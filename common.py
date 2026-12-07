# -*- coding: utf-8 -*-
"""公共函数：读数据、造伪 spot、建图、NNLS、评测。

设计原则
--------
1. 每个函数只做一件事，便于单独调用和检查；
2. 所有随机过程都接收 rng，保证可复现；
3. 内存友好：逐层处理，不一次性把 20 层读进内存。
"""

import os
import gzip

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import cKDTree
from scipy.optimize import nnls

import config


# =====================================================================
# 1. 读数据
# =====================================================================
def read_table(path=None):
    """读 Table 4，只保留需要的列。"""
    path = path or config.TABLE_CSV
    return pd.read_csv(
        path,
        usecols=["cell_id", "layer", "x_align", "y_align", "cell_type", "nCount_RNA"],
    )


def read_layer(sec):
    """读一个切片的 10x 矩阵，返回 (barcodes, gene_names, cells x genes 稀疏矩阵)。

    矩阵文件是"特征 x 细胞"，这里转置并只保留 Gene Expression 的 422 行。
    """
    d = os.path.join(config.RAW_DIR, sec)
    bc = pd.read_csv(os.path.join(d, "barcodes.tsv.gz"), header=None)[0].astype(str).values
    ft = pd.read_csv(os.path.join(d, "features.tsv.gz"), header=None, sep="\t")

    is_gene = (ft[2] == "Gene Expression").values
    genes = ft.loc[is_gene, 1].astype(str).values

    with gzip.open(os.path.join(d, "matrix.mtx.gz"), "rb") as f:
        M = sio.mmread(f).tocsr()

    M = M[np.where(is_gene)[0], :].T.tocsr().astype(np.float32)  # cells x genes
    return bc, genes, M


def load_layer_cells(layer, table=None):
    """读某一层，并对齐 Table 4 的坐标与类型。

    返回 dict：
        bc     : 保留下来的条码
        M      : cells x genes（原始计数）
        xy     : (n,2) 对齐后的平面坐标
        types  : (n,) 类型 id（0..n_types-1）
        counts : (n,) 每个细胞的总计数
        type_names : 类型名列表
    """
    table = table if table is not None else read_table()
    cands = [s for s, l in config.SEC2LAYER.items() if l == layer]
    if not cands:
        avail = sorted(set(config.SEC2LAYER.values()))
        raise KeyError(f"层 {layer} 不在本次数据包内（可用层 {avail[0]}–{avail[-1]}）")
    sec = cands[0]
    bc, genes, M = read_layer(sec)

    sub = table[table.layer == layer].set_index("cell_id")
    has = np.array([b in sub.index for b in bc])
    bc = bc[has]
    M = M[has]

    sub = sub.loc[bc]
    xy = sub[["x_align", "y_align"]].values.astype(np.float64)

    names = sorted(table.cell_type.dropna().unique().tolist())
    name2id = {n: i for i, n in enumerate(names)}
    types = np.array([name2id.get(t, -1) for t in sub.cell_type.values], dtype=np.int32)

    ok = types >= 0
    return dict(bc=bc[ok], M=M[ok], xy=xy[ok], types=types[ok],
                counts=np.asarray(M[ok].sum(1)).ravel(),
                type_names=names, genes=genes)


# =====================================================================
# 2. 造伪 spot
# =====================================================================
def make_pseudospots(xy, M, types, K, rng):
    """同一层内，把空间相邻的 K 个细胞聚成一个伪 spot。

    做法：随机打乱顺序，每次取一个未被占用的细胞，用它的 K 近邻（同样未被占用）
    组成一个 spot。这样保证每个细胞最多用一次（无重叠）。

    返回：
        X : (n_spot, n_gene) 表达（计数求和）
        T : (n_spot, n_type) 真值比例
        C : (n_spot, 2) 质心坐标
    """
    n, n_type = xy.shape[0], int(types.max()) + 1
    tree = cKDTree(xy)
    assigned = np.zeros(n, dtype=bool)

    groups = []
    for i in rng.permutation(n):
        if assigned[i]:
            continue
        k_probe = min(K * 4, n)
        cand = tree.query(xy[i], k=k_probe)[1]
        grp = [j for j in cand if not assigned[j]][:K]
        if len(grp) < K:
            continue
        assigned[grp] = True
        groups.append(np.array(grp))

    X = np.zeros((len(groups), M.shape[1]), dtype=np.float32)
    T = np.zeros((len(groups), n_type), dtype=np.float32)
    C = np.zeros((len(groups), 2), dtype=np.float64)
    for s, g in enumerate(groups):
        X[s] = np.asarray(M[g].sum(0)).ravel()
        binc = np.bincount(types[g], minlength=n_type).astype(np.float32)
        T[s] = binc / K
        C[s] = xy[g].mean(0)
    return X, T, C


# =====================================================================
# 3. 参考谱
# =====================================================================
def build_reference(cells, n_type, split=0.5):
    """用一半细胞建参考谱（按类型求均值）。

    用 x 的中位数把细胞分成两半：一半做参考，另一半造伪 spot，
    避免参考谱里混进被测细胞。
    """
    x = cells["xy"][:, 0]
    cut = np.median(x)
    ref_mask = x <= cut

    M, types = cells["M"], cells["types"]
    lib = np.asarray(M.sum(1)).ravel()
    lib[lib == 0] = 1
    Xcpm = M.multiply(1e4 / lib[:, None]).tocsr()

    B = np.zeros((n_type, M.shape[1]), dtype=np.float32)
    for t in range(n_type):
        sel = ref_mask & (types == t)
        if sel.sum() == 0:
            continue
        B[t] = np.asarray(Xcpm[sel].mean(0)).ravel()
    return B, ~ref_mask


# =====================================================================
# 4. 读出：NNLS
# =====================================================================
def nnls_proportions(X, B, batch_note=True):
    """对每个 spot 解非负最小二乘，得到比例。

    X : (n_spot, n_gene) 计数
    B : (n_type, n_gene) 参考谱
    返回 π：(n_spot, n_type)，每行和为 1
    """
    lib = X.sum(1)
    lib[lib == 0] = 1
    Xn = X / lib[:, None]
    Bt = B.T

    n_type = B.shape[0]
    P = np.zeros((X.shape[0], n_type), dtype=np.float32)
    for i in range(X.shape[0]):
        coef, _ = nnls(Bt, Xn[i])
        s = coef.sum()
        P[i] = coef / s if s > 0 else 1.0 / n_type
    return P


# =====================================================================
# 5. 建图与平滑
# =====================================================================
def knn_graph(coords, k):
    """kNN 图，返回对称化、行归一化的稀疏邻接矩阵（csr）。"""
    from scipy.sparse import csr_matrix
    n = coords.shape[0]
    k = min(k, n - 1)
    _, idx = cKDTree(coords).query(coords, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].reshape(-1)
    A = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    A = A + A.T
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    from scipy.sparse import diags
    D = diags(1.0 / deg)
    return D @ A


def per_layer_graph(coords, layers, k):
    """每层单独建 kNN 图，再拼成块对角矩阵。

    这是真正的"二维"基线：只用平面内邻居，绝不跨层。
    注意：如果直接在所有点的 xy 上建图，不同层的点坐标几乎重合，
    会连出大量"竖直方向"的边，那已经不是二维基线了。
    """
    from scipy.sparse import block_diag
    blocks = [knn_graph(coords[layers == l], k) for l in np.unique(layers)]
    return block_diag(blocks).tocsr()


def smooth(P, A, alpha):
    """图平滑：π' = (1-α)π + α·mean(邻居π)，再归一化。"""
    Pn = A @ P
    Q = (1 - alpha) * P + alpha * Pn
    s = Q.sum(1, keepdims=True)
    s[s == 0] = 1
    return Q / s


# =====================================================================
# 6. 评测
# =====================================================================
def evaluate(P, T, min_support=1e-6):
    """返回 MAE 与逐类型 Pearson 均值。

    只对真值非零的类型算 Pearson（全零时相关无定义）。
    """
    mae = float(np.abs(P - T).mean())
    rs = []
    for t in range(T.shape[1]):
        t_true = T[:, t]
        if t_true.std() < 1e-8:
            continue
        r = np.corrcoef(P[:, t], t_true)[0, 1]
        if np.isfinite(r):
            rs.append(r)
    return mae, float(np.mean(rs)) if rs else float("nan")