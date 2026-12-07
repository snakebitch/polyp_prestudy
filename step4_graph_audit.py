# -*- coding: utf-8 -*-
"""第 4 步：图结构审计

用途
----
核实"按 xy 在全部点上建 kNN，会不会连出跨层边"这一判断。
文档 3.5 节引用的两个比例由本脚本生成。

做法
----
对同一批伪 spot，分别用 xy 与 xyz 建 k=6 的 kNN 图，
统计**无向边**中两端属于不同层的比例。

运行
----
    python step4_graph_audit.py
"""

import os
import numpy as np
from scipy.spatial import cKDTree

import config
import common


def undirected_cross_frac(coords, layers, k=6):
    """返回 (跨层边占比, 边数, 平均度)。边按无向去重统计。"""
    _, idx = cKDTree(coords).query(coords, k=k + 1)
    a = np.repeat(np.arange(len(coords)), k)
    b = idx[:, 1:].reshape(-1)

    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    keep = lo != hi
    edges = np.unique(np.stack([lo[keep], hi[keep]], axis=1), axis=0)

    cross = (layers[edges[:, 0]] != layers[edges[:, 1]]).mean()
    return float(cross), len(edges), 2 * len(edges) / len(coords)


def main():
    table = common.read_table()
    rng = np.random.default_rng(config.SEEDS[0])

    layers = [3, 4, 5]
    Cs, Ls = [], []
    for L in layers:
        cells = common.load_layer_cells(L, table)
        n_type = len(cells["type_names"])
        B, test_mask = common.build_reference(cells, n_type)
        sub = dict(xy=cells["xy"][test_mask], M=cells["M"][test_mask],
                   types=cells["types"][test_mask])
        X, T, C = common.make_pseudospots(sub["xy"], sub["M"], sub["types"],
                                          config.K_CELLS, rng)
        Cs.append(C)
        Ls.append(np.full(len(C), L, dtype=np.int32))

    C = np.vstack(Cs)
    L = np.concatenate(Ls)
    z = (L - config.Z0_LAYER) * config.LAYER_SPACING_UM
    xyz = np.column_stack([C, z])

    print(f"层: {layers}，伪 spot 总数 {len(C):,}，K={config.K_CELLS}，k={config.KNN_K}")

    for name, coords in [("全部点按 xy", C), ("全部点按 xyz", xyz)]:
        frac, n_edge, deg = undirected_cross_frac(coords, L, config.KNN_K)
        print(f"  {name} 建图：跨层边 {frac*100:.1f}%   边数 {n_edge:,}   平均度 {deg:.1f}")

    # 对照：每层单独建图，跨层边必然为 0
    A = common.per_layer_graph(C, L, config.KNN_K)
    row = A.getrow(0).toarray().ravel()
    nbr = np.where(row > 0)[0]
    print(f"  每层单独建图：点 0 的邻居层号 {sorted(set(L[nbr].tolist()))}")


if __name__ == "__main__":
    main()