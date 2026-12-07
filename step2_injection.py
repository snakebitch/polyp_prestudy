# -*- coding: utf-8 -*-
"""第 2 步：阳性对照（"测试的测试"）

问题
----
研究问题：这套伪 spot 评测，能不能测出三维的价值？

思路
----
在数据里人为注入一个"只有深度方向才能利用"的信号，然后看三维图能不能把它检出来。

具体做法
--------
1. 按层造伪 spot，得到表达 X、真值 T、质心 C、层号；
2. 对相邻两层 (L, L+1)，按 xy 最近邻把两层的 spot 配对；
3. 随机选一部分 L 层的 spot，把它的信号和配对 spot 混合：
       X' = (1-β)·X + β·X_pair
       T' = (1-β)·T + β·T_pair
   β 越大，这个 spot 的真值越依赖"下一层"的信息。
4. 三种读出对比：
       none : 直接 NNLS，不用图
       2d   : NNLS + xy 图平滑
       3d   : NNLS + xyz 图平滑
5. 只在被注入的 spot 上算指标。

判读
----
- β=0 时三种方法应当一致（ sanity check ）；
- β>0 时，如果 3d 明显优于 2d 与 none，说明评测有检出力；
- 如果 3d 也不动，说明这套评测对深度信号是"盲"的。

运行
----
    python step2_injection.py --layers 3 4 5 6 7 8 --K 10 --betas 0 0.2 0.4 0.6
"""

import os
import argparse
import json

import numpy as np
import pandas as pd

import config
import common


def build_all(layers, K, rng):
    """逐层造伪 spot，返回堆叠后的数组。"""
    table = common.read_table()
    Xs, Ts, Cs, Ls = [], [], [], []
    Bs = []
    n_type = None

    for L in layers:
        cells = common.load_layer_cells(L, table)
        if n_type is None:
            n_type = len(cells["type_names"])

        B, test_mask = common.build_reference(cells, n_type)
        Bs.append(B)

        sub = dict(xy=cells["xy"][test_mask], M=cells["M"][test_mask],
                   types=cells["types"][test_mask], counts=cells["counts"][test_mask])
        X, T, C = common.make_pseudospots(sub["xy"], sub["M"], sub["types"], K, rng)
        Xs.append(X); Ts.append(T); Cs.append(C)
        Ls.append(np.full(len(X), L, dtype=np.int32))
        print(f"  layer {L}: {len(X):,} spots")

    X = np.vstack(Xs); T = np.vstack(Ts); C = np.vstack(Cs); L = np.concatenate(Ls)
    B = np.mean(Bs, axis=0)
    return X, T, C, L, B, n_type


def inject(X, T, C, L, beta, frac, rng, n_partner=1):
    """构造"只有跨层才能利用"的信号。

    对相邻两层 (L, L+1)：
      1. 随机选 L 层一部分 spot，按 xy 最近邻在 L+1 找配对点；
      2. 把配对点改写成这个 spot 的"干净副本"（表达与真值都复制过去），
         相当于假设相邻层是同一块组织的另一次测量；
      3. 把这个 spot 自己的计数按 (1-β) 降采样，使它单看时很噪；
    于是：
      - 不用图 / 只用平面图 → 只能拿到噪声版本；
      - 用三维图 → 能借到配对点的干净信息。

    beta 是"降采样强度"：0 表示不降采样，1 表示计数全部丢失。
    """
    X2, T2 = X.copy(), T.copy()
    sel_mask = np.zeros(len(X), dtype=bool)

    for L0 in np.unique(L):
        i0 = np.where(L == L0)[0]
        i1 = np.where(L == L0 + 1)[0]
        if len(i1) == 0:
            continue

        from scipy.spatial import cKDTree
        if beta <= 0:
            # β=0：只记录将被注入的位置，不做任何修改（干净基线）
            pick = rng.choice(i0, int(len(i0) * frac), replace=False)
            sel_mask[pick] = True
            continue

        m = min(n_partner, len(i1))
        _, js = cKDTree(C[i1]).query(C[i0], k=m)
        if m == 1:
            js = js[:, None]

        pick = rng.choice(i0, int(len(i0) * frac), replace=False)
        pos = {v: k for k, v in enumerate(i0)}          # 全局下标 -> 在 i0 中的位置
        rows = np.array([pos[p] for p in pick])

        # 1) 把干净副本写进相邻层最近的 m 个点（增强跨层证据）
        for col in range(m):
            pair = i1[js[rows, col]]
            X2[pair] = X[pick]
            T2[pair] = T[pick]

        # 2) 被注入点降采样
        keep = max(0.0, 1.0 - beta)
        for i in pick:
            row = X[i]
            tot = float(row.sum())
            if tot <= 0:
                continue
            n_keep = int(tot * keep)
            if n_keep <= 0:
                X2[i] = 0
            else:
                p = row.astype(np.float64)
                p = p / p.sum()
                p[-1] = max(0.0, 1.0 - p[:-1].sum())   # 防止浮点误差导致和 > 1
                X2[i] = rng.multinomial(n_keep, p).astype(np.float32)
        sel_mask[pick] = True

    return X2, T2, sel_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", nargs="*", type=int, default=config.DEFAULT_LAYERS)
    ap.add_argument("--K", type=int, default=config.K_CELLS)
    ap.add_argument("--knn", type=int, default=config.KNN_K)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    ap.add_argument("--betas", nargs="*", type=float, default=[0.0, 0.2, 0.4, 0.6])
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--n_partner", type=int, default=1,
                    help="把干净副本写进相邻层最近的几个点，默认 1")
    ap.add_argument("--seeds", nargs="*", type=int, default=config.SEEDS)
    args = ap.parse_args()

    os.makedirs(config.OUT_DIR, exist_ok=True)
    rows = []

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        print(f"\n=== seed {seed} ===")
        X, T, C, L, B, n_type = build_all(args.layers, args.K, rng)

        # 两种图只建一次（结构不随 beta 变）
        z = (L - config.Z0_LAYER) * config.LAYER_SPACING_UM
        coords3d = np.column_stack([C, z])
        A2 = common.per_layer_graph(C, L, args.knn)   # 二维：每层单独建图
        A3 = common.knn_graph(coords3d, args.knn)      # 三维：xyz 一起建图

        for beta in args.betas:
            Xi, Ti, mask = inject(X, T, C, L, beta, args.frac,
                                  np.random.default_rng(seed + 1000), args.n_partner)
            P0 = common.nnls_proportions(Xi, B)
            P2 = common.smooth(P0, A2, args.alpha)
            P3 = common.smooth(P0, A3, args.alpha)

            for name, P in [("none", P0), ("2d", P2), ("3d", P3)]:
                mae, r = common.evaluate(P[mask], Ti[mask])
                rows.append(dict(seed=seed, beta=beta, method=name,
                                 n_injected=int(mask.sum()), mae=mae, pearson=r))
            print(f"  beta={beta:.1f}  done ({mask.sum():,} injected spots)")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(config.OUT_DIR, "step2_injection.csv")
    df.to_csv(out_csv, index=False)

    piv = df.groupby(["beta", "method"])[["mae", "pearson"]].agg(["mean", "std"]).round(4)
    print("\n汇总（均值±标准差）")
    print(piv.to_string())

    with open(os.path.join(config.OUT_DIR, "step2_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"\n已写出 {out_csv}")

    print("\n判读：")
    print("  beta=0 三种方法应基本一致；")
    print("  beta 增大时，若 3d 的 pearson 上升、mae 下降且明显优于 2d，说明评测有检出力；")
    print("  若 3d 与 2d 的差距不随 beta 增大而扩大，说明这套评测测不出深度信号。")


if __name__ == "__main__":
    main()