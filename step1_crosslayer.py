# -*- coding: utf-8 -*-
"""第 1 步：跨层重复计数核查

研究问题：相邻切片是否出现同一细胞跨层；如果是，对深度结构有何影响

四个检验
--------
A. 条码重叠：相邻两层的 barcodes 是否有重复。有重复 = 同一个分割对象出现在两层。
B. 近邻距离：相邻层最近邻距离分布，和"隔 3 层"比。
C. 表达相关：按距离分箱，算跨层点对的表达相关系数。
   如果同一细胞被切两半，d≈0 处相关系数应该明显高于远距离。
D. 低计数检验：d<2 μm 的点对，计数是否只有普通细胞的一半（被切开则计数偏低）。

运行
----
    python step1_crosslayer.py --pairs 3-4 10-11 20-21
"""

import os
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config
import common


def barcode_overlap(secs):
    sets = {}
    for s in secs:
        p = os.path.join(config.RAW_DIR, s, "barcodes.tsv.gz")
        sets[s] = set(pd.read_csv(p, header=None)[0].astype(str))
    out = []
    keys = list(sets)
    for a, b in zip(keys[:-1], keys[1:]):
        inter = len(sets[a] & sets[b])
        out.append(dict(a=a, b=b, n_a=len(sets[a]), n_b=len(sets[b]),
                        overlap=inter, rate=inter / min(len(sets[a]), len(sets[b]))))
    return pd.DataFrame(out)


def nn_distance(xy_a, xy_b, n_sample=20000, rng=None):
    rng = rng or np.random.default_rng(0)
    A = xy_a if len(xy_a) <= n_sample else xy_a[rng.choice(len(xy_a), n_sample, replace=False)]
    B = xy_b if len(xy_b) <= n_sample else xy_b[rng.choice(len(xy_b), n_sample, replace=False)]
    d, _ = cKDTree(B).query(A, k=1)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=["3-4", "10-11", "20-21"])
    ap.add_argument("--layers-for-overlap", default="3-4-5-6")
    args = ap.parse_args()

    table = common.read_table()
    os.makedirs(config.OUT_DIR, exist_ok=True)

    # ---------- A 条码重叠 ----------
    layers = [int(x) for x in args.layers_for_overlap.split("-")]
    secs = [[s for s, l in config.SEC2LAYER.items() if l == L][0] for L in layers]
    ov = barcode_overlap(secs)
    ov.to_csv(os.path.join(config.OUT_DIR, "step1_barcode_overlap.csv"), index=False)
    print("\n[A] 相邻层条码重叠")
    print(ov.to_string(index=False))

    # ---------- B/C/D 逐对 ----------
    rows, corr_rows, count_rows = [], [], []
    for pair in args.pairs:
        l1, l2 = [int(x) for x in pair.split("-")]
        c1 = common.load_layer_cells(l1, table)
        c2 = common.load_layer_cells(l2, table)

        # B 距离
        d_adj = nn_distance(c1["xy"], c2["xy"])
        # 隔 3 层做对照；超出数据包范围（如 21+2=23）就跳过
        avail = set(config.SEC2LAYER.values())
        l3 = l2 + 2
        if l3 in avail:
            c3 = common.load_layer_cells(l3, table)
            d_far = nn_distance(c1["xy"], c3["xy"])
        else:
            d_far = None   # 数据包内没有这一层，跳过对照
        rows.append(dict(pair=pair,
                         med_adj=float(np.median(d_adj)),
                         p2_adj=float((d_adj < 2).mean()),
                         med_far=float(np.median(d_far)) if d_far is not None else np.nan,
                         p2_far=float((d_far < 2).mean()) if d_far is not None else np.nan))

        # C 表达相关（只取两层都能匹配上的细胞）
        rng = np.random.default_rng(0)
        tree = cKDTree(c2["xy"])
        d, idx = tree.query(c1["xy"], k=1)

        lib1 = np.asarray(c1["M"].sum(1)).ravel(); lib1[lib1 == 0] = 1
        lib2 = np.asarray(c2["M"].sum(1)).ravel(); lib2[lib2 == 0] = 1
        A = np.log1p(c1["M"].multiply(1e4 / lib1[:, None]).toarray())
        B = np.log1p(c2["M"].multiply(1e4 / lib2[:, None]).toarray())

        for lo, hi in [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20)]:
            sel = np.where((d >= lo) & (d < hi))[0]
            if len(sel) == 0:
                continue
            sel = rng.choice(sel, min(300, len(sel)), replace=False)
            rs = []
            for i in sel:
                a, b = A[i], B[idx[i]]
                if a.std() == 0 or b.std() == 0:
                    continue
                rs.append(np.corrcoef(a, b)[0, 1])
            corr_rows.append(dict(pair=pair, lo=lo, hi=hi, n=len(sel),
                                  mean_r=float(np.nanmean(rs)) if rs else np.nan))

        # D 低计数：近邻对 vs 全体
        near = np.where(d < 2)[0]
        if len(near) > 0:
            near = rng.choice(near, min(500, len(near)), replace=False)
            count_rows.append(dict(pair=pair,
                                   near_median=float(np.median(c1["counts"][near])),
                                   all_median=float(np.median(c1["counts"])),
                                   ratio=float(np.median(c1["counts"][near]) / np.median(c1["counts"]))))

    dist = pd.DataFrame(rows)
    corr = pd.DataFrame(corr_rows)
    cnt = pd.DataFrame(count_rows)
    dist.to_csv(os.path.join(config.OUT_DIR, "step1_distance.csv"), index=False)
    corr.to_csv(os.path.join(config.OUT_DIR, "step1_corr.csv"), index=False)
    cnt.to_csv(os.path.join(config.OUT_DIR, "step1_counts.csv"), index=False)

    print("\n[B] 最近邻距离（相邻 vs 隔层）")
    print(dist.to_string(index=False))
    print("\n[C] 表达相关 vs 距离")
    print(corr.to_string(index=False))
    print("\n[D] 近邻对的计数水平")
    print(cnt.to_string(index=False))

    print("\n判断标准：")
    print("  - A 重叠率若为 0，说明不存在同一分割对象跨层；")
    print("  - C 若 d<1 μm 的 r 明显高于 d>5 μm，才提示同一细胞被切两半；")
    print("  - D 若近邻对计数只有全体的一半，也提示被切开。")


if __name__ == "__main__":
    main()