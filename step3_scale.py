# -*- coding: utf-8 -*-
"""第 3 步：规模实验（当前主线）

关注点
------
不再追问"三维有没有增益"，而是回答：
    点数增加时，时间与内存怎么长？精度会不会掉？

两种扩展方式
------------
layers（默认）：逐层加入 3→22 层，点数自然增长，局部密度不变。
                这是最干净的规模曲线，不会因为抽样改变邻域结构。
spots：         固定 20 层，按目标点数随机抽样。密度会变，仅作补充。

测什么
------
- 伪 spot 构建耗时（累计）
- kNN 图构建耗时
- NNLS 读出耗时
- 进程 RSS（峰值由外部观察，这里记录采样点）
- 每个检查点的 MAE / Pearson

运行
----
    python step3_scale.py --mode layers --K 10 --knn 10
    python step3_scale.py --mode spots --targets 20000 50000 100000 180000
"""

import os
import time
import json
import argparse

import numpy as np
import pandas as pd
import psutil

import config
import common

PROC = psutil.Process()


def rss_mb():
    return PROC.memory_info().rss / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["layers", "spots"], default="layers")
    ap.add_argument("--layers", nargs="*", type=int,
                    default=list(range(3, 23)))
    ap.add_argument("--targets", nargs="*", type=int,
                    default=[20000, 50000, 100000, 180000])
    ap.add_argument("--K", type=int, default=config.K_CELLS)
    ap.add_argument("--knn", type=int, default=config.KNN_K)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoints", nargs="*", type=int, default=[3, 5, 8, 12, 16, 20],
                    help="在这些层之后记录一次（每一层都测会太慢）")
    args = ap.parse_args()

    os.makedirs(config.OUT_DIR, exist_ok=True)
    table = common.read_table()
    rng = np.random.default_rng(args.seed)

    rows = []
    Xs, Ts, Cs, Ls, Bs = [], [], [], [], []
    t_build = 0.0
    t_graph = 0.0
    t_nnls = 0.0

    def checkpoint(tag, n_layers):
        """在当前累积的数据上测建图与读出。"""
        nonlocal t_graph, t_nnls
        X = np.vstack(Xs); T = np.vstack(Ts); C = np.vstack(Cs); L = np.concatenate(Ls)
        B = np.mean(Bs, axis=0)

        z = (L - config.Z0_LAYER) * config.LAYER_SPACING_UM
        coords = np.column_stack([C, z])

        t0 = time.time()
        A = common.knn_graph(coords, args.knn)
        dt_g = time.time() - t0

        t0 = time.time()
        P = common.nnls_proportions(X, B)
        dt_n = time.time() - t0

        P = common.smooth(P, A, args.alpha)
        mae, r = common.evaluate(P, T)

        t_graph += dt_g
        t_nnls += dt_n
        shot = t_build + dt_g + dt_n          # 一次跑完的真实耗时
        cum = t_build + t_graph + t_nnls      # 含前面检查点的重复计算
        rows.append(dict(
            tag=tag, n_layers=n_layers, n_spots=len(X),
            spots_per_layer=len(X) / max(n_layers, 1),
            build_s=round(t_build, 2), graph_s=round(dt_g, 2), nnls_s=round(dt_n, 2),
            shot_s=round(shot, 2), cum_s=round(cum, 2),
            rss_mb=round(rss_mb(), 1),
            mae=round(mae, 5), pearson=round(r, 4),
            edges=int(A.nnz),
        ))
        print(f"  [{tag}] spots={len(X):,} layers={n_layers} "
              f"build={t_build:.1f}s graph={dt_g:.1f}s nnls={dt_n:.1f}s "
              f"rss={rss_mb():.0f}MB mae={mae:.5f} r={r:.4f}", flush=True)

    def add_layer(L0):
        nonlocal t_build
        t0 = time.time()
        cells = common.load_layer_cells(L0, table)
        n_type = len(cells["type_names"])
        B, test_mask = common.build_reference(cells, n_type)
        sub = dict(xy=cells["xy"][test_mask], M=cells["M"][test_mask],
                   types=cells["types"][test_mask])
        X, T, C = common.make_pseudospots(sub["xy"], sub["M"], sub["types"], args.K, rng)
        t_build += time.time() - t0
        Xs.append(X); Ts.append(T); Cs.append(C)
        Ls.append(np.full(len(X), L0, dtype=np.int32))
        Bs.append(B)
        del cells, sub
        return len(X)

    print(f"mode={args.mode} K={args.K} knn={args.knn} alpha={args.alpha}", flush=True)
    print(f"起始 RSS: {rss_mb():.0f} MB", flush=True)

    if args.mode == "layers":
        n = 0
        for L0 in args.layers:
            add_layer(L0)
            n += 1
            if L0 in args.checkpoints:
                checkpoint(f"L{args.layers[0]}..L{L0}", n)

    else:  # spots
        for L0 in args.layers:
            add_layer(L0)
        X = np.vstack(Xs); T = np.vstack(Ts); C = np.vstack(Cs); L = np.concatenate(Ls)
        B = np.mean(Bs, axis=0)
        for target in args.targets:
            m = min(target, len(X))
            idx = rng.choice(len(X), m, replace=False)
            Xs[:] = [X[idx]]; Ts[:] = [T[idx]]; Cs[:] = [C[idx]]; Ls[:] = [L[idx]]
            checkpoint(f"N{m}", len(args.layers))

    df = pd.DataFrame(rows)
    out = os.path.join(config.OUT_DIR, f"step3_scale_K{args.K}.csv")
    df.to_csv(out, index=False)
    with open(os.path.join(config.OUT_DIR, "step3_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print("\n", df.to_string(index=False), sep="")
    print(f"\n已写出 {out}")


if __name__ == "__main__":
    main()