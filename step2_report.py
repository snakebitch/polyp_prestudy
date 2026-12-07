# -*- coding: utf-8 -*-
"""把 step2 的结果整理成一页纸（Markdown）。

为什么用 DiD
------------
3D 与 2D 的差在 β=0 时就已经存在（数据本身有微弱的深度连续性）。
要判断"评测能不能测出注入信号"，必须看这个差**相对 β=0 增加了多少**：

    DiD(β, seed) = [3d - 2d](β, seed) - [3d - 2d](0, seed)

按种子配对计算，再报均值 ± 标准差，"单调上升"才不是噪声。

用法：
    python step2_report.py
"""

import os
import numpy as np
import pandas as pd

import config

CSV = os.path.join(config.OUT_DIR, "step2_injection.csv")
MD = os.path.join(config.OUT_DIR, "step2_summary.md")


def main():
    df = pd.read_csv(CSV)
    p = (df.pivot_table(index=["seed", "beta"], columns="method", values="pearson")
           .reset_index())
    p["gap"] = p["3d"] - p["2d"]

    base = p[p.beta == 0].set_index("seed")["gap"]
    p["did"] = p["gap"] - p["seed"].map(base)

    mean = p.groupby("beta")[["gap", "did"]].mean()
    std = p.groupby("beta")[["gap", "did"]].std()
    per_seed = p.pivot(index="beta", columns="seed", values="did")

    lines = ["# 阳性对照结果（自动生成）", "",
             f"- 记录数：{len(df)}（β {p.beta.nunique()} 档 × 3 种读出 × 种子 {sorted(int(x) for x in p.seed.unique())}）",
             f"- 被注入 spot 数：{int(df[df.method == '3d'].n_injected.iloc[0]):,}",
             "", "## 主表", "",
             "| β | none r | 2d r | 3d r | 3d-2d | **DiD（均值±标准差）** |",
             "|---|---|---|---|---|---|"]
    for b in sorted(mean.index):
        sub = p[p.beta == b]
        r = {m: float(sub[m].mean()) for m in ['none', '2d', '3d'] if m in sub.columns}
        lines.append(f"| {b:.1f} | {r.get('none', np.nan):.3f} | {r.get('2d', np.nan):.3f} | "
                     f"{r.get('3d', np.nan):.3f} | {mean.loc[b, 'gap']:+.4f} | "
                     f"**{mean.loc[b, 'did']:+.4f} ± {std.loc[b, 'did']:.4f}** |")

    lines += ["", "## 每个种子的 DiD", "",
              "| β | " + " | ".join(f"seed {int(s)}" for s in per_seed.columns) + " |",
              "|---|" + "---|" * len(per_seed.columns)]
    for b in per_seed.index:
        vals = " | ".join(f"{per_seed.loc[b, s]:+.4f}" for s in per_seed.columns)
        lines.append(f"| {b:.1f} | {vals} |")

    dids = mean["did"].values
    monotone = bool(np.all(np.diff(dids) > 0))
    n_seed_mono = int(sum(np.all(np.diff(per_seed.loc[:, s].values) > 0) for s in per_seed.columns))
    top, sd_top = dids[-1], std["did"].iloc[-1]

    lines += ["", "## 怎么读", "",
              "`3d-2d` 是原始差值；`DiD` 是相对 β=0 的增量，并按种子配对，",
              "所以它的标准差只反映注入效应本身的波动，不掺种子间的基线差异。", "",
              f"- β 最大时 DiD = **{top:+.4f} ± {sd_top:.4f}**（约 {abs(top / sd_top):.0f} 个标准差）；",
              f"- 均值是否单调上升：**{'是' if monotone else '否'}**；",
              f"- 种子层面单调的个数：**{n_seed_mono} / {len(per_seed.columns)}**；",
              "",
              "判读：",
              "- DiD 显著大于 0 且随 β 上升 → 评测**有检出力**；",
              "- 但绝对值很小（0.01 量级）→ 只能说能检出，不能说足够灵敏；",
              "- 若要主张评测可靠，还需要在 α、k 的网格上都保持为正。"]

    with open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n已写出 {MD}")


if __name__ == "__main__":
    main()