# -*- coding: utf-8 -*-
"""把 step3 的规模实验结果画成三联图（K=10 与 K=5 两条曲线）。

左：点数 - 端到端耗时（对数坐标）
中：点数 - 进程内存
右：点数 - 精度（Pearson）

用法：
    python step3_plot.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

import config

FP = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
FPB = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
OUT = os.path.join(config.OUT_DIR, "step3_scale.png")


def load(k):
    p = os.path.join(config.OUT_DIR, f"step3_scale_K{k}.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p).sort_values("n_spots")


def main():
    files = {k: load(k) for k in (10, 5)}
    files = {k: v for k, v in files.items() if v is not None}
    colors = {10: "#2F63C8", 5: "#B3562F"}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=200)

    ax = axes[0]
    for k, df in files.items():
        ax.plot(df.n_spots, df.shot_s, "o-", color=colors[k], lw=1.4, ms=4, label=f"K={k}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("伪 spot 数", fontproperties=FP, fontsize=9)
    ax.set_ylabel("单次端到端耗时 (s)", fontproperties=FP, fontsize=9)
    ax.set_title("时间随点数增长", fontproperties=FPB, fontsize=10)
    ax.grid(alpha=0.3, ls=":"); ax.legend(prop=FP, fontsize=8)

    ax = axes[1]
    for k, df in files.items():
        ax.plot(df.n_spots, df.rss_mb, "o-", color=colors[k], lw=1.4, ms=4, label=f"K={k}")
    ax.set_xscale("log")
    ax.set_xlabel("伪 spot 数", fontproperties=FP, fontsize=9)
    ax.set_ylabel("进程 RSS (MB)", fontproperties=FP, fontsize=9)
    ax.set_title("内存随点数变化", fontproperties=FPB, fontsize=10)
    ax.grid(alpha=0.3, ls=":"); ax.legend(prop=FP, fontsize=8)

    ax = axes[2]
    for k, df in files.items():
        ax.plot(df.n_spots, df.pearson, "o-", color=colors[k], lw=1.4, ms=4, label=f"Pearson K={k}")
    ax.set_xscale("log")
    ax.set_xlabel("伪 spot 数", fontproperties=FP, fontsize=9)
    ax.set_ylabel("Pearson", fontproperties=FP, fontsize=9)
    ax.set_title("精度随点数变化", fontproperties=FPB, fontsize=10)
    ax.grid(alpha=0.3, ls=":"); ax.legend(prop=FP, fontsize=8)

    for a in axes:
        for lab in a.get_xticklabels() + a.get_yticklabels():
            lab.set_fontproperties(FP); lab.set_fontsize(8)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"已写出 {OUT}")


if __name__ == "__main__":
    main()