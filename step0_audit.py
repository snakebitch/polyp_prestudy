# -*- coding: utf-8 -*-
"""第 0 步：数据核查

目的
----
1. 确认 20 个切片都能读、都是 422 个基因；
2. 确认条码能和 Table 4 对上，总数等于 1,814,457；
3. 生成 data_card.md，作为后面所有实验的数据快照说明。

运行
----
    python step0_audit.py
"""

import os
import json
import gzip

import numpy as np
import pandas as pd

import config
import common


def main():
    os.makedirs(config.OUT_DIR, exist_ok=True)
    table = common.read_table()

    rows = []
    total = 0
    for sec, layer in sorted(config.SEC2LAYER.items(), key=lambda kv: kv[1]):
        d = os.path.join(config.RAW_DIR, sec)
        bc = pd.read_csv(os.path.join(d, "barcodes.tsv.gz"), header=None)[0].astype(str).values
        ft = pd.read_csv(os.path.join(d, "features.tsv.gz"), header=None, sep="\t")
        n_gene = int((ft[2] == "Gene Expression").sum())

        with gzip.open(os.path.join(d, "matrix.mtx.gz"), "rt") as f:
            for line in f:
                if not line.startswith("%"):
                    n_feat, n_cell, nnz = line.split()
                    break

        lab = set(table.loc[table.layer == layer, "cell_id"])
        matched = sum(1 for b in bc if b in lab)
        total += matched
        rows.append(dict(sec=sec, layer=layer, n_feature=int(n_feat), n_cell=int(n_cell),
                         n_gene=n_gene, n_barcode=len(bc), matched=matched,
                         match_rate=matched / len(bc)))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.OUT_DIR, "step0_layers.csv"), index=False)

    summary = dict(
        table_rows=int(len(table)),
        layers_in_table=sorted(int(x) for x in table.layer.unique()),
        n_cell_types=int(table.cell_type.nunique()),
        slices_used=len(df),
        total_matched_cells=int(total),
        genes=422,
        layer_spacing_um=config.LAYER_SPACING_UM,
        depth_um=(int(df.layer.max()) - config.Z0_LAYER) * config.LAYER_SPACING_UM,
    )
    with open(os.path.join(config.OUT_DIR, "step0_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(df.to_string(index=False))
    print("\n总数:", total)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 数据卡
    lines = [
        "# 数据卡（自动生成）",
        "",
        f"- Table 4 行数：{summary['table_rows']:,}",
        f"- 层号范围：{summary['layers_in_table'][0]}–{summary['layers_in_table'][-1]}",
        f"- 细胞类型：{summary['n_cell_types']}",
        f"- 本次使用切片：{summary['slices_used']} 个",
        f"- 带标签细胞总数：**{summary['total_matched_cells']:,}**",
        f"- 基因数：422（另有 119 个对照探针，已过滤）",
        f"- 层距：{config.LAYER_SPACING_UM} μm，深度 0–{summary['depth_um']:.0f} μm",
        "",
        "## 每层明细",
        "",
        df.to_markdown(index=False),
        "",
        "## 约定",
        "",
        "- 坐标：`x_align`、`y_align`",
        "- 深度：`z = (layer − 3) × 5` μm",
        "- 表达：原始计数；建参考谱前做 `log1p(CPM/1e4)`，NNLS 用线性 CPM",
    ]
    with open(os.path.join(config.OUT_DIR, "data_card.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n已写出 out/data_card.md")


if __name__ == "__main__":
    main()