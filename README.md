# polyp_prestudy

结肠息肉 Space-map（Xenium）三维解卷积的预实验代码。

围绕三个问题：

1. 相邻切片是否存在同一细胞跨层重复计数；
2. 伪 spot 规模增大时，时间与内存如何增长，瓶颈在哪；
3. 现有评测能否检出人为注入的跨层信号。

## 数据

原始数据不随仓库提供。解压后应包含：

```
raw/sec_{3..16,25..30}/{barcodes,features,matrix}.tsv.gz|mtx.gz
Table_4_Xenium-Polyp_Aligned.csv.gz
```

用环境变量 `GRAPHOT_DATA` 指向该目录：

```bash
set GRAPHOT_DATA=D:\data\polyp\结肠息肉原始数据
```

未设置时回退到作者本机路径。

约定：`sec_25`–`sec_30` 对应第 17–22 层；`matrix.mtx.gz` 为“特征 × 细胞”，需转置；541 个特征中 119 个是对照探针，需过滤。

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python run_all.py                    # 数据核查 + 跨层核查 + 规模实验 + 出图
python run_all.py --fast             # 只跑前两步
python run_all.py --with-injection   # 再加阳性对照
python run_all.py --full             # 全部，含 K=10 完整曲线
```

分步运行：

```bash
python step0_audit.py
python step1_crosslayer.py --pairs 3-4 10-11 20-21
python step3_scale.py --mode layers --K 5 --knn 10 --checkpoints 5 12 22
python step3_plot.py
python step4_graph_audit.py
python step2_injection.py --layers 3 4 5 6 --knn 10 --alpha 0.5 \
       --n_partner 1 --frac 0.2 --betas 0 0.3 0.6 0.9 --seeds 0 1 2
python step2_report.py
```

结果写入 `out/`，日志写入 `logs/`（两者都不入库）。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 路径、层号映射、K、k、α、种子 |
| `common.py` | 读数据、造伪 spot、建图、NNLS、评测 |
| `step0_audit.py` | 数据核查 |
| `step1_crosslayer.py` | 跨层重复计数的四类检验 |
| `step2_injection.py` | 阳性对照（注入跨层信号） |
| `step2_report.py` | 阳性对照汇总，按种子配对计算双重差分 |
| `step3_scale.py` | 规模实验，测时间、内存、精度 |
| `step3_plot.py` | 规模三联图 |
| `step4_graph_audit.py` | 图结构审计（跨层边比例） |
| `run_all.py` | 一键运行 |

## 主要结果

- 数据链路：20 个切片、1,814,457 个带标签细胞，与数据说明一致。
- 跨层重复：三对切片、四类检验均未发现同一细胞跨层重复计数；受 UMI 数量限制，只能表述为未发现。
- 规模：16.8 万伪 spot、约 40 秒、约 1.06 GB，时间近似线性；建图仅占约 1%，开销主要在点构造与逐点 NNLS 读出。
- 阳性对照：双重差分随注入强度单调上升，评测具备检出力但灵敏度有限。
- 二维基线若在全部点上用 xy 建图，跨层边占 74.4%，与 xyz 的 71.7% 接近，对照不成立；应按层单独建图。


## 环境

Python 3.10+，numpy、pandas、scipy、psutil、matplotlib。Windows 上实测。

## 说明

本仓库为预实验代码，读出使用 NNLS + 图平滑，不是 GraphOT 主模型；绝对精度不代表主模型性能。
