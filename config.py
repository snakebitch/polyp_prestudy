# -*- coding: utf-8 -*-
"""全局配置：路径、层映射、实验参数。

改这里就够了，其他脚本不要硬编码路径。
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- 数据路径 ----------------
# 数据体积较大，不随代码发布。请用环境变量 GRAPHOT_DATA 指向解压后的数据目录，
# 例如：set GRAPHOT_DATA=D:\data\polyp\结肠息肉原始数据
DATA_ROOT = os.environ.get(
    "GRAPHOT_DATA",
    r"E:\GraphOT_team\data\polyp\结肠息肉原始数据",
)
RAW_DIR   = os.path.join(DATA_ROOT, "raw")
TABLE_CSV = os.path.join(DATA_ROOT, "Table_4_Xenium-Polyp_Aligned.csv.gz")

# 输出目录：默认在脚本同级的 out/，可用 GRAPHOT_OUT 覆盖
OUT_DIR = os.environ.get("GRAPHOT_OUT", os.path.join(HERE, "out"))

# ---------------- 层号映射 ----------------
# 原始切片文件名 sec_N 与 Table 4 的 layer 列不一致（sec_25..30 -> 17..22）
SEC2LAYER = {f"sec_{i}": i for i in range(3, 17)}
SEC2LAYER.update({f"sec_{i}": i - 8 for i in range(25, 31)})

# 本次预实验使用的层（数据共 20 层，这里默认取前 6 层做速度可控的实验）
DEFAULT_LAYERS = [3, 4, 5, 6, 7, 8]

# ---------------- 物理量 ----------------
LAYER_SPACING_UM = 5.0          # 层距，微米
Z0_LAYER = 3                    # 深度零点所在层号

def layer_to_z(layer):
    """层号 -> 深度（微米）。"""
    return (layer - Z0_LAYER) * LAYER_SPACING_UM

# ---------------- 伪 spot 与建图 ----------------
K_CELLS = 10        # 粒度：每个伪 spot 聚多少个细胞
KNN_K   = 6         # 图：每个点的邻居数
ALPHA   = 0.5       # 图平滑强度

# ---------------- 随机种子 ----------------
SEEDS = [0, 1, 2]