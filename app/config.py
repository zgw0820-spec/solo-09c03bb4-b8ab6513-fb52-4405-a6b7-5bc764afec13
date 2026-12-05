"""全局固定配置：图像质检分类模型结构、内置两批特征与训练超参。

本试跑保持图像质检模型原定的整批（full-batch）训练批大小不变：
先训练 16 条样本的小批，再训练 64 条样本的大批；每批只做一次
全批量梯度下降更新。重算激活的目的是在不缩小批大小的前提下压缩
激活内存峰值。
"""

from __future__ import annotations

# 24 维图像质检手工特征（亮度/对比度/清晰度/噪声/缺陷统计等）
INPUT_DIM: int = 24

# 5 个隐藏层的宽度（逐层加宽，使大批上的单层激活体积有明显差异）
HIDDEN_SIZES: tuple[int, ...] = (32, 48, 64, 96, 128)

# 4 个质检判定类别：合格 / 轻微缺陷 / 严重缺陷 / 拒收
NUM_CLASSES: int = 4
LABEL_NAMES: tuple[str, ...] = ("合格", "轻微缺陷", "严重缺陷", "拒收")

# 两批内置特征：先小批后大批（批大小保持模型原定配置，不随显存/内存上限缩小）
BATCH_SIZES: tuple[int, ...] = (16, 64)
BATCH_NAMES: tuple[str, ...] = ("small", "large")
BATCH_LABELS_ZH: tuple[str, ...] = ("小批(16)", "大批(64)")

# Dropout（反置 dropout）保留概率
DEFAULT_KEEP_PROB: float = 0.8

# 全批量 SGD 学习率
DEFAULT_LEARNING_RATE: float = 0.05

# 数值类型与字节记账单位
DTYPE: str = "float64"
FLOAT_BYTES: int = 8          # np.float64 / np.asarray(..., dtype=float64).nbytes 每元素
MASK_BYTES: int = 1           # 布尔掩码 np.bool_ 每元素 1 字节

# 内置特征数据集的固定生成种子（与请求传入的训练种子相互独立，保证“内置”不变）
DATA_SEED: int = 20261205
TEACHER_SEED: int = 987654321

# 演示用请求上限（由 scripts/selfcheck.py 实测峰值后确定，见 examples/）
# 成功重算请求：高于受限路实测峰值、低于参考路全激活峰值
DEMO_SUCCESS_CAP: int = 150_000
# 分层失败请求：小批可完成、大批在第 4 隐藏层触发“单层放不下”
DEMO_LAYER_OOM_CAP: int = 40_000
# 极小上限：小批第 1 层即失败，已完成更新数为 0
DEMO_TINY_CAP: int = 2_048

# --- 换版权重核验 -----------------------------------------------------------
# 与题目约束一致：2～6 份候选、最多 12 条样本、总试跑次数上限由请求给出
VERIFY_MIN_CANDIDATES: int = 2
VERIFY_MAX_CANDIDATES: int = 6
VERIFY_MAX_SAMPLES: int = 12
# 附录中的实测核验场景（由 scripts/build_verify_examples.py 生成 examples/）
DEMO_VERIFY_ADAPTIVE_MAX_RUNS: int = 2   # 静态最少 3 次、自适应最少 2 次
DEMO_VERIFY_INFEASIBLE_RUNS: int = 1     # 可为 4 候选区分但上限不足
