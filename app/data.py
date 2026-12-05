"""内置图像质检特征数据集。

数据是代码内置的固定两批特征（不读外部文件、不随请求种子变化），
用固定种子的 NumPy 随机数按“图像质检手工特征”的常见量纲生成，
再用一个固定的教师线性模型产生质检标签，保证分类器有可学信号。

请求传入的 seed 只驱动模型初始化与 Dropout 掩码序列；数据本身恒定，
因此两次同种子试跑（参考路 / 受限重算路）面对的是完全相同的两批样本。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    BATCH_NAMES,
    BATCH_SIZES,
    DATA_SEED,
    HIDDEN_SIZES,
    INPUT_DIM,
    LABEL_NAMES,
    NUM_CLASSES,
    TEACHER_SEED,
)

# 24 个图像质检特征的名字（顺序即特征列顺序）
FEATURE_NAMES: tuple[str, ...] = (
    "brightness_mean",        # 图像平均亮度
    "brightness_std",         # 亮度波动
    "contrast_rms",           # RMS 对比度
    "sharpness_lap_var",      # 拉普拉斯方差（清晰度）
    "noise_estimate",         # 噪声估计
    "blur_score",             # 模糊评分
    "overexposed_ratio",      # 过曝像素占比
    "underexposed_ratio",     # 欠曝像素占比
    "saturation_mean",        # 平均饱和度
    "hue_dominant_deg",       # 主色相
    "color_temperature_k",     # 色温
    "wb_r_gain",              # 白平衡 R 增益
    "wb_b_gain",              # 白平衡 B 增益
    "edge_density",           # 边缘密度
    "texture_energy",         # 纹理能量
    "texture_contrast",       # 纹理对比度
    "defect_blob_count",      # 缺陷斑点数
    "defect_area_ratio",      # 缺陷面积占比
    "scratch_length_um",      # 划痕长度
    "spot_count",             # 污点数量
    "illumination_uniformity",  # 光照均匀度
    "focus_score",            # 对焦评分
    "jpeg_block_artifact",    # JPEG 块效应
    "effective_resolution_mp",  # 有效分辨率
)

# 每个特征原始分布的 (均值, 标准差, 下限, 上限)，仅用于造出有量纲、
# 有界的“质检特征”观感；喂给模型前会按固定均值/尺度标准化。
_FEATURE_SPECS: tuple[tuple[float, float, float, float], ...] = (
    (128.0, 18.0, 40.0, 220.0),    # brightness_mean
    (22.0, 7.0, 4.0, 60.0),         # brightness_std
    (48.0, 12.0, 10.0, 110.0),      # contrast_rms
    (320.0, 90.0, 40.0, 900.0),     # sharpness_lap_var
    (6.5, 2.2, 0.5, 20.0),          # noise_estimate
    (0.18, 0.07, 0.01, 0.6),        # blur_score
    (0.03, 0.025, 0.0, 0.25),       # overexposed_ratio
    (0.04, 0.03, 0.0, 0.3),         # underexposed_ratio
    (0.42, 0.12, 0.05, 0.9),        # saturation_mean
    (120.0, 45.0, 0.0, 360.0),      # hue_dominant_deg
    (5600.0, 600.0, 3000.0, 9000.0),  # color_temperature_k
    (1.05, 0.08, 0.8, 1.3),         # wb_r_gain
    (1.02, 0.08, 0.8, 1.3),         # wb_b_gain
    (0.12, 0.04, 0.01, 0.4),        # edge_density
    (0.35, 0.1, 0.02, 0.8),         # texture_energy
    (0.28, 0.09, 0.02, 0.7),        # texture_contrast
    (2.0, 2.5, 0.0, 18.0),          # defect_blob_count
    (0.012, 0.015, 0.0, 0.12),      # defect_area_ratio
    (18.0, 22.0, 0.0, 220.0),       # scratch_length_um
    (1.5, 2.0, 0.0, 15.0),          # spot_count
    (0.92, 0.05, 0.6, 1.0),         # illumination_uniformity
    (0.86, 0.09, 0.3, 1.0),         # focus_score
    (0.08, 0.05, 0.0, 0.4),         # jpeg_block_artifact
    (12.0, 3.0, 2.0, 48.0),         # effective_resolution_mp
)

# 缺陷相关特征列索引：这些列越大/越差，标签越偏向拒收。
_DEFECT_COLS = (4, 5, 6, 7, 16, 17, 18, 19, 22)
_QUALITY_COLS = (3, 13, 20, 21, 23)  # 越大越好的列


@dataclass(frozen=True)
class BuiltinBatch:
    """一批内置特征：X 为已标准化的 (B, INPUT_DIM) float64，y 为 (B,) int。"""

    index: int
    name: str
    size: int
    X: np.ndarray
    y: np.ndarray
    raw: np.ndarray

    @property
    def bytes_x(self) -> int:
        return int(self.X.nbytes)


def _standardization_constants() -> tuple[np.ndarray, np.ndarray]:
    """由特征规格的均值与半程尺度构造固定标准化常数。"""
    means = np.array([spec[0] for spec in _FEATURE_SPECS], dtype=np.float64)
    scales = np.array([max((spec[3] - spec[2]) / 6.0, 1e-6) for spec in _FEATURE_SPECS],
                      dtype=np.float64)
    return means, scales


_STD_MEAN, _STD_SCALE = _standardization_constants()


def _teacher_labels(X_std: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """用固定教师权重 + 缺陷列非线性项生成 4 类质检标签。"""
    w_teacher = rng.normal(0.0, 1.0 / np.sqrt(INPUT_DIM),
                           size=(INPUT_DIM, NUM_CLASSES))
    # 让缺陷列对“差类别”有更强的定向作用
    defect_weight = np.zeros((INPUT_DIM, NUM_CLASSES), dtype=np.float64)
    for c, col in enumerate(_DEFECT_COLS):
        severity = c / max(len(_DEFECT_COLS) - 1, 1)  # 0..1
        defect_weight[col, 1:] += severity * 0.9
        defect_weight[col, 3] += severity * 1.6
    quality_weight = np.zeros_like(defect_weight)
    for col in _QUALITY_COLS:
        quality_weight[col, 0] += 1.2
        quality_weight[col, 3] -= 0.8

    logits = X_std @ (w_teacher + defect_weight + quality_weight)
    logits += rng.normal(0.0, 0.35, size=logits.shape)
    return np.argmax(logits, axis=1).astype(np.int64)


def build_builtin_batches() -> list[BuiltinBatch]:
    """生成固定的两批内置特征（小批在前、大批在后）。

    每次调用返回全新数组，但因为 DATA_SEED 固定，内容逐次一致。
    """
    data_rng = np.random.default_rng(DATA_SEED)
    teacher_rng = np.random.default_rng(TEACHER_SEED)

    batches: list[BuiltinBatch] = []
    for index, (name, n) in enumerate(zip(BATCH_NAMES, BATCH_SIZES)):
        raw = np.empty((n, INPUT_DIM), dtype=np.float64)
        for j, (mu, sd, lo, hi) in enumerate(_FEATURE_SPECS):
            raw[:, j] = data_rng.normal(mu, sd, size=n)
        raw = np.clip(raw, np.array([s[2] for s in _FEATURE_SPECS]),
                      np.array([s[3] for s in _FEATURE_SPECS]))

        X = (raw - _STD_MEAN) / _STD_SCALE
        y = _teacher_labels(X, teacher_rng)
        batches.append(BuiltinBatch(
            index=index, name=name, size=n, X=np.ascontiguousarray(X),
            y=np.ascontiguousarray(y), raw=raw,
        ))
    return batches


def feature_meta() -> dict:
    """供 API / 报告展示的特征元信息。"""
    return {
        "feature_names": list(FEATURE_NAMES),
        "label_names_zh": list(LABEL_NAMES),
        "input_dim": INPUT_DIM,
        "hidden_sizes": list(HIDDEN_SIZES),
        "num_classes": NUM_CLASSES,
    }
