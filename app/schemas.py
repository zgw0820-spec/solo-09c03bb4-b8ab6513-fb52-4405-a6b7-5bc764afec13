"""Pydantic 请求/响应模型（请求侧强校验；响应以字典返回以便表达失败分支）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .config import DEFAULT_LEARNING_RATE, DEFAULT_KEEP_PROB


class TrainRecomputeRequest(BaseModel):
    """CPU 激活重算试跑请求。

    - seed: 随机种子，同时驱动两条路径的权重初始化与 Dropout 序列。
    - activation_byte_limit: 隐藏激活 + 掩码同时驻留的字节上限（含重算）。
    """

    seed: int = Field(..., ge=0, description="随机种子（非负整数）")
    activation_byte_limit: int = Field(
        ..., gt=0, description="激活+掩码驻留字节上限，重算缓冲同样计入"
    )
    keep_prob: float = Field(
        DEFAULT_KEEP_PROB, gt=0.0, le=1.0, description="Dropout 保留概率"
    )
    learning_rate: float = Field(
        DEFAULT_LEARNING_RATE, gt=0.0, le=10.0, description="全批量 SGD 学习率"
    )
    include_parameters: bool = Field(
        False, description="成功时是否在响应中附带两路最终参数嵌套数组"
    )


# ---------------------------------------------------------------------------
# 换版权重核验
# ---------------------------------------------------------------------------

class CandidateWeightIn(BaseModel):
    """一份带版本号的训练导出权重。

    ``weights`` 可以是按 canonical 顺序的数组列表，或参数名对象；
    ``weights_b64`` 是同一字节流的 base64。两者必须二选一。
    """

    version: str = Field(..., min_length=1, description="版本号（候选内唯一）")
    weights: Any = Field(
        None, description="按 canonical 顺序的嵌套数组，或 {参数名: 数组}"
    )
    weights_b64: str | None = Field(
        None, description="canonical 顺序 little-endian float64 字节流的 base64"
    )


class VerifySampleIn(BaseModel):
    """一条已标准化的图像质检特征样本（训练时同一标准化口径，24 维）。"""

    sample_id: str = Field(..., min_length=1, description="样本编号（会话内唯一）")
    features: list[float] = Field(..., description="长度 24 的标准化特征")


class VerifyStartRequest(BaseModel):
    candidates: list[CandidateWeightIn] = Field(
        ..., min_length=2, max_length=6, description="2～6 份带版本号的训练导出权重"
    )
    samples: list[VerifySampleIn] = Field(
        ..., min_length=1, max_length=12, description="最多 12 条标准化样本"
    )
    max_runs: int = Field(
        ..., gt=0, description="总试跑次数上限（样本发出即计入一次）"
    )


class VerifyObservationIn(BaseModel):
    """工位回传的一条试跑结果：样本编号 + 预测类别。"""

    sample_id: str = Field(..., min_length=1)
    class_index: int | None = Field(None, ge=0, description="类别编号 0..3")
    class_label: str | None = Field(
        None, description="类别中文名（与 class_index 二选一或同时给出）"
    )


class VerifyRoundRequest(BaseModel):
    round: int = Field(..., ge=1, description="本轮编号（必须等于会话当前待回包轮次）")
    observations: list[VerifyObservationIn] = Field(
        ..., min_length=1, description="本轮全部样本的完整回包"
    )
