"""Pydantic 请求/响应模型（请求侧强校验；响应以字典返回以便表达失败分支）。"""

from __future__ import annotations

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
