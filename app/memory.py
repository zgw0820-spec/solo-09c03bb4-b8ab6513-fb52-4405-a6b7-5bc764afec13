"""激活字节账本与上限判定。

记账边界（在 API 与报告中明确披露）：

* 计入激活上限的类别（counted）：
  - ``activation``：隐藏层激活矩阵。实现把 ReLU 与反置 Dropout 融合进
    同一个 float64 缓冲（``F = relu(Z) * M / keep``），每层同时只有一个
    该类缓冲；重算时产生的同名缓冲同样记账（“重算也计入”）。
  - ``mask``：Dropout 布尔掩码（``np.bool_``，每元素 1 字节）。掩码在
    整个批次的前向/反传期间驻留，因为重放必须复用前向用过的同一掩码，
    不能重新抽随机数。
* 不计入激活上限、但单独跟踪的类别：
  - ``input``：内置批特征 X（输入层，非隐藏层激活，且由内置数据集持有）。
  - ``output``：输出 logits / softmax 概率（B×类别数，非隐藏层）。
  - ``gradient``：反传产生的激活梯度与参数梯度工作区（宽度×宽度的参数
    梯度属于模型状态，本来就不在“激活”口径内）。

账本按 acquire/release 事件实时汇总驻留字节，并记录 counted 口径的峰值。
当新数组入会使 counted 总量超过 ``cap_bytes`` 时抛出 :class:`CapViolation`。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from .config import FLOAT_BYTES, MASK_BYTES


class MemoryTrialError(RuntimeError):
    """内存试跑相关错误的基类。"""


class LayerFitError(MemoryTrialError):
    """单个隐藏层所需的最小空间都放不下。

    在批次开始前的逐层门控中抛出：``required_bytes`` 是该层“一个激活
    矩阵 + 一个掩码”的最小驻留字节数。
    """

    def __init__(
        self,
        *,
        batch_index: int,
        batch_name: str,
        layer: int,
        hidden_width: int,
        batch_size: int,
        required_bytes: int,
        limit_bytes: int,
        phase: str = "preflight",
    ) -> None:
        self.batch_index = batch_index
        self.batch_name = batch_name
        self.layer = layer
        self.hidden_width = hidden_width
        self.batch_size = batch_size
        self.required_bytes = required_bytes
        self.limit_bytes = limit_bytes
        self.phase = phase
        super().__init__(
            f"批次 {batch_index}({batch_name}) 第 {layer} 隐藏层 "
            f"(width={hidden_width}, B={batch_size}) 单层最少需要 "
            f"{required_bytes} 字节，超过激活上限 {limit_bytes} 字节"
            f"（阶段={phase}）"
        )

    def to_dict(self) -> dict:
        return {
            "type": "layer_not_fit",
            "batch_index": self.batch_index,
            "batch_name": self.batch_name,
            "failed_layer": self.layer,
            "hidden_width": self.hidden_width,
            "batch_size": self.batch_size,
            "required_bytes": self.required_bytes,
            "limit_bytes": self.limit_bytes,
            "phase": self.phase,
            "message": str(self),
        }


class CapViolation(MemoryTrialError):
    """运行期账本发现 counted 驻留总量超过上限（兜底强制）。"""

    def __init__(
        self,
        *,
        limit_bytes: int,
        resident_bytes: int,
        requested_bytes: int,
        key: str,
        category: str,
        batch_index: int | None = None,
        layer: int | None = None,
    ) -> None:
        self.limit_bytes = limit_bytes
        self.resident_bytes = resident_bytes
        self.requested_bytes = requested_bytes
        self.key = key
        self.category = category
        self.batch_index = batch_index
        self.layer = layer
        super().__init__(
            f"激活字节上限 {limit_bytes} 被突破：当前驻留 {resident_bytes} + "
            f"请求 {requested_bytes}（{category}:{key}），"
            f"batch={batch_index} layer={layer}"
        )


def layer_required_bytes(batch_size: int, hidden_width: int) -> int:
    """单层最小需求 = 该层一个 float64 激活矩阵 + 一个 bool 掩码。"""
    return batch_size * hidden_width * FLOAT_BYTES + batch_size * hidden_width * MASK_BYTES


@dataclass
class ByteLedger:
    """极简的驻留字节账本（CPU 试跑用，不接管真实分配器）。"""

    cap_bytes: int | None = None
    # key -> 字节数
    _resident: dict[str, int] = field(default_factory=dict)
    # key -> 是否计入激活上限口径
    _counted: dict[str, bool] = field(default_factory=dict)
    # key -> 类别名（用于 release 时回减分类别当前值）
    _category_of: dict[str, str] = field(default_factory=dict)
    # 分类别当前/峰值字节
    category_current: dict[str, int] = field(default_factory=dict)
    category_peak: dict[str, int] = field(default_factory=dict)
    # counted 口径的峰值
    peak_managed_bytes: int = 0
    peak_total_bytes: int = 0
    # 上下文（出错时定位批次/层）
    batch_index: int | None = None
    current_layer: int | None = None

    @property
    def managed_bytes(self) -> int:
        """计入上限的驻留字节（隐藏激活 + 掩码）。"""
        return sum(n for k, n in self._resident.items() if self._counted.get(k, True))

    @property
    def total_bytes(self) -> int:
        return sum(self._resident.values())

    def acquire_bytes(
        self,
        key: str,
        nbytes: int,
        category: str = "activation",
        *,
        counted: bool = True,
        layer: int | None = None,
    ) -> int:
        if key in self._resident:
            raise RuntimeError(f"账本键重复入帐: {key}")
        if counted and self.cap_bytes is not None:
            if self.managed_bytes + nbytes > self.cap_bytes:
                raise CapViolation(
                    limit_bytes=self.cap_bytes,
                    resident_bytes=self.managed_bytes,
                    requested_bytes=nbytes,
                    key=key,
                    category=category,
                    batch_index=self.batch_index,
                    layer=layer if layer is not None else self.current_layer,
                )
        self._resident[key] = int(nbytes)
        self._counted[key] = counted
        self._category_of[key] = category
        self.category_current[category] = self.category_current.get(category, 0) + int(nbytes)
        self.category_peak[category] = max(
            self.category_peak.get(category, 0), self.category_current[category]
        )
        self.peak_managed_bytes = max(self.peak_managed_bytes, self.managed_bytes)
        self.peak_total_bytes = max(self.peak_total_bytes, self.total_bytes)
        return int(nbytes)

    def acquire_array(
        self,
        key: str,
        arr: np.ndarray,
        category: str = "activation",
        *,
        counted: bool = True,
        layer: int | None = None,
    ) -> int:
        return self.acquire_bytes(
            key, int(arr.nbytes), category, counted=counted, layer=layer
        )

    def release(self, key: str) -> None:
        n = self._resident.pop(key, None)
        counted = self._counted.pop(key, None)
        category = self._category_of.pop(key, None)
        if n is None:
            return
        if category is not None:
            self.category_current[category] = max(
                0, self.category_current.get(category, 0) - n
            )
        _ = counted

    @contextmanager
    def resident(
        self,
        key: str,
        arr: np.ndarray,
        category: str = "activation",
        *,
        counted: bool = True,
        layer: int | None = None,
    ) -> Iterator[np.ndarray]:
        self.acquire_array(key, arr, category, counted=counted, layer=layer)
        try:
            yield arr
        finally:
            self.release(key)

    def snapshot(self) -> dict:
        return {
            "managed_bytes": self.managed_bytes,
            "total_bytes": self.total_bytes,
            "peak_managed_bytes": self.peak_managed_bytes,
            "peak_total_bytes": self.peak_total_bytes,
            "category_peak": dict(self.category_peak),
            "resident_keys": sorted(self._resident.keys()),
        }
