"""纯 NumPy 的带 Dropout 多层分类器与训练算子。

设计要点（保证参考路与受限重算路逐位可比）：

1. 两条路径各自用 ``np.random.default_rng(seed)`` 建立独立生成器，
   初始化权重的抽取顺序完全一致（按层 He 正态），Dropout 掩码也按
   层顺序用同一种调用方式抽取。
2. Dropout 采用反置缩放：``F = relu(Z) * M / keep``，其中 ``M`` 是
   bool 保留掩码（保留位为 True）。ReLU 与 Dropout 融合进同一个
   float64 缓冲原地完成，因此每层前向只产生一个隐藏激活矩阵。
3. 反传时不需要单独保存 ReLU 前的 Z：由于 Dropout 的掩码因子会把
   被丢弃位置的梯度乘成 0，且正缩放不改变符号，
   ``dZ = dF * M / keep * (F > 0)`` 与严格链式法则等价。
4. 受限路在反向阶段重放层前向时调用的是同一个 :func:`forward_hidden`，
   输入（X/上一层重算缓冲）、权重、掩码、运算顺序完全相同，因此
   重算出的激活与前向用过的掩码对应的激活一致。
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

from .config import DTYPE, HIDDEN_SIZES, INPUT_DIM, NUM_CLASSES


# ---------------------------------------------------------------------------
# 参数初始化与序列化
# ---------------------------------------------------------------------------

def layer_dims() -> tuple[int, ...]:
    return (INPUT_DIM, *HIDDEN_SIZES, NUM_CLASSES)


def init_params(rng: np.random.Generator) -> list[np.ndarray]:
    """按固定顺序初始化 [W1,b1, W2,b2, ..., Wo,bo]。

    权重用 He 正态（scale=sqrt(2/fan_in)），偏置全 0；偏置不消耗 RNG。
    每次以相同 seed 新建 Generator 调用，得到完全相同的初始参数。
    """
    dims = layer_dims()
    params: list[np.ndarray] = []
    for fan_in, fan_out in zip(dims[:-1], dims[1:]):
        w = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)).astype(
            DTYPE, copy=False
        )
        b = np.zeros(fan_out, dtype=DTYPE)
        params.extend([np.ascontiguousarray(w), b])
    return params


def param_names() -> list[str]:
    """与 init_params 顺序对应的参数名。"""
    names: list[str] = []
    for i in range(len(HIDDEN_SIZES)):
        names.append(f"hidden{i + 1}.W")
        names.append(f"hidden{i + 1}.b")
    names.append("output.W")
    names.append("output.b")
    return names


def params_to_dict(params: Iterable[np.ndarray]) -> dict[str, list]:
    """把参数列表序列化为 {参数名: 嵌套 list}（用于失败时返回已完成更新）。"""
    return {name: np.asarray(p, dtype=np.float64).tolist()
            for name, p in zip(param_names(), params)}


def params_checksum(params: Iterable[np.ndarray]) -> str:
    """对全部参数的 float64 字节流求 sha256，作为“参数一致”的强指纹。"""
    h = hashlib.sha256()
    for p in params:
        h.update(np.ascontiguousarray(p, dtype=np.float64).tobytes())
    return h.hexdigest()


def params_norm(params: Iterable[np.ndarray]) -> float:
    return float(np.sqrt(sum(float(np.sum(np.square(p, dtype=np.float64))) for p in params)))


def max_param_diff(a: Iterable[np.ndarray], b: Iterable[np.ndarray]) -> float:
    """两路参数逐张量最大绝对差。"""
    worst = 0.0
    for pa, pb in zip(a, b):
        worst = max(worst, float(np.max(np.abs(pa.astype(np.float64) - pb.astype(np.float64)))))
    return worst


# ---------------------------------------------------------------------------
# 前向算子
# ---------------------------------------------------------------------------

def draw_dropout_mask(
    rng: np.random.Generator, batch_size: int, width: int, keep_prob: float
) -> np.ndarray:
    """按原随机序列抽取一个 bool Dropout 掩码（与参考路同序同形）。"""
    u = rng.random(size=(batch_size, width), dtype=DTYPE)
    return np.ascontiguousarray(u < keep_prob)


def mask_checksum(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def forward_hidden(
    d_prev: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray,
    keep_prob: float,
) -> np.ndarray:
    """单层融合前向：线性 -> ReLU(原地) -> 反置 Dropout(原地)。

    返回的 ``F`` 既是本层隐藏激活，也是下一层的输入（Dropout 后）。
    所有路径（参考前向 / 受限原前向 / 受限反向重算）都调用本函数，
    保证运算与舍入顺序一致。
    """
    z = np.dot(d_prev, w)
    z += b  # 偏置原地加
    np.maximum(z, 0.0, out=z)          # ReLU 原地
    z *= mask                          # bool 掩码原地相乘（被丢弃位置变 0）
    z /= keep_prob                     # 反置缩放原地完成
    return np.ascontiguousarray(z)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def cross_entropy_loss(probs: np.ndarray, y: np.ndarray) -> float:
    b = y.shape[0]
    # 数值稳定：probs 来自 softmax，取对应类概率
    picked = probs[np.arange(b), y]
    return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))


def one_hot(y: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    out = np.zeros((y.shape[0], num_classes), dtype=DTYPE)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


# ---------------------------------------------------------------------------
# 反传算子
# ---------------------------------------------------------------------------

def output_gradients(
    probs: np.ndarray, y: np.ndarray, f_last: np.ndarray, w_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """输出层 softmax+CE 的梯度，以及输出层权重梯度与传到最后隐藏层的梯度。"""
    b = y.shape[0]
    d_z_out = (probs - one_hot(y)) / b
    g_w_out = np.dot(f_last.T, d_z_out)
    g_b_out = np.sum(d_z_out, axis=0)
    d_f_last = np.dot(d_z_out, w_out.T)
    return g_w_out, g_b_out, d_f_last


def hidden_backward(
    f_layer: np.ndarray,
    mask: np.ndarray,
    d_f: np.ndarray,
    keep_prob: float,
) -> np.ndarray:
    """融合层（ReLU+反置Dropout）的反传，返回对该层激活 F 的上游...

    实际返回 ``dZ_l``（对线性输出 Z 的梯度），供权重梯度与继续反传使用：
    ``dZ = dF * M / keep * (F > 0)``。
    """
    d_z = d_f * mask.astype(DTYPE, copy=False)
    d_z /= keep_prob
    d_z *= (f_layer > 0)
    return d_z


def linear_weight_grad(f_input: np.ndarray, d_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.dot(f_input.T, d_z), np.sum(d_z, axis=0)


def sgd_update(params: list[np.ndarray], grads: list[np.ndarray], lr: float) -> None:
    """原地 SGD 更新（两条路径在相同梯度上执行相同的原地更新）。"""
    for p, g in zip(params, grads):
        p -= lr * g


def grad_global_norm(grads: list[np.ndarray]) -> float:
    return float(np.sqrt(sum(float(np.sum(np.square(g, dtype=np.float64))) for g in grads)))
