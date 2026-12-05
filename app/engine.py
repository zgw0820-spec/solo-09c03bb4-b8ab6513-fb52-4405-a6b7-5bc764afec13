"""试跑编排：同一种子下并行两条训练路径并逐步比对。

* 参考路 ``reference``：前向保留每层融合激活 F_l 与掩码 M_l，反向直接
  复用，不做重算（“保留全部激活”）。
* 受限路 ``capped``：所有掩码常驻（重放必须复用前向掩码），前向激活
  用完即释放；反向按 L..1 逐层重放 1..l 的前向链来重建所需激活，
  每次重放都经 :class:`ByteLedger` 记账，重算字节同样受上限约束。

两路径使用相同 seed、相同 RNG 抽取顺序、相同算子与相同 SGD 更新，
因此每步损失与参数应一致（仅有浮点舍入级差异）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import (
    DEFAULT_LEARNING_RATE,
    DEFAULT_KEEP_PROB,
    HIDDEN_SIZES,
    LABEL_NAMES,
)
from .data import BuiltinBatch, build_builtin_batches, feature_meta
from .memory import ByteLedger, CapViolation, LayerFitError, layer_required_bytes
from .model import (
    cross_entropy_loss,
    draw_dropout_mask,
    forward_hidden,
    grad_global_norm,
    hidden_backward,
    init_params,
    linear_weight_grad,
    mask_checksum,
    max_param_diff,
    output_gradients,
    params_checksum,
    params_norm,
    params_to_dict,
    softmax,
    sgd_update,
)

L = len(HIDDEN_SIZES)


@dataclass
class StepRecord:
    batch_index: int
    batch_name: str
    batch_size: int
    loss: float
    grad_norm: float
    param_norm_before: float
    param_norm_after: float
    checksum_after: str
    mask_checksums: list[str]
    peak_managed_bytes: int
    peak_total_bytes: int
    category_peak: dict[str, int]
    forward_counts: list[int]
    recompute_counts: list[int]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "batch_name": self.batch_name,
            "batch_size": self.batch_size,
            "loss": self.loss,
            "grad_norm": self.grad_norm,
            "param_norm_before": self.param_norm_before,
            "param_norm_after": self.param_norm_after,
            "param_checksum": self.checksum_after,
            "mask_checksums": self.mask_checksums,
            "peak_activation_bytes": self.peak_managed_bytes,
            "peak_total_tracked_bytes": self.peak_total_bytes,
            "category_peak_bytes": self.category_peak,
            "forward_counts": self.forward_counts,
            "recompute_counts_per_layer": self.recompute_counts,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


class PathState:
    """一条训练路径的可变状态：独立 RNG 与参数。"""

    def __init__(self, seed: int, learning_rate: float, keep_prob: float) -> None:
        self.seed = seed
        self.learning_rate = learning_rate
        self.keep_prob = keep_prob
        # 与另一条路径各自从同一 seed 建立，抽取序列完全相同
        self.rng = np.random.default_rng(seed)
        self.params: list[np.ndarray] = init_params(self.rng)


# ---------------------------------------------------------------------------
# 参考路：保留全部激活，无重算
# ---------------------------------------------------------------------------

def reference_step(state: PathState, batch: BuiltinBatch) -> StepRecord:
    t0 = time.perf_counter()
    ledger = ByteLedger(cap_bytes=None)
    ledger.batch_index = batch.index
    b = batch.size

    masks: list[np.ndarray] = []
    activations: list[np.ndarray] = []
    d_prev = batch.X

    for l, width in enumerate(HIDDEN_SIZES, start=1):
        ledger.current_layer = l
        mask = draw_dropout_mask(state.rng, b, width, state.keep_prob)
        ledger.acquire_array(f"ref_mask_l{l}", mask, category="mask", layer=l)
        masks.append(mask)

        w = state.params[2 * (l - 1)]
        bias = state.params[2 * (l - 1) + 1]
        f = forward_hidden(d_prev, w, bias, mask, state.keep_prob)
        # 参考路：该激活保留到本步反传结束
        ledger.acquire_array(f"ref_F_l{l}", f, category="activation", layer=l)
        activations.append(f)
        d_prev = f

    w_out, b_out = state.params[-2], state.params[-1]
    logits = np.dot(d_prev, w_out) + b_out
    ledger.acquire_array("ref_logits", logits, category="output", counted=False)
    probs = softmax(logits)
    ledger.acquire_array("ref_probs", probs, category="output", counted=False)
    loss = cross_entropy_loss(probs, batch.y)

    grads: list[np.ndarray | None] = [None] * len(state.params)
    g_w_out, g_b_out, d_f = output_gradients(probs, batch.y, activations[-1], w_out)
    grads[-2], grads[-1] = g_w_out, g_b_out

    for l in range(L, 0, -1):
        idx = 2 * (l - 1)
        w_l = state.params[idx]
        f_l = activations[l - 1]
        mask_l = masks[l - 1]

        d_z = hidden_backward(f_l, mask_l, d_f, state.keep_prob)
        f_input = batch.X if l == 1 else activations[l - 2]
        g_w, g_b = linear_weight_grad(f_input, d_z)
        grads[idx] = g_w
        grads[idx + 1] = g_b
        d_f = np.dot(d_z, w_l.T)

    grads_list = [g for g in grads if g is not None]
    grad_norm = grad_global_norm(grads_list)
    norm_before = params_norm(state.params)
    sgd_update(state.params, grads_list, state.learning_rate)
    norm_after = params_norm(state.params)

    return StepRecord(
        batch_index=batch.index,
        batch_name=batch.name,
        batch_size=b,
        loss=loss,
        grad_norm=grad_norm,
        param_norm_before=norm_before,
        param_norm_after=norm_after,
        checksum_after=params_checksum(state.params),
        mask_checksums=[mask_checksum(m) for m in masks],
        peak_managed_bytes=ledger.peak_managed_bytes,
        peak_total_bytes=ledger.peak_total_bytes,
        category_peak=dict(ledger.category_peak),
        forward_counts=[1] * L,
        recompute_counts=[0] * L,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# 受限路：字节上限 + 掩码常驻 + 反向重放
# ---------------------------------------------------------------------------

def capped_step(state: PathState, batch: BuiltinBatch, cap_bytes: int) -> StepRecord:
    b = batch.size

    # 逐层“单层最小空间”门控：任一隐藏层的 激活+掩码 都放不下即失败。
    # 按前向层序检查，第一个放不下的层就是失败层。
    for l, width in enumerate(HIDDEN_SIZES, start=1):
        req = layer_required_bytes(b, width)
        if req > cap_bytes:
            raise LayerFitError(
                batch_index=batch.index,
                batch_name=batch.name,
                layer=l,
                hidden_width=width,
                batch_size=b,
                required_bytes=req,
                limit_bytes=cap_bytes,
                phase="preflight_layer_gate",
            )

    t0 = time.perf_counter()
    ledger = ByteLedger(cap_bytes=cap_bytes)
    ledger.batch_index = batch.index

    masks: list[np.ndarray] = []
    mask_keys: list[str] = []

    # ---- 原前向：掩码全部常驻；激活缓冲只保留“下一层输入”所必需的一个，
    #      新层算完即释放上一层激活（不做跨层保留）。----
    d_prev = batch.X
    prev_key: str | None = None
    for l, width in enumerate(HIDDEN_SIZES, start=1):
        ledger.current_layer = l
        mask = draw_dropout_mask(state.rng, b, width, state.keep_prob)
        mkey = f"cap_mask_b{batch.index}_l{l}"
        ledger.acquire_array(mkey, mask, category="mask", layer=l)
        masks.append(mask)
        mask_keys.append(mkey)

        w = state.params[2 * (l - 1)]
        bias = state.params[2 * (l - 1) + 1]
        f = forward_hidden(d_prev, w, bias, mask, state.keep_prob)
        key = f"cap_fwd_F_l{l}"
        ledger.acquire_array(key, f, category="activation", layer=l)
        if prev_key is not None:
            ledger.release(prev_key)
        prev_key = key
        d_prev = f

    # ---- 输出层（使用前向末尾的 F_L 计算损失与输出梯度）----
    w_out, b_out = state.params[-2], state.params[-1]
    logits = np.dot(d_prev, w_out) + b_out
    ledger.acquire_array("cap_logits", logits, category="output", counted=False)
    probs = softmax(logits)
    ledger.acquire_array("cap_probs", probs, category="output", counted=False)
    loss = cross_entropy_loss(probs, batch.y)

    grads: list[np.ndarray | None] = [None] * len(state.params)
    g_w_out, g_b_out, d_f = output_gradients(probs, batch.y, d_prev, w_out)
    grads[-2], grads[-1] = g_w_out, g_b_out

    # F_L 的前向缓冲不再保留：输出梯度已算完，隐藏层反传改为重放重建。
    if prev_key is not None:
        ledger.release(prev_key)
    prev_key = None

    recompute_counts = [0] * L

    # ---- 反向：l 从最后一层到第一层；每次从 X 重放 1..l 的前向链 ----
    for l in range(L, 0, -1):
        ledger.current_layer = l

        d_chain = batch.X          # 重放链当前输入（第 1 层时即内置 X，不入账）
        chain_key: str | None = None  # d_chain 对应、已入帐的激活键
        target_f: np.ndarray | None = None
        target_key: str | None = None
        input_f: np.ndarray | None = None
        input_key: str | None = None

        for k in range(1, l + 1):
            mk = masks[k - 1]
            w_k = state.params[2 * (k - 1)]
            b_k = state.params[2 * (k - 1) + 1]
            fk = forward_hidden(d_chain, w_k, b_k, mk, state.keep_prob)
            rkey = f"cap_replay_b{batch.index}_target{l}_k{k}"
            ledger.acquire_array(rkey, fk, category="activation", layer=k)
            recompute_counts[k - 1] += 1  # 该层前向在反传中被重算一次

            if k < l:
                # 链上中间缓冲：新缓冲已建好，释放旧的携带缓冲，压低峰值
                if chain_key is not None:
                    ledger.release(chain_key)
                chain_key = rkey
                d_chain = fk
            else:
                # 到达目标层 l：保留其输入 F_{l-1} 与目标激活 F_l
                input_f = d_chain
                input_key = chain_key
                target_f = fk
                target_key = rkey

        assert target_f is not None and input_f is not None and target_key is not None
        idx = 2 * (l - 1)
        w_l = state.params[idx]
        d_z = hidden_backward(target_f, masks[l - 1], d_f, state.keep_prob)
        g_w, g_b = linear_weight_grad(input_f, d_z)
        grads[idx] = g_w
        grads[idx + 1] = g_b
        d_f = np.dot(d_z, w_l.T)

        # 本层重放激活随即释放（梯度已算出）
        ledger.release(target_key)
        if input_key is not None:
            ledger.release(input_key)

    # 反传结束，释放全部常驻掩码
    for mkey in mask_keys:
        ledger.release(mkey)

    grads_list = [g for g in grads if g is not None]
    grad_norm = grad_global_norm(grads_list)
    norm_before = params_norm(state.params)
    sgd_update(state.params, grads_list, state.learning_rate)
    norm_after = params_norm(state.params)

    return StepRecord(
        batch_index=batch.index,
        batch_name=batch.name,
        batch_size=b,
        loss=loss,
        grad_norm=grad_norm,
        param_norm_before=norm_before,
        param_norm_after=norm_after,
        checksum_after=params_checksum(state.params),
        mask_checksums=[mask_checksum(m) for m in masks],
        peak_managed_bytes=ledger.peak_managed_bytes,
        peak_total_bytes=ledger.peak_total_bytes,
        category_peak=dict(ledger.category_peak),
        forward_counts=[1] * L,
        recompute_counts=recompute_counts,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# 内存计划 / 逐层字节表
# ---------------------------------------------------------------------------

def memory_plan(batches: list[BuiltinBatch], cap_bytes: int) -> dict[str, Any]:
    """给出每批每层的字节明细与纯重算调度的解析峰值估计。"""
    per_batch: list[dict[str, Any]] = []
    for batch in batches:
        rows = []
        mask_total = 0
        pair_peak = 0
        prev_act = 0  # F_{l-1} 字节；第 1 层的输入 X 不计入隐藏激活口径
        for l, width in enumerate(HIDDEN_SIZES, start=1):
            act_bytes = batch.size * width * 8
            mask_bytes = batch.size * width * 1
            req = act_bytes + mask_bytes
            mask_total += mask_bytes
            pair_peak = max(pair_peak, prev_act + act_bytes)
            rows.append({
                "layer": l,
                "width": width,
                "activation_bytes": act_bytes,
                "mask_bytes": mask_bytes,
                "layer_min_required_bytes": req,
            })
            prev_act = act_bytes
        # 纯重算调度的 counted 峰值解析估计 = 全部常驻掩码 + 最大相邻激活对
        analytical_peak = mask_total + pair_peak
        per_batch.append({
            "batch_index": batch.index,
            "batch_name": batch.name,
            "batch_size": batch.size,
            "layers": rows,
            "mask_total_bytes": mask_total,
            "analytical_recompute_peak_bytes": analytical_peak,
            "full_activation_peak_bytes": sum(r["activation_bytes"] + r["mask_bytes"] for r in rows),
            "layer_gate_passes": all(r["layer_min_required_bytes"] <= cap_bytes for r in rows),
            "first_failing_layer": next(
                (r["layer"] for r in rows if r["layer_min_required_bytes"] > cap_bytes),
                None,
            ),
        })
    return {"cap_bytes": cap_bytes, "per_batch": per_batch}


# ---------------------------------------------------------------------------
# 顶层实验
# ---------------------------------------------------------------------------

def run_experiment(
    seed: int,
    activation_byte_limit: int,
    keep_prob: float = DEFAULT_KEEP_PROB,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    include_parameters: bool = False,
) -> dict[str, Any]:
    """运行完整试跑并返回可直接 JSON 序列化的结果字典。"""
    batches = build_builtin_batches()
    cap = int(activation_byte_limit)
    wall0 = time.perf_counter()

    # 1) 参考路：同种子、保留全部激活、跑完两批
    ref_state = PathState(seed, learning_rate, keep_prob)
    ref_steps: list[StepRecord] = []
    ref_snapshots: list[list[np.ndarray]] = []
    for batch in batches:
        rec = reference_step(ref_state, batch)
        ref_steps.append(rec)
        ref_snapshots.append([p.copy() for p in ref_state.params])
    ref_elapsed_ms = sum(r.elapsed_ms for r in ref_steps)
    ref_peak = max(r.peak_managed_bytes for r in ref_steps)
    ref_total_peak = max(r.peak_total_bytes for r in ref_steps)

    # 2) 受限路：同种子、同一 RNG 序列，按上限训练，失败则保留已完成更新
    cap_state = PathState(seed, learning_rate, keep_prob)
    cap_steps: list[StepRecord] = []
    cap_snapshots: list[list[np.ndarray]] = []
    error: Exception | None = None
    cap_elapsed_ms = 0.0
    for batch in batches:
        try:
            rec = capped_step(cap_state, batch, cap)
        except (LayerFitError, CapViolation) as exc:  # noqa: BLE001 - 统一转为失败响应
            error = exc
            break
        cap_steps.append(rec)
        cap_snapshots.append([p.copy() for p in cap_state.params])
        cap_elapsed_ms += rec.elapsed_ms

    capped_completed_all = len(cap_steps) == len(batches)
    cap_peak = max((r.peak_managed_bytes for r in cap_steps), default=0)
    cap_total_peak = max((r.peak_total_bytes for r in cap_steps), default=0)

    # 3) 逐步差值（只对受限路已完成的步骤）
    step_diffs: list[dict[str, Any]] = []
    mask_entries: list[dict[str, Any]] = []
    all_masks_match = True
    for bi, rec_c in enumerate(cap_steps):
        rec_r = ref_steps[bi]
        param_diff = max_param_diff(ref_snapshots[bi], cap_snapshots[bi])
        ref_norm = max(1e-12, float(np.max(np.abs(np.concatenate(
            [p.reshape(-1) for p in ref_snapshots[bi]]
        )))))
        checksum_match = rec_r.checksum_after == rec_c.checksum_after
        step_diffs.append({
            "step": bi,
            "batch_index": bi,
            "batch_name": batches[bi].name,
            "batch_size": batches[bi].size,
            "reference_loss": rec_r.loss,
            "capped_loss": rec_c.loss,
            "loss_abs_diff": abs(rec_r.loss - rec_c.loss),
            "reference_grad_norm": rec_r.grad_norm,
            "capped_grad_norm": rec_c.grad_norm,
            "grad_norm_abs_diff": abs(rec_r.grad_norm - rec_c.grad_norm),
            "reference_param_checksum": rec_r.checksum_after,
            "capped_param_checksum": rec_c.checksum_after,
            "param_checksum_match": checksum_match,
            "max_param_abs_diff": param_diff,
            "max_param_relative_diff": param_diff / ref_norm,
            "reference_peak_activation_bytes": rec_r.peak_managed_bytes,
            "capped_peak_activation_bytes": rec_c.peak_managed_bytes,
            "capped_recompute_counts_per_layer": rec_c.recompute_counts,
        })
        for l, (ck_r, ck_c) in enumerate(zip(rec_r.mask_checksums, rec_c.mask_checksums), start=1):
            match = ck_r == ck_c
            all_masks_match &= match
            mask_entries.append({
                "batch_index": bi,
                "layer": l,
                "reference_mask_sha256": ck_r,
                "capped_mask_sha256": ck_c,
                "match": match,
            })

    # 4) 重算次数汇总
    recompute_per_batch = [
        {"batch_index": r.batch_index, "batch_name": r.batch_name,
         "counts_per_layer": r.recompute_counts}
        for r in cap_steps
    ]
    recompute_total = [0] * L
    for r in cap_steps:
        for l, c in enumerate(r.recompute_counts):
            recompute_total[l] += c

    # 5) 峰值对比（成功跑完两批时给出完整节省比例）
    peaks_by_batch = []
    for bi, batch in enumerate(batches):
        peaks_by_batch.append({
            "batch_index": bi,
            "batch_name": batch.name,
            "batch_size": batch.size,
            "reference_peak_bytes": ref_steps[bi].peak_managed_bytes,
            "capped_peak_bytes": cap_steps[bi].peak_managed_bytes if bi < len(cap_steps) else None,
        })

    if capped_completed_all:
        saving_bytes = ref_peak - cap_peak
        peak_comparison: dict[str, Any] = {
            "reference_peak_bytes": ref_peak,
            "capped_peak_bytes": cap_peak,
            "saving_bytes": saving_bytes,
            "saving_ratio": saving_bytes / ref_peak if ref_peak else 0.0,
            "activation_byte_limit": cap,
            "capped_peak_within_limit": cap_peak <= cap,
            "reference_peak_exceeds_limit": ref_peak > cap,
            "peaks_by_batch": peaks_by_batch,
        }
    else:
        peak_comparison = {
            "reference_peak_bytes_all_batches": ref_peak,
            "capped_peak_bytes_completed_portion": cap_peak,
            "activation_byte_limit": cap,
            "capped_completed_batches": len(cap_steps),
            "peaks_by_batch": peaks_by_batch,
            "note": "受限路在失败层中断，峰值对比仅覆盖已完成批次；详见 failure。",
        }

    # 6) 失败块：报失败层 + 此前完成的更新（含完整参数）
    failure: dict[str, Any] | None = None
    if error is not None:
        if isinstance(error, LayerFitError):
            err_info = error.to_dict()
        else:
            err_info = {
                "type": "cap_violation",
                "batch_index": error.batch_index,
                "failed_layer": error.layer,
                "required_bytes": error.resident_bytes + error.requested_bytes,
                "limit_bytes": error.limit_bytes,
                "message": str(error),
            }
        failure = {
            **err_info,
            "completed_update_count": len(cap_steps),
            "completed_updates": [r.to_dict() for r in cap_steps],
            "parameters_after_last_completed_update": params_to_dict(cap_state.params),
            "parameter_checksum_after_last_completed_update": params_checksum(cap_state.params),
            "hint": "已提交的更新按批次原子提交：失败批次的更新不会应用；"
                    "上述参数为最后一个已完成批次（或初始参数）。",
        }

    result: dict[str, Any] = {
        "service": "qc-activation-recompute-cpu-trial",
        "status": "completed" if error is None else "failed_layer",
        "wall_elapsed_ms": round((time.perf_counter() - wall0) * 1000.0, 3),
        "request": {
            "seed": seed,
            "activation_byte_limit": cap,
            "keep_prob": keep_prob,
            "learning_rate": learning_rate,
            "include_parameters": include_parameters,
        },
        "model": feature_meta() | {
            "dtype": "float64",
            "optimizer": "vanilla SGD (full-batch, one update per batch)",
            "dropout": "inverted dropout after each hidden ReLU",
            "label_names_zh": list(LABEL_NAMES),
        },
        "accounting": {
            "cap_categories": ["hidden activation float64 buffers", "dropout mask bool"],
            "activation_bytes_per_element": 8,
            "mask_bytes_per_element": 1,
            "excluded_from_cap": [
                "内置输入特征 X (B x 24)",
                "输出 logits / softmax 概率 (B x 4)",
                "反传梯度与参数梯度工作区（含 width x width 参数梯度）",
                "模型参数本身（模型状态，非激活驻留）",
            ],
            "recompute_counting": "反向每次重放执行一层前向即给该层 +1；"
                                  "重算产生的激活缓冲同样进入账本并受上限约束。",
            "rng_order": "每路径独立 default_rng(seed)：先按层抽取权重，"
                         "再按批次(小->大)、层(1->L)顺序抽取掩码；"
                         "重算复用常驻掩码，不消耗 RNG，下一批沿用原序列。",
        },
        "batches": [
            {"index": b.index, "name": b.name, "size": b.size,
             "feature_bytes_x": b.bytes_x,
             "label_counts": {str(c): int(np.sum(b.y == c)) for c in range(len(LABEL_NAMES))}}
            for b in batches
        ],
        "memory_plan": memory_plan(batches, cap),
        "paths": {
            "reference": {
                "mode": "keep_all_activations",
                "status": "completed",
                "elapsed_ms": round(ref_elapsed_ms, 3),
                "activation_peak_bytes": ref_peak,
                "total_tracked_peak_bytes": ref_total_peak,
                "steps": [r.to_dict() for r in ref_steps],
                **(
                    {"parameters_final": params_to_dict(ref_state.params)}
                    if include_parameters else {}
                ),
            },
            "capped": {
                "mode": "mask_resident_activation_recompute",
                "status": "completed" if error is None else "failed",
                "elapsed_ms": round(cap_elapsed_ms, 3),
                "activation_peak_bytes": cap_peak,
                "total_tracked_peak_bytes": cap_total_peak,
                "steps": [r.to_dict() for r in cap_steps],
                "recompute_counts_per_batch": recompute_per_batch,
                "recompute_counts_total_per_layer": recompute_total,
                **(
                    {"parameters_final": params_to_dict(cap_state.params)}
                    if include_parameters and error is None else {}
                ),
            },
        },
        "step_diffs": step_diffs,
        "mask_consistency": {"all_masks_match": all_masks_match, "entries": mask_entries},
        "peak_comparison": peak_comparison,
        "failure": failure,
    }
    return result
