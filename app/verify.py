"""换版后“实际启用权重”核验：候选权重分类、自适应选样与轮次状态机。

场景
----
质检工位换版后，运维拿到 2～6 份带版本号的训练导出权重，但工位只肯按
“发样本 → 回传类别”的方式试机，且总试跑次数有限。本模块以现有分类器
（:mod:`app.model` 的 24→32→48→64→96→128→4 结构）对每条样本计算每个
候选的预测类别：

* 推理时**关闭 Dropout**（标准反置 Dropout 在推理期是恒等映射，不做缩放）；
* 预测取 logits 最大者，**同分时取类别顺序靠前的一项**（``np.argmax`` 的
  首个最大值语义，类别 0..3 的“靠前”即编号更小）。

开测前用自适应决策树动态规划判断“是否存在能在总试跑次数上限内辨清每个
候选的方案”。每轮只发一条样本（“一条或多条”中取一条即可满足契约），
发出即计入次数；回包必须覆盖本轮全部样本编号才推进候选集。仅当剩余候选
只有一个版本时报 ``unique_match``；若回包类别与所有候选都不符则报
``unknown``（说明工位实际权重不在候选集合内）。

状态机（每个会话独立）：

``active`` --完整回包且仍有 ≥2 个候选--> ``active``（发下一轮）
``active`` --完整回包且剩 1 个候选-----> ``unique_match``（终止）
``active`` --完整回包且剩 0 个候选-----> ``unknown``（终止）
``active`` --回包缺样本/多编号/重复---> 仍 ``active``（不推进，可重发完整回包）

会话通过进程内字典保存（单进程 uvicorn / compose 单副本场景）。服务重启
会丢失进行中的会话；这是本试跑规模的已知限制，见 README。
"""

from __future__ import annotations

import base64
import math
import threading
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from .config import (
    HIDDEN_SIZES,
    INPUT_DIM,
    LABEL_NAMES,
    NUM_CLASSES,
    VERIFY_MAX_CANDIDATES,
    VERIFY_MAX_SAMPLES,
    VERIFY_MIN_CANDIDATES,
)
from .model import layer_dims, param_names

# 单次决策最多 6 个候选 -> 子集 DP 只有 2^6 个状态；样本最多 12 条。
MAX_CANDIDATES = VERIFY_MAX_CANDIDATES
MIN_CANDIDATES = VERIFY_MIN_CANDIDATES
MAX_SAMPLES = VERIFY_MAX_SAMPLES
INF = 10**9


class VerifyInputError(ValueError):
    """请求字段语义/形状不合法（由路由转成 HTTP 422）。"""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


class VerifySessionError(RuntimeError):
    """会话不存在 / 轮次不匹配等（由路由转成 HTTP 404 / 409）。"""

    def __init__(self, http_status: int, code: str, message: str) -> None:
        self.http_status = http_status
        self.code = code
        self.message = message
        super().__init__(message)


# ---------------------------------------------------------------------------
# 权重格式：canonical 顺序、b64 与嵌套数组
# ---------------------------------------------------------------------------

def canonical_shapes() -> list[tuple[int, ...]]:
    dims = layer_dims()
    shapes: list[tuple[int, ...]] = []
    for fan_in, fan_out in zip(dims[:-1], dims[1:]):
        shapes.append((fan_in, fan_out))  # W
        shapes.append((fan_out,))         # b
    return shapes


SHAPES = canonical_shapes()
NAMES = param_names()


def encode_params_b64(params: list[np.ndarray]) -> str:
    """把参数按 canonical 顺序拼成 little-endian float64 字节流再做 base64。

    这是“训练导出权重”的紧凑传输格式；``weights_b64`` 字段即该字符串。
    """
    chunks = []
    for name, p, shape in zip(NAMES, params, SHAPES):
        arr = np.ascontiguousarray(p, dtype="<f8")
        if arr.shape != shape:
            raise ValueError(f"{name} 形状 {arr.shape} != 期望 {shape}")
        chunks.append(arr.tobytes(order="C"))
    return base64.b64encode(b"".join(chunks)).decode("ascii")


def _check_array(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise VerifyInputError("invalid_weights", f"{name} 无法转为 float64: {exc}") from exc
    if arr.shape != shape:
        raise VerifyInputError(
            "invalid_weights",
            f"{name} 形状 {arr.shape} 与现有分类器要求 {shape} 不一致",
        )
    if not np.all(np.isfinite(arr)):
        raise VerifyInputError("invalid_weights", f"{name} 含非有限数值（NaN/Inf）")
    return np.ascontiguousarray(arr, dtype=np.float64)


def decode_params_b64(blob: str) -> list[np.ndarray]:
    try:
        raw = base64.b64decode(blob, validate=True)
    except Exception as exc:  # noqa: BLE001 - 统一为输入错误
        raise VerifyInputError("invalid_weights", f"weights_b64 不是合法 base64: {exc}") from exc
    offset = 0
    params: list[np.ndarray] = []
    for name, shape in zip(NAMES, SHAPES):
        n = int(np.prod(shape))
        need = n * 8
        if offset + need > len(raw):
            raise VerifyInputError(
                "invalid_weights",
                f"weights_b64 字节数不足：{name} 需要 {need} 字节，剩余 {len(raw) - offset}",
            )
        chunk = np.frombuffer(raw[offset:offset + need], dtype="<f8").reshape(shape)
        if not np.all(np.isfinite(chunk)):
            raise VerifyInputError("invalid_weights", f"{name} 含非有限数值（NaN/Inf）")
        params.append(np.ascontiguousarray(chunk, dtype=np.float64))
        offset += need
    if offset != len(raw):
        raise VerifyInputError(
            "invalid_weights",
            f"weights_b64 字节数多余：期望 {offset} 字节，实际 {len(raw)}",
        )
    return params


def params_from_payload(payload: dict[str, Any]) -> list[np.ndarray]:
    """接受 ``weights``（嵌套数组或按参数名对象）或 ``weights_b64``。"""
    has_weights = payload.get("weights") is not None
    has_b64 = payload.get("weights_b64") is not None
    if has_weights == has_b64:
        raise VerifyInputError(
            "invalid_weights",
            "每个候选必须且只能提供 weights 或 weights_b64 之一",
        )
    if has_b64:
        blob = payload.get("weights_b64")
        if not isinstance(blob, str):
            raise VerifyInputError("invalid_weights", "weights_b64 必须为字符串")
        return decode_params_b64(blob)

    weights = payload["weights"]
    if isinstance(weights, dict):
        missing = [n for n in NAMES if n not in weights]
        extra = [k for k in weights if k not in NAMES]
        if missing or extra:
            raise VerifyInputError(
                "invalid_weights",
                f"weights 参数名不匹配：缺少 {missing}，多余 {extra}",
            )
        return [
            _check_array(name, weights[name], shape)
            for name, shape in zip(NAMES, SHAPES)
        ]
    if isinstance(weights, (list, tuple)):
        if len(weights) != len(NAMES):
            raise VerifyInputError(
                "invalid_weights",
                f"weights 需按 {NAMES} 顺序提供 {len(NAMES)} 个数组，实际 {len(weights)}",
            )
        return [
            _check_array(name, value, shape)
            for name, value, shape in zip(NAMES, weights, SHAPES)
        ]
    raise VerifyInputError("invalid_weights", "weights 必须为数组列表或参数名对象")


# ---------------------------------------------------------------------------
# 关闭 Dropout 的推理与同分决胜
# ---------------------------------------------------------------------------

def predict_classes(params: list[np.ndarray], features: np.ndarray) -> np.ndarray:
    """对已标准化特征做**无 Dropout** 推理，返回每个样本的类别编号。

    ``features`` 形状 (N, INPUT_DIM)。训练期用的是反置 Dropout
    (``F = relu(Z) * M / keep``)，推理期标准做法是恒等映射（不再乘掩码、
    也不做 ``1/keep`` 缩放），因此这里只有线性 + ReLU。

    同分决胜：``np.argmax`` 返回**首个**最大值，即类别编号最小、
    类别顺序靠前的一项（0 合格 → 3 拒收）。
    """
    h = np.asarray(features, dtype=np.float64)
    if h.ndim != 2 or h.shape[1] != INPUT_DIM:
        raise ValueError(f"features 形状必须为 (N, {INPUT_DIM})，实际 {h.shape}")
    for i in range(len(HIDDEN_SIZES)):
        w = params[2 * i]
        b = params[2 * i + 1]
        z = np.dot(h, w)
        z += b
        np.maximum(z, 0.0, out=z)
        h = z
    logits = np.dot(h, params[-2]) + params[-1]
    return np.argmax(logits, axis=1).astype(np.int64)


def class_label(class_index: int) -> str:
    return LABEL_NAMES[class_index]


# ---------------------------------------------------------------------------
# 样本与候选校验
# ---------------------------------------------------------------------------

def validate_samples(raw_samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
    if not 1 <= len(raw_samples) <= MAX_SAMPLES:
        raise VerifyInputError(
            "invalid_sample_count",
            f"样本数量需在 1..{MAX_SAMPLES}，实际 {len(raw_samples)}",
        )
    ids: list[str] = []
    rows: list[list[float]] = []
    for idx, sample in enumerate(raw_samples):
        sid = sample.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise VerifyInputError("invalid_sample_id", f"第 {idx + 1} 条样本 sample_id 为空")
        if sid in ids:
            raise VerifyInputError("duplicate_sample_id", f"sample_id 重复: {sid}")
        ids.append(sid)
        feats = sample.get("features")
        if not isinstance(feats, (list, tuple)) or len(feats) != INPUT_DIM:
            raise VerifyInputError(
                "invalid_sample_features",
                f"样本 {sid} 的 features 必须是长度 {INPUT_DIM} 的数值数组",
            )
        try:
            f = [float(v) for v in feats]
        except (TypeError, ValueError) as exc:
            raise VerifyInputError(
                "invalid_sample_features", f"样本 {sid} 含非数值特征: {exc}"
            ) from exc
        if not all(math.isfinite(v) for v in f):
            raise VerifyInputError(
                "invalid_sample_features", f"样本 {sid} 含 NaN/Inf 特征"
            )
        rows.append(f)
    return (
        [{"sample_id": sid, "features": row} for sid, row in zip(ids, rows)],
        np.asarray(rows, dtype=np.float64),
    )


def validate_candidates(raw: list[dict[str, Any]]) -> tuple[list[str], list[list[np.ndarray]]]:
    if not MIN_CANDIDATES <= len(raw) <= MAX_CANDIDATES:
        raise VerifyInputError(
            "invalid_candidate_count",
            f"候选权重数量需在 {MIN_CANDIDATES}..{MAX_CANDIDATES}，实际 {len(raw)}",
        )
    versions: list[str] = []
    params: list[list[np.ndarray]] = []
    for idx, cand in enumerate(raw):
        version = cand.get("version")
        if not isinstance(version, str) or not version.strip():
            raise VerifyInputError("invalid_version", f"第 {idx + 1} 个候选 version 为空")
        if version in versions:
            raise VerifyInputError("duplicate_version", f"候选版本号重复: {version}")
        versions.append(version)
        try:
            p = params_from_payload(cand)
        except VerifyInputError as exc:
            raise VerifyInputError(
                exc.code, f"候选 {version}: {exc.message}"
            ) from exc
        params.append(p)
    return versions, params


# ---------------------------------------------------------------------------
# 自适应可行性规划（子集 DP）
# ---------------------------------------------------------------------------

def _group_mask(mask: int, preds: np.ndarray, sample_index: int, m: int) -> list[int]:
    groups: dict[int, int] = {}
    for i in range(m):
        if (mask >> i) & 1:
            cls = int(preds[i, sample_index])
            groups[cls] = groups.get(cls, 0) | (1 << i)
    return list(groups.values())


@dataclass
class Plan:
    cost: int
    first_sample: int | None


def min_plan(preds: np.ndarray, sample_count: int) -> Plan:
    """最坏情况下的最少试跑次数（每轮 1 条样本、按回包自适应选下一条）。

    状态是“仍可能为实际权重的候选子集”。发送一条样本后，按回传类别把
    候选集分成若干互不相交的组；只有实际所在的那一组会继续，因此代价
    为 ``1 + max_g cost(g)``。候选子集最多 2^6 个，直接记忆化 DP。
    """
    m = int(preds.shape[0])

    @lru_cache(maxsize=None)
    def solve(mask: int) -> int:
        if mask.bit_count() <= 1:
            return 0
        best = INF
        for s in range(sample_count):
            groups = _group_mask(mask, preds, s, m)
            if len(groups) <= 1:
                continue
            worst_child = max(solve(g) for g in groups)
            if worst_child >= INF:
                continue
            best = min(best, 1 + worst_child)
        return best

    full = (1 << m) - 1
    total = solve(full)
    first: int | None = None
    if total < INF:
        for s in range(sample_count):
            groups = _group_mask(full, preds, s, m)
            if len(groups) <= 1:
                continue
            worst = max(solve(g) for g in groups)
            if 1 + worst == total:
                first = s
                break
    return Plan(cost=total, first_sample=first)


def static_min_samples(preds: np.ndarray, sample_count: int) -> int | None:
    """一次性预选若干样本、不按回包调整时的最少样本数（仅用于对比展示）。"""
    from itertools import combinations

    m = int(preds.shape[0])
    for k in range(1, sample_count + 1):
        for cols in combinations(range(sample_count), k):
            sigs = {tuple(int(preds[i, c]) for c in cols) for i in range(m)}
            if len(sigs) == m:
                return k
    return None


def indistinguishable_groups(preds: np.ndarray, versions: list[str]) -> list[list[str]]:
    """在全部样本上预测完全相同、无法靠样本区分的候选组。"""
    sigs: dict[tuple[int, ...], list[int]] = {}
    for i in range(preds.shape[0]):
        sig = tuple(int(v) for v in preds[i])
        sigs.setdefault(sig, []).append(i)
    return [
        [versions[i] for i in members]
        for members in sigs.values()
        if len(members) > 1
    ]


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------

@dataclass
class Session:
    session_id: str
    versions: list[str]
    preds: np.ndarray
    samples: list[dict[str, Any]]
    features: np.ndarray
    max_runs: int
    used_runs: int
    round_number: int
    active_mask: int
    observed_indexes: set[int]
    pending_ids: list[str]
    pending_indexes: list[int]
    status: str
    history: list[dict[str, Any]] = field(default_factory=list)
    incomplete_attempts: int = 0
    matched_version: str | None = None
    terminal_reason: str | None = None
    preflight: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def active_indices(self) -> list[int]:
        return [i for i in range(len(self.versions)) if (self.active_mask >> i) & 1]

    def remaining_versions(self) -> list[str]:
        return [self.versions[i] for i in self.active_indices()]

    def budget_view(self) -> dict[str, int]:
        return {
            "max_runs": self.max_runs,
            "used_runs": self.used_runs,
            "remaining_runs": max(0, self.max_runs - self.used_runs),
        }

    def pending_samples(self) -> list[dict[str, Any]]:
        return [self.samples[i] for i in self.pending_indexes]

    def observed_ids(self) -> set[str]:
        return {self.samples[i]["sample_id"] for i in self.observed_indexes}


_SESSIONS: dict[str, Session] = {}
_SESSIONS_LOCK = threading.Lock()


def _preflight(versions: list[str], preds: np.ndarray, sample_count: int, max_runs: int) -> dict[str, Any]:
    groups = indistinguishable_groups(preds, versions)
    plan = min_plan(preds, sample_count)
    static = static_min_samples(preds, sample_count)
    base = {
        "candidate_count": len(versions),
        "sample_count": sample_count,
        "max_runs": max_runs,
        "adaptive_min_runs": None if plan.cost >= INF else plan.cost,
        "static_min_runs": static,
        "indistinguishable_groups": groups,
    }
    if groups:
        return {
            **base,
            "feasible": False,
            "reason": "samples_cannot_separate",
            "reason_zh": "样本分不开",
            "message_zh": (
                f"存在 {len(groups)} 组候选在全部 {sample_count} 条提供样本上预测完全相同，"
                "无论试跑多少次都无法区分；请补充能区分这些版本的样本。"
            ),
        }
    if plan.cost >= INF or plan.cost > max_runs:
        required = None if plan.cost >= INF else plan.cost
        return {
            **base,
            "feasible": False,
            "reason": "insufficient_runs",
            "reason_zh": "次数不够",
            "message_zh": (
                f"样本本身可区分全部 {len(versions)} 个候选，但最坏情况至少需要 "
                f"{required} 次试跑，超过上限 {max_runs} 次；请提高上限或补充更有区分力的样本。"
            ),
        }
    return {
        **base,
        "feasible": True,
        "reason": None,
        "reason_zh": None,
        "message_zh": (
            f"可在最坏 {plan.cost} 次试跑内辨清 {len(versions)} 个候选"
            f"（上限 {max_runs} 次）；首轮发出 1 条按最坏情况最优选择的样本。"
        ),
        "first_sample_index": plan.first_sample,
    }


def create_session(
    raw_candidates: list[dict[str, Any]],
    raw_samples: list[dict[str, Any]],
    max_runs: int,
) -> dict[str, Any]:
    """校验输入、开测前可行性判断；可行则创建会话并发出第 1 轮样本。"""
    if not isinstance(max_runs, int) or max_runs <= 0:
        raise VerifyInputError("invalid_max_runs", "max_runs 必须为正整数")
    versions, params = validate_candidates(raw_candidates)
    samples, features = validate_samples(raw_samples)
    preds = np.stack([predict_classes(p, features) for p in params])  # M x N

    preflight = _preflight(versions, preds, len(samples), max_runs)
    if not preflight["feasible"]:
        return {
            "status": "infeasible",
            "session_id": None,
            "preflight": preflight,
        }

    first_index = int(preflight["first_sample_index"])
    session = Session(
        session_id=uuid.uuid4().hex,
        versions=versions,
        preds=preds,
        samples=samples,
        features=features,
        max_runs=max_runs,
        used_runs=1,
        round_number=1,
        active_mask=(1 << len(versions)) - 1,
        observed_indexes=set(),
        pending_ids=[samples[first_index]["sample_id"]],
        pending_indexes=[first_index],
        status="active",
    )
    session.preflight = preflight
    with _SESSIONS_LOCK:
        _SESSIONS[session.session_id] = session

    return {
        "status": "active",
        "session_id": session.session_id,
        "round": 1,
        "preflight": session.preflight,
        "candidates": {
            "total": len(versions),
            "remaining_versions": session.remaining_versions(),
        },
        "budget": session.budget_view(),
        "next_samples": session.pending_samples(),
        "invariants": {
            "station_weights_fixed": True,
            "dropout_at_inference": "disabled",
            "tie_break": "lowest class index (类别顺序靠前)",
            "counting": "样本发出即计入一次试跑；每轮 1 条样本",
        },
        "message_zh": "核验已开始；请按 next_samples 试跑并回传本轮全部样本编号与类别。",
    }


def _choose_next_sample(
    session: Session, active: list[int], candidates: list[int]
) -> tuple[int | None, int | None]:
    """在未观测样本中选一条，使剩余候选的最坏后续试跑次数最少。

    返回 ``(样本下标, 发出该样本后剩余的最坏后续次数)``；没有任何
    未观测样本还能切分剩余候选时返回 ``(None, None)``。
    """
    m = len(active)
    table = np.array([session.preds[i] for i in active])
    observed = set(session.observed_indexes)
    best_index: int | None = None
    best_cost = INF
    for s in candidates:
        groups = _group_mask((1 << m) - 1, table, s, m)
        if len(groups) <= 1:
            continue
        exclude = observed | {s}
        after = max(_plan_with_exclude(table, g, exclude) for g in groups)
        if after >= INF:
            continue
        total = 1 + after
        if total < best_cost:
            best_cost = total
            best_index = s
    if best_index is None:
        return None, None
    return best_index, best_cost - 1


def _plan_with_exclude(table: np.ndarray, mask: int, exclude: set[int]) -> int:
    """子集 DP，但只在 ``exclude`` 之外的样本中选下一轮（同上，样本列表靠前同分优先）。"""
    m = table.shape[0]

    @lru_cache(maxsize=None)
    def solve(subset: int) -> int:
        if subset.bit_count() <= 1:
            return 0
        best = INF
        for s in range(table.shape[1]):
            if s in exclude:
                continue
            groups = _group_mask(subset, table, s, m)
            if len(groups) <= 1:
                continue
            child = max(solve(g) for g in groups)
            if child >= INF:
                continue
            best = min(best, 1 + child)
        return best

    return solve(mask)


def get_session(session_id: str) -> Session:
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(session_id)
    if session is None:
        raise VerifySessionError(404, "session_not_found", f"核验会话不存在: {session_id}")
    return session


def _resolve_observation_class(obs: dict[str, Any]) -> int:
    idx = obs.get("class_index")
    label = obs.get("class_label")
    if idx is not None and label is not None:
        if label not in LABEL_NAMES:
            raise VerifyInputError("invalid_class", f"未知类别标签: {label}")
        if LABEL_NAMES.index(label) != int(idx):
            raise VerifyInputError(
                "invalid_class",
                f"类别编号 {idx} 与标签 {label} 不一致",
            )
    if idx is not None:
        try:
            v = int(idx)
        except (TypeError, ValueError) as exc:
            raise VerifyInputError("invalid_class", f"class_index 非法: {idx}") from exc
        if not 0 <= v < NUM_CLASSES:
            raise VerifyInputError("invalid_class", f"class_index 越界: {v}（应为 0..{NUM_CLASSES - 1}）")
        return v
    if label is not None:
        if label not in LABEL_NAMES:
            raise VerifyInputError("invalid_class", f"未知类别标签: {label}")
        return LABEL_NAMES.index(label)
    raise VerifyInputError("invalid_class", "回包缺少 class_index / class_label")


def _terminal_view(session: Session, **extra: Any) -> dict[str, Any]:
    active = session.active_indices()
    view = {
        "status": session.status,
        "session_id": session.session_id,
        "candidates": {
            "total": len(session.versions),
            "remaining_count": len(active),
            "remaining_versions": session.remaining_versions(),
        },
        "budget": session.budget_view(),
        "history": session.history,
        "incomplete_attempts": session.incomplete_attempts,
        **extra,
    }
    return view


def submit_round(session_id: str, round_number: int, raw_observations: list[dict[str, Any]]) -> dict[str, Any]:
    """提交某一轮的完整回包；只有完整回包才缩小候选并推进轮次。"""
    session = get_session(session_id)
    with session.lock:
        if session.status != "active":
            raise VerifySessionError(
                409, "session_finished", f"会话已结束（status={session.status}），不能再提交回包"
            )
        if round_number != session.round_number:
            raise VerifySessionError(
                409,
                "round_mismatch",
                f"回包轮次 {round_number} 与会话当前待回包轮次 {session.round_number} 不一致",
            )

        # 先校验回包编号与类别，再判断预算：任何一次不合格的完整回包都
        # 不会推进候选，也不会额外计次。
        expected_ids = list(session.pending_ids)
        ids: list[str] = []
        classes: list[int] = []
        for obs in raw_observations:
            sid = obs.get("sample_id")
            ids.append(sid if isinstance(sid, str) else "")
            classes.append(_resolve_observation_class(obs))

        seen: dict[str, int] = {}
        duplicate_ids = sorted({sid for sid in ids if ids.count(sid) > 1})
        for sid in ids:
            seen[sid] = seen.get(sid, 0) + 1
        unexpected = sorted({sid for sid in ids if sid not in expected_ids and sid != ""})
        missing = [sid for sid in expected_ids if sid not in seen]

        if missing or unexpected or duplicate_ids or any(sid == "" for sid in ids):
            session.incomplete_attempts += 1
            return {
                "status": "incomplete",
                "session_id": session.session_id,
                "round": session.round_number,
                "complete": False,
                "expected_sample_ids": expected_ids,
                "received_sample_ids": ids,
                "missing_sample_ids": missing,
                "unexpected_sample_ids": unexpected,
                "duplicate_sample_ids": duplicate_ids,
                "candidates": {
                    "total": len(session.versions),
                    "remaining_versions": session.remaining_versions(),
                },
                "budget": session.budget_view(),
                "message_zh": (
                    "本轮回包不完整，候选集未推进；已发出的样本仍计入试跑次数。"
                    "请补齐本轮全部样本编号后重发同一轮完整回包。"
                ),
            }

        # 完整回包：按本轮观测过滤候选（集合运算按 int 进行，避免
        # 依赖 numpy 标量 -> Python int 的隐式转换）
        observed_map = {sid: cls for sid, cls in zip(ids, classes)}
        before = session.active_indices()
        pending_indexes = list(session.pending_indexes)
        new_mask = 0
        for i in before:
            if all(int(session.preds[i, s]) == observed_map[session.samples[s]["sample_id"]]
                   for s in pending_indexes):
                new_mask |= 1 << i
        session.active_mask = new_mask
        session.observed_indexes.update(pending_indexes)

        round_record = {
            "round": session.round_number,
            "sent_sample_ids": list(session.pending_ids),
            "received": [{"sample_id": sid, "class_index": cls,
                          "class_label": class_label(cls)} for sid, cls in zip(ids, classes)],
            "complete": True,
            "candidates_before": len(before),
            "candidates_after": len(session.active_indices()),
            "remaining_versions": session.remaining_versions(),
        }
        session.history.append(round_record)
        session.pending_ids = []
        session.pending_indexes = []

        active = session.active_indices()
        if len(active) == 0:
            session.status = "unknown"
            session.terminal_reason = "no_candidate_matches_observations"
            return _terminal_view(
                session,
                round_result=round_record,
                reason="no_candidate_matches_observations",
                message_zh=(
                    "回传类别与所有候选的预测都不一致，候选集缩为 0 版；"
                    "工位实际启用的权重不在本次提供的候选中（未知）。"
                ),
            )

        if len(active) == 1:
            session.status = "unique_match"
            session.matched_version = session.versions[active[0]]
            return _terminal_view(
                session,
                round_result=round_record,
                matched_version=session.matched_version,
                message_zh=(
                    f"候选集只剩 1 版，唯一匹配：{session.matched_version}。"
                    "全部回包与该候选在每条已发样本上的预测一致。"
                ),
            )

        remaining_runs = session.max_runs - session.used_runs
        plan = min_plan(session.preds[active], len(session.samples))
        if plan.cost >= INF:
            session.status = "unresolved"
            session.terminal_reason = "samples_cannot_separate"
            return _terminal_view(
                session,
                round_result=round_record,
                reason="samples_cannot_separate",
                message_zh="剩余候选已无法再用提供样本区分（理论上不应发生，开测前已拦截）。",
            )
        if plan.cost > remaining_runs:
            session.status = "unresolved"
            session.terminal_reason = "insufficient_remaining_runs"
            return _terminal_view(
                session,
                round_result=round_record,
                reason="insufficient_remaining_runs",
                required_remaining_runs=plan.cost,
                message_zh=(
                    f"剩余候选仍需最坏 {plan.cost} 次试跑，但只剩 {remaining_runs} 次，"
                    "无法在上限内完成核验。"
                ),
            )

        # 下一轮：在“仍未观测”的样本中选一条，使剩余候选在最坏情况下
        # 的后续试跑次数最少；同分取样本列表靠前者。
        unobserved = [
            s for s in range(len(session.samples))
            if session.samples[s]["sample_id"] not in session.observed_ids()
        ]
        # 只有“发出即计入”才会消耗配额；选择时按已发出的本轮样本之后的
        # 剩余次数约束（下一步发出后必须仍有足够配额完成核验）。
        next_index, next_cost = _choose_next_sample(session, active, unobserved)
        if next_index is None or next_cost > remaining_runs - 1:
            session.status = "unresolved"
            session.terminal_reason = "insufficient_remaining_runs"
            return _terminal_view(
                session,
                round_result=round_record,
                reason="insufficient_remaining_runs",
                required_remaining_runs=None if next_index is None else next_cost,
                message_zh=(
                    "剩余候选已无法在上限内完成核验（开测前的上限判断与"
                    "实际回包路径不一致）。"
                ),
            )

        session.pending_ids = [session.samples[next_index]["sample_id"]]
        session.pending_indexes = [next_index]
        session.round_number += 1
        session.used_runs += 1

        return {
            "status": "active",
            "session_id": session.session_id,
            "round": session.round_number,
            "round_result": round_record,
            "candidates": {
                "total": len(session.versions),
                "remaining_count": len(active),
                "remaining_versions": session.remaining_versions(),
            },
            "budget": session.budget_view(),
            "next_samples": session.pending_samples(),
            "next_plan": {
                "remaining_min_runs_after_this_round": next_cost,
                "selected_sample_reason": (
                    "在未观测样本中，该样本使剩余候选的最坏后续试跑次数最少；"
                    "同分时取样本列表靠前的一条。"
                ),
            },
            "message_zh": "回包完整，候选已缩小；请按 next_samples 试跑下一轮。",
        }


def session_view(session_id: str) -> dict[str, Any]:
    session = get_session(session_id)
    with session.lock:
        return {
            "status": session.status,
            "session_id": session.session_id,
            "round": session.round_number,
            "candidates": {
                "total": len(session.versions),
                "remaining_count": len(session.active_indices()),
                "remaining_versions": session.remaining_versions(),
            },
            "budget": session.budget_view(),
            "pending_samples": session.pending_samples(),
            "history": session.history,
            "incomplete_attempts": session.incomplete_attempts,
            "matched_version": session.matched_version,
            "preflight": session.preflight,
        }


def reset_sessions() -> None:
    """仅供自测使用：清空进程内会话。"""
    with _SESSIONS_LOCK:
        _SESSIONS.clear()
