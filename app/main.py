"""FastAPI 应用：CPU 图像质检模型激活重算内存试跑接口。

启动（本地）：
    /tmp/venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
或 Docker Compose：
    docker compose up --build
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .config import (
    BATCH_SIZES,
    DEMO_LAYER_OOM_CAP,
    DEMO_SUCCESS_CAP,
    DEMO_TINY_CAP,
    HIDDEN_SIZES,
    INPUT_DIM,
    LABEL_NAMES,
    NUM_CLASSES,
    VERIFY_MAX_SAMPLES,
    VERIFY_MIN_CANDIDATES,
    VERIFY_MAX_CANDIDATES,
)
from .data import feature_meta
from .engine import run_experiment
from .model import param_names
from .schemas import (
    TrainRecomputeRequest,
    VerifyRoundRequest,
    VerifyStartRequest,
)
from .verify import (
    VerifyInputError,
    VerifySessionError,
    canonical_shapes,
    create_session,
    session_view,
    submit_round,
)

app = FastAPI(
    title="图像质检模型 · 激活重算内存试跑 + 换版权重核验 (CPU + NumPy + FastAPI)",
    version="1.1.0",
    description=(
        "① 同一种子跑两条训练路径：保留全部激活的参考路 vs 字节上限内"
        "“掩码常驻 + 反向重算”的受限路，返回逐步损失/参数差值与峰值。"
        "② 换版核验：用 2～6 份训练导出权重、最多 12 条标准化样本和总试跑"
        "次数上限，开测前判断可行性，按“发样本→回传类别”的完整回包缩小"
        "候选，返回剩余版本与下一轮样本，只剩一版报唯一匹配、零版报未知。"
    ),
)


@app.get("/healthz", tags=["meta"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config", tags=["meta"])
def get_config() -> dict:
    """返回固定模型/数据配置、试跑示例上限与核验约束。"""
    return {
        "model": feature_meta(),
        "batch_sizes": list(BATCH_SIZES),
        "hidden_sizes": list(HIDDEN_SIZES),
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "example_caps": {
            "fits_with_recompute": DEMO_SUCCESS_CAP,
            "layer_oom_after_small_batch": DEMO_LAYER_OOM_CAP,
            "tiny_fails_first_layer": DEMO_TINY_CAP,
        },
        "weight_verify": {
            "candidate_count": f"{VERIFY_MIN_CANDIDATES}..{VERIFY_MAX_CANDIDATES}",
            "max_samples": VERIFY_MAX_SAMPLES,
            "max_runs": "由请求给出（正整数）",
            "inference": "Dropout disabled",
            "tie_break": "lowest class index",
        },
    }


@app.post("/api/train-recompute", tags=["train"])
def train_recompute(req: TrainRecomputeRequest) -> dict:
    """执行一次完整双路试跑并返回全部对账信息。

    即使受限路触发单层失败，HTTP 仍返回 200（业务结果在 ``status`` /
    ``failure`` 中），因为“报出失败层并返回此前完成的更新”是接口的
    正常契约；只有请求参数非法时才返回 422。
    """
    return run_experiment(
        seed=req.seed,
        activation_byte_limit=req.activation_byte_limit,
        keep_prob=req.keep_prob,
        learning_rate=req.learning_rate,
        include_parameters=req.include_parameters,
    )


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "qc-activation-recompute-cpu-trial",
        "docs": "/docs",
        "health": "/healthz",
        "config": "/api/config",
        "train_endpoint": "POST /api/train-recompute",
        "weight_verify_endpoints": [
            "POST /api/weight-verify/start",
            "POST /api/weight-verify/{session_id}/rounds",
            "GET /api/weight-verify/{session_id}",
        ],
        "example_requests": [
            "examples/train_fits.json (上限 150000：全部激活放不下，但重算可跑完)",
            "examples/train_layer_oom.json (上限 40000：大批第 4 层失败，返回小批更新)",
            "examples/train_tiny.json (上限 2048：小批第 1 层即失败)",
            "examples/verify_adaptive.json (核验：按回包挑选样本，上限内唯一匹配)",
            "examples/verify_infeasible_runs.json (核验：样本可分但次数不够)",
            "examples/verify_infeasible_samples.json (核验：样本分不开)",
        ],
    }


# ---------------------------------------------------------------------------
# 换版后“实际启用权重”核验
# ---------------------------------------------------------------------------

def _verify_http_error(exc: Exception) -> JSONResponse:
    if isinstance(exc, VerifyInputError):
        status = 422
        body = {"detail": {"code": exc.code, "message": exc.message}}
    elif isinstance(exc, VerifySessionError):
        status = exc.http_status
        body = {"detail": {"code": exc.code, "message": exc.message}}
    else:  # pragma: no cover - 防御
        status = 500
        body = {"detail": {"code": "internal_error", "message": str(exc)}}
    return JSONResponse(status_code=status, content=body)


@app.get("/api/weight-verify/spec", tags=["weight-verify"])
def weight_verify_spec() -> dict:
    """核验接口所需的权重顺序/形状与类别顺序（便于构造训练导出）。"""
    return {
        "param_order": [
            {"name": n, "shape": list(s)} for n, s in zip(param_names(), canonical_shapes())
        ],
        "label_names_zh": list(LABEL_NAMES),
        "inference": "Dropout disabled (identity at inference); argmax over logits",
        "tie_break": "first maximum -> lowest class index (类别顺序靠前)",
        "constraints": {
            "candidates": f"{VERIFY_MIN_CANDIDATES}..{VERIFY_MAX_CANDIDATES}",
            "samples": f"1..{VERIFY_MAX_SAMPLES}",
            "max_runs": "positive int; one sample per round, sent = counted",
        },
    }


@app.post("/api/weight-verify/start", tags=["weight-verify"])
def weight_verify_start(req: VerifyStartRequest) -> JSONResponse:
    """开测前可行性判断；可行则创建会话并发出第 1 轮样本。

    业务不可行（样本分不开 / 次数不够）时 HTTP 200，``status=infeasible``；
    请求字段/权重形状非法返回 422。
    """
    try:
        result = create_session(
            [c.model_dump() for c in req.candidates],
            [s.model_dump() for s in req.samples],
            req.max_runs,
        )
    except VerifyInputError as exc:
        return _verify_http_error(exc)
    return JSONResponse(status_code=200, content=result)


@app.post("/api/weight-verify/{session_id}/rounds", tags=["weight-verify"])
def weight_verify_round(session_id: str, req: VerifyRoundRequest) -> JSONResponse:
    """提交完整回包；只有完整回包才推进候选。"""
    try:
        result = submit_round(
            session_id,
            req.round,
            [o.model_dump() for o in req.observations],
        )
    except (VerifyInputError, VerifySessionError) as exc:
        return _verify_http_error(exc)
    return JSONResponse(status_code=200, content=result)


@app.get("/api/weight-verify/{session_id}", tags=["weight-verify"])
def weight_verify_status(session_id: str) -> JSONResponse:
    try:
        result = session_view(session_id)
    except VerifySessionError as exc:
        return _verify_http_error(exc)
    return JSONResponse(status_code=200, content=result)
