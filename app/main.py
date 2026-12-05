"""FastAPI 应用：CPU 图像质检模型激活重算内存试跑接口。

启动（本地）：
    /tmp/venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
或 Docker Compose：
    docker compose up --build
"""

from __future__ import annotations

from fastapi import FastAPI

from .config import (
    DEMO_LAYER_OOM_CAP,
    DEMO_SUCCESS_CAP,
    DEMO_TINY_CAP,
    HIDDEN_SIZES,
    BATCH_SIZES,
    INPUT_DIM,
    NUM_CLASSES,
)
from .data import feature_meta
from .engine import run_experiment
from .schemas import TrainRecomputeRequest

app = FastAPI(
    title="图像质检模型 · 激活重算内存试跑 (CPU + NumPy + FastAPI)",
    version="1.0.0",
    description=(
        "同一种子跑两条路径：保留全部激活的参考路 vs 字节上限内"
        "“掩码常驻 + 反向重算”的受限路；返回逐步损失/参数差值、"
        "两路激活峰值与各层重算次数；单层放不下时返回失败层与此前更新。"
    ),
)


@app.get("/healthz", tags=["meta"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config", tags=["meta"])
def get_config() -> dict:
    """返回固定模型/数据配置与三条示例请求使用的上限。"""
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
        "example_requests": [
            "examples/train_fits.json (上限 150000：全部激活放不下，但重算可跑完)",
            "examples/train_layer_oom.json (上限 40000：大批第 4 层失败，返回小批更新)",
            "examples/train_tiny.json (上限 2048：小批第 1 层即失败)",
        ],
    }
