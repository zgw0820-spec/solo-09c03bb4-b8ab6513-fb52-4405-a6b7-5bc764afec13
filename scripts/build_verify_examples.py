"""生成换版权重核验的示例请求（可复现的 fixture，避免手写 12 万字符）。

用法（仓库根目录）：
    python3 scripts/build_verify_examples.py

生成：
* ``examples/verify_adaptive.json``
    4 份候选（由内置分类器在 seed 0/1/2/3 各完成两批训练得到），
    7 条标准化样本，``max_runs=2``。静态预选至少需要 3 条样本；
    按回包自适应选择只需 2 条（先发 1 号样本按 0/3 分组，剩 2 条候选取
    实际分组再各发 1 条），演示“必须按回包选样才够用”。
* ``examples/verify_infeasible_samples.json``
    2 份仅在工位权重上预测相同（所有给定样本预测都相同）的候选，
    开测前即判定“样本分不开”。
* ``examples/verify_infeasible_runs.json``
    4 份候选 + 1 条样本，样本能区分但最坏需要 2 次，上限 1 次 ->
    “次数不够”。

示例中的候选权重均为**真实训练导出**（同一内置分类器完整两批训练后的
参数），不是随机伪造值。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from app.data import build_builtin_batches  # noqa: E402
from app.engine import PathState, reference_step  # noqa: E402
from app.verify import encode_params_b64, predict_classes  # noqa: E402

EXAMPLES = REPO_ROOT / "examples"


def trained_params(seed: int) -> list[np.ndarray]:
    state = PathState(seed, 0.05, 0.8)
    for batch in build_builtin_batches():
        reference_step(state, batch)
    return state.params


def sample_from_builtin(sample_id: str, global_index: int) -> dict:
    """以内置标准化特征为样本来源；用 repr 精确保留 float64 数值。"""
    batches = build_builtin_batches()
    x = np.vstack([b.X for b in batches])[global_index]
    return {"sample_id": sample_id, "features": [float(v) for v in x]}


def candidate(version: str, params: list[np.ndarray]) -> dict:
    return {"version": version, "weights_b64": encode_params_b64(params)}


def main() -> int:
    EXAMPLES.mkdir(exist_ok=True)

    # ---- 1) 自适应优势示例：静态 3 条 vs 自适应 2 条 ----
    # 内置 80 条样本中的全局下标：1,7,42,55,59,65,73
    # seed0: [3,0,3,3,0,3,3]  seed1: [3,3,3,3,3,3,3]
    # seed2: [0,3,0,3,3,3,3]  seed3: [0,3,3,3,3,3,0]
    adaptive_samples = [
        sample_from_builtin(f"S{global_index}", global_index)
        for global_index in (1, 7, 42, 55, 59, 65, 73)
    ]
    adaptive = {
        "_comment": (
            "4 个候选 = seed 0/1/2/3 完整两批训练导出。7 条样本中，"
            "任意 2 条都不能区分 4 个候选，静态预选至少 3 条；"
            "自适应只需 2 条：第 1 轮 S1 把候选分成 {v1} 与 {v0,v2,v3}，"
            "第 2 轮按实际分组选 S7（隔离 v0）或 S73（隔离 v3），"
            "随后仅剩 2 版可再区分，见 README 的实测运行。"
        ),
        "candidates": [candidate(f"qc-v{i}-seed{seed}", trained_params(seed))
                       for i, seed in enumerate((0, 1, 2, 3))],
        "samples": adaptive_samples,
        "max_runs": 2,
    }
    (EXAMPLES / "verify_adaptive.json").write_text(
        json.dumps(adaptive, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 2) 样本分不开：seed1 与 seed42 在选定的 2 条样本上预测相同 ----
    # 全局下标 1、7 上两者都预测为 3 类（两者在全部 80 条上有 9 条不同，
    # 其中 4、6 等样本可区分；但本例只提供 1、7 两条，故开测前即不可行）。
    # 修复方式：把全局下标 4（或 6）加入样本即可区分这两版。
    infeasible_samples = [
        sample_from_builtin("D1", 1), sample_from_builtin("D7", 7),
    ]
    infeasible = {
        "_comment": (
            "qc-v1(seed1) 与 qc-v2(seed42) 在给定 2 条样本上预测完全相同"
            "（均为 3 类）；两者在其它样本（如全局下标 4/6）上不同，"
            "但未提供样本，故无法区分。"
        ),
        "candidates": [
            candidate("qc-v1-seed1", trained_params(1)),
            candidate("qc-v2-seed42", trained_params(42)),
        ],
        "samples": infeasible_samples,
        "max_runs": 6,
    }
    (EXAMPLES / "verify_infeasible_samples.json").write_text(
        json.dumps(infeasible, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 3) 次数不够：3 条样本能区分全部 4 候选，但上限只有 1 次 ----
    # 4 候选在 S1/S7/S73 上的预测为
    #   seed0=[3,0,3] seed1=[3,3,3] seed2=[0,3,3] seed3=[0,3,0]
    # 任一条都只能把候选分成两组，最坏需 2 次；max_runs=1 -> 次数不够
    too_few_runs = {
        "_comment": (
            "3 条样本可以区分全部 4 个候选（静态最少 3 条、自适应最少 2 条），"
            "但 max_runs=1，最坏情况所需次数超过上限。"
        ),
        "candidates": [candidate(f"qc-v{i}-seed{seed}", trained_params(seed))
                       for i, seed in enumerate((0, 1, 2, 3))],
        "samples": [
            sample_from_builtin("S1", 1),
            sample_from_builtin("S7", 7),
            sample_from_builtin("S73", 73),
        ],
        "max_runs": 1,
    }
    (EXAMPLES / "verify_infeasible_runs.json").write_text(
        json.dumps(too_few_runs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 自检：预测矩阵与可行性结论
    from app.verify import (
        min_plan, static_min_samples, validate_candidates, validate_samples,
    )

    for name in ("verify_adaptive.json", "verify_infeasible_samples.json",
                 "verify_infeasible_runs.json"):
        payload = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
        versions, params = validate_candidates(payload["candidates"])
        samples, features = validate_samples(payload["samples"])
        preds = np.stack([predict_classes(p, features) for p in params])
        plan = min_plan(preds, len(samples))
        print(f"{name}: versions={versions}")
        print(f"  prediction matrix=\n{preds}")
        print(f"  adaptive_min={None if plan.cost >= 10**9 else plan.cost} "
              f"first={plan.first_sample} static_min={static_min_samples(preds, len(samples))}")
        print(f"  candidate size bytes=", len(payload["candidates"][0]["weights_b64"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
