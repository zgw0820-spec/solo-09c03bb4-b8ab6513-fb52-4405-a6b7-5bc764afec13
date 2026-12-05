#!/usr/bin/env python3
"""交付前自测：引擎等价性 / 内存上限 / 失败层契约 / FastAPI 接口。

在仓库根目录执行（使用装有依赖的 Python）：
    python scripts/selfcheck.py
退出码 0 表示全部通过。脚本只依赖 app 包与 fastapi/httpx（TestClient）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from app.config import (  # noqa: E402
    DEMO_LAYER_OOM_CAP,
    DEMO_SUCCESS_CAP,
    DEMO_TINY_CAP,
    HIDDEN_SIZES,
)
from app.engine import PathState, run_experiment  # noqa: E402
from app.model import params_checksum  # noqa: E402

PASS = 0
FAIL = 0
LINES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        LINES.append(f"  [PASS] {name} {detail}")
        print(f"  [PASS] {name} {detail}")
    else:
        FAIL += 1
        LINES.append(f"  [FAIL] {name} {detail}")
        print(f"  [FAIL] {name} {detail}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")
    LINES.append(f"\n=== {title} ===")


def expected_recompute_two_batches() -> list[int]:
    L = len(HIDDEN_SIZES)
    # 反向目标层 l=L..1，每次重放 1..l；第 k 层在 l=k..L 的重放中
    # 被执行 L-k+1 次；每批一步、共两批。
    per_batch = [L - k + 1 for k in range(1, L + 1)]  # [5,4,3,2,1]
    return [2 * c for c in per_batch]                  # [10,8,6,4,2]


def main() -> int:
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    section("1. 多种子双路等价性 + 重算计数 + 峰值（成功上限）")
    for seed in (0, 1, 42, 20261205):
        r = run_experiment(seed=seed, activation_byte_limit=DEMO_SUCCESS_CAP)
        check(f"seed={seed} 两批全部跑完", r["status"] == "completed",
              f"status={r['status']}")
        check(f"seed={seed} 逐步损失完全一致(容差1e-12)",
              all(d["loss_abs_diff"] < 1e-12 for d in r["step_diffs"]),
              f"max_loss_diff={max(d['loss_abs_diff'] for d in r['step_diffs']):.2e}")
        check(f"seed={seed} 逐步参数一致(容差1e-10)",
              all(d["max_param_abs_diff"] < 1e-10 for d in r["step_diffs"]),
              f"max_param_diff={max(d['max_param_abs_diff'] for d in r['step_diffs']):.2e}")
        check(f"seed={seed} 参数 sha256 每步相同",
              all(d["param_checksum_match"] for d in r["step_diffs"]))
        check(f"seed={seed} 所有 Dropout 掩码指纹一致",
              r["mask_consistency"]["all_masks_match"],
              f"entries={len(r['mask_consistency']['entries'])}")
        cap_peak = r["peak_comparison"]["capped_peak_bytes"]
        ref_peak = r["peak_comparison"]["reference_peak_bytes"]
        check(f"seed={seed} 受限峰值 {cap_peak} <= 上限 {DEMO_SUCCESS_CAP}",
              cap_peak <= DEMO_SUCCESS_CAP)
        check(f"seed={seed} 参考峰值 {ref_peak} > 上限（全部激活放不下）",
              ref_peak > DEMO_SUCCESS_CAP)
        check(f"seed={seed} 重算确实省内存", cap_peak < ref_peak,
              f"节省 {ref_peak - cap_peak} B "
              f"({r['peak_comparison']['saving_ratio']:.1%})")
        check(f"seed={seed} 各层重算总次数 {r['paths']['capped']['recompute_counts_total_per_layer']}"
              f" == {expected_recompute_two_batches()}",
              r["paths"]["capped"]["recompute_counts_total_per_layer"]
              == expected_recompute_two_batches())
        per_batch = [b["counts_per_layer"]
                     for b in r["paths"]["capped"]["recompute_counts_per_batch"]]
        check(f"seed={seed} 每批重算计数均为 [5,4,3,2,1]",
              per_batch == [[5, 4, 3, 2, 1], [5, 4, 3, 2, 1]], str(per_batch))
        # 训练确实在发生：参数范数随更新变化，损失为有限值
        losses = [s["loss"] for s in r["paths"]["reference"]["steps"]]
        check(f"seed={seed} 损失有限且为正数",
              all(np.isfinite(l) and l > 0 for l in losses), f"losses={[round(l,4) for l in losses]}")

    # ------------------------------------------------------------------
    section("2. 分层失败契约：40000 上限 -> 大批第 4 层失败，返回小批更新")
    r = run_experiment(seed=20261205, activation_byte_limit=DEMO_LAYER_OOM_CAP)
    f = r["failure"]
    check("status=failed_layer", r["status"] == "failed_layer")
    check("失败批次=1(large)", f is not None and f["batch_index"] == 1
          and f["batch_name"] == "large", str(None if f is None else (f["batch_index"], f["batch_name"])))
    check("失败层=4", f is not None and f["failed_layer"] == 4,
          f"failed_layer={f['failed_layer'] if f else None}")
    check("第4层需求=55296 > 上限40000",
          f is not None and f["required_bytes"] == 55296 and f["limit_bytes"] == 40000)
    check("此前完成更新数=1（小批）", f is not None and f["completed_update_count"] == 1)
    check("返回的最后更新参数校验和 == 参考路小批后校验和",
          f is not None
          and f["parameter_checksum_after_last_completed_update"]
          == r["paths"]["reference"]["steps"][0]["param_checksum"])
    check("失败响应携带完整参数张量",
          f is not None and "hidden1.W" in f["parameters_after_last_completed_update"]
          and len(f["parameters_after_last_completed_update"]["output.b"]) == 4)
    check("step_diffs 只含已完成的第 0 步且一致",
          len(r["step_diffs"]) == 1
          and r["step_diffs"][0]["batch_index"] == 0
          and r["step_diffs"][0]["param_checksum_match"])
    check("参考路仍跑完全部两批",
          len(r["paths"]["reference"]["steps"]) == 2
          and r["paths"]["reference"]["status"] == "completed")
    check("受限路峰值（已完成部分）=34560 且未超限",
          r["paths"]["capped"]["activation_peak_bytes"] == 34560)

    # ------------------------------------------------------------------
    section("3. 极小上限：2048 -> 小批第 1 层即失败，完成更新数=0，返回初始参数")
    r = run_experiment(seed=20261205, activation_byte_limit=DEMO_TINY_CAP)
    f = r["failure"]
    init_ck = params_checksum(PathState(20261205, 0.05, 0.8).params)
    check("失败批次=0(small) 失败层=1",
          f is not None and f["batch_index"] == 0 and f["failed_layer"] == 1,
          str(None if f is None else (f["batch_index"], f["failed_layer"])))
    check("第1层需求=4608 > 2048",
          f is not None and f["required_bytes"] == 4608)
    check("完成更新数=0", f is not None and f["completed_update_count"] == 0)
    check("返回参数为同种子初始参数",
          f is not None and f["parameter_checksum_after_last_completed_update"] == init_ck)

    # ------------------------------------------------------------------
    section("4. 上限恰等于解析峰值 138240（边界相等可通过）")
    r = run_experiment(seed=7, activation_byte_limit=138240)
    check("边界上限下两批完成", r["status"] == "completed", r["status"])
    check("受限峰值恰好 138240",
          r["peak_comparison"]["capped_peak_bytes"] == 138240)
    check("边界下参数仍逐位一致",
          all(d["max_param_abs_diff"] == 0.0 for d in r["step_diffs"]))

    # ------------------------------------------------------------------
    section("5. FastAPI / TestClient HTTP 层")
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.get("/healthz")
    check("GET /healthz 200", resp.status_code == 200 and resp.json()["status"] == "ok",
          str(resp.status_code))
    resp = client.get("/api/config")
    cfg = resp.json()
    check("GET /api/config 200 且含示例上限",
          resp.status_code == 200 and cfg["example_caps"]["fits_with_recompute"] == DEMO_SUCCESS_CAP)

    example_dir = REPO_ROOT / "examples"
    for fname, expect_status, expect_layer in (
        ("train_fits.json", "completed", None),
        ("train_layer_oom.json", "failed_layer", 4),
        ("train_tiny.json", "failed_layer", 1),
    ):
        payload = json.loads((example_dir / fname).read_text(encoding="utf-8"))
        resp = client.post("/api/train-recompute", json=payload)
        ok_http = resp.status_code == 200
        body = resp.json() if ok_http else {}
        if expect_status == "completed":
            ok_body = body.get("status") == "completed"
            ok_diff = all(d["param_checksum_match"] for d in body.get("step_diffs", []))
        else:
            ok_body = body.get("status") == "failed_layer" and body.get("failure", {}).get(
                "failed_layer") == expect_layer
            ok_diff = True
        check(f"POST {fname} -> HTTP200 / {expect_status}"
              + (f" layer={expect_layer}" if expect_layer else ""),
              ok_http and ok_body and ok_diff,
              f"http={resp.status_code}")

    resp = client.post("/api/train-recompute",
                       json={"seed": -1, "activation_byte_limit": 1000})
    check("非法 seed (-1) 返回 422", resp.status_code == 422, str(resp.status_code))
    resp = client.post("/api/train-recompute",
                       json={"seed": 1, "activation_byte_limit": 0})
    check("非法 cap (0) 返回 422", resp.status_code == 422, str(resp.status_code))

    resp = client.post("/api/train-recompute",
                       json={"seed": 20261205, "activation_byte_limit": DEMO_SUCCESS_CAP,
                             "include_parameters": True})
    body = resp.json()
    # 显式校验 hidden5.W 形状为 96 行 x 128 列
    w5 = body["paths"]["capped"]["parameters_final"]["hidden5.W"]
    params_ok = (resp.status_code == 200
                 and "hidden1.W" in body["paths"]["capped"]["parameters_final"]
                 and len(w5) == 96 and len(w5[0]) == 128)
    check("include_parameters=true 返回完整参数且形状正确 (hidden5.W=96x128)", params_ok)

    # ------------------------------------------------------------------
    section("6. 实测数据汇总（供报告引用）")
    r = run_experiment(seed=20261205, activation_byte_limit=DEMO_SUCCESS_CAP)
    print("  配置: input=24 hidden=[32,48,64,96,128] classes=4 batches=[16,64]")
    print(f"  参考路峰值(大批): {r['peak_comparison']['reference_peak_bytes']} B "
          f"= {r['peak_comparison']['reference_peak_bytes']/1024:.2f} KiB")
    print(f"  受限路峰值(大批): {r['peak_comparison']['capped_peak_bytes']} B "
          f"= {r['peak_comparison']['capped_peak_bytes']/1024:.2f} KiB")
    print(f"  节省: {r['peak_comparison']['saving_bytes']} B "
          f"({r['peak_comparison']['saving_ratio']:.2%})")
    print(f"  上限: {DEMO_SUCCESS_CAP} B = {DEMO_SUCCESS_CAP/1024:.2f} KiB")
    for d in r["step_diffs"]:
        print(f"  step{d['step']} batch={d['batch_name']} B={d['batch_size']} "
              f"ref_loss={d['reference_loss']:.6f} cap_loss={d['capped_loss']:.6f} "
              f"loss_diff={d['loss_abs_diff']:.2e} param_diff={d['max_param_abs_diff']:.2e} "
              f"recompute={d['capped_recompute_counts_per_layer']}")
    print(f"  总墙钟(双路+对账): {r['wall_elapsed_ms']} ms")
    print(f"  自测耗时: {time.perf_counter()-t_start:.2f} s")

    print(f"\n结果: {PASS} passed, {FAIL} failed")
    report = REPO_ROOT / "scripts" / "selfcheck_last_output.txt"
    report.write_text("\n".join(LINES) + f"\n\n结果: {PASS} passed, {FAIL} failed\n",
                      encoding="utf-8")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
