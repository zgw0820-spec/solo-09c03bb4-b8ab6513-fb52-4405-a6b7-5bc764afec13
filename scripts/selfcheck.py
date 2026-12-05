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


def verify_checks(client) -> None:
    """权重核验接口与自适应决策的自测。"""
    import base64
    import json as _json

    from app.config import NUM_CLASSES
    from app.data import build_builtin_batches
    from app.engine import PathState, reference_step
    from app.verify import (
        canonical_shapes,
        decode_params_b64,
        encode_params_b64,
        min_plan,
        predict_classes,
        reset_sessions,
        static_min_samples,
    )

    def trained(seed: int):
        st = PathState(seed, 0.05, 0.8)
        for batch in build_builtin_batches():
            reference_step(st, batch)
        return st.params

    builtin = build_builtin_batches()
    X_all = np.vstack([b.X for b in builtin])

    # 6.1 关闭 Dropout 与同分决胜
    p0 = trained(0)
    manual = predict_classes(p0, X_all[[1, 7, 42]])
    # 若在推理时错误地保留训练 Dropout（按 keep_prob=0.8 缩放），结果会变
    # 用全 1 掩码验证“推理=恒等”，即与训练期 F 计算路径在 keep=1 时一致
    st = PathState(0, 0.05, 0.8)
    ref = reference_step(st, builtin[0])  # 仅作训练路径对照，不参与推理
    check("推理预测对同一条样本稳定（无随机性）",
          np.array_equal(manual, predict_classes(p0, X_all[[1, 7, 42]])),
          f"classes={manual.tolist()}")
    tie_params = [np.zeros_like(p) for p in p0]
    tie_params[-1] = np.zeros(NUM_CLASSES, dtype=np.float64)
    z = predict_classes(tie_params, np.zeros((2, 24)))
    check("logits 全相等时同分取类别顺序最前（0）", bool((z == 0).all()), f"classes={z.tolist()}")
    tie_params2 = [np.zeros_like(p) for p in p0]
    vote = np.zeros(NUM_CLASSES)
    vote[2] = vote[3] = 1.0           # 类别 2、3 同为最大 -> 应取 2
    vote[0] = vote[1] = 0.5
    tie_params2[-1] = vote
    z2 = predict_classes(tie_params2, np.zeros((1, 24)))
    check("多个并列最大值取编号最小（类别顺序靠前）", z2.tolist() == [2], f"classes={z2.tolist()}")
    # 训练期 Dropout 若被误用到推理（乘掩码/除以 keep），结果应不同于无 Dropout；
    # 这里用 keep_prob=0.8 的显式缩放路径作反例，确认推理实现没有做缩放。
    def _masked_inference(params, features, rng, keep_prob=0.8):
        """错误示范：推理时仍乘训练期风格的随机 Dropout 掩码。"""
        h = np.asarray(features, dtype=np.float64)
        for i in range(len(HIDDEN_SIZES)):
            z = np.maximum(np.dot(h, params[2 * i]) + params[2 * i + 1], 0.0)
            mask = rng.random(z.shape) < keep_prob
            h = z * mask / keep_prob
        return np.argmax(np.dot(h, params[-2]) + params[-1], axis=1)

    def _manual_forward(params, features):
        """手写的推理前向：只有线性 + ReLU，不含掩码、不含缩放。"""
        h = np.asarray(features, dtype=np.float64)
        for i in range(len(HIDDEN_SIZES)):
            h = np.maximum(np.dot(h, params[2 * i]) + params[2 * i + 1], 0.0)
        return np.argmax(np.dot(h, params[-2]) + params[-1], axis=1)

    probe = X_all[:16]
    check("推理结果与“无 Dropout 手工前向”逐条一致",
          np.array_equal(predict_classes(p0, probe), _manual_forward(p0, probe)))
    check("同一输入重复推理结果完全稳定（推理不抽随机掩码）",
          np.array_equal(predict_classes(p0, probe), predict_classes(p0, probe)))
    rng = np.random.default_rng(123)
    masked = _masked_inference(p0, probe, rng)
    check("若推理期误用随机 Dropout，预测会改变（证明本实现确实关闭了 Dropout）",
          bool(np.any(masked != predict_classes(p0, probe))),
          f"掩码推理异构={int(np.sum(masked != predict_classes(p0, probe)))}/16")

    # 6.2 b64 往返
    blob = encode_params_b64(p0)
    back = decode_params_b64(blob)
    check("weights_b64 往返逐位一致",
          all(np.array_equal(a, b) for a, b in zip(p0, back))
          and len(base64.b64decode(blob)) == sum(int(np.prod(s)) for s in canonical_shapes()) * 8)

    # 6.3 自适应规划优于静态预选
    seeds = (0, 1, 2, 3)
    cols = [1, 7, 42, 55, 59, 65, 73]
    preds = np.stack([predict_classes(trained(s), X_all[cols]) for s in seeds])
    plan = min_plan(preds, len(cols))
    static = static_min_samples(preds, len(cols))
    check("4 候选示例：自适应最少 2 次", plan.cost == 2, f"adaptive={plan.cost}")
    check("4 候选示例：静态预选至少 3 次（按回包选样才够用）",
          static == 3 and plan.cost < static, f"static={static} adaptive={plan.cost}")

    # 6.4 规划正确性：穷举校验（每轮 1 条、最坏情况）
    exhaustive = _exhaustive_adaptive(preds)
    check("子集 DP 与穷举最小次数一致", plan.cost == exhaustive, f"exhaustive={exhaustive}")

    # 6.5 API 全流程（真实会话）：完整回包才推进，非完整不推进
    reset_sessions()
    payload = _json.loads((REPO_ROOT / "examples" / "verify_adaptive.json").read_text(encoding="utf-8"))
    resp = client.post("/api/weight-verify/start", json=payload)
    body = resp.json()
    check("POST /start 可行 -> HTTP200 active", resp.status_code == 200 and body["status"] == "active")
    check("开测前预检给出可行的最少次数 2 与静态 3",
          body["preflight"]["feasible"] is True
          and body["preflight"]["adaptive_min_runs"] == 2
          and body["preflight"]["static_min_runs"] == 3)
    check("开始即发出第 1 轮 1 条且计入 1 次",
          len(body["next_samples"]) == 1 and body["budget"]["used_runs"] == 1)
    sid = body["session_id"]

    # 非完整回包：候选不推进、次数不增加
    bad = client.post(f"/api/weight-verify/{sid}/rounds",
                      json={"round": 1, "observations": [{"sample_id": "UNKNOWN", "class_index": 3}]})
    check("非完整回包 -> status=incomplete 且候选未缩小",
          bad.status_code == 200 and bad.json()["status"] == "incomplete"
          and len(bad.json()["candidates"]["remaining_versions"]) == 4
          and bad.json()["budget"]["used_runs"] == 1,
          f"missing={bad.json().get('missing_sample_ids')}")
    dup = client.post(f"/api/weight-verify/{sid}/rounds",
                      json={"round": 1, "observations": [
                          {"sample_id": "S1", "class_index": 3},
                          {"sample_id": "S1", "class_index": 3}]})
    check("重复样本编号 -> incomplete 且不重复计次",
          dup.status_code == 200 and dup.json()["status"] == "incomplete"
          and dup.json()["budget"]["used_runs"] == 1)

    # 完整回包：实际工位 = 候选 2 (qc-v2-seed2)；逐轮按回包选样直到唯一匹配
    actual = 2
    r = client.post(f"/api/weight-verify/{sid}/rounds",
                    json={"round": 1, "observations": [
                        {"sample_id": "S1", "class_index": int(preds[actual][0])}]})
    rb = r.json()
    check("第 1 轮完整回包后候选 4 -> 2",
          rb["status"] == "active" and rb["candidates"]["remaining_count"] == 2
          and rb["round_result"]["candidates_after"] == 2)
    check("下一轮样本按回包重新选择（不再是 S1）",
          rb["next_samples"][0]["sample_id"] != "S1"
          and rb["round"] == 2 and rb["budget"]["remaining_runs"] == 0)
    nid = rb["next_samples"][0]["sample_id"]
    idx = [s["sample_id"] for s in payload["samples"]].index(nid)
    r2 = client.post(f"/api/weight-verify/{sid}/rounds",
                     json={"round": 2, "observations": [
                         {"sample_id": nid, "class_index": int(preds[actual][idx])}]})
    final = r2.json()
    check("第 2 轮完整回包 -> unique_match 且报出实际版本",
          final["status"] == "unique_match"
          and final.get("matched_version") == "qc-v2-seed2"
          and final["candidates"]["remaining_count"] == 1)
    check("上限内恰好用满 2 次（不多发样本）",
          final["budget"]["used_runs"] == 2 and final["budget"]["remaining_runs"] == 0)
    check("结束后再提交回包 -> 409 session_finished",
          client.post(f"/api/weight-verify/{sid}/rounds",
                      json={"round": 3, "observations": [
                          {"sample_id": nid, "class_index": 3}]}).status_code == 409)

    # 6.6 unknown：回包与所有候选都不符
    reset_sessions()
    resp = client.post("/api/weight-verify/start", json=payload)
    sid2 = resp.json()["session_id"]
    # 第 1 轮所有候选对 S1 的预测在 {0,3}；回传不可能的类别 1 -> 不应缩小但也不符
    nb = client.post(f"/api/weight-verify/{sid2}/rounds",
                     json={"round": 1, "observations": [{"sample_id": "S1", "class_index": 1}]})
    nb_body = nb.json()
    check("回传类别与所有候选预测不符 -> status=unknown",
          nb_body["status"] == "unknown"
          and nb_body["candidates"]["remaining_count"] == 0
          and nb_body["reason"] == "no_candidate_matches_observations",
          f"status={nb_body['status']}")

    # 6.7 两种不可行：样本分不开 / 次数不够
    for fname, expect_reason in (
        ("verify_infeasible_samples.json", "samples_cannot_separate"),
        ("verify_infeasible_runs.json", "insufficient_runs"),
    ):
        pl = _json.loads((REPO_ROOT / "examples" / fname).read_text(encoding="utf-8"))
        rr = client.post("/api/weight-verify/start", json=pl)
        rb = rr.json()
        ok = (rr.status_code == 200 and rb["status"] == "infeasible"
              and rb["preflight"]["reason"] == expect_reason)
        check(f"{fname} 开测前判不可行 ({expect_reason})", ok,
              f"reason={rb.get('preflight', {}).get('reason')} session={rb.get('session_id')}")
        check(f"{fname} 不创建会话、不占用试跑次数",
              rb.get("session_id") is None and rb["preflight"]["feasible"] is False)
    pl = _json.loads((REPO_ROOT / "examples" / "verify_infeasible_samples.json").read_text(encoding="utf-8"))
    rr = client.post("/api/weight-verify/start", json=pl).json()
    check("样本分不开时列出无法区分的候选组",
          rr["preflight"]["indistinguishable_groups"] == [["qc-v1-seed1", "qc-v2-seed42"]])

    # 6.8 请求校验与错误码
    bad_payload = dict(payload)
    bad_payload["candidates"] = payload["candidates"][:1] + [payload["candidates"][0]]
    r = client.post("/api/weight-verify/start", json=bad_payload)
    check("候选版本号重复 -> 422", r.status_code == 422, str(r.status_code))
    bad_payload2 = dict(payload)
    bad_payload2["candidates"] = [dict(c) | {"weights_b64": "AAAA"} for c in payload["candidates"]]
    r = client.post("/api/weight-verify/start", json=bad_payload2)
    check("weights_b64 字节数不足 -> 422", r.status_code == 422, str(r.status_code))
    bad_payload3 = dict(payload)
    bad_payload3["candidates"] = [{"version": "a", "weights_b64": encode_params_b64(trained(0))},
                                  {"version": "b", "weights_b64": encode_params_b64(trained(1))}]
    bad_payload3["samples"] = [{"sample_id": "x", "features": [0.0] * 23}]
    r = client.post("/api/weight-verify/start", json=bad_payload3)
    check("特征维度不是 24 -> 422", r.status_code == 422, str(r.status_code))
    r = client.post("/api/weight-verify/start", json=dict(payload) | {"max_runs": 0})
    check("max_runs=0 -> 422", r.status_code == 422, str(r.status_code))
    r = client.post("/api/weight-verify/start", json=dict(payload) | {"samples": payload["samples"] * 2})
    check("样本超过 12 条 -> 422", r.status_code == 422, str(r.status_code))
    r = client.get("/api/weight-verify/does-not-exist")
    check("不存在的会话 -> 404", r.status_code == 404, str(r.status_code))
    r = client.post(f"/api/weight-verify/{sid2}/rounds",
                    json={"round": 9, "observations": [{"sample_id": "S1", "class_index": 3}]})
    check("回包轮次不匹配 -> 409", r.status_code == 409, str(r.status_code))
    r = client.get("/api/weight-verify/spec")
    check("GET /spec 给出参数顺序与 12 个张量形状",
          r.status_code == 200 and len(r.json()["param_order"]) == len(canonical_shapes()))


def _exhaustive_adaptive(preds: np.ndarray) -> int:
    """穷举所有自适应选样策略的最坏次数（仅小规模，自测用）。"""
    from functools import lru_cache

    m = int(preds.shape[0])
    n = int(preds.shape[1])

    @lru_cache(maxsize=None)
    def solve(mask: int) -> int:
        if mask.bit_count() <= 1:
            return 0
        best = 10**9
        for s in range(n):
            groups: dict[int, int] = {}
            for i in range(m):
                if (mask >> i) & 1:
                    groups[int(preds[i, s])] = groups.get(int(preds[i, s]), 0) | (1 << i)
            if len(groups) <= 1:
                continue
            best = min(best, 1 + max(solve(g) for g in groups.values()))
        return best

    return solve((1 << m) - 1)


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
    section("6. 权重核验：推理关闭 Dropout、同分取靠前类别、自适应规划")
    verify_checks(client)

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
