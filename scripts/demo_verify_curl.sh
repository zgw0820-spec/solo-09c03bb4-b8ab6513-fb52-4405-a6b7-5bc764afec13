#!/usr/bin/env bash
# 换版权重核验 API 的 curl 演示（自适应选样 + 两种不可行）。
#
# 前置：服务已启动（docker compose up --build -d 或本地 uvicorn），
# 用法：BASE_URL=http://127.0.0.1:8000 bash scripts/demo_verify_curl.sh
#
# 说明：
# * 脚本扮演“工位”：每轮只回传服务在 next_samples 中给出的样本编号，
#   类别由“实际启用候选”的权重本地推理得出（模拟工位真实回包）。
# * 第 1 节演示按回包选样：同样 7 条样本中静态预选需要 3 次，
#   按回包自适应只需 2 次（max_runs=2），只有动态选样才够用。
# * 第 2/3 节演示开测前不可行：样本分不开 / 次数不够，均不创建会话。
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$HERE/.."
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

CURL=(curl -sS -H 'Content-Type: application/json')

echo "== 0) 核验接口的权重顺序/形状 =="
curl -sS "$BASE_URL/api/weight-verify/spec" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps({
      "param_order": r["param_order"],
      "label_names_zh": r["label_names_zh"],
      "tie_break": r["tie_break"],
    }, ensure_ascii=False, indent=2))'

echo
echo "== 1) 自适应选样（max_runs=2；同一批样本静态预选最少要 3 次）=="
"${CURL[@]}" -X POST "$BASE_URL/api/weight-verify/start" \
  --data @"$ROOT/examples/verify_adaptive.json" >"$TMP/start.json"

python3 - "$TMP/start.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({
    "status": r["status"],
    "session_id": r["session_id"],
    "preflight": {
        k: r["preflight"][k] for k in (
            "feasible", "adaptive_min_runs", "static_min_runs", "sample_count",
            "max_runs", "indistinguishable_groups", "message_zh")
    },
    "round": r["round"],
    "next_samples": [s["sample_id"] for s in r["next_samples"]],
    "budget": r["budget"],
}, ensure_ascii=False, indent=2))
PY

SID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["session_id"])' "$TMP/start.json")
ROUND=1
STATION_VERSION="${STATION_VERSION:-qc-v2-seed2}"

while :; do
  # 工位从本轮 next_samples 中取样本编号，用实际启用候选本地推理出类别
  curl -sS "$BASE_URL/api/weight-verify/$SID" >"$TMP/state.json"
  python3 - "$TMP/state.json" "$ROOT/examples/verify_adaptive.json" \
      "$STATION_VERSION" "$ROUND" "$TMP/round.json" <<'PY'
import json, sys
sys.path.insert(0, ".")
from app.verify import decode_params_b64, predict_classes
import numpy as np

state = json.load(open(sys.argv[1], encoding="utf-8"))
payload = json.load(open(sys.argv[2], encoding="utf-8"))
station = sys.argv[3]
round_no = int(sys.argv[4])

cand = next(c for c in payload["candidates"] if c["version"] == station)
params = decode_params_b64(cand["weights_b64"])
sent_ids = [s["sample_id"] for s in state["pending_samples"]]
by_id = {s["sample_id"]: s for s in payload["samples"]}
features = np.array([by_id[sid]["features"] for sid in sent_ids], dtype=np.float64)
classes = predict_classes(params, features)
out = {
    "round": round_no,
    "observations": [
        {"sample_id": sid, "class_index": int(c)}
        for sid, c in zip(sent_ids, classes)
    ],
}
json.dump(out, open(sys.argv[5], "w", encoding="utf-8"))
print("     工位回传:", json.dumps(out, ensure_ascii=False))
PY

  "${CURL[@]}" -X POST "$BASE_URL/api/weight-verify/$SID/rounds" \
    --data @"$TMP/round.json" >"$TMP/reply.json"

  python3 - "$TMP/reply.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
keep = {
    "status": r["status"],
    "round": r.get("round"),
    "remaining_versions": r.get("candidates", {}).get("remaining_versions"),
    "budget": r.get("budget"),
    "matched_version": r.get("matched_version"),
}
if r["status"] == "active":
    keep["next_samples"] = [s["sample_id"] for s in r.get("next_samples", [])]
    keep["next_plan"] = r.get("next_plan")
elif r["status"] == "unique_match":
    keep["message_zh"] = r.get("message_zh")
elif r["status"] == "unknown":
    keep["reason"] = r.get("reason")
print(json.dumps(keep, ensure_ascii=False, indent=2))
PY

  STATUS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$TMP/reply.json")
  if [ "$STATUS" != "active" ]; then
    break
  fi
  ROUND=$((ROUND + 1))
  if [ "$ROUND" -gt 8 ]; then
    echo "!! 轮次异常，停止演示"; break
  fi
done

echo
echo "== 1b) 非完整回包的契约：候选不推进，且不额外计次 =="
"${CURL[@]}" -X POST "$BASE_URL/api/weight-verify/start" \
  --data @"$ROOT/examples/verify_adaptive.json" >"$TMP/start2.json"
SID2=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["session_id"])' "$TMP/start2.json")
SAMPLE2=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["next_samples"][0]["sample_id"])' "$TMP/start2.json")
echo "  本轮应回样本: $SAMPLE2；这里故意回传错误编号 MISSING"
"${CURL[@]}" -X POST "$BASE_URL/api/weight-verify/$SID2/rounds" \
  -d '{"round":1,"observations":[{"sample_id":"MISSING","class_index":3}]}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps({
      "status": r["status"], "complete": r["complete"],
      "missing_sample_ids": r["missing_sample_ids"],
      "remaining_versions": r["candidates"]["remaining_versions"],
      "budget": r["budget"],
      "message_zh": r["message_zh"]}, ensure_ascii=False, indent=2))'

echo
echo "== 2) 无法辨清：样本分不开 =="
"${CURL[@]}" -X POST "$BASE_URL/api/weight-verify/start" \
  --data @"$ROOT/examples/verify_infeasible_samples.json" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps({
      "status": r["status"],
      "session_id": r["session_id"],
      "preflight": {k: r["preflight"][k] for k in (
          "feasible","reason","reason_zh","message_zh","indistinguishable_groups")},
    }, ensure_ascii=False, indent=2))'

echo
echo "== 3) 无法辨清：次数不够 =="
"${CURL[@]}" -X POST "$BASE_URL/api/weight-verify/start" \
  --data @"$ROOT/examples/verify_infeasible_runs.json" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps({
      "status": r["status"],
      "session_id": r["session_id"],
      "preflight": {k: r["preflight"][k] for k in (
          "feasible","reason","reason_zh","adaptive_min_runs","static_min_runs")},
      "message": r["preflight"]["message_zh"],
    }, ensure_ascii=False, indent=2))'
