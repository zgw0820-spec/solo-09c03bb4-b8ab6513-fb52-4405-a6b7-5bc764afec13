#!/usr/bin/env bash
# 演示三条 API 请求。用法：
#   docker compose up --build -d
#   bash scripts/demo_curl.sh
# 或指定地址：BASE_URL=http://127.0.0.1:8000 bash scripts/demo_curl.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "== health =="
curl -sS "$BASE_URL/healthz"; echo

echo
echo "== 1) 放不下全部激活、但重算后两批仍能跑完 (cap=150000) =="
curl -sS -X POST "$BASE_URL/api/train-recompute" \
  -H 'Content-Type: application/json' \
  --data @"$HERE/../examples/train_fits.json" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps({
      "status": r["status"],
      "step_diffs": [{k:d[k] for k in ("step","batch_name","loss_abs_diff","max_param_abs_diff","param_checksum_match")} for d in r["step_diffs"]],
      "mask_all_match": r["mask_consistency"]["all_masks_match"],
      "peak_comparison": {k:v for k,v in r["peak_comparison"].items() if k!="peaks_by_batch"},
      "recompute_total": r["paths"]["capped"]["recompute_counts_total_per_layer"],
    }, ensure_ascii=False, indent=2))'

echo
echo "== 2) 上限 40000：小批完成，大批第 4 层放不下，返回小批更新 =="
curl -sS -X POST "$BASE_URL/api/train-recompute" \
  -H 'Content-Type: application/json' \
  --data @"$HERE/../examples/train_layer_oom.json" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); f=r["failure"]; print(json.dumps({
      "status": r["status"],
      "failure": {k:f[k] for k in ("batch_index","batch_name","failed_layer","required_bytes","limit_bytes","completed_update_count","parameter_checksum_after_last_completed_update")},
      "completed_step_losses": [s["loss"] for s in f["completed_updates"]],
    }, ensure_ascii=False, indent=2))'

echo
echo "== 3) 上限 2048：小批第 1 层即失败，无已完成更新 =="
curl -sS -X POST "$BASE_URL/api/train-recompute" \
  -H 'Content-Type: application/json' \
  --data @"$HERE/../examples/train_tiny.json" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); f=r["failure"]; print(json.dumps({
      "status": r["status"],
      "failure": {k:f[k] for k in ("batch_name","failed_layer","required_bytes","limit_bytes","completed_update_count")},
    }, ensure_ascii=False, indent=2))'
