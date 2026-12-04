#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/dump_common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_DUMP_RUN="${2:-phase6-review1}"
WV_DUMP_SOURCE="${3:-sample-v1}"
WV_DUMP_DEVICE="${4:-cuda}"
WV_DUMP_RECORDS="${5:-8}"
WV_DUMP_ENCODE_ROWS="${6:-32}"
WV_DUMP_THREADS="${7:-4}"
wv_dump_name "$WV_DUMP_RUN"
wv_dump_name "$WV_DUMP_SOURCE"
wv_dump_service "$WV_DUMP_DEVICE"
for WV_DUMP_SIZE in "$WV_DUMP_RECORDS" "$WV_DUMP_ENCODE_ROWS" "$WV_DUMP_THREADS"; do
  wv_dump_positive "$WV_DUMP_SIZE"
done
wv_dump_inventory "$WV_DUMP_SOURCE"
wv_compose run --rm --no-deps tool python scripts/fetch_model.py --verify-only
wv_compose run --rm --no-deps "$WV_DUMP_SERVICE" python scripts/qualify_dump_recovery.py \
  --source-root "/data/artifacts/dump-sources/$WV_DUMP_SOURCE" \
  --inventory "/data/artifacts/dump-sources/$WV_DUMP_SOURCE/inventory.json" \
  --output "/data/artifacts/phase6/recovery/$WV_DUMP_RUN" \
  --state-root "/data/state/dump-recovery/$WV_DUMP_RUN" \
  --cache-dir /data/cache/huggingface/hub --passage-device "$WV_DUMP_DEVICE" \
  --batch-records "$WV_DUMP_RECORDS" --encode-batch-rows "$WV_DUMP_ENCODE_ROWS" \
  --cpu-threads "$WV_DUMP_THREADS" --report "/data/reports/dump-$WV_DUMP_RUN-recovery.json"
printf 'Recovery qualification artifacts on host: %s/phase6/recovery/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_DUMP_RUN"
printf 'Recovery qualification report on host: %s/dump-%s-recovery.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_DUMP_RUN"
