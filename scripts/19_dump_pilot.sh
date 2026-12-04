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
WV_DUMP_PARTITION_ROWS="${7:-2048}"
WV_DUMP_THREADS="${8:-4}"
WV_DUMP_SOURCE_BYTES="${9:-8388608}"
WV_DUMP_ARTIFACT_BYTES="${10:-67108864}"
WV_DUMP_PASSAGES="${11:-4096}"
WV_DUMP_MAX_BATCHES="${12:-}"
wv_dump_name "$WV_DUMP_RUN"
wv_dump_name "$WV_DUMP_SOURCE"
wv_dump_service "$WV_DUMP_DEVICE"
for WV_DUMP_SIZE in "$WV_DUMP_RECORDS" "$WV_DUMP_ENCODE_ROWS" "$WV_DUMP_PARTITION_ROWS" "$WV_DUMP_THREADS" "$WV_DUMP_SOURCE_BYTES" "$WV_DUMP_ARTIFACT_BYTES" "$WV_DUMP_PASSAGES"; do
  wv_dump_positive "$WV_DUMP_SIZE"
done
WV_DUMP_OPTIONAL_FLAGS=()
if [[ -n "$WV_DUMP_MAX_BATCHES" ]]; then
  wv_dump_positive "$WV_DUMP_MAX_BATCHES"
  WV_DUMP_OPTIONAL_FLAGS=(--max-batches "$WV_DUMP_MAX_BATCHES")
fi
wv_dump_inventory "$WV_DUMP_SOURCE"
wv_compose run --rm --no-deps tool python scripts/fetch_model.py --verify-only
printf 'Processing the pilot and separate structural stress set on %s.\n' "$WV_DUMP_DEVICE"
wv_compose run --rm --no-deps "$WV_DUMP_SERVICE" wikivector dump run \
  --source-root "/data/artifacts/dump-sources/$WV_DUMP_SOURCE" \
  --inventory "/data/artifacts/dump-sources/$WV_DUMP_SOURCE/inventory.json" \
  --store-root /data/artifacts/phase6/store --state-root "/data/state/dump-pipeline/$WV_DUMP_RUN" \
  --run-name "$WV_DUMP_RUN" --namespace dev --cache-dir /data/cache/huggingface/hub \
  --passage-device "$WV_DUMP_DEVICE" --batch-records "$WV_DUMP_RECORDS" \
  --batch-source-bytes "$WV_DUMP_SOURCE_BYTES" --batch-artifact-bytes "$WV_DUMP_ARTIFACT_BYTES" \
  --batch-passages "$WV_DUMP_PASSAGES" --encode-batch-rows "$WV_DUMP_ENCODE_ROWS" \
  --partition-rows "$WV_DUMP_PARTITION_ROWS" --cpu-threads "$WV_DUMP_THREADS" \
  "${WV_DUMP_OPTIONAL_FLAGS[@]}" --json --report "/data/reports/dump-$WV_DUMP_RUN.json"
printf 'Immutable dump artifacts on host: %s/phase6/store/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)"
printf 'Local recovery state on host: %s/dump-pipeline/%s/\n' "$(wv_env_value WV_STATE_HOST_PATH)" "$WV_DUMP_RUN"
printf 'Dump run report on host: %s/dump-%s.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_DUMP_RUN"
