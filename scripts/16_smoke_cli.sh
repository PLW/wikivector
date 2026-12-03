#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_SMOKE_RUN="${2:-phase5-review1}"
WV_SMOKE_SOURCE="${3:-smoke-v1}"
WV_SMOKE_DEVICE="${4:-cuda}"
WV_SMOKE_BATCH="${5:-32}"
WV_SMOKE_QUERY_BATCH="${6:-8}"
WV_SMOKE_SHARD_ROWS="${7:-65536}"
WV_SMOKE_PASSAGE_ROWS="${8:-256}"
WV_SMOKE_PHRASE_ROWS="${9:-32}"
WV_SMOKE_PART_ROWS="${10:-1000}"
for WV_SMOKE_NAME in "$WV_SMOKE_RUN" "$WV_SMOKE_SOURCE"; do
  [[ "$WV_SMOKE_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Smoke run/source names must contain only letters, digits, underscores or dashes.'
done
for WV_SMOKE_SIZE in "$WV_SMOKE_BATCH" "$WV_SMOKE_QUERY_BATCH" "$WV_SMOKE_SHARD_ROWS" "$WV_SMOKE_PASSAGE_ROWS" "$WV_SMOKE_PHRASE_ROWS" "$WV_SMOKE_PART_ROWS"; do
  [[ "$WV_SMOKE_SIZE" =~ ^[1-9][0-9]*$ ]] || wv_die 'Smoke batch, shard, selection and part sizes must be positive integers.'
done
case "$WV_SMOKE_DEVICE" in
  cuda) WV_SMOKE_SERVICE=gpu ;;
  cpu) WV_SMOKE_SERVICE=tool ;;
  *) wv_die 'Smoke passage device must be cuda or cpu.' ;;
esac
WV_SMOKE_SOURCE_ROOT="/data/artifacts/phase5/sources/$WV_SMOKE_SOURCE"
WV_SMOKE_ROOT="/data/artifacts/phase5/$WV_SMOKE_RUN"
printf 'Verifying the explicitly fetched source and model caches with network disabled.\n'
wv_compose run --rm --no-deps tool python scripts/fetch_smoke_sources.py \
  --manifest /app/configs/phase5-smoke-sources.json --output "$WV_SMOKE_SOURCE_ROOT" --verify-only
wv_compose run --rm --no-deps tool python scripts/fetch_model.py --verify-only
printf 'Encoding 20–50 source articles on %s; query encoding and selection use the CPU.\n' "$WV_SMOKE_DEVICE"
wv_compose run --rm --no-deps "$WV_SMOKE_SERVICE" wikivector workflow run \
  --source-root "$WV_SMOKE_SOURCE_ROOT" \
  --snapshot "$WV_SMOKE_SOURCE_ROOT/source-snapshot.json" \
  --query /app/configs/phase5-smoke-query.json \
  --output "$WV_SMOKE_ROOT" \
  --cache-dir /data/cache/huggingface/hub \
  --passage-device "$WV_SMOKE_DEVICE" \
  --embedding-batch-size "$WV_SMOKE_BATCH" --query-batch-size "$WV_SMOKE_QUERY_BATCH" \
  --minimum-documents 20 --maximum-documents 50 \
  --shard-rows "$WV_SMOKE_SHARD_ROWS" \
  --passage-block-size "$WV_SMOKE_PASSAGE_ROWS" \
  --phrase-batch-size "$WV_SMOKE_PHRASE_ROWS" --part-rows "$WV_SMOKE_PART_ROWS" \
  --json --report "/data/reports/smoke-$WV_SMOKE_RUN.json"
printf 'Replaying selection from stored passage/query vectors with different batching.\n'
wv_compose run --rm --no-deps tool wikivector workflow replay \
  --manifest "$WV_SMOKE_ROOT/workflow.json" \
  --passage-block-size 127 --phrase-batch-size 2 --part-rows 500 \
  --output "$WV_SMOKE_ROOT-replay" \
  --json --report "/data/reports/smoke-$WV_SMOKE_RUN-replay.json"
printf 'Workflow outputs on host: %s/phase5/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_SMOKE_RUN"
printf 'Final workflow manifest on host: %s/phase5/%s/workflow.json\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_SMOKE_RUN"
printf 'Replay exports on host: %s/phase5/%s-replay/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_SMOKE_RUN"
printf 'Workflow report on host: %s/smoke-%s.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_SMOKE_RUN"
printf 'Replay report on host: %s/smoke-%s-replay.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_SMOKE_RUN"
