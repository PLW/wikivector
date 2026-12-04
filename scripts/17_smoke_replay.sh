#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_SMOKE_RUN="${2:-phase5-review1}"
WV_SMOKE_PASSAGE_ROWS="${3:-127}"
WV_SMOKE_PHRASE_ROWS="${4:-2}"
WV_SMOKE_PART_ROWS="${5:-500}"
[[ "$WV_SMOKE_RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Smoke run name must contain only letters, digits, underscores or dashes.'
for WV_SMOKE_SIZE in "$WV_SMOKE_PASSAGE_ROWS" "$WV_SMOKE_PHRASE_ROWS" "$WV_SMOKE_PART_ROWS"; do
  [[ "$WV_SMOKE_SIZE" =~ ^[1-9][0-9]*$ ]] || wv_die 'Replay block, phrase batch and part sizes must be positive integers.'
done
printf 'Verifying and replaying saved vectors; no encoder or download is required.\n'
wv_compose run --rm --no-deps tool wikivector workflow replay \
  --manifest "/data/artifacts/phase5/$WV_SMOKE_RUN/workflow.json" \
  --passage-block-size "$WV_SMOKE_PASSAGE_ROWS" --phrase-batch-size "$WV_SMOKE_PHRASE_ROWS" \
  --part-rows "$WV_SMOKE_PART_ROWS" --output "/data/artifacts/phase5/$WV_SMOKE_RUN-replay" \
  --json --report "/data/reports/smoke-$WV_SMOKE_RUN-replay.json"
printf 'Replay exports on host: %s/phase5/%s-replay/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_SMOKE_RUN"
printf 'Replay report on host: %s/smoke-%s-replay.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_SMOKE_RUN"
