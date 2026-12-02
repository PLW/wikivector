#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_SELECTION_RUN="${2:-phase4-review1}"
WV_SELECTION_PASSAGE_ROWS="${3:-256}"
WV_SELECTION_PHRASE_ROWS="${4:-32}"
WV_SELECTION_PART_ROWS="${5:-1000}"
[[ "$WV_SELECTION_RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Selection run name must contain only letters, digits, underscores or dashes.'
for WV_SELECTION_SIZE in "$WV_SELECTION_PASSAGE_ROWS" "$WV_SELECTION_PHRASE_ROWS" "$WV_SELECTION_PART_ROWS"; do
  [[ "$WV_SELECTION_SIZE" =~ ^[1-9][0-9]*$ ]] || wv_die 'Selection block, phrase batch and export part sizes must be positive integers.'
done
WV_SELECTION_ROOT="/data/artifacts/phase4/$WV_SELECTION_RUN"
printf 'Checking seven handwritten selection cases in %s.\n' "$WV_SELECTION_ROOT"
wv_compose run --rm --no-deps tool wikivector selection demo \
  --output "$WV_SELECTION_ROOT" \
  --passage-block-size "$WV_SELECTION_PASSAGE_ROWS" \
  --phrase-batch-size "$WV_SELECTION_PHRASE_ROWS" \
  --part-rows "$WV_SELECTION_PART_ROWS" \
  --json --report "/data/reports/selection-$WV_SELECTION_RUN.json"
printf 'Selection outputs on host: %s/phase4/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_SELECTION_RUN"
printf 'Selection report on host: %s/selection-%s.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_SELECTION_RUN"
