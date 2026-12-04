#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/dump_common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_DUMP_RUN="${2:-phase6-review1}"
wv_dump_name "$WV_DUMP_RUN"
wv_compose run --rm --no-deps tool wikivector dump verify \
  --store-root /data/artifacts/phase6/store --state-root "/data/state/dump-pipeline/$WV_DUMP_RUN" \
  --run-name "$WV_DUMP_RUN" --namespace dev --json \
  --report "/data/reports/dump-$WV_DUMP_RUN-verify.json"
printf 'Dump verification report on host: %s/dump-%s-verify.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_DUMP_RUN"
