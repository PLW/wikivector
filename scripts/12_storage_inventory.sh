#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
status=0
wv_compose run --rm --no-deps tool wikivector storage inventory --json --output /data/reports/storage-inventory.json || status=$?
printf 'Read-only inventory report on host: %s/storage-inventory.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
exit "$status"
