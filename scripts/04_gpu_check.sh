#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
report_root="$(wv_env_value WV_REPORT_HOST_PATH)"
bash "$WV_REPO_ROOT/scripts/00_host_preflight.sh" --target "$WV_TARGET" --output "$report_root/host-gpu.json"
wv_image_metadata
wv_write_image_report
wv_compose run --rm --no-deps gpu wikivector doctor --device cuda --json --output /data/reports/doctor-gpu.json
