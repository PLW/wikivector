#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
printf 'Publishing six reviewed passages with handwritten oracle vectors in the dev namespace.\n'
printf 'This checks storage and row alignment; it does not measure semantic retrieval quality.\n'
wv_compose run --rm --no-deps tool wikivector storage demo --json --output /data/reports/storage-demo.json
wv_compose run --rm --no-deps tool python scripts/storage_paths.py \
  --host-artifacts "$(wv_env_value WV_ARTIFACT_HOST_PATH)" \
  --host-cache "$(wv_env_value WV_CACHE_HOST_PATH)" \
  --host-reports "$(wv_env_value WV_REPORT_HOST_PATH)"
printf 'Publication report on host: %s/storage-demo.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
