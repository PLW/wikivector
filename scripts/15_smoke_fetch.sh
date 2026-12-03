#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_SMOKE_SOURCE="${2:-smoke-v1}"
[[ "$WV_SMOKE_SOURCE" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Smoke source name must contain only letters, digits, underscores or dashes.'
printf 'Explicit source download: pinned Wikipedia revisions and content checksums.\n'
wv_compose run --rm --no-deps smoke-fetch python scripts/fetch_smoke_sources.py \
  --manifest /app/configs/phase5-smoke-sources.json \
  --output "/data/artifacts/phase5/sources/$WV_SMOKE_SOURCE"
printf 'Smoke sources on host: %s/phase5/sources/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_SMOKE_SOURCE"
