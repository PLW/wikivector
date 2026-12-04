#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/dump_common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_DUMP_SOURCE="${2:-sample-v1}"
WV_DUMP_FETCH_MODE="${3:-fetch}"
wv_dump_name "$WV_DUMP_SOURCE"
WV_DUMP_FETCH_FLAGS=()
case "$WV_DUMP_FETCH_MODE" in
  fetch) WV_DUMP_FETCH_SERVICE=dump-fetch ;;
  verify) WV_DUMP_FETCH_SERVICE=tool; WV_DUMP_FETCH_FLAGS=(--verify-only) ;;
  *) wv_die 'Dump source mode must be fetch or verify.' ;;
esac
wv_compose run --rm --no-deps "$WV_DUMP_FETCH_SERVICE" python scripts/fetch_dump_sample.py \
  --manifest /app/configs/phase6-dump-sample.json \
  --output "/data/artifacts/dump-sources/$WV_DUMP_SOURCE" "${WV_DUMP_FETCH_FLAGS[@]}"
if [[ "$WV_DUMP_FETCH_MODE" == verify ]]; then
  wv_compose run --rm --no-deps \
    -e "WV_DUMP_SAMPLE=/data/artifacts/dump-sources/$WV_DUMP_SOURCE" \
    tool python -m pytest tests/integration/test_real_dump_integration.py \
    --strict-markers --disable-socket -o cache_dir=/tmp/pytest \
    --junitxml="/data/reports/dump-sample-$WV_DUMP_SOURCE.xml"
fi
printf 'Real-dump source cache on host: %s/dump-sources/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_DUMP_SOURCE"
