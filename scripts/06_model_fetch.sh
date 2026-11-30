#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
printf 'Explicit model download: network enabled for this one-shot operation.\n'
wv_compose run --rm --no-deps model-fetch
