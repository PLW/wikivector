#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
printf 'Explicit tokenizer download: five pinned tokenizer/config files; no model weights.\n'
wv_compose run --rm --no-deps tokenizer-fetch
