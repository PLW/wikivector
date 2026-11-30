#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_compose config --quiet
wv_compose build --pull dev
wv_image_metadata
wv_write_image_report
