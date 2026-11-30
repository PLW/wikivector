#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
if (($#)); then shift; fi
if (($# == 0)); then wv_die 'Provide a Compose subcommand'; fi
wv_compose "$@"
