#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_DEMO_RUN="${2:-phase2-fixtures}"
[[ "$WV_DEMO_RUN" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || wv_die 'Run name must be a simple letters/digits/dot/dash/underscore name.'
WV_DEMO_ROOT="/data/artifacts/phase2/$WV_DEMO_RUN"
printf 'Building attributed fixture passages offline in %s; existing runs are never overwritten.\n' "$WV_DEMO_ROOT"
wv_compose run --rm --no-deps tool python scripts/fetch_tokenizer.py --verify-only
wv_compose run --rm --no-deps tool python scripts/export_fixture_source.py --output "$WV_DEMO_ROOT/source"
wv_compose run --rm --no-deps tool wikivector passages \
  --source-root "$WV_DEMO_ROOT/source" \
  --snapshot "$WV_DEMO_ROOT/source/source-snapshot.json" \
  --output "$WV_DEMO_ROOT/passages" --json
