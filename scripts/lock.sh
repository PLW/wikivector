#!/usr/bin/env bash
# Maintainer operation: resolves package metadata; ordinary builds consume the lock.
set -euo pipefail
WV_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WV_REPO_ROOT"
if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' 'uv 0.13.9 is required to regenerate the lock. The supplied application image includes it.' >&2
  exit 2
fi
if [[ "$(uv --version | awk '{print $2}')" != '0.13.9' ]]; then
  printf '%s\n' 'Lock regeneration requires uv 0.13.9; update the resolver pin deliberately.' >&2
  exit 2
fi
WV_LOCK_TEMP="$(mktemp "$WV_REPO_ROOT/.requirements.XXXXXX")"
trap 'rm -f -- "$WV_LOCK_TEMP"' EXIT
uv pip compile pyproject.toml \
  --all-extras \
  --python-version 3.12.14 \
  --python-platform x86_64-manylinux_2_28 \
  --generate-hashes \
  --emit-index-url \
  --custom-compile-command 'bash scripts/lock.sh' \
  --output-file "$WV_LOCK_TEMP"
mv -- "$WV_LOCK_TEMP" requirements.lock
printf '%s\n' 'Review requirements.lock, rebuild the shared image, and run the offline and cached-tokenizer checks.'
