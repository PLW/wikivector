#!/usr/bin/env bash
# Run on the H100; every invocation starts a fresh trial and retains the existing cache.
set -Eeuo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$repo_root"
qa_python="${WV_QA_PYTHON:-$HOME/.venvs/wikivector-gptoss/bin/python}"
if [[ ! -x "$qa_python" ]]; then
  printf 'Training Python is unavailable: %s\nSet WV_QA_PYTHON to the existing pinned H100 environment.\n' "$qa_python" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$qa_python" -m experiments.lecture_qa.h100_restart "$@"
