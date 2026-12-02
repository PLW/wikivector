#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
printf 'Verifying the pinned tokenizer and running integration cases with network disabled.\n'
wv_compose run --rm --no-deps tool python scripts/fetch_tokenizer.py --verify-only
wv_compose run --rm --no-deps tool python -m pytest \
  tests/integration/test_tokenizer_integration.py \
  tests/integration/test_chunk_tokenizer.py \
  tests/integration/test_passage_examples_integration.py \
  --strict-markers --disable-socket -o cache_dir=/tmp/pytest \
  --junitxml=/data/reports/tokenizer-tests.xml
