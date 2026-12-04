#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
WV_MODEL_DEVICE="${2:-cpu}"
case "$WV_MODEL_DEVICE" in
  cpu) WV_MODEL_SERVICE=tool; WV_MODEL_MARKERS='model and not gpu' ;;
  cuda) WV_MODEL_SERVICE=gpu; WV_MODEL_MARKERS='model and gpu' ;;
  *) wv_die 'Model test device must be cpu or cuda.' ;;
esac
printf 'Verifying the recorded model/tokenizer cache; downloads are disabled.\n'
wv_compose run --rm --no-deps tool python scripts/fetch_model.py --verify-only
printf 'Checking encoder-library imports on CPU before loading model weights.\n'
wv_compose run --rm --no-deps tool python scripts/check_model_runtime.py \
  --report /data/reports/model-runtime.json
printf 'Running cached E5 integration tests on %s with network disabled.\n' "$WV_MODEL_DEVICE"
wv_compose run --rm --no-deps "$WV_MODEL_SERVICE" python -m pytest \
  tests/integration/test_e5.py -m "$WV_MODEL_MARKERS" \
  --strict-markers --disable-socket -o cache_dir=/tmp/pytest \
  --junitxml="/data/reports/model-$WV_MODEL_DEVICE-tests.xml"
printf 'Model test report on host: %s/model-%s-tests.xml\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_MODEL_DEVICE"
printf 'Model runtime report on host: %s/model-runtime.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
