#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
check="${2:-all}"
wv_image_metadata
run_check() {
  case "$1" in
    lint)
      wv_compose run --rm --no-deps tool ruff check src tests scripts experiments
      wv_compose run --rm --no-deps tool ruff format --check src tests scripts experiments
      ;;
    typecheck) wv_compose run --rm --no-deps tool mypy src/wikivector tests/typecheck_protocols.py ;;
    # ASGI's in-process test client uses an asyncio Unix socketpair. Internet
    # sockets remain disabled, and the tool container still has network:none.
    unit) wv_compose run --rm --no-deps tool python -m pytest tests/unit --strict-markers --disable-socket --allow-unix-socket -o cache_dir=/tmp/pytest --junitxml=/data/reports/unit-tests.xml ;;
    fixtures) wv_compose run --rm --no-deps tool python scripts/fetch_wikipedia_fixtures.py --verify-only ;;
    contracts) wv_compose run --rm --no-deps tool python scripts/contract_examples.py ;;
    passages) wv_compose run --rm --no-deps tool python scripts/phase2_examples.py ;;
    storage) wv_compose run --rm --no-deps tool python scripts/phase3_examples.py ;;
    selection) wv_compose run --rm --no-deps tool python scripts/phase4_examples.py ;;
    workflow) wv_compose run --rm --no-deps tool python scripts/phase5_examples.py ;;
    dump) wv_compose run --rm --no-deps tool python scripts/phase6_examples.py ;;
    catalog-records) wv_compose run --rm --no-deps tool python scripts/phase7_examples.py ;;
    http-records) wv_compose run --rm --no-deps tool python scripts/phase8_examples.py ;;
    runtime)
      wv_compose run --rm --no-deps tool python scripts/check_model_runtime.py --report /data/reports/model-runtime.json
      printf 'Model runtime report on host: %s/model-runtime.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
      ;;
    doctor) wv_compose run --rm --no-deps tool wikivector doctor --device cpu --json --output /data/reports/doctor-cpu.json ;;
    *) wv_die "Check must be all, lint, typecheck, unit, fixtures, contracts, passages, storage, selection, workflow, dump, catalog-records, http-records, runtime or doctor" ;;
  esac
}
if [[ "$check" == all ]]; then
  for selected in lint typecheck fixtures contracts passages storage selection workflow dump unit catalog-records http-records doctor runtime; do
    printf 'Running %s inside the shared image with network disabled.\n' "$selected"
    run_check "$selected"
  done
else
  run_check "$check"
fi
