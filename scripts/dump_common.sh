#!/usr/bin/env bash
# Helpers shared by the Phase 6 host wrappers, sourced after common.sh.
set -Eeuo pipefail

wv_dump_name() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Dump run/source names must contain only letters, digits, underscores or dashes.'
}

wv_dump_positive() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]] || wv_die 'Dump batch sizes and thread counts must be positive integers.'
}

wv_dump_service() {
  case "$1" in
    cuda) WV_DUMP_SERVICE=gpu ;;
    cpu) WV_DUMP_SERVICE=tool ;;
    *) wv_die 'Dump passage device must be cuda or cpu.' ;;
  esac
}

wv_dump_inventory() {
  local source_name="$1" source_root counts
  wv_dump_name "$source_name"
  source_root="/data/artifacts/dump-sources/$source_name"
  printf 'Verifying the retained real-dump ranges and deterministic samples offline.\n'
  wv_compose run --rm --no-deps tool python scripts/fetch_dump_sample.py \
    --manifest /app/configs/phase6-dump-sample.json --output "$source_root" --verify-only
  counts="$(python3 - "$(wv_env_value WV_ARTIFACT_HOST_PATH)/dump-sources/$source_name/selection.json" <<'PY'
import json, pathlib, sys
selection = json.loads(pathlib.Path(sys.argv[1]).read_bytes())
for name in ('pilot', 'stress'):
    count = selection[name + '_pages']
    if type(count) is not int or count < 0:
        raise SystemExit('Verified dump selection has an invalid expected page count')
    print(f'{name}.xml={count}')
PY
)"
  local -a expected
  mapfile -t expected <<< "$counts"
  wv_compose run --rm --no-deps tool wikivector dump inventory \
    --source-root "$source_root" --file pilot.xml --file stress.xml \
    --wiki enwiki --language en --base-url https://en.wikipedia.org \
    --name "$source_name" --output "$source_root/inventory.json" \
    --expected-pages "${expected[0]}" --expected-pages "${expected[1]}"
}
