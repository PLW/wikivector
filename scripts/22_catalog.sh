#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
WV_CATALOG_ACTION="${2:-check}"
WV_CATALOG_SCHEMA="${3:-wikivector}"
[[ "$WV_CATALOG_SCHEMA" =~ ^[a-z][a-z0-9_]{0,62}$ ]] || wv_die 'Catalog schema must be a lowercase PostgreSQL identifier (maximum 63 characters).'
export WV_CATALOG_SCHEMA
case "$WV_CATALOG_ACTION" in
  up)
    # Starting PostgreSQL needs neither the application image nor a model cache.
    wv_compose_base --profile catalog up -d --wait --wait-timeout 120 postgres
    printf 'PostgreSQL is ready. Apply the catalog schema explicitly with make WV_TARGET=%s catalog-migrate.\n' "$WV_TARGET"
    ;;
  down)
    wv_compose_base stop postgres
    ;;
  migrate|check)
    wv_image_metadata
    wv_compose run --rm --no-deps tool-catalog wikivector catalog "$WV_CATALOG_ACTION" \
      --config "/app/configs/$WV_TARGET.yaml" --schema "$WV_CATALOG_SCHEMA" \
      --json --report "/data/reports/catalog-$WV_CATALOG_ACTION.json"
    printf 'Catalog report on host: %s/catalog-%s.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_CATALOG_ACTION"
    ;;
  test)
    wv_image_metadata
    wv_compose run --rm --no-deps tool-catalog python -m pytest \
      tests/integration/test_catalog_postgres.py \
      tests/integration/test_job_worker_postgres.py \
      tests/integration/test_job_recovery_postgres.py \
      tests/integration/test_jobs_cli_postgres.py \
      --strict-markers --strict-config -m integration \
      -o cache_dir=/tmp/pytest --junitxml=/data/reports/catalog-tests.xml
    # A configured live-service gate cannot pass by skipping every database test.
    # Validate the actual result report with no database or network dependency.
    wv_compose run --rm --no-deps tool python -c '
import json
from pathlib import Path
from xml.etree import ElementTree
path = Path("/data/reports/catalog-tests.xml")
cases = list(ElementTree.parse(path).getroot().iter("testcase"))
skipped = sum(case.find("skipped") is not None for case in cases)
failed = sum(case.find("failure") is not None or case.find("error") is not None for case in cases)
report = {"tests": len(cases), "skipped": skipped, "failed": failed}
report["status"] = "pass" if cases and not skipped and not failed else "fail"
path.with_name("catalog-tests-summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
if report["status"] != "pass":
    raise SystemExit("Catalog tests must execute and pass with no skips; inspect catalog-tests.xml")
'
    printf 'Catalog test report on host: %s/catalog-tests.xml\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
    ;;
  *) wv_die 'Catalog action must be up, down, migrate, check or test.' ;;
esac
