#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
WV_HTTP_ACTION="${2:-status}"

wv_http_name() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Run names must use letters, digits, underscores or dashes (maximum 80 characters).'
}
wv_http_schema() {
  [[ "$1" =~ ^[a-z][a-z0-9_]{0,62}$ ]] || wv_die 'Catalog schema must be a lowercase PostgreSQL identifier (maximum 63 characters).'
}
wv_http_positive() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]] || wv_die 'HTTP limits must be positive integers.'
}
wv_http_path() {
  [[ "$1" == /* && "$1" != / ]] || wv_die 'HTTP store/workflow roots must be absolute non-root container paths.'
}

# Controlled fixtures have isolated stores and therefore an isolated job queue.
# Printing this schema must work before Docker/environment/bootstrap exists.
case "$WV_HTTP_ACTION" in
  demo|demo-schema)
    wv_target "${1:-${WV_TARGET:-a10}}"
    WV_HTTP_RUN="${3:-phase8-review1}"
    wv_http_name "$WV_HTTP_RUN"
    WV_CATALOG_SCHEMA="${4:-}"
    if [[ -z "$WV_CATALOG_SCHEMA" ]]; then
      wv_need python3
      WV_CATALOG_SCHEMA="$(python3 - "$WV_TARGET" "$WV_HTTP_RUN" <<'PY'
import hashlib, sys
target, run = sys.argv[1:]
digest = hashlib.sha256(('\0'.join(('http-demo', target, run))).encode()).hexdigest()[:12]
print(f'wv_http_{target}_{run.lower().replace("-", "_")[:28]}_{digest}')
PY
)"
    fi
    wv_http_schema "$WV_CATALOG_SCHEMA"
    [[ "$WV_CATALOG_SCHEMA" != wikivector && "$WV_CATALOG_SCHEMA" != "${CATALOG_SCHEMA:-wikivector}" ]] || wv_die 'Controlled HTTP fixtures require a separate schema/store pair; set HTTP_DEMO_SCHEMA separately from CATALOG_SCHEMA.'
    if [[ "$WV_HTTP_ACTION" == demo-schema ]]; then
      printf '%s\n' "$WV_CATALOG_SCHEMA"
      exit 0
    fi
    ;;
esac

wv_load "${1:-${WV_TARGET:-a10}}"
case "$WV_HTTP_ACTION" in
  services-up)
    # The shared service probe talks directly to PostgreSQL and Qdrant.
    # There is no dependency on API readiness or a migrated catalog.
    bash "$WV_REPO_ROOT/scripts/05_services.sh" "$WV_TARGET" up
    ;;
  down) wv_compose stop api ;;
  status)
    wv_image_metadata
    wv_compose run --rm --no-deps tool-http python -c '
import json, urllib.error, urllib.request
failed = False
for endpoint in ("live", "ready"):
    try:
        response = urllib.request.urlopen("http://api:8000/health/" + endpoint, timeout=10)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        body = json.load(response)
        print(json.dumps({"endpoint": endpoint, "status": response.status, "body": body}))
        failed = failed or response.status != 200
raise SystemExit(1 if failed else 0)
'
    ;;
  test)
    wv_image_metadata
    wv_compose run --rm --no-deps tool-http python scripts/check_http_tests.py \
      --report /data/reports/http-tests.xml
    printf 'HTTP/Qdrant integration report on host: %s/http-tests.xml\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
    ;;
  benchmark)
    WV_HTTP_RUN="${3:-phase8-ann1}"
    wv_http_name "$WV_HTTP_RUN"
    wv_image_metadata
    # Deliberately separate from tiny correctness fixtures and from CPU CI.
    # A unique output directory retains the vectors and measured recall report.
    wv_compose run --rm --no-deps tool-http python scripts/benchmark_ann.py \
      --output-dir "/data/reports/ann-benchmark/$WV_HTTP_RUN" \
      --points "${4:-10000}" --dimension "${5:-768}" --queries "${6:-32}" \
      --limit "${7:-10}" --hnsw-ef "${8:-1024}" --minimum-recall "${9:-0.9}"
    printf 'ANN benchmark on host: %s/ann-benchmark/%s/\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_HTTP_RUN"
    ;;
  demo)
    wv_image_metadata
    wv_compose run --rm --no-deps tool-http python scripts/smoke_http.py \
      --controlled --source-store "/data/artifacts/phase8/demo/$WV_HTTP_RUN/corpus" \
      --result-store "/data/artifacts/phase8/demo/$WV_HTTP_RUN/results" \
      --schema "$WV_CATALOG_SCHEMA" --namespace dev --label default \
      --cpu-threads 4 --query-batch-size 32 --run-id "$WV_HTTP_RUN" \
      --config "/app/configs/$WV_TARGET.yaml" \
      --report "/data/reports/http-$WV_HTTP_RUN-demo.json"
    printf 'Controlled HTTP report on host: %s/http-%s-demo.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_HTTP_RUN"
    ;;
  bootstrap|up|smoke)
    WV_CATALOG_SCHEMA="${3:-wikivector}"
    WV_JOB_SOURCE_STORE="${4:-/data/artifacts/catalog/corpus}"
    WV_JOB_RESULT_STORE="${5:-/data/artifacts/catalog/jobs}"
    WV_JOB_NAMESPACE="${6:-dev}"
    WV_API_RELEASE_LABEL="${7:-default}"
    WV_API_CPU_THREADS="${8:-4}"
    WV_API_QUERY_BATCH_SIZE="${9:-32}"
    WV_JOB_MAXIMUM_ROWS="${10:-100000}"
    wv_http_schema "$WV_CATALOG_SCHEMA"
    wv_http_path "$WV_JOB_SOURCE_STORE"
    wv_http_path "$WV_JOB_RESULT_STORE"
    [[ "$WV_JOB_SOURCE_STORE" != "$WV_JOB_RESULT_STORE" ]] || wv_die 'Source and result stores must be separate.'
    case "$WV_JOB_NAMESPACE" in dev|prod) ;; *) wv_die 'HTTP namespace must be dev or prod.' ;; esac
    [[ "$WV_API_RELEASE_LABEL" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$ ]] || wv_die 'Release label contains unsupported characters.'
    for WV_HTTP_LIMIT in "$WV_API_CPU_THREADS" "$WV_API_QUERY_BATCH_SIZE" "$WV_JOB_MAXIMUM_ROWS"; do
      wv_http_positive "$WV_HTTP_LIMIT"
    done
    export WV_CATALOG_SCHEMA WV_JOB_SOURCE_STORE WV_JOB_RESULT_STORE WV_JOB_NAMESPACE
    export WV_API_RELEASE_LABEL WV_API_CPU_THREADS WV_API_QUERY_BATCH_SIZE WV_JOB_MAXIMUM_ROWS
    wv_image_metadata
    if [[ "$WV_HTTP_ACTION" == up ]]; then
      WV_API_BIND_HOST="${11:-127.0.0.1}"
      WV_API_PORT="${12:-8000}"
      [[ "$WV_API_BIND_HOST" =~ ^[A-Za-z0-9.:_-]+$ ]] || wv_die 'Invalid API bind host.'
      wv_http_positive "$WV_API_PORT"
      ((WV_API_PORT <= 65535)) || wv_die 'API port must be at most 65535.'
      export WV_API_BIND_HOST WV_API_PORT
      wv_compose --profile http up -d api
      printf 'API listens on %s:%s; check make http-status after activating a validated release.\n' "$WV_API_BIND_HOST" "$WV_API_PORT"
    else
      WV_HTTP_WORKFLOW="${11:-/data/artifacts/phase5/phase5-review1}"
      wv_http_path "$WV_HTTP_WORKFLOW"
      WV_HTTP_ARGS=(--workflow-root "$WV_HTTP_WORKFLOW" --source-store "$WV_JOB_SOURCE_STORE" --result-store "$WV_JOB_RESULT_STORE" --config "/app/configs/$WV_TARGET.yaml" --schema "$WV_CATALOG_SCHEMA" --namespace "$WV_JOB_NAMESPACE" --label "$WV_API_RELEASE_LABEL" --cpu-threads "$WV_API_CPU_THREADS" --query-batch-size "$WV_API_QUERY_BATCH_SIZE" --maximum-rows "$WV_JOB_MAXIMUM_ROWS")
      if [[ "$WV_HTTP_ACTION" == bootstrap ]]; then
        wv_compose run --rm --no-deps tool-http python scripts/bootstrap_http.py \
          "${WV_HTTP_ARGS[@]}" --report /data/reports/http-bootstrap.json
        printf 'Bootstrap report on host: %s/http-bootstrap.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
      else
        WV_HTTP_RUN="${12:-phase8-review1}"
        wv_http_name "$WV_HTTP_RUN"
        wv_compose run --rm --no-deps tool-http python scripts/smoke_http.py \
          "${WV_HTTP_ARGS[@]}" --run-id "$WV_HTTP_RUN" --report "/data/reports/http-$WV_HTTP_RUN-smoke.json"
        printf 'Real-encoder HTTP smoke report on host: %s/http-%s-smoke.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_HTTP_RUN"
      fi
    fi
    ;;
  *) wv_die 'HTTP action must be services-up, bootstrap, test, up, down, status, smoke, demo, demo-schema or benchmark.' ;;
esac
