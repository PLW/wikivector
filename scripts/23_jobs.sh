#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
WV_JOBS_ACTION="${2:-demo}"

wv_jobs_name() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || wv_die 'Job and workflow run names must contain only letters, digits, underscores or dashes (maximum 80 characters).'
}
wv_jobs_schema() {
  [[ "$1" =~ ^[a-z][a-z0-9_]{0,62}$ ]] || wv_die 'Catalog schema must be a lowercase PostgreSQL identifier (maximum 63 characters).'
}
wv_jobs_positive() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]] || wv_die 'Worker limits and intervals must be positive integers.'
}

# One (schema, namespace) queue must address one logical store pair. Every
# validation run has isolated stores, so it also needs a separate queue schema.
# These print-only actions work before environment setup and never use Docker.
case "$WV_JOBS_ACTION" in
  demo|recovery|schema-demo|schema-recovery)
    wv_target "${1:-${WV_TARGET:-a10}}"
    WV_JOBS_KIND="${WV_JOBS_ACTION#schema-}"
    WV_JOBS_DEFAULT=phase7-review1
    [[ "$WV_JOBS_KIND" != recovery ]] || WV_JOBS_DEFAULT=phase7-recovery1
    WV_JOBS_RUN="${3:-$WV_JOBS_DEFAULT}"
    wv_jobs_name "$WV_JOBS_RUN"
    WV_CATALOG_SCHEMA="${4:-}"
    if [[ -z "$WV_CATALOG_SCHEMA" ]]; then
      wv_need python3
      WV_CATALOG_SCHEMA="$(python3 - "$WV_JOBS_KIND" "$WV_TARGET" "$WV_JOBS_RUN" <<'PY'
import hashlib, sys
kind, target, run = sys.argv[1:]
readable = run.lower().replace('-', '_')[:28]
digest = hashlib.sha256(('\0'.join((kind, target, run))).encode()).hexdigest()[:12]
print(f'wv_{kind}_{target}_{readable}_{digest}')
PY
)"
    fi
    wv_jobs_schema "$WV_CATALOG_SCHEMA"
    [[ "$WV_CATALOG_SCHEMA" != wikivector && "$WV_CATALOG_SCHEMA" != "${CATALOG_SCHEMA:-wikivector}" ]] || wv_die 'Validation jobs require their own schema/store pair; use JOBS_DEMO_SCHEMA or JOBS_RECOVERY_SCHEMA, separate from CATALOG_SCHEMA.'
    if [[ "$WV_JOBS_ACTION" == schema-* ]]; then
      printf '%s\n' "$WV_CATALOG_SCHEMA"
      exit 0
    fi
    ;;
esac

wv_jobs_failure() {
  local status="$1"
  printf 'Validation schema: %s. If the failure reports a missing migration, run: make WV_TARGET=%s catalog-migrate CATALOG_SCHEMA=%s\n' "$WV_CATALOG_SCHEMA" "$WV_TARGET" "$WV_CATALOG_SCHEMA" >&2
  printf 'Use this schema only with the stores for this validation run. The validation command does not apply migrations.\n' >&2
  exit "$status"
}

wv_load "${1:-${WV_TARGET:-a10}}"
case "$WV_JOBS_ACTION" in
  demo|recovery)
    wv_image_metadata
    if [[ "$WV_JOBS_ACTION" == demo ]]; then
      wv_compose run --rm --no-deps tool-catalog python scripts/phase7_demo.py \
        --output "/data/artifacts/phase7/demo/$WV_JOBS_RUN" \
        --report "/data/reports/jobs-$WV_JOBS_RUN-demo.json" \
        --config "/app/configs/$WV_TARGET.yaml" --schema "$WV_CATALOG_SCHEMA" || wv_jobs_failure "$?"
      printf 'Controlled-vector job artifacts on host: %s/phase7/demo/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_JOBS_RUN"
      printf 'Job demo report on host: %s/jobs-%s-demo.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_JOBS_RUN"
    else
      WV_JOBS_WORKFLOW="${5:-phase5-review1}"
      wv_jobs_name "$WV_JOBS_WORKFLOW"
      WV_JOBS_WORKFLOW_ROOT="/data/artifacts/phase5/$WV_JOBS_WORKFLOW"
      wv_compose run --rm --no-deps tool-catalog python scripts/qualify_jobs_recovery.py \
        --source-store "/data/artifacts/phase7/recovery/$WV_JOBS_RUN/corpus" \
        --result-store "/data/artifacts/phase7/recovery/$WV_JOBS_RUN/results" \
        --workflow-root "$WV_JOBS_WORKFLOW_ROOT" --run-name "$WV_JOBS_RUN" \
        --report "/data/reports/jobs-$WV_JOBS_RUN-recovery.json" \
        --config "/app/configs/$WV_TARGET.yaml" --schema "$WV_CATALOG_SCHEMA" || wv_jobs_failure "$?"
      printf 'Job recovery artifacts on host: %s/phase7/recovery/%s/\n' "$(wv_env_value WV_ARTIFACT_HOST_PATH)" "$WV_JOBS_RUN"
      printf 'Job recovery report on host: %s/jobs-%s-recovery.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)" "$WV_JOBS_RUN"
    fi
    ;;
  worker-once|workers-up)
    WV_CATALOG_SCHEMA="${3:-wikivector}"
    WV_JOB_SOURCE_STORE="${4:-/data/artifacts/catalog/corpus}"
    WV_JOB_RESULT_STORE="${5:-/data/artifacts/catalog/jobs}"
    WV_JOB_NAMESPACE="${6:-dev}"
    WV_JOB_WORKER_ID="${7:-}"
    WV_JOB_LEASE_SECONDS="${8:-30}"
    WV_JOB_HEARTBEAT_SECONDS="${9:-5}"
    WV_JOB_MAXIMUM_ROWS="${10:-100000}"
    wv_jobs_schema "$WV_CATALOG_SCHEMA"
    for WV_JOBS_PATH in "$WV_JOB_SOURCE_STORE" "$WV_JOB_RESULT_STORE"; do
      [[ "$WV_JOBS_PATH" == /* && "$WV_JOBS_PATH" != / ]] || wv_die 'Worker store roots must be absolute non-root container paths.'
    done
    case "$WV_JOB_NAMESPACE" in dev|prod) ;; *) wv_die 'Worker namespace must be dev or prod.' ;; esac
    for WV_JOBS_LIMIT in "$WV_JOB_LEASE_SECONDS" "$WV_JOB_HEARTBEAT_SECONDS" "$WV_JOB_MAXIMUM_ROWS"; do
      wv_jobs_positive "$WV_JOBS_LIMIT"
    done
    export WV_CATALOG_SCHEMA WV_JOB_SOURCE_STORE WV_JOB_RESULT_STORE WV_JOB_NAMESPACE
    export WV_JOB_LEASE_SECONDS WV_JOB_HEARTBEAT_SECONDS WV_JOB_MAXIMUM_ROWS
    wv_image_metadata
    if [[ "$WV_JOBS_ACTION" == workers-up ]]; then
      [[ -z "$WV_JOB_WORKER_ID" ]] || wv_die 'Long-running workers generate unique worker IDs; JOBS_WORKER_ID applies only to jobs-worker-once.'
      wv_compose --profile workers up -d worker
    else
      WV_JOBS_ID_ARGS=()
      [[ -z "$WV_JOB_WORKER_ID" ]] || WV_JOBS_ID_ARGS=(--worker-id "$WV_JOB_WORKER_ID")
      wv_compose run --rm --no-deps tool-catalog wikivector jobs worker \
        --config "/app/configs/$WV_TARGET.yaml" --schema "$WV_CATALOG_SCHEMA" \
        --source-store "$WV_JOB_SOURCE_STORE" --result-store "$WV_JOB_RESULT_STORE" \
        --namespace "$WV_JOB_NAMESPACE" "${WV_JOBS_ID_ARGS[@]}" \
        --lease-seconds "$WV_JOB_LEASE_SECONDS" --heartbeat-seconds "$WV_JOB_HEARTBEAT_SECONDS" \
        --maximum-rows "$WV_JOB_MAXIMUM_ROWS" --once --json --report /data/reports/jobs-worker-once.json
      printf 'Worker report on host: %s/jobs-worker-once.json\n' "$(wv_env_value WV_REPORT_HOST_PATH)"
    fi
    ;;
  workers-down)
    wv_compose stop worker
    ;;
  *) wv_die 'Job action must be demo, recovery, schema-demo, schema-recovery, worker-once, workers-up or workers-down.' ;;
esac
