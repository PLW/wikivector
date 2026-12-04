#!/usr/bin/env bash
# Sourced by entry-point scripts. Never source a user-controlled dotenv as shell.
set -Eeuo pipefail

WV_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export WV_REPO_ROOT

wv_die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
wv_need() { command -v "$1" >/dev/null 2>&1 || wv_die "Required command missing: $1"; }
wv_target() {
  WV_TARGET="${1:-${WV_TARGET:-a10}}"
  case "$WV_TARGET" in a10|h100) ;; *) wv_die "Target must be a10 or h100" ;; esac
  export WV_TARGET
}

wv_env_value() {
  python3 - "$WV_ENV_FILE" "$1" <<'PY'
import pathlib, sys
values = {}
for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    if not line or line.lstrip().startswith('#'):
        continue
    key, sep, value = line.partition('=')
    if not sep:
        raise SystemExit('Invalid environment file: expected KEY=value')
    values[key.strip()] = value.strip()
value = values.get(sys.argv[2])
if value is None:
    raise SystemExit('Missing environment setting: ' + sys.argv[2])
print(value)
PY
}

wv_load() {
  wv_target "${1:-${WV_TARGET:-a10}}"
  wv_need python3
  WV_ENV_FILE="$WV_REPO_ROOT/deploy/$WV_TARGET.env"
  [[ -f "$WV_ENV_FILE" ]] || wv_die "Run scripts/01_init_environment.sh --target $WV_TARGET first"
  [[ "$(wv_env_value WV_TARGET)" == "$WV_TARGET" ]] || wv_die "Environment target does not match requested target"
  local lock_values
  lock_values="$(python3 - "$WV_REPO_ROOT/deploy/images.lock.json" <<'PY'
import json, pathlib, re, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text())
for key in ('python_base', 'postgres', 'qdrant'):
    value = data[key]
    if not isinstance(value, str) or not re.fullmatch(r'[^\s@]+@sha256:[0-9a-f]{64}', value):
        raise SystemExit(f'{key} must be an immutable image reference in images.lock.json')
    print(value)
version = data['uv_version']
if not isinstance(version, str) or not re.fullmatch(r'\d+\.\d+\.\d+', version):
    raise SystemExit('uv_version must be a pinned version')
print(version)
PY
)"
  local -a values
  mapfile -t values <<< "$lock_values"
  export WV_PYTHON_BASE_IMAGE="${values[0]}"
  export WV_POSTGRES_IMAGE="${values[1]}"
  export WV_QDRANT_IMAGE="${values[2]}"
  export WV_UV_VERSION="${values[3]}"
  WV_SOURCE_REVISION="$(git -C "$WV_REPO_ROOT" rev-parse HEAD 2>/dev/null || printf unversioned)"
  WV_LOCK_SHA256="$(python3 - "$WV_REPO_ROOT/requirements.lock" <<'PY'
import hashlib, pathlib, sys
print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
PY
)"
  export WV_SOURCE_REVISION WV_LOCK_SHA256 WV_ENV_FILE
}

wv_prepare_model_cache() {
  # Older environments already have /data/cache bound from this host path.
  # Create the named volume's backing subdirectory as the calling user, so the
  # Docker daemon never creates a root-owned model cache or moves cached bytes.
  local cache_host
  cache_host="$(wv_env_value WV_CACHE_HOST_PATH)"
  [[ "$cache_host" == /* && "$cache_host" != / ]] || wv_die 'Cache root must be an absolute non-root path.'
  [[ -d "$cache_host" && -w "$cache_host" ]] || wv_die "Configured cache root is not writable: $cache_host"
  mkdir -p -- "$cache_host/huggingface"
  [[ -w "$cache_host/huggingface" && -x "$cache_host/huggingface" ]] || wv_die "Model cache is not writable: $cache_host/huggingface"
}

wv_compose_base() {
  wv_need docker
  docker compose --project-directory "$WV_REPO_ROOT" \
    --env-file "$WV_ENV_FILE" -f "$WV_REPO_ROOT/deploy/compose.yaml" "$@"
}

wv_compose() {
  # Read-only inspection, image builds, and service shutdown must still work if
  # the local SSD cache is absent. App container startup needs its backing path.
  case "${1:-}" in
    config|version|build|stop|down|kill|rm|logs|ps) ;;
    *) wv_prepare_model_cache ;;
  esac
  wv_compose_base "$@"
}

wv_image_metadata() {
  local app_image image_data
  app_image="$(wv_env_value WV_APP_IMAGE)"
  image_data="$(docker image inspect "$app_image" --format '{{json .}}' | python3 -c '
import json, sys
x=json.load(sys.stdin)
labels=x.get("Config", {}).get("Labels", {}) or {}
print(x["Id"])
print((x.get("RepoDigests") or [""])[0])
print(labels.get("org.opencontainers.image.revision", "unknown"))
print(labels.get("io.wikivector.requirements.sha256", "unknown"))
')"
  local -a values
  mapfile -t values <<< "$image_data"
  export WV_CHECKOUT_SOURCE_REVISION="$WV_SOURCE_REVISION"
  export WV_CHECKOUT_LOCK_SHA256="$WV_LOCK_SHA256"
  export WV_IMAGE_ID="${values[0]}"
  export WV_IMAGE_DIGEST="${values[1]}"
  export WV_SOURCE_REVISION="${values[2]}"
  export WV_LOCK_SHA256="${values[3]}"
}

wv_write_image_report() {
  local destination
  destination="$(wv_env_value WV_REPORT_HOST_PATH)/image.json"
  python3 - "$destination" <<'PY'
import datetime, json, os, pathlib, sys
report = {
    'schema_version': 1,
    'recorded_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'target': os.environ['WV_TARGET'],
    'local_image_id': os.environ['WV_IMAGE_ID'],
    'registry_repo_digest': os.environ.get('WV_IMAGE_DIGEST') or None,
    'source_revision': os.environ['WV_SOURCE_REVISION'],
    'requirements_sha256': os.environ['WV_LOCK_SHA256'],
    'checkout_source_revision': os.environ.get('WV_CHECKOUT_SOURCE_REVISION'),
    'checkout_requirements_sha256': os.environ.get('WV_CHECKOUT_LOCK_SHA256'),
}
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps(report, indent=2) + '\n')
print(f'Image report: {path}')
if report['registry_repo_digest'] is None:
    print('The image is local; no registry digest is available until it is pushed/pulled.')
PY
}
