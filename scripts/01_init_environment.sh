#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

target="${WV_TARGET:-a10}"
artifact_root=""
state_root=""
scratch_root=""
storage_mode="lambda-nfs"
storage_mode_explicit=0
while (($#)); do
  case "$1" in
    --target) target="${2:?--target requires a10 or h100}"; shift 2 ;;
    --artifact-root) artifact_root="${2:?--artifact-root requires an absolute path}"; shift 2 ;;
    --state-root) state_root="${2:?--state-root requires an absolute path}"; shift 2 ;;
    --scratch) scratch_root="${2:?--scratch requires an absolute path}"; shift 2 ;;
    --storage-mode) storage_mode="${2:?--storage-mode requires lambda-nfs or external-copy}"; storage_mode_explicit=1; shift 2 ;;
    --help|-h) printf 'Usage: %s --target a10|h100 --artifact-root /absolute/path [--storage-mode lambda-nfs|external-copy] [--state-root /absolute/ssd/path]\n       %s --target a10 --scratch /absolute/ci/path\nDefault storage mode: lambda-nfs (verified NFS mount). external-copy uses local working files; external durability is unverified.\n' "$0" "$0"; exit 0 ;;
    *) wv_die "Unknown option: $1" ;;
  esac
done
wv_target "$target"
wv_need python3
umask 077
python3 - "$WV_REPO_ROOT" "$WV_TARGET" "$artifact_root" "$state_root" "$scratch_root" "$storage_mode" "$storage_mode_explicit" <<'PY'
import json, os, pathlib, re, secrets, subprocess, sys

repo, target, artifact_arg, state_arg, scratch_arg, selected_mode, mode_explicit = sys.argv[1:]
repo = pathlib.Path(repo)
env_path = repo / 'deploy' / f'{target}.env'
if selected_mode not in ('lambda-nfs', 'external-copy'):
    raise SystemExit('--storage-mode must be lambda-nfs or external-copy.')
if artifact_arg and scratch_arg:
    raise SystemExit('Provide exactly one of --artifact-root or --scratch.')
if scratch_arg and selected_mode != 'lambda-nfs':
    raise SystemExit('--scratch cannot be combined with --storage-mode external-copy.')
if scratch_arg and state_arg:
    raise SystemExit('--scratch defines all working paths; do not also pass --state-root.')
if scratch_arg and target != 'a10':
    raise SystemExit('--scratch is for the A10-named CPU CI profile only; production requires persistent storage or explicit external-copy staging.')

def absolute_path(value):
    path = pathlib.Path(value).expanduser()
    if not path.is_absolute():
        raise SystemExit(f'Expected an absolute path: {value}')
    result = path.resolve()
    # Unquoted dotenv values must remain literal and portable across Compose.
    if not re.fullmatch(r'[A-Za-z0-9_./:+-]+', str(result)):
        raise SystemExit('Use paths without spaces, quotes, dollar signs or shell metacharacters.')
    if result == pathlib.Path('/'):
        raise SystemExit('Refusing to use the filesystem root as project storage.')
    return result

def durability_notice(mode):
    if mode == 'external-copy':
        print('External durability is unverified: these are local working files. Publish and verify an external copy before relying on it for recovery.')
    elif mode == 'scratch-ci':
        print('CI scratch files are temporary; no external durability is established.')

if env_path.exists():
    saved = {}
    for line in env_path.read_text(encoding='utf-8').splitlines():
        if not line or line.lstrip().startswith('#'):
            continue
        key, separator, value = line.partition('=')
        if not separator:
            raise SystemExit('Existing environment file is malformed; review it deliberately.')
        saved[key.strip()] = value.strip()
    saved_mode = saved.get('WV_STORAGE_MODE')
    if saved_mode not in ('persistent', 'external-copy', 'scratch-ci'):
        raise SystemExit('Existing environment has an unknown storage mode; review it deliberately.')
    expected = {'WV_TARGET': target}
    if scratch_arg:
        base = absolute_path(scratch_arg)
        expected.update(WV_STORAGE_MODE='scratch-ci', WV_ARTIFACT_HOST_PATH=str(base / 'artifacts'), WV_CACHE_HOST_PATH=str(base / 'cache'), WV_STATE_HOST_PATH=str(base / 'state'), WV_REPORT_HOST_PATH=str(base / 'reports'))
    else:
        if artifact_arg or mode_explicit == '1':
            expected['WV_STORAGE_MODE'] = 'persistent' if selected_mode == 'lambda-nfs' else 'external-copy'
        if artifact_arg:
            artifact = absolute_path(artifact_arg)
            expected.update(WV_ARTIFACT_HOST_PATH=str(artifact), WV_REPORT_HOST_PATH=str(artifact / 'environment-reports'))
        if state_arg:
            base = absolute_path(state_arg)
            expected.update(WV_CACHE_HOST_PATH=str(base / 'cache'), WV_STATE_HOST_PATH=str(base / 'state'))
    conflicts = [name for name, value in expected.items() if saved.get(name) != value]
    if conflicts:
        raise SystemExit('Existing environment conflicts with the requested storage mode/path (' + ', '.join(conflicts) + '). No settings or credentials were changed; review and deliberately edit the environment file before changing storage.')
    print(f'Preserved existing {env_path}; saved storage mode: {saved_mode}.')
    durability_notice(saved_mode)
    raise SystemExit(0)
if not artifact_arg and not scratch_arg:
    raise SystemExit('Provide exactly one of --artifact-root or --scratch.')

if scratch_arg:
    base = absolute_path(scratch_arg)
    artifact = base / 'artifacts'
    cache = base / 'cache'
    state = base / 'state'
    reports = base / 'reports'
    storage_mode = 'scratch-ci'
else:
    artifact = absolute_path(artifact_arg)
    if selected_mode == 'lambda-nfs':
        ancestor = artifact
        while not ancestor.exists():
            if ancestor.parent == ancestor:
                raise SystemExit('No existing ancestor for artifact root')
            ancestor = ancestor.parent
        try:
            result = subprocess.run(['findmnt', '--json', '--target', str(ancestor), '--output', 'TARGET,FSTYPE,SOURCE'], capture_output=True, text=True, timeout=10, check=True)
            mounts = json.loads(result.stdout)['filesystems']
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            raise SystemExit(f'Cannot verify persistent artifact mount: {exc}') from exc
        if not mounts or mounts[0]['fstype'] not in ('nfs', 'nfs4'):
            raise SystemExit('Artifact root must be on the attached Lambda NFS Filesystem in lambda-nfs mode. Use --storage-mode external-copy for local working files backed by a separately verified external archive, or --scratch for CPU CI.')
    base = absolute_path(state_arg) if state_arg else repo / '.local' / target
    cache, state = base / 'cache', base / 'state'
    reports = artifact / 'environment-reports'
    storage_mode = 'persistent' if selected_mode == 'lambda-nfs' else 'external-copy'
for path in (artifact, cache, cache / 'huggingface', state / 'postgres', state / 'qdrant', reports):
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
        raise SystemExit(f'Path is not a writable directory: {path}')
values = {
    'WV_TARGET': target, 'WV_UID': str(os.getuid()), 'WV_GID': str(os.getgid()),
    'WV_APP_IMAGE': 'wikivector:phase8', 'WV_STORAGE_MODE': storage_mode,
    'WV_ARTIFACT_HOST_PATH': str(artifact), 'WV_CACHE_HOST_PATH': str(cache),
    'WV_REPORT_HOST_PATH': str(reports), 'WV_STATE_HOST_PATH': str(state),
    'WV_POSTGRES_PASSWORD': secrets.token_hex(32), 'WV_OMP_NUM_THREADS': '4',
    'WV_JOB_NAMESPACE': 'prod' if target == 'h100' else 'dev',
    'WV_API_BIND_HOST': '127.0.0.1', 'WV_API_PORT': '8000',
    'WV_API_CPU_THREADS': '4', 'WV_API_QUERY_BATCH_SIZE': '32',
    'WV_QDRANT_THREADS': '4',
}
env_path.parent.mkdir(parents=True, exist_ok=True)
with env_path.open('x', encoding='utf-8') as handle:
    handle.write('# Generated by scripts/01_init_environment.sh; contains a secret. Do not commit.\n')
    for key, value in values.items():
        handle.write(f'{key}={value}\n')
env_path.chmod(0o600)
print(f'Created {env_path} (mode 0600).')
print(f'Artifact storage: {artifact} ({storage_mode})')
print(f'Cache: {cache}')
print(f'Service working state: {state}')
print(f'Environment reports: {reports}')
durability_notice(storage_mode)
PY
