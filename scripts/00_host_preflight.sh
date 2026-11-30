#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

target="${WV_TARGET:-a10}"
device=cuda
output=""
while (($#)); do
  case "$1" in
    --target) target="${2:?--target requires a10 or h100}"; shift 2 ;;
    --cpu-only) device=cpu; shift ;;
    --output) output="${2:?--output requires a file path}"; shift 2 ;;
    --help|-h) printf 'Usage: %s [--target a10|h100] [--cpu-only] [--output FILE]\n' "$0"; exit 0 ;;
    *) wv_die "Unknown option: $1" ;;
  esac
done
wv_target "$target"
wv_need python3
python3 - "$WV_TARGET" "$device" "$output" <<'PY'
import datetime, json, os, pathlib, platform, shutil, subprocess, sys

target, device, output = sys.argv[1:]
checks = []

def record(name, ok, detail):
    checks.append({'name': name, 'status': 'pass' if ok else 'fail', 'detail': detail})

def command(name, argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=25, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        record(name, False, str(exc))
        return
    # Commands are fixed inspection commands; never include environment contents.
    record(name, result.returncode == 0, (result.stdout + result.stderr).strip())

record('platform', platform.system() == 'Linux' and platform.machine() == 'x86_64', platform.platform())
command('docker_daemon', ['docker', 'version', '--format', '{{.Server.Version}}'])
command('compose', ['docker', 'compose', 'version'])
if device == 'cuda':
    command('nvidia_driver', ['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv'])
else:
    checks.append({'name': 'nvidia_driver', 'status': 'skipped', 'detail': 'Explicit --cpu-only: GPU gate remains unverified.'})
memory_bytes = None
try:
    for line in pathlib.Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemTotal:'):
            memory_bytes = int(line.split()[1]) * 1024
except (OSError, ValueError):
    pass
disk = shutil.disk_usage(pathlib.Path.cwd())
report = {
    'schema_version': 1,
    'recorded_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'target': target,
    'requested_device': device,
    'ok': not any(c['status'] == 'fail' for c in checks),
    'host': {'cpu_count': os.cpu_count(), 'memory_bytes': memory_bytes, 'cwd': str(pathlib.Path.cwd()), 'disk_total_bytes': disk.total, 'disk_free_bytes': disk.free},
    'checks': checks,
}
text = json.dumps(report, indent=2) + '\n'
if output:
    destination = pathlib.Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text)
print(text, end='')
raise SystemExit(0 if report['ok'] else 1)
PY
