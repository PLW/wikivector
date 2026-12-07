#!/usr/bin/env bash
# Host entry point for the explicit, resumable modern-AI campaign steps.
# Commands are printed before execution. No mode starts databases or an API.
set -Eeuo pipefail

WV_CAMPAIGN_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
WV_CAMPAIGN_TARGET="${WV_CAMPAIGN_TARGET:-a10}"
WV_CAMPAIGN_HOST_DUMPS="${WV_CAMPAIGN_HOST_DUMPS:-/home/ubuntu/wikipedia}"
WV_CAMPAIGN_PLAN="${WV_CAMPAIGN_PLAN:-$WV_CAMPAIGN_REPO_ROOT/configs/modern-ai-campaign.json}"
WV_CAMPAIGN_TMPDIR="${WV_CAMPAIGN_TMPDIR:-/data/state/campaign-tmp}"
WV_CAMPAIGN_WORKFLOW_ROOT="${WV_CAMPAIGN_WORKFLOW_ROOT:-/data/artifacts/phase5/shard-pilot-1500-main-20261206T023608Z}"
WV_CAMPAIGN_DRY_RUN=0

wv_campaign_die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

wv_campaign_help() {
  cat <<'HELP'
Usage: bash scripts/modern_ai_runbook.sh [--dry-run] MODE [CAMPAIGN OPTIONS]

Run from the existing A10 checkout, after rebuilding its shared image.
The default plan is configs/modern-ai-campaign.json. Every command is printed.

Modes:
  help                 Show this runbook without Docker or model access.
  preflight            Inspect the host, 19 source names/sizes, output space,
                       CUDA access, and the already cached model/tokenizer.
  performance          Read-only host/GPU and Compose gpu/tool container snapshot.
                       Starts no container; requires no inventory or plan.
  fetch-checksums       Explicitly download the official SHA256SUMS on the host;
                       keep an existing identical file, never replace one.
  inventory            Hash all 19 local archives against SHA256SUMS and pin them.
  prepare-query        Encode the 40 query lines once on CPU, without a cutoff.
  screen               Standalone CPU-only title/lead regex prepass. Requires
                       --screening-policy HOST_JSON; writes a reduced article
                       corpus. --cpu-workers auto runs independent shards in
                       parallel; --shard and --max-batches bound a pilot.
  screen-diagnostics   Read saved screening reasons, counts and bounded examples.
                       Requires --screened-corpus CONTAINER_PATH; defaults to
                       --shard first --max-batches 16 --examples-per-reason 3.
                       Works on a partial pilot without rescanning XML or encoding.
  score                Score saved pilot vectors; the default workflow is the
                       completed 1,500-article pilot. --shard first scores up to
                       16 accepted releases instead. No cutoff is required.
  probe                Ingest at most 16 NEW batches of the first shard on GPU.
                       This is a real resumable part of the campaign, not a sample.
  run                  Ingest/resume the campaign on GPU. With --threshold or
                       --thresholds, select committed batches as they become
                       available. Retains all passage text and vectors.
  run-stream           Encode on GPU, select immediately, and publish only
                       matching passage text/vectors. Requires --threshold or
                       --thresholds. --screened-corpus CONTAINER_PATH reads the
                       completed reduced article corpus. Without that flag,
                       --after-committed continues after a pinned
                       archive checkpoint; export that earlier prefix separately.
                       Both run modes accept --cpu-workers auto|N and
                       --cpu-prefetch N without changing the pinned plan.
  select               Select saved vectors on CPU with an explicitly supplied
                       --threshold SCORE or --thresholds HOST_JSON.
  select-committed     Select a named shard's already committed vector releases,
                       including an incomplete/failed run. Explicit partial
                       corpus; --max-releases N bounds a quick preview.
  failures             List failed outcomes from the accepted journal, without
                       passage encoding or a full-corpus verification pass.
  status               Inspect pinned inventory, shard completion and checkpoints.
  verify               Independently verify ingested stores and source identities.

Examples:
  bash scripts/modern_ai_runbook.sh --dry-run probe
  bash scripts/modern_ai_runbook.sh performance
  bash scripts/modern_ai_runbook.sh screen \
    --screening-policy "$PWD/configs/modern-ai-screening-v2.json" --cpu-workers auto
  bash scripts/modern_ai_runbook.sh screen-diagnostics \
    --screened-corpus "$WV_CAMPAIGN_SCREENED_CORPUS" --shard first --max-batches 2
  bash scripts/modern_ai_runbook.sh run-stream --screened-corpus "$WV_CAMPAIGN_SCREENED_CORPUS" \
    --threshold 0.82 --cpu-workers auto --shard first --max-batches 16
  bash scripts/modern_ai_runbook.sh failures --shard first --limit 100
  bash scripts/modern_ai_runbook.sh select-committed --shard first \
    --threshold 0.82 --max-releases 16
  bash scripts/modern_ai_runbook.sh run-stream --shard first --after-committed \
    --threshold 0.82 --cpu-workers auto --max-batches 16
  bash scripts/modern_ai_runbook.sh run-stream --threshold 0.82 --cpu-workers auto
  bash scripts/modern_ai_runbook.sh score
  bash scripts/modern_ai_runbook.sh score --shard first --max-releases 16
  bash scripts/modern_ai_runbook.sh run --shard first
  bash scripts/modern_ai_runbook.sh run --shard first --cpu-workers auto --threshold 0.82
  bash scripts/modern_ai_runbook.sh select --threshold "$WV_CAMPAIGN_THRESHOLD"
  bash scripts/modern_ai_runbook.sh run --thresholds /absolute/path/cutoffs.json

Environment overrides (all host paths must be absolute):
  WV_CAMPAIGN_TARGET          a10 (or h100 after its environment is qualified)
  WV_CAMPAIGN_HOST_DUMPS      /home/ubuntu/wikipedia; mounted at /data/dumps:ro
  WV_CAMPAIGN_PLAN            Absolute host path to the campaign JSON
  WV_CAMPAIGN_TMPDIR          /data/state/campaign-tmp; private mounted SSD scratch
  WV_CAMPAIGN_WORKFLOW_ROOT   Container path to the saved Phase 5 pilot

--dry-run prints commands without starting Docker, downloading, or writing files.
The host plan is mounted read-only at /campaign/plan.json. Supplied thresholds and
screening-policy JSON files are mounted read-only at /campaign/thresholds.json
and /campaign/screening-policy.json. Other path arguments, including
--screened-corpus, --workflow-root and --output, are container paths on existing
mounts. Executed command echoes go to stderr; CLI JSON remains on stdout.
There is no implicit threshold, confirmation prompt, or automatic bulk launch.
See docs/MODERN_AI_RUNBOOK.md for the ordered steps and monitoring commands.
HELP
}

wv_campaign_print() {
  local WV_CAMPAIGN_PRINT_FD=2
  if ((WV_CAMPAIGN_DRY_RUN)); then WV_CAMPAIGN_PRINT_FD=1; fi
  printf '$' >&"$WV_CAMPAIGN_PRINT_FD"
  printf ' %q' "$@" >&"$WV_CAMPAIGN_PRINT_FD"
  printf '\n' >&"$WV_CAMPAIGN_PRINT_FD"
}

wv_campaign_exec() {
  wv_campaign_print "$@"
  if ((WV_CAMPAIGN_DRY_RUN == 0)); then
    "$@"
  fi
}

# A dry run may be requested before or after the mode. Preserve all other words
# as individual arguments; never eval a user argument or source a dotenv file.
WV_CAMPAIGN_ARGS=()
for WV_CAMPAIGN_ARG in "$@"; do
  if [[ "$WV_CAMPAIGN_ARG" == --dry-run ]]; then
    WV_CAMPAIGN_DRY_RUN=1
  else
    WV_CAMPAIGN_ARGS+=("$WV_CAMPAIGN_ARG")
  fi
done
set -- "${WV_CAMPAIGN_ARGS[@]}"
WV_CAMPAIGN_MODE="${1:-help}"
if (($#)); then shift; fi
case "$WV_CAMPAIGN_MODE" in
  help|--help|-h) wv_campaign_help; exit 0 ;;
  preflight|performance|fetch-checksums|inventory|prepare-query|screen|screen-diagnostics|score|probe|run|run-stream|select|select-committed|failures|status|verify) ;;
  *) wv_campaign_die "Unknown mode: $WV_CAMPAIGN_MODE (use help)" ;;
esac

# This urgent diagnostic path reads the host directly. It remains available
# before inventory, when a source mount is missing, or while a job is running.
if [[ "$WV_CAMPAIGN_MODE" == performance ]]; then
  (($# == 0)) || wv_campaign_die 'performance takes no options.'
  wv_campaign_exec nvidia-smi \
    --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw --format=csv
  wv_campaign_exec df -h
  wv_campaign_exec bash -eu -c \
    'ps -eo pid,ppid,etimes,pcpu,pmem,rss,stat,comm --sort=-pcpu | head -n 40'
  wv_campaign_exec docker ps --filter label=com.docker.compose.service=gpu \
    --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}'
  wv_campaign_exec docker ps --filter label=com.docker.compose.service=tool \
    --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}'
  wv_campaign_exec bash -eu -c '
mapfile -t containers < <(
  for service in gpu tool; do
    docker ps --filter "label=com.docker.compose.service=$service" --format "{{.ID}}"
  done
)
if ((${#containers[@]} == 0)); then
  printf "No running Compose gpu or tool containers to inspect.\n"
  exit 0
fi
docker stats --no-stream "${containers[@]}"
for container in "${containers[@]}"; do
  printf "Container processes: %s\n" "$container"
  docker top "$container" -eo pid,ppid,etime,time,pcpu,pmem,stat,comm
done
'
  exit 0
fi

[[ "$WV_CAMPAIGN_TARGET" == a10 || "$WV_CAMPAIGN_TARGET" == h100 ]] || \
  wv_campaign_die 'WV_CAMPAIGN_TARGET must be a10 or h100.'
for WV_CAMPAIGN_PATH in "$WV_CAMPAIGN_HOST_DUMPS" "$WV_CAMPAIGN_PLAN"; do
  [[ "$WV_CAMPAIGN_PATH" == /* && "$WV_CAMPAIGN_PATH" != / ]] || \
    wv_campaign_die 'The source directory and plan must be absolute, non-root host paths.'
  [[ "$WV_CAMPAIGN_PATH" != *:* && "$WV_CAMPAIGN_PATH" != *$'\n'* ]] || \
    wv_campaign_die 'Bind-mount paths cannot contain a colon or newline.'
done
[[ "$WV_CAMPAIGN_TMPDIR" == /data/state/* && "$WV_CAMPAIGN_TMPDIR" != *$'\n'* ]] || \
  wv_campaign_die 'WV_CAMPAIGN_TMPDIR must be below the mounted /data/state directory.'
[[ "$WV_CAMPAIGN_TMPDIR" != */../* && "$WV_CAMPAIGN_TMPDIR" != */.. ]] || \
  wv_campaign_die 'WV_CAMPAIGN_TMPDIR must not escape its state mount through .. components.'
[[ -r "$WV_CAMPAIGN_PLAN" && -f "$WV_CAMPAIGN_PLAN" ]] || \
  wv_campaign_die "Campaign plan is not a readable file: $WV_CAMPAIGN_PLAN"
command -v python3 >/dev/null 2>&1 || wv_campaign_die 'Host python3 is required.'
cd -- "$WV_CAMPAIGN_REPO_ROOT"

# Reading the small plan is allowed during --dry-run; the archive and deployment
# directories need not exist until an actual command is executed.
WV_CAMPAIGN_PLAN_VALUES="$(python3 - "$WV_CAMPAIGN_PLAN" <<'PY'
import json
import pathlib
import sys

plan = json.loads(pathlib.Path(sys.argv[1]).read_text())
for key in ("source_root", "checksum_manifest", "checksum_manifest_url", "cache_dir"):
    value = plan.get(key)
    if not isinstance(value, str) or not value or "\n" in value or "\r" in value:
        raise SystemExit(f"Plan requires a nonempty single-line {key}")
    print(value)
PY
)"
mapfile -t WV_CAMPAIGN_PLAN_FIELDS <<< "$WV_CAMPAIGN_PLAN_VALUES"
[[ "${WV_CAMPAIGN_PLAN_FIELDS[0]}" == /data/dumps ]] || \
  wv_campaign_die 'This host wrapper mounts source_root at /data/dumps; keep that plan value.'
[[ "${WV_CAMPAIGN_PLAN_FIELDS[1]}" == /data/dumps/SHA256SUMS ]] || \
  wv_campaign_die 'This wrapper expects checksum_manifest at /data/dumps/SHA256SUMS.'

if ((WV_CAMPAIGN_DRY_RUN == 0)); then
  [[ -d "$WV_CAMPAIGN_HOST_DUMPS" && -r "$WV_CAMPAIGN_HOST_DUMPS" ]] || \
    wv_campaign_die "Dump directory is absent or unreadable: $WV_CAMPAIGN_HOST_DUMPS"
fi

WV_CAMPAIGN_MOUNTS=(
  --volume "$WV_CAMPAIGN_HOST_DUMPS:/data/dumps:ro"
  --volume "$WV_CAMPAIGN_PLAN:/campaign/plan.json:ro"
)
WV_CAMPAIGN_FORWARD=()
WV_CAMPAIGN_THRESHOLDS_SEEN=0
WV_CAMPAIGN_SCREENING_SEEN=0
while (($#)); do
  case "$1" in
    --thresholds)
      (($# >= 2)) || wv_campaign_die '--thresholds requires an absolute host JSON path.'
      WV_CAMPAIGN_FILE_KIND=thresholds
      WV_CAMPAIGN_JSON_FILE="$2"
      shift 2
      ;;
    --thresholds=*)
      WV_CAMPAIGN_FILE_KIND=thresholds
      WV_CAMPAIGN_JSON_FILE="${1#*=}"
      shift
      ;;
    --screening-policy)
      (($# >= 2)) || wv_campaign_die '--screening-policy requires an absolute host JSON path.'
      WV_CAMPAIGN_FILE_KIND=screening-policy
      WV_CAMPAIGN_JSON_FILE="$2"
      shift 2
      ;;
    --screening-policy=*)
      WV_CAMPAIGN_FILE_KIND=screening-policy
      WV_CAMPAIGN_JSON_FILE="${1#*=}"
      shift
      ;;
    *) WV_CAMPAIGN_FORWARD+=("$1"); shift; continue ;;
  esac
  if [[ "$WV_CAMPAIGN_FILE_KIND" == thresholds ]]; then
    [[ "$WV_CAMPAIGN_MODE" == run || "$WV_CAMPAIGN_MODE" == run-stream || \
       "$WV_CAMPAIGN_MODE" == select || \
       "$WV_CAMPAIGN_MODE" == select-committed ]] || \
      wv_campaign_die '--thresholds is supported by run, run-stream, select, and select-committed.'
    ((WV_CAMPAIGN_THRESHOLDS_SEEN == 0)) || wv_campaign_die 'Supply --thresholds only once.'
    WV_CAMPAIGN_THRESHOLDS_SEEN=1
  else
    [[ "$WV_CAMPAIGN_MODE" == screen ]] || \
      wv_campaign_die '--screening-policy is supported by screen.'
    ((WV_CAMPAIGN_SCREENING_SEEN == 0)) || wv_campaign_die 'Supply --screening-policy only once.'
    WV_CAMPAIGN_SCREENING_SEEN=1
  fi
  [[ "$WV_CAMPAIGN_JSON_FILE" == /* && "$WV_CAMPAIGN_JSON_FILE" != *:* && \
     "$WV_CAMPAIGN_JSON_FILE" != *$'\n'* ]] || \
    wv_campaign_die "--$WV_CAMPAIGN_FILE_KIND must name an absolute host path without colon/newline."
  [[ -f "$WV_CAMPAIGN_JSON_FILE" && -r "$WV_CAMPAIGN_JSON_FILE" ]] || \
    wv_campaign_die "JSON is not a readable host file: $WV_CAMPAIGN_JSON_FILE"
  WV_CAMPAIGN_MOUNTS+=(--volume "$WV_CAMPAIGN_JSON_FILE:/campaign/$WV_CAMPAIGN_FILE_KIND.json:ro")
  WV_CAMPAIGN_FORWARD+=("--$WV_CAMPAIGN_FILE_KIND" "/campaign/$WV_CAMPAIGN_FILE_KIND.json")
done

wv_campaign_container() {
  local WV_CAMPAIGN_SERVICE="$1"
  shift
  if [[ "$WV_CAMPAIGN_MODE" == screen-diagnostics ]]; then
    wv_campaign_exec bash scripts/compose.sh "$WV_CAMPAIGN_TARGET" \
      run --rm --no-deps -T "${WV_CAMPAIGN_MOUNTS[@]}" "$WV_CAMPAIGN_SERVICE" "$@"
    return
  fi
  # TMPDIR is on the configured state mount, not the container's small /tmp tmpfs.
  # umask applies to newly created scratch files, receipts, and exports only.
  wv_campaign_exec bash scripts/compose.sh "$WV_CAMPAIGN_TARGET" \
    run --rm --no-deps -T "${WV_CAMPAIGN_MOUNTS[@]}" \
    -e "TMPDIR=$WV_CAMPAIGN_TMPDIR" "$WV_CAMPAIGN_SERVICE" \
    sh -eu -c 'umask 077; mkdir -p -- "$TMPDIR"; chmod 700 -- "$TMPDIR"; exec "$@"' \
    modern-ai-runbook "$@"
}

case "$WV_CAMPAIGN_MODE" in
  fetch-checksums)
    ((${#WV_CAMPAIGN_FORWARD[@]} == 0)) || wv_campaign_die 'fetch-checksums takes no options.'
    # This is the sole network-enabled mode. A hard link publishes the complete
    # download without overwriting any previous manifest; the temp is removed.
    wv_campaign_exec bash -eu -c '
umask 077
destination=$1
url=$2
temporary=$(mktemp "${destination}.download.XXXXXX")
trap '\''rm -f -- "$temporary"'\'' EXIT
curl --fail --location --proto "=https" --tlsv1.2 --output "$temporary" "$url"
test -s "$temporary"
if test -e "$destination"; then
  cmp --silent -- "$temporary" "$destination" || {
    printf "Existing SHA256SUMS differs; leaving it unchanged: %s\n" "$destination" >&2
    exit 1
  }
  printf "Existing SHA256SUMS matches the downloaded bytes: %s\n" "$destination"
else
  ln -- "$temporary" "$destination"
  printf "Saved SHA256SUMS: %s\n" "$destination"
fi
printf "Next run inventory to validate manifest entries and all archive hashes.\n"
' modern-ai-fetch "$WV_CAMPAIGN_HOST_DUMPS/SHA256SUMS" "${WV_CAMPAIGN_PLAN_FIELDS[2]}"
    ;;
  preflight)
    ((${#WV_CAMPAIGN_FORWARD[@]} == 0)) || wv_campaign_die 'preflight takes no options.'
    wv_campaign_exec bash scripts/00_host_preflight.sh --target "$WV_CAMPAIGN_TARGET"
    wv_campaign_exec python3 -c '
import json, pathlib, shutil, sys
plan = json.loads(pathlib.Path(sys.argv[1]).read_text())
source = pathlib.Path(sys.argv[2])
environment = pathlib.Path(sys.argv[3])
values = {}
for line in environment.read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    key, separator, value = line.partition("=")
    if not separator:
        raise SystemExit("Invalid deployment environment line")
    values[key.strip()] = value.strip()
files = sorted(source.glob(plan["source_glob"]))
expected = plan["expected_shards"]
if len(files) != expected or not all(p.is_file() for p in files):
    raise SystemExit(f"Expected {expected} regular source files; found {len(files)}")
report = {"source_files": [{"name": p.name, "bytes": p.stat().st_size} for p in files], "source_total_gib": sum(p.stat().st_size for p in files) / 1024**3, "filesystems": []}
for field, mount, key in (("artifact_root", "/data/artifacts", "WV_ARTIFACT_HOST_PATH"), ("state_root", "/data/state", "WV_STATE_HOST_PATH"), ("report_root", "/data/reports", "WV_REPORT_HOST_PATH")):
    relative = pathlib.PurePosixPath(plan[field]).relative_to(mount)
    path = pathlib.Path(values[key]) / str(relative)
    existing = path
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    usage = shutil.disk_usage(existing)
    report["filesystems"].append({"purpose": field, "host_path": str(path), "free_bytes": usage.free, "free_gib": round(usage.free / 1024**3, 2), "total_gib": round(usage.total / 1024**3, 2)})
print(json.dumps(report, indent=2))
reserve = plan["minimum_free_disk_gib"]
if any(item["free_bytes"] < reserve * 1024**3 for item in report["filesystems"]):
    raise SystemExit(f"Free disk is below the campaign reserve of {reserve} GiB")
' "$WV_CAMPAIGN_PLAN" "$WV_CAMPAIGN_HOST_DUMPS" "$WV_CAMPAIGN_REPO_ROOT/deploy/$WV_CAMPAIGN_TARGET.env"
    wv_campaign_container tool wikivector doctor --device cpu --require-cache --json
    wv_campaign_container tool python scripts/fetch_model.py --verify-only \
      --cache-dir "${WV_CAMPAIGN_PLAN_FIELDS[3]}"
    wv_campaign_container gpu wikivector doctor --device cuda --require-cache --json
    wv_campaign_container tool wikivector campaign --help
    ;;
  probe)
    ((${#WV_CAMPAIGN_FORWARD[@]} == 0)) || \
      wv_campaign_die 'probe has fixed first-shard/16-batch bounds; use run for custom bounds.'
    wv_campaign_container gpu wikivector campaign run --plan /campaign/plan.json \
      --shard first --max-batches 16 --json
    ;;
  score)
    WV_CAMPAIGN_SCORE_HAS_SOURCE=0
    for WV_CAMPAIGN_ARG in "${WV_CAMPAIGN_FORWARD[@]}"; do
      case "$WV_CAMPAIGN_ARG" in
        --workflow-root|--workflow-root=*|--shard|--shard=*) WV_CAMPAIGN_SCORE_HAS_SOURCE=1 ;;
      esac
    done
    if ((WV_CAMPAIGN_SCORE_HAS_SOURCE == 0)); then
      WV_CAMPAIGN_FORWARD=(--workflow-root "$WV_CAMPAIGN_WORKFLOW_ROOT" "${WV_CAMPAIGN_FORWARD[@]}")
    fi
    wv_campaign_container tool wikivector campaign score --plan /campaign/plan.json \
      "${WV_CAMPAIGN_FORWARD[@]}" --json
    ;;
  run|run-stream)
    wv_campaign_container gpu wikivector campaign "$WV_CAMPAIGN_MODE" --plan /campaign/plan.json \
      "${WV_CAMPAIGN_FORWARD[@]}" --json
    ;;
  *)
    wv_campaign_container tool wikivector campaign "$WV_CAMPAIGN_MODE" \
      --plan /campaign/plan.json "${WV_CAMPAIGN_FORWARD[@]}" --json
    ;;
esac
