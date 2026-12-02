#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
wv_image_metadata
mode="${2:-network}"
case "$mode" in network|local) ;; *) wv_die 'Storage check mode must be network or local.' ;; esac
artifact_host="$(wv_env_value WV_ARTIFACT_HOST_PATH)"
cache_host="$(wv_env_value WV_CACHE_HOST_PATH)"
report_host="$(wv_env_value WV_REPORT_HOST_PATH)"
wv_need findmnt
printf 'Qualifying storage from the shared container; mode=%s.\n' "$mode"
printf 'Artifact root on %s host: %s\n' "$WV_TARGET" "$artifact_host"
printf 'Artifact root inside container: /data/artifacts\n'
findmnt --json --target "$artifact_host" --output TARGET,SOURCE,FSTYPE,OPTIONS > "$report_host/storage-host-mount.json"
findmnt --json --target "$cache_host" --output TARGET,SOURCE,FSTYPE,OPTIONS > "$report_host/storage-host-cache-mount.json"
arguments=(storage qualify --json --output /data/reports/storage-qualification.json)
if [[ "$mode" == local ]]; then arguments+=(--allow-local); fi
status=0
wv_compose run --rm --no-deps tool wikivector "${arguments[@]}" || status=$?
printf 'Qualification report on host: %s/storage-qualification.json\n' "$report_host"
printf 'Host mount evidence: %s/storage-host-mount.json\n' "$report_host"
exit "$status"
