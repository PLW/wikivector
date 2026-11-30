#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
wv_load "${1:-${WV_TARGET:-a10}}"
action="${2:-doctor}"
case "$action" in
  up)
    wv_compose --profile services up -d postgres qdrant
    wv_image_metadata
    # Qdrant readiness is tested using Python in our image; no assumed curl/wget.
    for attempt in {1..20}; do
      if wv_compose run --rm --no-deps tool-services wikivector doctor --device cpu --services --json --output /data/reports/doctor-services.json; then
        exit 0
      fi
      if ((attempt < 20)); then sleep 3; fi
    done
    wv_die "Services did not pass readiness checks; inspect docker compose logs"
    ;;
  down) wv_compose stop postgres qdrant ;;
  doctor)
    wv_image_metadata
    wv_compose run --rm --no-deps tool-services wikivector doctor --device cpu --services --json --output /data/reports/doctor-services.json
    ;;
  *) wv_die "Action must be up, down or doctor" ;;
esac
