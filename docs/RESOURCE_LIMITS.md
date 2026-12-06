# Operational resource limits and the 1,500-article retry

Workload byte and row budgets are now centralized in
[`configs/resource-limits.yaml`](../configs/resource-limits.yaml). Compose mounts
the selected host file read-only at `/etc/wikivector/resource-limits.yaml` and
sets `WV_RESOURCE_LIMITS` for tool, GPU, API and worker containers. An edit to
this policy needs a new container, not another image build, once the code update
below has been installed. Edit policies between jobs; do not change the mounted
policy while a job is running.

For a private deployment-specific policy, copy the file to a path outside the
checkout and set `WV_RESOURCE_LIMITS_HOST_PATH=/absolute/host/path.yaml` in the
private `deploy/a10.env` or `deploy/h100.env`. The same logical policy should be
available to every process that publishes or reads that corpus.

[Validation profiles](VALIDATION_PROFILES.md) separately configure the optional
CPU verification passes in the application YAML selected by `--config`. Those
switches belong under `validation` in application configuration; they are not
fields in this resource-limit policy.

## What is configurable

All byte values are positive integers. Unknown keys, duplicate YAML keys, YAML
aliases, booleans masquerading as integers and malformed values fail validation.
No limit reserves RAM or disk; a file-size budget is not a peak-memory estimate.

| Setting | Reviewed profile | Applies to |
|---|---:|---|
| `configuration_json_bytes` | 2 MiB | User configuration/plan records |
| `artifact_json_bytes` | 128 MiB | Artifact JSON, manifests, receipts and vector-ID mappings |
| `source_jsonl_bytes` | 64 MiB | One JSONL source batch |
| `source_line_bytes` | 4 MiB | One raw-source JSONL record |
| `source_revisions` | 10,000 | Revisions in one JSONL source batch |
| `canonical_jsonl_bytes` | 512 MiB | One canonical document or passage JSONL artifact |
| `canonical_line_bytes` | 16 MiB | One canonical JSONL record |
| `reader_rows` | 1,000,000 | A bounded combined corpus/selection reader |
| `selection_input_json_bytes` | 256 MiB | Synthetic selection input JSON |
| `selection_result_bytes` | 1 GiB | A complete materialized selection result |
| `selection_part_bytes` | 256 MiB | One exported part, including uncompressed Parquet allowance |
| `query_vectors_bytes` | 16 MiB | One saved query-vector array |
| `http_response_bytes` | 32 MiB | One Qdrant response, not an entire collection |

Explicit Python/CLI capacity arguments remain supported. Components with an
admission ceiling (catalog, job and service corpus readers) permit a lower row
limit but reject one above `reader_rows`; their existing schema bounds also
apply. Low-level release/export readers retain their positive explicit override
behavior. A per-job argument cannot be assumed to raise every downstream cap.
The legacy `WV_MAX_CANONICAL_JSONL_BYTES` overrides only `canonical_jsonl_bytes`
when supplied. Remove an old override if the YAML policy should be authoritative.
Library calls without `WV_RESOURCE_LIMITS` retain historical conservative
defaults, including 16 MiB artifact JSON and 256 MiB canonical JSONL. Therefore
the configured container path, not an unconfigured host Python process, is the
deployment reference.

The artifact budget is deliberately separate from configuration JSON. Under the
current fixed-width passage-ID format, even one million IDs serialize to
78,000,068 bytes, below the reviewed 128 MiB metadata budget. The writer, restored
input reader, release reader, inventory reconciliation, catalog and service
readers use the same policy; a larger write allowance must not leave a smaller
default read allowance downstream.

## Additional declared constraints

The resource policy does not change model or serialized-contract semantics.
E5's 512-token input bound, vector dimensions, numerical comparison rules and
existing v1 schema bounds remain unchanged. The Phase 5 workflow contract still
permits at most 10,000 documents in one invocation; the 20,000-document target
is an aggregate corpus built from multiple batches.

Execution-specific controls remain explicit: workflow `--maximum-passages`,
dump batch sizes, shard rows, export part rows and GPU batch size. The target
environment's `WV_JOB_MAXIMUM_ROWS` is also an explicit API/worker bound. Existing
deployments may set it to 100,000; when admitting a 400,000-row corpus, deliberately
choose a sufficient value, such as 500,000, after memory qualification. The worker
can also set an explicit `--maximum-output-bytes`; an explicit value still limits
the job even if the generic result reader allows a larger file.

XML policies and reader/format protections such as NPY header and Parquet Thrift
metadata bounds remain their declared structural checks. The resource policy
loader has a fixed 64 KiB bootstrap guard: a file cannot configure its own limit
before being parsed. These guards are not whole-corpus capacity estimates.

## Why the previous attempt failed

The measured run had 28,679 passages. Its v1 passage-ID mapping is exactly:

```text
78 × 28,679 + 68 = 2,237,030 bytes
```

The old importer read that data through the 2,097,152-byte configuration reader.
Encoding completed, but the mapping read failed before the first immutable
source artifact was published. Normal exception cleanup removes the temporary
vectors. The failed workflow is incomplete and cannot be replayed as a successful
run. The independent `source-1500-v1` and `passages-1500-v1` directories survive.

The corrected workflow constructs, serializes and read-validates its complete
passage-ID mapping before either encoder executes. Tests include the actual
28,679-ID failure and a 400,000-ID mapping. This admits known input/metadata
sizes before inference; final selection size remains content-dependent and is
checked independently at publication and read time.

The dump pipeline also checks finalized batch counts, canonical-file sizes and
every serialized source/canonical line before new encoding, including when
resuming prepared work under a different resource policy. A smaller policy can
reject a prepared batch without discarding it; admit that batch with a reviewed
policy or start a separately configured run with smaller declared batches.

## Update and inspect the active policy

On the A10 host in the existing checkout:

```bash
git status --short --branch
git fetch origin
git switch ops/single-shard-extraction
git pull --ff-only origin ops/single-shard-extraction
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check

bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector doctor --device cpu --json
```

Use `main` after PR #9 merges. Preserve local edits if Git reports a conflict.
This initial update needs the image rebuilt because reader code changed. Later
policy-value edits use the mounted file and need only new containers. Doctor's
`resource_limits` check reports the effective values and their configuration
hash. New workflow environment evidence records them too. These operational
settings do not enter passage, embedding-space, source-release or semantic
workflow-configuration identity; old workflow manifests remain readable.

Run a lightweight capacity preflight on the existing inspection artifacts:

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T \
  tool python scripts/estimate_capacity.py \
  --passage-run /data/artifacts/shard-pilot/passages-1500-v1 \
  --scenario 10000:200000 --scenario 20000:400000 \
  --check-current
```

This checks receipt schema and artifact sizes and reports known byte/row bounds.
It does not replace checksum/provenance validation or certify RAM, line limits
or final selection size. See [Capacity planning](CAPACITY_PLANNING.md) for the
full report interpretation and scale projections.

## Retry in a fresh workflow directory

Preserve the failed `shard-pilot-1500-v1` directory and retained container for
inspection. No extraction or manual passage-build repeat is required. The Phase 5
workflow itself still reconstructs its internal passages from the saved source.

First check the new destination and create its scratch directory:

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T tool python - <<'PY'
from pathlib import Path
root = Path('/data/artifacts/phase5/shard-pilot-1500-v2')
if root.exists():
    raise SystemExit(f'STOP: destination already exists: {root}')
Path('/data/state/shard-pilot-1500-v2-tmp').mkdir(parents=True, exist_ok=True)
print('PASS: fresh destination and scratch directory ready.')
PY
```

After the check passes, start the new container using the shared resource policy:

```bash
bash scripts/compose.sh a10 run -d --no-deps -T \
  --name wikivector-a10-shard-pilot-1500-v2 \
  -e TMPDIR=/data/state/shard-pilot-1500-v2-tmp \
  gpu wikivector workflow run \
  --source-root /data/artifacts/shard-pilot/source-1500-v1 \
  --snapshot /data/artifacts/shard-pilot/source-1500-v1/source-snapshot.json \
  --query /app/configs/phase5-smoke-query.json \
  --output /data/artifacts/phase5/shard-pilot-1500-v2 \
  --passage-device cuda \
  --minimum-documents 1500 --maximum-documents 1500 \
  --maximum-passages 100000 \
  --embedding-batch-size 32 --query-batch-size 8 --cpu-threads 4 \
  --shard-rows 4096 --passage-block-size 256 --phrase-batch-size 32 \
  --part-rows 1000 \
  --report /data/reports/shard-pilot-1500-v2-workflow.json --json
```

`docker logs --tail 100 wikivector-a10-shard-pilot-1500-v2` and
`docker inspect --format '{{json .State}}' wikivector-a10-shard-pilot-1500-v2`
refer only to this attempt. Successful final JSON has `completion: complete`,
`reused: false`, `documents: 1500` and the measured passage count. GPU idle time
alone is not a completion or failure signal.
