# Resume a pilot after the canonical JSONL read limit

**Current configuration:** operational budgets now live in
[`configs/resource-limits.yaml`](../configs/resource-limits.yaml), mounted into
all application containers. See [Resource limits and recovery](RESOURCE_LIMITS.md)
for the subsequent row-ID metadata correction and retry of the failed 1,500-article
workflow. The legacy per-command override below remains supported, but changing
the shared YAML policy is the preferred configuration method.

The original `load_passage_run` error, `Phase 3 run importer is bounded to
256 MiB per JSONL artifact`, is an application file-size guard. It is not a
Python `MemoryError`, a CUDA allocation error or evidence of a Docker RAM limit.
Keep the completed source and passage directories. This failure occurs while
validating the passage build, before encoding this experiment.

## The measured 1,500-article pilot

The operator reported these sizes and receipt counts:

| Item | Value |
|---|---:|
| Source documents | 1,500 |
| Passages | 28,679 |
| Covered / eligible canonical blocks | 86,182 / 86,182 |
| `documents.jsonl` | 295,022,391 bytes (281.4 MiB) |
| `passages.jsonl` | 429,519,237 bytes (409.6 MiB) |

Both files exceed 268,435,456 bytes (256 MiB). A **536,870,912-byte (512 MiB)
per-file budget** admits both. This does not prove provenance correctness;
repeat the full validation below. Parsed records, text, spans and Python objects
can consume substantially more RAM than their serialized byte count. The
existing workflow also repeats CPU provenance validation at several boundaries.

## 1. Update the code and rebuild the shared image

On the A10 host, inside the checkout:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch ops/single-shard-extraction
git pull --ff-only origin ops/single-shard-extraction
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

Preserve local edits if Git reports a conflict; do not reset or clean the
checkout. Until PR #9 is merged, the correction is on the branch above. After
merge, update `main` instead. `tool` and `gpu` run the code installed in the
image, so pulling Python source alone is insufficient. No environment
reinitialization or model download is needed.

Confirm both that the new module is packaged and that the container receives
the intended budget:

```bash
bash scripts/compose.sh a10 run --rm --no-deps \
  -e WV_MAX_CANONICAL_JSONL_BYTES=536870912 \
  tool python -c 'from wikivector.storage.limits import canonical_jsonl_limit; print(canonical_jsonl_limit())'
```

Expected output: `536870912`. If the module cannot be imported, the container
still has an older image. Setting the environment variable in that image does
not change the old hard-coded guard.

## 2. Revalidate the existing passage build

Use the existing `passages-1500-v1` directory. Do not rerun `wikivector passages`
into it.

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T \
  -e WV_MAX_CANONICAL_JSONL_BYTES=536870912 \
  tool python - <<'PY'
from pathlib import Path
from wikivector.storage.importer import load_passage_run
from wikivector.storage.limits import canonical_jsonl_limit

root = Path('/data/artifacts/shard-pilot/passages-1500-v1')
print(f'Canonical JSONL limit: {canonical_jsonl_limit():,} bytes', flush=True)
for name in ('documents.jsonl', 'passages.jsonl'):
    print(f'{name}: {(root / name).stat().st_size:,} bytes', flush=True)
print('Validating checksums, records, source spans and coverage...', flush=True)
run = load_passage_run(root)
receipt = run.receipt
print(f'Documents: {receipt.documents}')
print(f'Passages: {receipt.passages}')
print(f'Maximum input tokens: {receipt.maximum_input_tokens}')
print(f'Covered blocks: {receipt.covered_blocks}/{receipt.eligible_blocks}')
if receipt.documents != 1500:
    raise SystemExit('STOP: expected exactly 1,500 source documents.')
if not 1 <= receipt.passages <= 100000:
    raise SystemExit('STOP: passage count is outside this experiment\'s bounds.')
print('PASS: full passage-run validation completed.')
PY
```

This validation is CPU work and may take time. The GPU is not requested. Proceed
only when it prints `PASS` and exits successfully. If another check fails,
retain the files and diagnose that specific error.

## 3. Start the fresh workflow with the same budget

The source and inspected passage directories already exist. The complete
workflow root below must still be absent. The workflow reconstructs passages
from the pinned source; the current CLI does not accept the prior passage build
as a reusable workflow input.

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T tool python - <<'PY'
from pathlib import Path
root = Path('/data/artifacts/phase5/shard-pilot-1500-v1')
if root.exists():
    raise SystemExit(f'STOP: existing workflow root: {root}; inspect it before continuing.')
Path('/data/state/shard-pilot-1500-v1-tmp').mkdir(parents=True, exist_ok=True)
print('PASS: fresh workflow destination and scratch directory ready.')
PY
```

Run the GPU monitor in a second A10 shell before launching:

```bash
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw \
  --format=csv -l 1
```

After the destination check passes, start the retained named container:

```bash
bash scripts/compose.sh a10 run -d --no-deps -T \
  --name wikivector-a10-shard-pilot-1500-v1 \
  -e WV_MAX_CANONICAL_JSONL_BYTES=536870912 \
  -e TMPDIR=/data/state/shard-pilot-1500-v1-tmp \
  gpu wikivector workflow run \
  --source-root /data/artifacts/shard-pilot/source-1500-v1 \
  --snapshot /data/artifacts/shard-pilot/source-1500-v1/source-snapshot.json \
  --query /app/configs/phase5-smoke-query.json \
  --output /data/artifacts/phase5/shard-pilot-1500-v1 \
  --passage-device cuda \
  --minimum-documents 1500 --maximum-documents 1500 \
  --maximum-passages 100000 \
  --embedding-batch-size 32 --query-batch-size 8 --cpu-threads 4 \
  --shard-rows 4096 --passage-block-size 256 --phrase-batch-size 32 \
  --part-rows 1000 \
  --report /data/reports/shard-pilot-1500-v1-workflow.json --json
```

The 100,000 passage option is an admission bound, not a request to generate that
many passages. It leaves room for the measured 28,679. No GPU batch-size,
precision, tokenization or selection semantics change with the JSONL budget.

## 4. Diagnose this named run

While it is running:

```bash
WV_CID=wikivector-a10-shard-pilot-1500-v1
docker top "$WV_CID" -eo pid,etime,time,pcpu,stat,args
docker stats --no-stream "$WV_CID"
docker logs --tail 80 "$WV_CID"
```

After it exits, the retained container still supplies its status and logs:

```bash
docker inspect --format '{{json .State}}' wikivector-a10-shard-pilot-1500-v1
docker logs wikivector-a10-shard-pilot-1500-v1
```

Successful final JSON has `completion: "complete"`, `reused: false` and
`documents: 1500`. `workflow.json` is the final completion manifest;
`passage-execution.json` appears after passage encoding and publication. Idle
GPU samples during parsing, reading, publication or CPU selection are expected;
they do not alone identify a CUDA problem. The new `environment.json` records
`canonical_jsonl_max_bytes` alongside library and image provenance.

## 5. Keep the budget available to subsequent readers

The per-command `-e` above affects only that container. Replay needs a sufficient
budget too, although it performs no encoding:

```bash
bash scripts/compose.sh a10 run --rm --no-deps \
  -e WV_MAX_CANONICAL_JSONL_BYTES=536870912 \
  -e TMPDIR=/data/state/shard-pilot-1500-v1-tmp \
  tool wikivector workflow replay \
  --manifest /data/artifacts/phase5/shard-pilot-1500-v1/workflow.json \
  --json
```

For persistent service use, set this line in the private `deploy/a10.env`:

```dotenv
WV_MAX_CANONICAL_JSONL_BYTES=536870912
```

Compose propagates it to new tool, GPU, API and worker containers. Existing
containers keep their old environment until recreated. Set a sufficient budget
on H100 as well when reading this release. The default remains 256 MiB when no
override is configured. Explicit Python `max_jsonl_bytes` arguments take
precedence over the environment.

This setting affects canonical document and traceable-passage JSONL only. Raw
source admission, 16 MiB canonical-line limits, row limits, manifest limits,
selection-export limits and all checksum/provenance validations remain in
effect. Resource budgets do not alter schema versions, configuration hashes,
passage identities, release identities or selection membership. The bounded
Phase 6 dump pipeline is the appropriate next path for whole-shard ingestion;
raising this pilot budget is not a streaming implementation.
