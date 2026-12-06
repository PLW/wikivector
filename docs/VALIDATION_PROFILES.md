# Validation controls for comparison experiments

The CPU workflow has configurable validation steps so an experiment can avoid
repeating complete corpus audits before producing a usable result. The default
profile keeps every check enabled. The A10 experiment profile disables five
additional verification passes and records each omission explicitly.

These settings apply to `wikivector workflow run`. They do not change the
source sample, parser, chunking, model, embedding calculations, filters, thresholds,
or exhaustive selection rule. A completed experimental run can be audited later
with `wikivector workflow replay`, using its saved artifacts and query vectors.
That audit requires neither GPU inference nor model downloads.

## Application configuration and resource limits

Validation switches belong to the application YAML selected by `--config`,
under its `validation` section. For example,
[`configs/a10-experiment.yaml`](../configs/a10-experiment.yaml) extends the usual
A10 application configuration:

```yaml
extends: a10.yaml
validation:
  repeat_release_verification: false
  repeat_selection_input_verification: false
  verify_export: false
  replay_selection: false
  final_workflow_audit: false
  progress: true
```

All six settings default to `true` when omitted. They are strict YAML booleans:
use `true` and `false`, not quoted strings or integers. Unknown fields fail
configuration validation. To retain a particular check, set its individual
switch to `true`; a profile is an explicit group of settings rather than a
hidden mode that overrides individual choices.

The existing resource policy is a separate schema. It still controls byte and
row bounds through `WV_RESOURCE_LIMITS_HOST_PATH`, which Compose mounts as
`/etc/wikivector/resource-limits.yaml`. Do not put the `validation` section into
that resource file. In the 1,500-article retry, the host file named
`$HOME/wikivector-runs/shard-pilot-1500-v3/config.yaml` is the **resource policy**,
despite its generic filename. The command below selects the **application
configuration** at `/app/configs/a10-experiment.yaml` independently.

## What each switch controls

| Setting | When `true` | When `false` |
|---|---|---|
| `repeat_release_verification` | Reload and verify the complete source release again immediately after its publication check. | Reuse the successful full release verification already performed at publication. |
| `repeat_selection_input_verification` | Perform a separate complete release verification before the selection reader loads and validates its rows. | Obtain verification and selection rows from one scoped, fully validated release load. |
| `verify_export` | Run the additional independent export-reader verification after export publication. | Skip that additional reader pass; the export writer's own validation and readback remain. |
| `replay_selection` | Run selection again with different passage/phrase batches and compare all accepted members and evidence. | Save the original complete selection without performing this additional comparison. |
| `final_workflow_audit` | Independently reread and reconcile the workflow's artifacts and cross-stage identities before publishing its final completion record. | Publish the completion record after the selected checks, with the final audit explicitly marked skipped. |
| `progress` | Emit flushed stage start, completion, failure and skip messages to stderr. | Suppress those messages while retaining timing events for the report. |

The experiment profile reduces full post-encoding provenance loads from eight
to three: the publication import, the mandatory publication verification, and
the validated selection input load. This is a count of complete validation
loads in the current implementation, not a measured runtime speedup. Parsing,
encoding, the retained validation passes, and export still take time. Large
individual articles can also be expensive to validate.

The following checks continue to run in the experiment profile:

- Strict input and record schemas, source identities, embedding-space
  compatibility, and configured capacity bounds.
- Passage construction and source/span validation, with full release validation
  before publication.
- Finite vector values, dimensions, normalization, row counts and passage-ID
  alignment.
- Immutable artifact publication, checksums, and guarded receipts.
- Complete CPU selection accounting across every eligible passage block and
  phrase batch, using the declared numerical comparison rule.
- Export construction and its required writer validation/readback.

The switches therefore reduce repeated validation work. They do not turn an
incomplete selection into a complete result or label an omitted replay as
verified. They also do not establish semantic retrieval quality; that remains
an evaluation question for the RAG and fine-tuning experiments.

## Evidence recorded with a run

New workflow manifests use schema version 2. They retain the selected policy
and its hash under `validation`, and record the five check outcomes as passed
or skipped. The `replay` and `export_verification` fields are null when their
corresponding optional operations were omitted. Existing schema version 1
workflow manifests remain readable.

Two immutable files make the execution policy inspectable:

- `validation-policy.json` contains the effective validation settings.
- `validation.json` contains validation/progress evidence through the stages
  preceding the optional final audit. The final audit's outcome is in
  `workflow.json`, and its duration is emitted in the stage log.

The progress log uses stderr so `--json` continues to produce machine-readable
result JSON on stdout. A stage start identifies the current operation; long
stages do not generate a per-row heartbeat. `workflow.json` is still written
last. Confirm successful process exit and the final completion record rather
than treating an idle GPU or a stage message as completion.

## Update the A10 checkout

Run these commands on the **A10 host, from the existing repository checkout**:

```bash
git status --short --branch
git fetch origin
git switch ops/single-shard-extraction
git pull --ff-only origin ops/single-shard-extraction
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

Use `main` once PR #9 is merged. Preserve local edits if Git reports conflicts.
The initial update requires rebuilding the image because application code and
the packaged experiment profile changed.

An already-running `shard-pilot-1500-v3` process retains its existing code and
settings. These instructions do not stop it, remove its container, or overwrite
its output. If it finishes successfully, its result can be used immediately.
Avoid starting a second bulk GPU run concurrently; use the new attempt below
when the A10 is available and a new experimental run is wanted.

## Run the existing 1,500 sources as a fresh v4 attempt

No XML extraction or separate manual passage-build repeat is needed. The
workflow reconstructs its internal passages from the existing source snapshot.
Use the current resource policy in the same host shell as the following
commands:

```bash
export WV_RESOURCE_LIMITS_HOST_PATH="$HOME/wikivector-runs/shard-pilot-1500-v3/config.yaml"
ls -l "$WV_RESOURCE_LIMITS_HOST_PATH"
```

Check the input files and fresh destination, then create scratch space on the
state mount. `/data/...` paths below are **container paths**:

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T \
  tool env -u WV_MAX_CANONICAL_JSONL_BYTES python - <<'PY'
from pathlib import Path

source = Path('/data/artifacts/shard-pilot/source-1500-v1')
snapshot = source / 'source-snapshot.json'
output = Path('/data/artifacts/phase5/shard-pilot-1500-v4')
scratch = Path('/data/state/shard-pilot-1500-v4-tmp')

if not snapshot.is_file():
    raise SystemExit(f'STOP: source snapshot is missing: {snapshot}')
if output.exists():
    raise SystemExit(f'STOP: output already exists: {output}')
scratch.mkdir(parents=True, exist_ok=True)
print('PASS: existing source snapshot, fresh output and scratch directory ready.')
PY
```

Proceed only after that prints `PASS`. Start the fresh workflow:

```bash
bash scripts/compose.sh a10 run -d --no-deps -T \
  --name wikivector-a10-shard-pilot-1500-v4 \
  -e TMPDIR=/data/state/shard-pilot-1500-v4-tmp \
  gpu env -u WV_MAX_CANONICAL_JSONL_BYTES \
  wikivector workflow run \
  --config /app/configs/a10-experiment.yaml \
  --source-root /data/artifacts/shard-pilot/source-1500-v1 \
  --snapshot /data/artifacts/shard-pilot/source-1500-v1/source-snapshot.json \
  --query /app/configs/phase5-smoke-query.json \
  --output /data/artifacts/phase5/shard-pilot-1500-v4 \
  --passage-device cuda \
  --minimum-documents 1500 --maximum-documents 1500 \
  --maximum-passages 100000 \
  --embedding-batch-size 32 --query-batch-size 8 --cpu-threads 4 \
  --shard-rows 4096 --passage-block-size 256 --phrase-batch-size 32 \
  --part-rows 1000 \
  --report /data/reports/shard-pilot-1500-v4-workflow.json --json
```

The `env -u` operation removes the legacy canonical-JSONL override inside the
container so the mounted resource policy supplies that bound. The scratch
setting keeps large temporary artifacts off Compose's small `/tmp` tmpfs.

Watch this attempt's progress:

```bash
WV_CID=wikivector-a10-shard-pilot-1500-v4
docker logs --follow --tail 100 "$WV_CID"
```

In another host terminal, inspect state or current resource use:

```bash
WV_CID=wikivector-a10-shard-pilot-1500-v4
docker inspect --format '{{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}' "$WV_CID"
docker stats --no-stream "$WV_CID"
```

For success, the final state must be `exited` with `exit=0`, and the result must
report `completion: complete`, 1,500 documents and the expected passage count
(28,679 for the unchanged measured source/parser/chunking configuration). The
five optional validation outcomes will be skipped under the supplied profile.
Keep the final source release, saved query vectors, selection manifest and
configuration together as the comparison corpus.

## Perform the complete audit later without re-encoding

Once v4 completes, use the CPU tool container to audit its saved artifacts and
recompute membership. `workflow replay` always performs the deep input and
export checks; the policy recorded by the original run does not disable them.

```bash
export WV_RESOURCE_LIMITS_HOST_PATH="$HOME/wikivector-runs/shard-pilot-1500-v3/config.yaml"

bash scripts/compose.sh a10 run --rm --no-deps -T \
  -e TMPDIR=/data/state/shard-pilot-1500-v4-tmp \
  tool env -u WV_MAX_CANONICAL_JSONL_BYTES \
  wikivector workflow replay \
  --manifest /data/artifacts/phase5/shard-pilot-1500-v4/workflow.json \
  --report /data/reports/shard-pilot-1500-v4-audit.json --json
```

This writes a separate audit report rather than changing the immutable original
manifest. A successful replay establishes agreement over the saved vectors and
source occurrences. It deliberately incurs the full CPU verification work, so
schedule it separately from the first experimental result if necessary.

## Use the result for the RAG versus fine-tuning comparison

Pin one completed source release and selected passage set for each comparison
condition. Retain its source revision links, query phrases and thresholds,
actual saved query vectors, passage vectors, tokenizer/model commits, and
selection manifest. Using the same corpus and saved retrieval representation
across conditions prevents a validation-profile change from silently becoming
a corpus or retrieval change.

These controls make it practical to obtain and reuse that experimental input.
They do not implement QLoRA training, question generation, evaluation splits or
answer-quality measurements. Record those experimental choices separately,
and retain the validation policy and later audit report alongside each result.
