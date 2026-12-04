# Phase 7: catalog and durable workers

Version **0.8.0** adds a PostgreSQL catalog and recoverable selection workers to
the validated Phase 6 code. **`main` is the authoritative branch through Phase 7.**
Phases 4–7 are merged with their histories preserved, including the XML mutation
correction. `phase/07-catalog-workers` is a historical implementation branch;
there is no phase tarball to overlay.

The catalog holds immutable release and policy records, job inputs, leases,
artifact references and accepted completions. Passage bodies, source revisions,
query vectors and result parts remain in the existing canonical artifact stores.
Selection still uses the authoritative CPU implementation and its existing
numerical rule. A worker never downloads or loads an encoder.

See [catalog and job contracts](CATALOG_AND_JOBS.md) for transaction semantics,
[validation evidence](PHASE7_VALIDATION.md) for observed results, and the
[reviewed examples](../examples/phase7/catalog.json) for the frozen v1 schemas.

## 1. Update and build on the A10

Run the commands in this guide **on the A10 host, from the repository checkout**.
The Make targets invoke the containers for you. Keep your existing private
`deploy/a10.env`, artifact directory, model cache and PostgreSQL data.

With your local changes committed or otherwise preserved, update `main`:

```bash
git status --short
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

The same checkout/update sequence applies when returning from a phase branch.
Preserve your local changes before switching; no phase branches need to be recreated.

Rebuilding uses the image tag already configured in your private environment
file; the installed package version becomes 0.8.0. Reinitializing the data paths
is unnecessary. The dependency lock, pinned Python/PostgreSQL images, model
commits and earlier record schemas are unchanged.

`make check` runs Ruff, formatting, strict mypy, the fixture/example gates,
offline unit tests and CPU diagnostics. It uses the network-disabled `tool`
container without PostgreSQL, Qdrant, a GPU or cached model weights.

## 2. Start PostgreSQL and migrate explicitly

```bash
make WV_TARGET=a10 catalog-up
make WV_TARGET=a10 catalog-migrate
make WV_TARGET=a10 catalog-check
make WV_TARGET=a10 catalog-test
```

`catalog-up` starts only PostgreSQL and waits for readiness. `catalog-migrate`
is the sole operator migration command. It applies the packaged SQL transaction
under a migration lock and records its version and checksum. Repeating the
command checks and reuses the same migration. Neither normal workers nor
validation scripts migrate on startup.

`catalog-check` must report `compatible: true` and schema version 1. A missing,
newer or checksum-incompatible schema makes startup fail before a worker claims
work. The default application schema is `wikivector`; use
`CATALOG_SCHEMA=another_name` consistently when selecting a different schema.

`catalog-test` exercises **real PostgreSQL** with isolated test schemas. It
includes competing claims, expiry, fencing, commit rollback, lost commit
acknowledgements, immutable job pins, CLI execution and actual process kills.
Tests explicitly migrate their own temporary schemas and remove only those
schemas. The wrapper fails if any selected test skips; an unavailable service
cannot produce a successful live-service gate.

The shared image now has three relevant execution contexts:

| Container | Network and purpose |
|---|---|
| `tool` | No network; offline checks, ordinary CPU doctor and saved-vector work that needs no catalog |
| `tool-catalog` | Private catalog network; migrations, submissions, live tests, verification and one-shot workers |
| `worker` | Private catalog network; persistent CPU worker, using the same application image |

PostgreSQL is not exposed on a host port. Qdrant and an HTTP server are not
required. `wikivector doctor --device cpu` retains its independent CPU behavior.

## 3. Run the small controlled-vector demonstration

Each queue schema and namespace must have one logical source/result store pair.
The demo uses isolated directories, so it also uses its own explicitly migrated
schema. This prevents an ordinary background worker from claiming its jobs.
The following helper prints the deterministic schema name without starting a
container or changing PostgreSQL:

```bash
WV_DEMO_SCHEMA=$(make -s WV_TARGET=a10 jobs-demo-schema JOBS_RUN_NAME=phase7-review1)
make WV_TARGET=a10 catalog-migrate CATALOG_SCHEMA="$WV_DEMO_SCHEMA"
make WV_TARGET=a10 jobs-demo JOBS_RUN_NAME=phase7-review1
```

The demo publishes six manually specified vectors, submits a pinned query,
runs a worker, verifies the complete exported result, and checks the handwritten
two-member oracle. Repeating `jobs-demo` with the same run name and schema must
reuse its accepted job and immutable output bytes. These vectors test arithmetic,
provenance and recovery plumbing; they do not measure semantic retrieval quality.

`JOBS_DEMO_SCHEMA` can override the derived name. If you set it, use that exact
name for the explicit migration and the demo. Keep it separate from ordinary
worker schemas and from runs with different stores.

## 4. Qualify interruption recovery with the real fixture

Use the saved, successful Phase 5 workflow created with the actual E5 encoder.
The default is `phase5-review1`. Confirm that it still replays:

```bash
make WV_TARGET=a10 smoke-replay SMOKE_RUN_NAME=phase5-review1
```

Then qualify recovery in another isolated queue and artifact directory:

```bash
WV_RECOVERY_SCHEMA=$(make -s WV_TARGET=a10 jobs-recovery-schema JOBS_RECOVERY_RUN_NAME=phase7-recovery1)
make WV_TARGET=a10 catalog-migrate CATALOG_SCHEMA="$WV_RECOVERY_SCHEMA"
make WV_TARGET=a10 jobs-recovery-check \
  JOBS_RECOVERY_RUN_NAME=phase7-recovery1 \
  JOBS_WORKFLOW_RUN_NAME=phase5-review1
make WV_TARGET=a10 image-info
```

The harness verifies and copies the source release graph and exact saved query
coordinates into its isolated stores. It never modifies the original Phase 5
workflow. It rejects the fake encoder for this public qualification command.

It establishes a baseline and then starts actual child worker processes, waits
for each named boundary, sends `SIGKILL`, and confirms termination. The three
boundaries are:

1. Before result output exists.
2. After durable output exists but before PostgreSQL accepts completion.
3. After PostgreSQL accepts completion but before the client receives the result.

After confirming a killed child, the harness expires only that child's test
lease using database time. It does not wait for long wall-clock sleeps. A fresh
worker reclaims incomplete work with a larger fencing token. An already committed
job remains completed and is not claimed again.

The report requires exact baseline membership and source occurrences, correct
export checksums and scan coverage, one accepted completion per job, and unchanged
durable bytes when an existing candidate is reused. A separate injected `ENOSPC`
case must remain paused and incomplete with zero accepted completions, then resume
to the baseline. No query re-encoding or corpus re-encoding occurs during recovery.

Use a **new recovery run name** for another full fault campaign. The harness
refuses to silently recycle an already used campaign; derive and explicitly
migrate its corresponding schema again. `JOBS_RECOVERY_SCHEMA` is an optional
explicit override subject to the same store-binding rule.

If the Phase 5 workflow is missing, create it using the existing Phase 5
`smoke-fetch`, `model-fetch` and `smoke-cli` steps as needed. Those downloads and
GPU execution remain separate from Phase 7 worker testing.

## 5. Submit an ordinary job and run the worker

The following example uses the normal `wikivector` schema and canonical job
stores. It imports an existing workflow's verified corpus and saved query,
registers an immutable catalog release, and submits the selection idempotently:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool-catalog \
  wikivector jobs submit-workflow \
  --config /app/configs/a10.yaml \
  --schema wikivector \
  --workflow-root /data/artifacts/phase5/phase5-review1 \
  --source-store /data/artifacts/catalog/corpus \
  --result-store /data/artifacts/catalog/jobs \
  --namespace dev \
  --idempotency-key phase7-first-selection \
  --json --report /data/reports/phase7-first-submission.json

make WV_TARGET=a10 jobs-worker-once
```

The submission response contains `job.job_id`. Retrying the same idempotency key
and request returns the original job. Reusing the key with changed input,
options or selector raises a conflict. A new scientific selection gets a new
key; a retry of the same selection keeps its original key.

`jobs-worker-once` claims at most one eligible `dev` job and exits. `idle` is a
successful no-work result. Its Make defaults allow 100,000 corpus rows, a
30-second lease and a 5-second heartbeat; the CLI has explicit configurable
budgets. Capacity exhaustion pauses a job rather than marking partial output
complete.

For continuous background processing:

```bash
make WV_TARGET=a10 workers-up
bash scripts/compose.sh a10 logs --tail=100 worker
make WV_TARGET=a10 workers-down
```

Workers generate unique IDs automatically. They check schema compatibility at
startup, claim in a short transaction, then read/compute/publish outside it while
heartbeating. Graceful shutdown stops after the current job; a forced process
termination leaves its incomplete lease available for later reclaim. Starting
multiple workers does not change acceptance or selection semantics.

Set `JOBS_NAMESPACE=prod` and separate canonical source/result roots when
deploying production work. For example, pass the same `JOBS_SOURCE_STORE`,
`JOBS_RESULT_STORE`, `JOBS_NAMESPACE` and `CATALOG_SCHEMA` to every worker for that
queue. Absolute mount paths may differ across machines only when they refer to
the same logical artifacts. SQL does not currently infer or enforce mount identity.

To inspect and verify a particular job, substitute its ID for the placeholder:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool-catalog \
  wikivector jobs status --schema wikivector \
  --job-id 'selection-job:v1:REPLACE_WITH_RETURNED_HASH' --json

bash scripts/compose.sh a10 run --rm --no-deps tool-catalog \
  wikivector jobs verify --schema wikivector \
  --job-id 'selection-job:v1:REPLACE_WITH_RETURNED_HASH' \
  --source-store /data/artifacts/catalog/corpus \
  --result-store /data/artifacts/catalog/jobs --json
```

Verification rechecks immutable inputs and exports and replays authoritative
selection from saved vectors. A candidate file without an accepted catalog
completion remains incomplete. Inspect `job.output.completion.export.manifest`
for JSONL/Parquet part references and `job.output.artifact` for the final job
completion record.

`jobs cancel --job-id ID` revokes a running or queued job without accepting output.
`jobs resume --job-id ID` returns cancelled, paused or failed work to the queue
with the original query vectors, resolved policies and release pins. Supply the
same `--schema` used at submission. Restore capacity or fix the diagnosed problem
before resuming; changing the pinned request requires a new job.

For already saved query vectors, `jobs prepare-query` validates and publishes
the exact NPY/specification/phrase mapping without database access. Use
`jobs submit-vectors --help` to submit those files against an immutable release
ID or an active label. Active labels resolve once, inside submission; moving a
label cannot alter an existing job's corpus.

## Host paths, reports and persistence

The wrappers print actual host paths. `/data/...` is a **container path**:

| Container path | Host equivalent |
|---|---|
| `/data/artifacts/catalog/corpus/` | `<WV_ARTIFACT_HOST_PATH>/catalog/corpus/` |
| `/data/artifacts/catalog/jobs/` | `<WV_ARTIFACT_HOST_PATH>/catalog/jobs/` |
| `/data/artifacts/phase7/demo/<run>/` | `<WV_ARTIFACT_HOST_PATH>/phase7/demo/<run>/` |
| `/data/artifacts/phase7/recovery/<run>/` | `<WV_ARTIFACT_HOST_PATH>/phase7/recovery/<run>/` |
| `/data/reports/` | `<WV_REPORT_HOST_PATH>/` |
| PostgreSQL `/var/lib/postgresql/data/` | `<WV_STATE_HOST_PATH>/postgres/` |

Typical reports are `catalog-migrate.json`, `catalog-check.json`,
`catalog-tests.xml`, `catalog-tests-summary.json`, `jobs-phase7-review1-demo.json`,
`jobs-phase7-recovery1-recovery.json`, `jobs-worker-once.json` and `image.json`.
Migration/check reports describe the most recently requested schema; keep a copy
with your run evidence if you want each separately. Canonical artifacts are
immutable; reports live outside their stores and may be refreshed.

`catalog-down` stops PostgreSQL without deleting its data. Container restart
persistence is distinct from instance replacement: the default PostgreSQL state
directory is on the configured state disk. Preserve PostgreSQL using a verified
database backup/restore process, alongside the canonical artifact store. Moving
artifacts between Lambda regions alone does not carry jobs, active pointers or
accepted completion rows. Do not copy a running PostgreSQL data directory as if
it were an immutable artifact release.

The existing Phase 3 qualification still governs the actual artifact filesystem.
This phase demonstrates worker-process interruption while PostgreSQL and storage
remain available; it does not claim host power-loss, database failover or
cross-region disaster recovery. Full-corpus streaming selection, an HTTP API,
Qdrant serving and GPU scoring remain subsequent work.
