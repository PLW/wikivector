# WikiVector — Phases 0 through 8

A Bash-driven environment for developing the Wikipedia passage store on Lambda
A10 and promoting the same software to Lambda H100. Phase 0 supplies packaging,
configuration, infrastructure, fixtures, diagnostics and tests. Phase 1 adds
strict v1 records, stable identities, query validation, shared metadata filters
and source/encoder/artifact protocols. Phase 2 adds traceable wikitext parsing,
tokenizer-aware passage construction, a verified JSONL source adapter, and an
offline passage-build command. Phase 3 adds immutable POSIX publication, aligned
Parquet/NPY shards, stage receipts, verified releases and a bounded SSD cache.
Phase 4 adds an independent selection oracle, exhaustive blocked CPU selection,
explicit numerical boundaries, complete source occurrences, and verified
JSONL/Parquet exports. Phase 5 adds the pinned E5 encoder, CPU queries, CUDA passage
execution, a complete source-to-selection CLI, and exact replay from saved
vectors. Phase 6 adds pinned XML dump inventories, bounded sequential ingestion,
explicit source outcomes, durable batch journals and recovery after interruption.
Phase 7 adds explicit PostgreSQL catalog migrations, immutable release and policy
records, pinned selection jobs, lease-fenced workers and verified crash recovery.
Phase 8 adds release-specific Qdrant collections, CPU query encoding, a bounded
FastAPI service, durable HTTP selection submission, and committed-file results
and exports. Parallel ingestion, full-corpus selection at scale and GPU selection
remain later work.

## Authoritative checkout and Phase 8

`main` is the consolidated authoritative repository through Phase 8, at
**version 0.9.0**. The historical implementation branch is
**`phase/08-qdrant-http`**; phase tarballs are not needed.

[Extracting an article pilot from one compressed shard](docs/SINGLE_SHARD.md)
provides concrete A10 commands for a deterministic 500-article source, readable
canonical text, passage review and optional encoding/service activation.

[Resource budgets and recovery](docs/RESOURCE_LIMITS.md) explains the shared
`configs/resource-limits.yaml`, the distinction between configuration and data
metadata, and the pre-encoding row-mapping gate. [Capacity planning](docs/CAPACITY_PLANNING.md)
provides measured projections and an offline estimator for 10,000–20,000
articles and 200,000–400,000 passages.

[Validation profiles for comparison experiments](docs/VALIDATION_PROFILES.md)
documents the configurable CPU verification passes, the A10 experiment profile,
stage progress logs, and a fresh 1,500-article run followed by an optional later
full audit using saved vectors.

[The modern AI campaign runbook](docs/MODERN_AI_RUNBOOK.md) gives the executable
steps for inventorying the 19 local compressed shards, preparing queries, scoring
the saved pilot, running a bounded GPU probe, resuming ingestion, and publishing
versioned selections. `bash scripts/modern_ai_runbook.sh help` lists every step;
`--dry-run` prints its exact commands without executing them. The
[query specification](docs/MODERN_AI_QUERY_SPEC.md) defines 40 independent texts
in seven reporting groups. Cutoffs are supplied explicitly after review.

[The grounded QA and QLoRA/BM25 runbook](docs/LECTURE_QA_RUNBOOK.md) starts from
frozen selected passages, generates a bounded GPT-6 Pro QA bank, and compares
base GPT-OSS-120B, BM25 retrieval, and configurable low-rank adapters. It includes
an isolated H100 qualification recipe, a dev-only architecture/retrieval matrix,
locked test evaluation and blinded human review. The training recipe must pass
its GPU smoke and adapter reload checks on the actual H100.

[The Phase 8 guide](docs/PHASE8.md) contains the complete A10 update, migration,
bootstrap, smoke, API and rollback instructions. [Validation](docs/PHASE8_VALIDATION.md)
separates measured results from the A10-host gate, and [ANN qualification](docs/PHASE8_ANN.md)
keeps approximate-search measurements separate from exhaustive correctness.

Run on the **A10 host, inside the repository checkout**, with local edits already
preserved:

```bash
git status --short --branch
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 workers-down
make WV_TARGET=a10 http-services-up
make WV_TARGET=a10 catalog-migrate
make WV_TARGET=a10 catalog-test
make WV_TARGET=a10 http-test
make WV_TARGET=a10 http-bootstrap
make WV_TARGET=a10 smoke-http HTTP_RUN_NAME=phase8-review1
make WV_TARGET=a10 http-up
make WV_TARGET=a10 workers-up
make WV_TARGET=a10 http-status
make WV_TARGET=a10 image-info
```

Use the existing private `deploy/a10.env`, persistent directories, model cache,
and saved `/data/artifacts/phase5/phase5-review1` workflow. A different saved run
can be selected with `HTTP_WORKFLOW_ROOT=/data/artifacts/phase5/YOUR_RUN` on both
`http-bootstrap` and `smoke-http`. These commands do not download weights or
re-encode the corpus. Query inference uses the cached E5 model on CPU.

`http-bootstrap` explicitly migrates, imports, validates and activates through the
CLI before API readiness is required. It safely reuses the preceding migration.
`smoke-http` starts its own temporary loopback API, runs a real HTTP selection and
CLI worker, checks pagination plus JSONL/Parquet reconstruction against saved-vector
CLI replay, and stops its own server. `http-up` starts the persistent API.

The API binds to `127.0.0.1:8000` on the host. `/docs` documents the request schemas;
`/health/live` and `/health/ready` distinguish process liveness from release readiness.
Search responses declare `bounded_ann` and their candidate limits. Exhaustive
selections retain the existing authoritative CPU membership rule and all source
occurrences. Their accepted files remain readable independently of Qdrant.

The SQL migration upgrades schema 1 to 2 without changing migration 1 or existing
release/job records. Restart workers with this version after migration. Preserve
the matching PostgreSQL state and canonical artifacts together. The existing
network-mount publication qualification remains a separate host requirement.

## Phase 7 update: version 0.8.0

Phase 7 is merged into `main`, including the validated Phase 6 source-mutation
correction. Its historical branch is `phase/07-catalog-workers`.
The [Phase 7 guide](docs/PHASE7.md) contains the complete A10 instructions,
submission commands and host/container paths.
[Catalog and job contracts](docs/CATALOG_AND_JOBS.md) explain SQL authority,
release pins, fencing, idempotency and recovery; [the validation record](docs/PHASE7_VALIDATION.md)
separates observed results from the target-host qualification.

Run **on the A10 host, from the checkout**:

```bash
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 catalog-up
make WV_TARGET=a10 catalog-migrate
make WV_TARGET=a10 catalog-check
make WV_TARGET=a10 catalog-test

WV_DEMO_SCHEMA=$(make -s WV_TARGET=a10 jobs-demo-schema JOBS_RUN_NAME=phase7-review1)
make WV_TARGET=a10 catalog-migrate CATALOG_SCHEMA="$WV_DEMO_SCHEMA"
make WV_TARGET=a10 jobs-demo JOBS_RUN_NAME=phase7-review1

WV_RECOVERY_SCHEMA=$(make -s WV_TARGET=a10 jobs-recovery-schema JOBS_RECOVERY_RUN_NAME=phase7-recovery1)
make WV_TARGET=a10 catalog-migrate CATALOG_SCHEMA="$WV_RECOVERY_SCHEMA"
make WV_TARGET=a10 jobs-recovery-check \
  JOBS_RECOVERY_RUN_NAME=phase7-recovery1 \
  JOBS_WORKFLOW_RUN_NAME=phase5-review1
make WV_TARGET=a10 image-info
```

`make check` remains offline and service-independent. `catalog-up` starts only
PostgreSQL; `catalog-migrate` is an explicit operator action. Workers check schema
compatibility at startup and never race to apply migrations. A separate
`tool-catalog` container reaches PostgreSQL over a private network; the existing
`tool` container retains network isolation. Qdrant is unnecessary.

The controlled demo selects the two expected members from six manually specified
vectors. The real recovery gate uses the saved Phase 5 corpus and actual query
vectors, kills worker processes at three publication boundaries, resumes them,
and requires identical membership, complete source evidence and exactly one
accepted completion. It also simulates disk exhaustion and verifies paused,
incomplete work can resume. No encoder is loaded during these worker tests.

Demo and recovery runs have separate schemas because their artifact stores are
isolated. Normal jobs use the `wikivector` schema and default roots
`/data/artifacts/catalog/corpus/` and `/data/artifacts/catalog/jobs/`. The wrappers
print the equivalent host paths and report locations. Use a fresh run name and
its corresponding explicitly migrated schema for each full recovery campaign.

PostgreSQL stores metadata and work state; bodies, vectors and exports stay in
immutable artifacts. A durable candidate becomes accepted only through a guarded
SQL completion transaction. The original dependency lock, source identities,
model pins and numerical selection policy remain unchanged. This phase qualifies
process recovery with available PostgreSQL/storage; preserving both the database
and artifacts across instance loss remains an operational backup requirement.

## Phase 6 update: version 0.7.0

Phase 6 is merged into `main`; its historical branch is `phase/06-dump-recovery`. The
[Phase 6 guide](docs/PHASE6.md) explains source policies, publication/recovery,
bounded memory, genuine dump sampling, and exact host/container paths.
[Phase 6 validation](docs/PHASE6_VALIDATION.md) separates observed CPU evidence
from the A10 CUDA and mounted-storage gate.

Run **on the A10 host, from the checkout**:

```bash
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 dump-fetch
make WV_TARGET=a10 dump-sample-verify
make WV_TARGET=a10 dump-pilot DUMP_RUN_NAME=phase6-review1
make WV_TARGET=a10 dump-verify DUMP_RUN_NAME=phase6-review1
make WV_TARGET=a10 dump-recovery-check DUMP_RUN_NAME=phase6-recovery1
make WV_TARGET=a10 image-info
```

After image construction, only `dump-fetch` enables networking among these
runtime commands; the previously verified E5 cache is reused.
The source set is drawn from actual multistream dump bytes: 600 candidate pages
from six complete compressed stream units across three shards, followed by a
deterministic 64-page pilot and a separate 13-page structural stress set. The
reviewed result accounts for **77 pages: 24 accepted, 41 redirects excluded,
12 other namespaces excluded, no failures, and 244 passages**. This is an
engineering sample, not a measurement of Wikipedia-wide topical recall.

`dump-pilot` uses the existing GPU service. It writes immutable artifacts under
`<WV_ARTIFACT_HOST_PATH>/phase6/store/`, with the final run manifest under
`namespaces/dev/dump-runs/phase6-review1/manifest.json`. Disposable recovery state
uses `<WV_STATE_HOST_PATH>/dump-pipeline/phase6-review1/`. The wrappers print the
actual host paths; `/data/...` paths apply inside containers.

The same command resumes a paused or interrupted run. `dump-recovery-check`
uses its own new output directory, kills an encoder process after a durable batch
receipt but before its checkpoint, resumes in another process, and verifies that
losing all local recovery state does not change committed outputs. PostgreSQL,
Qdrant and an HTTP server are unnecessary. Earlier schemas, model pins, selection
rules and the shared dependency lock remain unchanged.

## Phase 5 update: version 0.6.0

Phase 5 is merged into `main`; its historical branch is `phase/05-real-encoder`. The
[Phase 5 guide](docs/PHASE5.md) covers deployment, cache reuse, output locations,
and regeneration/replay. [The encoder contract](docs/ENCODER.md) defines the
pinned model, complete inputs, pooling, numerical settings and test tolerances.

Run **on the A10 host, from the checkout**:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 gpu-doctor
make WV_TARGET=a10 model-runtime-check
make WV_TARGET=a10 model-fetch
make WV_TARGET=a10 model-check
make WV_TARGET=a10 model-gpu-check
make WV_TARGET=a10 smoke-fetch
make WV_TARGET=a10 smoke-cli SMOKE_RUN_NAME=phase5-review1
make WV_TARGET=a10 image-info
```

`model-fetch` and `smoke-fetch` are the explicit network operations. Tests,
inference, selection and replay run offline without PostgreSQL, Qdrant or an HTTP
server. The named model-cache volume exposes the existing host Hugging Face
directory, preserving previously fetched assets. The shared dependency lock is
unchanged.

`model-runtime-check` imports the actual Torch/Transformers model classes and
checks the writable Torch runtime cache without loading weights. It also runs
inside `make check`, so the shared image's numeric-user runtime is exercised
before cached-model tests. See the [numeric UID recovery steps](docs/PHASE5.md#runtime-cache-and-numeric-user-ids)
if an older image reports `getpwuid(): uid not found`.

The smoke corpus contains **24 complete, revision-pinned Wikipedia articles**
and three unrelated controls within that total. Five explicit query phrases
exercise the entire workflow. `smoke-cli` uses the A10 for passage encoding,
the CPU for query encoding and authoritative selection, then replays stored
vectors under different selection/export batching. The final `workflow.json`
binds the source release, saved query vectors, verified JSONL/Parquet exports,
actual execution reports, checksums, and regeneration commands.

The wrapper prints the actual **host** paths. Container output is
`/data/artifacts/phase5/phase5-review1/`; host output is
`<WV_ARTIFACT_HOST_PATH>/phase5/phase5-review1/`. Replay an existing result without
loading a model using `make WV_TARGET=a10 smoke-replay SMOKE_RUN_NAME=phase5-review1`.
See [Phase 5 validation](docs/PHASE5_VALIDATION.md) for observed results and the
separate A10 CUDA acceptance gate. The smoke thresholds demonstrate workflow
operation; semantic recall and threshold calibration remain separate evaluation.

## Phase 4 update: version 0.5.0

Phase 4 is merged into `main`; its historical branch is `phase/04-selection-correctness`.
The [Phase 4 guide](docs/PHASE4.md) gives the exact host/container commands
and output paths; [the selection contract](docs/SELECTION.md) specifies numerical
boundaries, completeness, provenance, exports and cursors.

Run **on the A10 host, from the checkout**:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 selection-demo SELECTION_RUN_NAME=phase4-review1 PASSAGE_BLOCK_SIZE=2 PHRASE_BATCH_SIZE=1 EXPORT_PART_ROWS=2
make WV_TARGET=a10 selection-demo SELECTION_RUN_NAME=phase4-review2 PASSAGE_BLOCK_SIZE=5 PHRASE_BATCH_SIZE=3 EXPORT_PART_ROWS=3
make WV_TARGET=a10 image-info
```

The seven handwritten cases include empty/all-match selections, exact inclusive
boundaries, different phrase thresholds, and the regression in which only phrase
B qualifies despite phrase A having a higher score. `make check` verifies four
batching choices against the same independent reference and hand expectations.
These commands run offline in the shared image, without a model or service.

Container outputs are `/data/artifacts/phase4/<run>/<case>/`; the wrapper prints
the matching **host** paths and a separate JSON report. Each case has immutable
JSONL and Parquet parts, complete source links, a complete scan ledger, and a
manifest published last. Selection IDs remain stable when only batching or
export partition sizes change. Exports use their own store alongside the Phase 3
store. The original dependency lock and all earlier schemas remain unchanged.

This is an exhaustive arithmetic oracle over the supplied vectors. It retains
bounded pilot inputs and results in RAM; full-Wikipedia streaming and semantic
recall evaluation remain later work. See [the Phase 4 validation record](docs/PHASE4_VALIDATION.md).

## Phase 3 update: version 0.4.0

Phase 3 is merged into `main`; its historical branch is `phase/03-immutable-artifacts`.
The [Phase 3 guide](docs/PHASE3.md) explains the publication protocol, formats,
retry rules, cross-region storage choices and deployment gate. Every command
below runs **on the A10 host, from the checkout**; the wrappers run the shared
container and print the corresponding host output locations.

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 storage-demo
make WV_TARGET=a10 storage-inventory
make WV_TARGET=a10 storage-check
```

`storage-check` requires the actual NFS artifact mount and a separate local cache.
For an `external-copy` working directory or CI, use `storage-check-local`; its
report explicitly does not qualify Lambda network storage. These commands need
no GPU, PostgreSQL, Qdrant, model weights or tokenizer download.

The demo publishes **six handwritten oracle vectors** for the reviewed Phase 2
passages. It exercises storage, row alignment and recovery; it does not generate
semantic embeddings. Repeating it reuses the same accepted stage and release.
Default container output is `/data/artifacts/store/`, corresponding to
`<WV_ARTIFACT_HOST_PATH>/store/` on the host. Reports are separate from immutable
objects; see [the validation record](docs/PHASE3_VALIDATION.md).

## Phase 2 update: version 0.3.0

Phase 2 is the third implementation milestone: **construct traceable passages**.
Use the Git branch/PR for this change; the Phase 1 contracts remain readable and
their golden schemas/examples are unchanged. See the [Phase 2 guide](docs/PHASE2.md)
for the Git update sequence, output contracts, parsing policies and A10/H100 commands.

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 tokenizer-fetch
make WV_TARGET=a10 tokenizer-check
make WV_TARGET=a10 passages-demo RUN_NAME=phase2-review1
```

The first check is offline and needs no tokenizer cache. `tokenizer-fetch` is a
separate, explicit network operation for **five pinned tokenizer/config files**;
it never requests model weights. `tokenizer-check` and `passages-demo` run inside
the same packaged image with network disabled, without a GPU or services.

Passage builds preserve source revisions, raw and canonical Unicode spans,
section paths, complete input token counts, overlap and neighbor links. Default
targets are 384 content tokens, up to 48 overlap tokens, and at most 96 metadata
tokens; admission always rechecks the complete input against the 512-token
capacity. Unsupported templates remain raw with explicit audit flags.

[Phase 2 validation](docs/PHASE2_VALIDATION.md) distinguishes locally observed
results from the Docker/A10/H100 checks that must run on the deployment host.

## Phase 1 update: version 0.2.0

On an already qualified A10, update the source files while retaining the private
`deploy/a10.env` and existing working data. The distribution excludes private
environment files, caches, service data and reports. Then run:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

`make check` now includes the reviewed contract-example gate. For that gate alone:

```bash
make WV_TARGET=a10 contracts-check
```

The existing shared dependency lock, hardware profiles, storage choices and
Compose service layout are retained. No extra database or model download is
required. [Phase 1 guide](docs/PHASE1.md) explains the module/API boundaries,
compatibility decisions, examples and upgrade workflow. See also
[record contracts](docs/CONTRACTS.md), [identities](docs/IDENTITY.md),
[filters](docs/FILTERS.md), and [Phase 1 validation](docs/PHASE1_VALIDATION.md).

## Shared runtime

| Resource | Development | Production |
|---|---|---|
| GPU | NVIDIA A10 PCIe, 24 GiB | NVIDIA H100 PCIe, 80 GiB |
| vCPUs | 30 | 26 |
| System RAM | 200 GiB | 200 GiB |
| Instance SSD | 1.4 TiB | 1 TiB |

These are the supplied planning capacities; preflight records actual resources.
The shared image uses **Linux amd64, Python 3.12.14 and PyTorch 2.11.0+cu128**.
`requirements.lock` pins all Python dependencies and distribution hashes.
`deploy/images.lock.json` pins the Python base, PostgreSQL and Qdrant images by
registry digest. The CUDA wheels supply user-space libraries; NVIDIA Container
Toolkit exposes the host driver to the GPU container. CPU tools use the same
image without a GPU reservation.

## 1. Choose how artifacts persist

The environment supports two explicit storage modes on either A10 or H100:

- **`external-copy`**: compute uses a local SSD working directory. Completed
  artifacts must be copied and verified in an external archive, such as an
  S3-compatible object store or a MacBook/external SSD. Initialization and the
  doctor explicitly report external durability as unverified. This mode does
  not implement or silently perform transfers.
- **`lambda-nfs`**: use an attached Lambda persistent Filesystem. It must be in
  the instance's region/workspace and attached at launch. The initializer
  verifies the actual NFS mount. This remains the default for existing commands.

For A10/H100 instances in different regions, use local working copies with an
external archive. GPU development continues entirely on Linux. The Mac, if
chosen, only stores and transfers completed data. See `docs/STORAGE.md` for
the object-store and Mac relay strategies. Separate mutable working roots for
development and production in either mode.

Required host tools are Bash, Python 3, Make, Docker with Compose, `findmnt` for NFS,
NVIDIA Container Toolkit and a working NVIDIA driver. Lambda documents Docker
and the toolkit as preinstalled. Host Python packages are independent of the
application image. The scripts inspect the host; they do not reinstall drivers,
upgrade the operating system, or provision paid instances.

## 2. A10 quick start

Extract/copy the project onto the instance and enter its root. To use local
working data with an external archive:

```bash
bash scripts/00_host_preflight.sh --target a10

bash scripts/01_init_environment.sh \
  --target a10 \
  --storage-mode external-copy \
  --artifact-root /home/ubuntu/wikivector-data/a10/artifacts

make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 gpu-doctor
```

The equivalent initializer Make target is:

```bash
make WV_TARGET=a10 init STORAGE_MODE=external-copy \
  ARTIFACT_ROOT=/home/ubuntu/wikivector-data/a10/artifacts
```

For an attached Lambda Filesystem, initialize instead with
`--storage-mode lambda-nfs --artifact-root /lambda/nfs/YOUR_FILESYSTEM/wikivector/a10`.
Do not treat successful CPU/GPU tests as proof of an external backup: verify the
archive copy before removing an instance containing valuable new work.

Resolve a failing host check before continuing. Initialization writes
`deploy/a10.env` with mode `0600`, generates the optional database credential
once, and preserves existing settings on matching reruns. Conflicting mode/path
requests fail without modifying existing credentials; changing an existing
environment is a deliberate configuration edit. It also creates the working
directories. Use `--state-root /absolute/ssd/work/a10` to choose an SSD working
root; the default is `.local/a10` in the checkout. Paths must have no spaces or
shell metacharacters. Environment examples document settings; the initializer
creates the real private file.

The image build downloads pinned dependencies, including sizeable CUDA
libraries. **The test run downloads no model weights or Wikipedia files and
starts no databases.** Model and service checks are explicit later commands.

## 3. Scripts and Make targets

| Entry point | Purpose |
|---|---|
| `00_host_preflight.sh` / `make host-check` | Inspect platform, resources, Docker, Compose and NVIDIA driver |
| `01_init_environment.sh` / `make init ARTIFACT_ROOT=...` | Validate storage and create directories/private settings |
| `02_build.sh` / `make dev-build` | Build the shared image from the hashed lock; record image provenance |
| `03_check.sh` / `make check` | Ruff, format verification, strict mypy, fixture verification, offline unit tests and CPU doctor |
| `04_gpu_check.sh` / `make gpu-doctor` | Host GPU report plus actual CUDA allocation, matrix multiplication and synchronization |
| `05_services.sh` / `make services-up` | Optional PostgreSQL/Qdrant startup and readiness |
| `06_model_fetch.sh` / `make model-fetch` | Explicit download of the pinned encoder snapshot |
| `image_info.sh` / `make image-info` | Image ID, available registry digest and source/lock labels |
| `lock.sh` / `make lock` | Maintainer operation: regenerate the lock with uv 0.13.9 |

Make is a thin wrapper; the Bash scripts are directly usable. `make help`
lists individual checks, including `lint`, `typecheck`, `test-unit`,
`fixtures-verify`, `doctor`, `service-doctor` and `services-down`.

Acceptance checks run the **packaged code** in the `tool` container, with
`network_mode: none`, no GPU reservation, disabled Python sockets, and offline
Hugging Face/Transformers settings. The `dev` service mounts source, tests,
scripts and configuration for the edit/test loop using the same image:

```bash
bash scripts/compose.sh a10 run --rm --no-deps dev
```

Rebuild after source changes before packaged acceptance. This prevents a source
mount from hiding stale image contents. Scripts resolve their repository path
from their own location; run Make commands from the repository root.

## 4. Doctor and reports

The installed entry point is `wikivector doctor`, also available as
`python -m wikivector doctor`. Inside the configured application container:

```bash
wikivector doctor --device cpu --json
wikivector doctor --device cuda --json
wikivector doctor --device cpu --services --json
wikivector doctor --device cpu --require-cache --json
```

`--config PATH` selects a YAML configuration; `--output PATH` saves JSON
atomically. Compose normally supplies configuration and data paths.

Basic checks validate configuration, Linux amd64/Python 3.12, package versions,
free space, temporary write/flush/read/delete probes, and availability of the
pinned model's cache files. They do not import Torch, contact services, or fetch
files. The optional CUDA path records the driver, device properties and a
hand-checked FP32 matrix product. It is a device preflight; real encoder
qualification follows in Phase 5. Service checks use PostgreSQL `SELECT 1`
and Qdrant `/readyz`, with bounded timeouts and credentials omitted.

Exit status is **0** for pass or nonblocking warnings, **1** for required-check
failure, and **2** for invalid configuration or report-write failure. Missing
model weights produce an expected Phase 0 warning; `--require-cache` makes that
condition fail. The small free-space minimum is a Phase 0 sanity check, not the
later full-corpus capacity calculation.

Reports are under `<artifact-root>/environment-reports` as their steps run:
`image.json`, `host-gpu.json`, `doctor-cpu.json`, `doctor-gpu.json`, and
`unit-tests.xml`. Optional service checks write `doctor-services.json`.
A local image ID is available before publication; a registry digest is recorded
when present. Source/lock provenance comes from the actual image labels, with
current-checkout identity recorded separately. Commit the intended source in
Git before a qualified build; an archive without Git records `unversioned`.
`SOURCE_MANIFEST.sha256` inventories the tracked deliverable files, excluding itself.

## 5. Offline fixtures and test policy

All three fixture groups are bundled:

- Hand-authored wikitext and intended parsing expectations covering useful and
  unrelated prose, headings, links, Unicode, math, references, tables and an
  unsupported template.
- Four complete revision-pinned Wikipedia articles: **Transformer (deep
  learning)**, **Large language model**, **Vector space** and **Harbor**.
- Hand-constructed vectors, queries, thresholds and independently specified
  memberships, including inclusive boundaries and multi-phrase unions.

`tests/fixtures/manifest.json` records sizes, checksums and provenance.
Wikipedia attribution and source licenses are retained in the fixture README
and `THIRD_PARTY_NOTICES.md`. `tests/fakes.py` supplies deterministic normalized
hash vectors for plumbing; they do not establish semantic retrieval quality.
Phase 0 tests verify these contracts; the future parser and selector are not
pretended to exist.

Registered pytest markers are `integration`, `model`, `gpu`, `fault` and `slow`.
Unknown markers are errors. The default test directory is `tests/unit`; later
suites are explicitly selected. A restoration script can re-download a missing
Wikipedia file by its recorded revision and verifies bytes before publication.
It never advances revision pins. Normal tests only verify bundled data.

## 6. Optional services and model download

These commands are separate from the Phase 0 acceptance gate:

```bash
make WV_TARGET=a10 services-up
make WV_TARGET=a10 service-doctor
make WV_TARGET=a10 services-down

# Explicit network download; never called by the test suite.
make WV_TARGET=a10 model-fetch
```

PostgreSQL and Qdrant publish no host ports. Their working data lives on SSD;
ordinary stop preserves it, but instance termination loses it. Phase 0 does
not yet implement the later backup/checkpoint/restore system, so this service
state is disposable. In `lambda-nfs` mode, canonical artifacts and reports use
the mounted persistent storage. In `external-copy` mode, they remain on the GPU
instance until copied and verified in the external archive.

Model fetching uses the immutable `intfloat/e5-base-v2` commit in
`configs/base.yaml`, retrieves required tokenizer/config/safetensors files,
and writes a content-hash manifest. Verify an existing model cache offline:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  python scripts/fetch_model.py --verify-only
```

No model weights are bundled or needed for the initial tests.

## 7. H100 and CPU CI

H100 uses the same image and lock. Initialize with `--target h100`, the selected
storage mode and a separate artifact working root. At promotion, set `WV_APP_IMAGE` to the qualified
application's registry digest and repeat the GPU and later numerical/recovery/
capacity gates. Extra VRAM does not increase its CPU/RAM/SSD budgets.

The included GitHub Actions workflow builds this same CUDA-capable image on a
Linux runner without a GPU and executes the offline CPU checks. CI uses explicit
scratch storage, labeled `scratch-ci` in reports and disallowed for H100:

```bash
make init-scratch SCRATCH_ROOT=/absolute/temporary/ci/path
make host-check-cpu
make dev-build
make check
```

Allow several GiB for the CUDA libraries even on a CPU runner. Scratch checks do
not qualify persistent storage or GPU execution. `docs/VALIDATION.md` separates
the checks actually completed here from those still requiring Docker/A10.

## Primary references

- [Lambda system environment](https://docs.lambda.com/public-cloud/on-demand/managing-system-environment/)
- [Lambda Filesystems](https://docs.lambda.com/public-cloud/filesystems/)
- [Lambda data persistence](https://docs.lambda.com/public-cloud/importing-exporting-data/)
- [PyTorch installation variants](https://pytorch.org/get-started/previous-versions/)
- [Compose GPU reservations](https://docs.docker.com/compose/how-tos/gpu-support/)
- [pytest markers](https://docs.pytest.org/en/stable/how-to/mark.html)
- [uv compilation](https://docs.astral.sh/uv/pip/compile/)
- [E5 model card](https://huggingface.co/intfloat/e5-base-v2)
