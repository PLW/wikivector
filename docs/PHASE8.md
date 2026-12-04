# Phase 8 — Qdrant and the HTTP service

Version **0.9.0**, branch **`phase/08-qdrant-http`**, based on the consolidated
Phase 0–7 `main`. After this pull request is merged, use `main` for deployment.
Git is the update mechanism; no phase tarball needs to be overlaid.

The shared Linux image contains the CLI, API, worker and CPU tests. The new API
uses the existing corpus artifacts and selection engine. A physical Qdrant
collection belongs to one immutable catalog release; each accepted exhaustive
selection belongs to its saved query vectors and pinned release.

## 1. Update and verify the A10 checkout

These commands run **on the A10 host, from the repository directory**. Preserve
local edits before switching branches. Keep the existing private `deploy/a10.env`
and its persistent data paths.

```bash
git status --short --branch
git fetch origin
git switch phase/08-qdrant-http
git pull --ff-only

make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

`git switch` tracks the uniquely named remote branch automatically when there is
no local branch yet. After merge, replace that branch with `main` and use
`git pull --ff-only origin main`.

`make check` runs Ruff, formatting, strict mypy, all frozen schema/example checks,
offline CPU unit tests, fixture verification, the CPU doctor and encoder-library
import checks. It uses the same installed package and image as the service.
The CPU tool container has `network_mode: none` and no GPU. Pytest blocks TCP
sockets; it permits Unix socketpairs only for asyncio's internal wakeup mechanism
used by in-process ASGI tests. No test fetches a model or starts a database.

## 2. Start dependencies and explicitly migrate

Stop any old Phase 7 workers before upgrading the catalog. Their schema check
deliberately rejects the new ledger; restarting the rebuilt workers comes later.

```bash
make WV_TARGET=a10 workers-down
make WV_TARGET=a10 http-services-up
make WV_TARGET=a10 catalog-migrate
make WV_TARGET=a10 catalog-check
make WV_TARGET=a10 catalog-test
make WV_TARGET=a10 http-test
```

PostgreSQL 16.14 and Qdrant 1.17.0 use pinned images and an internal Compose
network. Neither publishes its database port on the host. Their state directories
remain persistent bind mounts. `http-services-up` probes them directly and does
not contact the API.

The explicit migration command validates every existing migration checksum,
then applies any missing ordered migration. Phase 8 adds
`0002_serving.sql`; `0001_catalog.sql` is byte-for-byte unchanged. A real upgrade
test verifies that a Phase 7 release and active-pointer generation survive.
API and worker startup check compatibility and perform no DDL.

`http-test` runs the real PostgreSQL/Qdrant suites. It fails if any selected test
is skipped or if no tests were collected. It uses isolated temporary schemas
and collection names, and does not change the application active pointer.

## 3. Bootstrap a saved real workflow

The normal input is the completed Phase 5 workflow already produced on the A10:

```text
/data/artifacts/phase5/phase5-review1/workflow.json
```

That is a **container path**. Its host location is beneath the existing
`WV_ARTIFACT_HOST_PATH` from `deploy/a10.env`. It is not necessarily `/data` on the
host. The wrappers print report host paths after each operation.

```bash
make WV_TARGET=a10 http-bootstrap
```

For a differently named workflow:

```bash
make WV_TARGET=a10 http-bootstrap \
  HTTP_WORKFLOW_ROOT=/data/artifacts/phase5/YOUR_RUN
```

The bootstrap script records and executes these commands in order:

1. `wikivector catalog migrate`.
2. `wikivector index import-workflow`: verify/replay the saved workflow, copy its
   reachable immutable artifacts into the canonical catalog stores, register the
   corpus, import Qdrant, validate the complete inventory, and publish its binding.
3. `wikivector index validate`: independently reread and reconcile Qdrant and the
   committed corpus.
4. `wikivector index activate`: repeat full validation, then promote the catalog
   pointer. The prior release and collection remain available.

The first command is intentionally explicit and idempotent even after step 2
above. No bootstrap operation requires a running API. Indexing saved vectors does
not load an encoder or download weights.

Default application settings:

| Setting | A10 default | Meaning |
| --- | --- | --- |
| `CATALOG_SCHEMA` | `wikivector` | One database namespace for these stores |
| `JOBS_NAMESPACE` | `dev` | Mutable job and active-pointer namespace |
| `JOBS_SOURCE_STORE` | `/data/artifacts/catalog/corpus` | Canonical corpus and serving records |
| `JOBS_RESULT_STORE` | `/data/artifacts/catalog/jobs` | Saved query vectors and selection outputs |
| `HTTP_RELEASE_LABEL` | `default` | Active alias used when a request omits `release` |
| `HTTP_CPU_THREADS` | `4` | Torch CPU threads for query execution |
| `HTTP_QUERY_BATCH_SIZE` | `32` | Query encoder batch size |
| `JOBS_MAXIMUM_ROWS` | `100000` | Explicit bounded-pilot corpus capacity |

Keep the schema, namespace and both store arguments identical across bootstrap,
API and workers. Isolated demo stores require an isolated schema because a worker
must be able to resolve every job artifact it can claim. Development and
production use distinct mutable namespaces; immutable source releases may be
shared deliberately.

For an already registered committed corpus, the CLI also offers `index import
--release-id ID`. It accepts an optional `--input-policy` and `--index-spec`.
The reviewed defaults are used otherwise. All index commands accept `--config`,
`--schema`, `--source-store`, `--result-store`, `--maximum-rows`, `--json`, and
`--report` where applicable. Use `wikivector index --help` for the subcommands.

## 4. Run the complete HTTP gate

The real E5 cache populated in Phase 5 must still be present. Only if it is absent,
use the existing explicit `make model-fetch` command before this test.

```bash
make WV_TARGET=a10 smoke-http HTTP_RUN_NAME=phase8-review1
```

Pass the same `HTTP_WORKFLOW_ROOT` override as bootstrap if needed. This command:

- Reuses the saved passage vectors and validates the release/index again.
- Starts an owned temporary Uvicorn server on a loopback port, with one API
  process and a reusable cached E5 **CPU** query encoder.
- Makes actual HTTP requests for liveness, readiness, search and source lookup.
- Checks that the canonical document slice reconstructs its passage and that
  each returned source occurrence has an exact revision URL.
- Submits an exhaustive selection, retries the request with its idempotency key,
  and runs the durable CPU selection worker through the CLI.
- Reads every ordered result page and every JSONL and Parquet export part.
- Verifies export byte counts/checksums and exact reconstruction against
  authoritative CLI replay over the **same saved query and passage vectors**.
- Requires one accepted completion and stops only its own temporary API server.

The smoke report is `/data/reports/http-phase8-review1-smoke.json` in the container.
The wrapper prints its actual host path. It includes release/configuration IDs,
query profile, immutable artifact references, member checksum, page/part counts,
the final completion manifest and replay commands.

Reusing the same run ID and same request reuses the completed job. A changed
request with that ID conflicts rather than replacing the previous selection.
Use a new run ID for an intentionally different query or configuration.

The gate does not run the API on GPU, re-encode the corpus, or qualify a GPU
selector. Bulk passage encoding still uses the separate CUDA workflow. The
exhaustive worker in this phase remains the authoritative CPU implementation.

## 5. Run the persistent API and workers

```bash
make WV_TARGET=a10 http-up
make WV_TARGET=a10 workers-up
make WV_TARGET=a10 http-status
make WV_TARGET=a10 image-info
```

`http-up` starts one Uvicorn process. Four bounded blocking-I/O threads handle
application calls. One separate encoder executor owns a single loaded E5 model,
with at most eight waiting encoding calls and four Torch CPU threads by default.
HTTP admission is bounded too; overload returns HTTP 503 with `Retry-After`.
Neither API nor selection worker receives a GPU device reservation.

The published API address defaults to `127.0.0.1:8000` on the Lambda host:

```bash
curl --fail http://127.0.0.1:8000/health/live
curl --fail http://127.0.0.1:8000/health/ready
```

For remote browser access, forward this loopback port from your own computer:

```bash
ssh -L 8000:127.0.0.1:8000 ubuntu@YOUR_LAMBDA_IP
```

Then open `http://127.0.0.1:8000/docs`. Phase 8 is an internal service with no
authentication layer; the default loopback binding keeps this deployment private.
There is no requirement to make the database or Qdrant externally reachable.

`http-down` stops the API; `workers-down` stops durable selection workers. Data
volumes and prior collections are retained. The API health probe expects 503
until the schema, active binding, query cache/profile and Qdrant collection are
ready. Liveness reports only that the API process can respond.

## 6. HTTP contract

| Method and path | Behavior |
| --- | --- |
| `GET /health/live` | Process liveness; no database/model/index access |
| `GET /health/ready` | Schema, active binding, cached CPU profile, live index checks |
| `POST /v1/search` | Bounded candidate union with authoritative scoring of those candidates |
| `POST /v1/selections` | Durable exhaustive job submission, HTTP 202 |
| `GET /v1/selections/{job_id}` | State, pinned release/query and accepted output if complete |
| `GET /v1/selections/{job_id}/results` | Ordered committed-file pages; `limit`, `cursor` |
| `GET /v1/selections/{job_id}/export` | Manifest and part URLs; `format=jsonl` or `parquet` |
| `GET /v1/selections/{job_id}/export?format=…&part=N` | Verified bytes of a committed part |
| `POST /v1/selections/{job_id}/cancel` | Existing guarded queue cancellation |
| `POST /v1/selections/{job_id}/resume` | Existing guarded queue resumption |
| `GET /v1/passages/{passage_id}` | Passage and every source occurrence |
| `GET /v1/documents/{document_id}` | Canonical text, structure and source audit; accepts canonical-document IDs too |
| `GET /v1/releases/{release_id}` | Immutable corpus, index-validation and query-profile binding |
| `GET /openapi.json` | Generated strict request schemas |

Passage/document lookups accept `?release_id=...`; otherwise they use the server's
configured active label. Search/selection bodies take a strict `QuerySpec` under
`query`, including the complete compatible embedding specification. Each phrase
requires its own ID and explicit threshold or resolvable versioned policy.
Omitted/null `release` means the configured label; explicitly choose either
`{"active_label":"default"}` or `{"release_id":"catalog-release:v1:..."}`.

Search also accepts `candidate_limit_per_phrase` (1–1000; default 100),
`result_limit` (1–1000; default 20), and `hnsw_ef` (16–4096; default 128).
The total requested candidate budget is at most 10,000. Responses declare
`mode: bounded_ann`, `exhaustive: false`, all limits, actual candidate counts,
the scoring rule, qualifying phrase evidence and provenance. A passage returned
for one phrase is scored against **every** phrase in the request. The strongest
qualifying score is reported; a higher score below its own threshold cannot
become the inclusion reason.

Selection submission adds `idempotency_key` and optional existing `JobOptions`.
The database first reserves the original request and resolved release, then the
application encodes outside a transaction and pins the actual query-vector
artifact once. Retries use that saved artifact and release, including after an
active-pointer change or API restart. Changed payloads return 409. A saved-query
retry does not require reloading or re-running the encoder.

Results/exports return 409 until the fenced worker has an accepted completion.
Cursors bind the job, release, export-manifest checksum and ordered passage
position. They never repeat an ANN query. Each page verifies the complete export;
there is no prefix from an incomplete or corrupt output. JSONL and Parquet parts
retain body text, exact revision links, all source occurrences and phrase evidence.
Completed results remain available when Qdrant or the encoder is unavailable.

Requests are limited to 64 KiB of actual body bytes, 256 phrases and 64 filter
clauses. Overlong tokenizer inputs are rejected with instructions to split them;
no phrase is truncated. Invalid inputs/cursors return 422, unknown resources 404,
and unavailable dependencies 503. Unsupported filter fields cannot reach Qdrant.

Reviewed examples live in `examples/phase8/`; their embedding space matches the
pinned real E5 baseline. They can be posted after activating a compatible corpus:

```bash
curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @examples/phase8/search.json http://127.0.0.1:8000/v1/search

curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @examples/phase8/selection.json http://127.0.0.1:8000/v1/selections
```

## 7. Release/index decisions

The canonical float32 NPY arrays, Parquet row mappings, text and manifests remain
authoritative. Qdrant stores cosine vectors plus the supported flat filter fields,
passage/revision/source references and checksums. It does not store corpus bodies.
A deterministic UUID identifies each passage; the complete passage ID remains in
the payload and is validated. Repeated occurrences of one unchanged passage
collapse to one point while retaining all source occurrences.

Qdrant normalizes cosine vectors on upload. The adapter therefore verifies
retrieved coordinates against the normalized canonical float32 vectors using
the named `atol=2e-6, rtol=2e-6` comparison policy. This is an index-integrity check,
not a membership epsilon. Search reranking and exhaustive selection use the
original stored coordinates and `f32-dot-f64-ordered-clamp-gte-v1`.

Import checks existing points before writing, rejects conflicting payloads or
vectors, creates all required typed payload indexes, uses acknowledged idempotent
upserts, waits for index completion, and scrolls the full collection to reconcile
every point. Payload comparison is type-sensitive. An interrupted import can
resume; an invalid index cannot be promoted. Physical collection names use the
full corpus release digest. No import deletes or overwrites a different release.

An immutable `ServingRelease` binds the existing `CatalogRelease`, exact CPU
query-execution profile and complete Qdrant validation receipt. The profile pins
input policy, CPU thread/batch settings, implementation and numerical-library
versions. The runtime must match it. Phase 8 permits one serving binding per
corpus release; reusing that release with different query/index settings is an
explicit conflict, not an in-place retune. Older v1 source, passage, corpus and
job contracts remain unchanged.

Use **`index activate`** for serving promotion. The older generic `catalog
activate` remains available for Phase 7 jobs without an index; pointing it at an
unindexed release makes API readiness fail closed. A prior validated release can
be promoted again through `index activate --release-id PREVIOUS_ID --label default`.
Add `--expected-generation N` for compare-and-set promotion. Existing jobs retain
their pinned release and vectors through either change.

Readiness performs live configuration/index/count checks after loading and
verifying the immutable corpus. Full payload/vector reconciliation is performed
at import and explicit validation/activation. Returned search hits are checked
against canonical payloads and vectors as well.

## 8. Controlled CI gate and larger ANN benchmark

CI has no model weights or GPU. It starts real PostgreSQL and Qdrant, explicitly
migrates a separate demo schema, then runs actual HTTP against the handwritten
six-vector fixture:

```bash
WV_HTTP_SCHEMA=$(make -s WV_TARGET=a10 smoke-http-demo-schema)
make WV_TARGET=a10 catalog-migrate CATALOG_SCHEMA="$WV_HTTP_SCHEMA"
make WV_TARGET=a10 smoke-http-demo HTTP_DEMO_SCHEMA="$WV_HTTP_SCHEMA"
```

The fake encoder lives in `tests/fakes.py` and is loaded only by explicit
`--controlled` smoke mode. It establishes plumbing and arithmetic, not semantic
quality. Controlled source/result stores are separate from normal jobs and must
not use the normal `wikivector` catalog schema.

The independent larger benchmark is:

```bash
make WV_TARGET=a10 ann-benchmark ANN_RUN_NAME=phase8-ann1
```

See [PHASE8_ANN.md](PHASE8_ANN.md) for telemetry proving actual HNSW searches,
saved inputs, pass/fail criteria and retained measurements at two settings.
Tiny correctness collections may use exact scans and cannot qualify ANN recall.
The benchmark is separate from `make check` and HTTP correctness gates.

## 9. H100 deployment and remaining capacity gates

Use the same source commit, dependency lock and image on H100, its existing
`deploy/h100.env`, and `WV_TARGET=h100`. New H100 defaults use `JOBS_NAMESPACE=prod`.
Keep the application and worker arguments aligned if overriding that namespace.
CPU query inference retains the profile declared during import; the H100 GPU is
available to the existing bulk-encoding workflow.

This phase remains the explicitly bounded in-memory pilot: default 100,000 source
rows, configurable up to 1,000,000, with bounded artifact reads and export sizes.
Exceeding a capacity bound fails or pauses incomplete work; it does not silently
truncate an exhaustive selection. Whole-Wikipedia memory/performance qualification,
streaming service readers, authentication, and GPU scoring are separate work.
The actual Lambda mount, host driver and A10/H100 GPU qualification also remain
host-specific gates. Preserve both PostgreSQL state and canonical artifacts for
recovery; a Qdrant collection can be rebuilt from the committed corpus.

## References and evidence

- [Validation record](PHASE8_VALIDATION.md) and machine-readable `phase8_validation.json`.
- [ANN qualification](PHASE8_ANN.md), including primary Qdrant references.
- [Qdrant cosine normalization](https://qdrant.tech/documentation/manage-data/collections/).
- [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/) for startup compatibility checks and shutdown.
- [Phase 7 catalog and fencing contracts](CATALOG_AND_JOBS.md).
