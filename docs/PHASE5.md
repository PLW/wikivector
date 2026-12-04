# Phase 5: complete the real encoder workflow

Phase 5 introduced the real encoder workflow in version **0.6.0**, connecting the
verified source, passage, storage and selection boundaries to the pinned E5 model.
**Current development and deployment use `main`, consolidated through Phase 7
at version 0.8.0.** The default A10 workflow encodes
passages on CUDA, encodes queries on CPU, and selects with the authoritative
Phase 4 CPU rule. No database, Qdrant collection or HTTP server is required.

This remains a bounded JSONL pilot. The smoke set contains 24 articles. Source
records, prepared passages, vectors and selection results are retained in memory
within declared limits; this command is not the future full-Wikipedia streaming
ingestion system.

## 1. Update and build on the A10 host

Run these commands **on the A10 host**, from the checkout. The wrappers enter the
appropriate container and print the corresponding host output paths.

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 gpu-doctor
```

Preserve intentional local edits before switching when Git reports a conflict.
The historical `phase/05-real-encoder` branch was developed from Phase 4 commit
`b267549cecf10dd614bd77379a72320165eb6b77`. Phases 4–7 are merged into `main`
with their commit ancestry preserved.
Use Git updates, without overlaying another tarball.

Existing `deploy/a10.env` settings remain in place. An existing image tag may
still say `phase4`; `dev-build` rebuilds the configured tag with the new package.
Image identity is recorded from the actual image ID and source/lock labels.
Current fresh environments default to `wikivector:phase7`. The dependency lock is
unchanged.

`make check` runs the packaged offline CPU tests, Ruff, strict typing, original
fixtures, the example/schema gates through Phase 7 and the weight-free model
runtime check. It needs no model weights, tokenizer download, GPU or service.
`gpu-doctor` independently checks the host/container NVIDIA path.

## 2. Prepare the model cache explicitly

```bash
make WV_TARGET=a10 model-runtime-check
make WV_TARGET=a10 model-fetch
make WV_TARGET=a10 model-check
make WV_TARGET=a10 model-gpu-check
```

`model-fetch` requests only six files from `intfloat/e5-base-v2` at commit
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`: five tokenizer/configuration files and
`model.safetensors`. It records size and SHA-256 for every file, and creates both
the model and tokenizer receipts. A Hugging Face cache hit reuses existing assets.

`model-runtime-check` verifies the explicit Torch cache, imports the actual model
classes and performs a basic CPU operation. It writes
`<WV_REPORT_HOST_PATH>/model-runtime.json`. It requires no cached model, download,
GPU or service. `model-check` and `model-gpu-check` also run this startup check
before invoking their cached-model tests, so a runtime failure is reported once.

The tests run with networking disabled and pytest sockets blocked. An explicitly
selected model gate fails if its cache is absent or invalid; it does not download
weights or quietly skip the gate. The CPU and CUDA tests compare independently
executed coordinates within the encoder contract's stated tolerances.

For existing complete assets that only need the new matching receipts, run this
**host command**, which invokes the packaged tool container:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  python scripts/fetch_model.py --record-cached
```

Recording an existing cache establishes integrity relative to those local bytes.
The receipts are not signatures proving the origin of manually copied files.
Ordinary `--verify-only` checks never rewrite receipts.

### Runtime cache and numeric user IDs

An older Phase 5 image can fail with:

```text
KeyError: 'getpwuid(): uid not found: 1000'
```

The container deliberately runs with the host user's numeric UID/GID for bind
mount ownership. It need not contain a matching username in `/etc/passwd`.
Pinned Torch initializes a runtime cache during model-class import and, without
an explicit directory, tries to derive its path from that missing username.
A later import retry in the same Python process can then report
`Artifact of type=precompile already registered in mega-cache artifact factory`.
This is partially initialized in-process Torch state; restart the process after
fixing the runtime configuration.

The image and shared Compose environment now set
`TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor`. Update `main`, rebuild,
and retry on the host:

```bash
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 model-runtime-check
make WV_TARGET=a10 model-check
make WV_TARGET=a10 model-gpu-check
make WV_TARGET=a10 image-info
```

Each Make target starts a fresh container process. Existing verified model and
tokenizer files remain usable; this correction does not require another fetch.
For direct Docker use, the rebuilt image provides the same runtime-cache default.
A host-shell export alone does not change the environment of an existing image
or override Compose's declared container environment.

### Named volume and host persistence

Every application service mounts the same named `model-cache` volume at
`/data/cache/huggingface`. It uses Docker's local driver with a bind to the existing
`<WV_CACHE_HOST_PATH>/huggingface` directory. Previously downloaded bytes remain
where they were; no migration or root-owned copy is required. The wrapper creates
the subdirectory as the calling user when starting an application container.

The default volume names are `wikivector-a10_model-cache` and
`wikivector-h100_model-cache`. They are local to their Docker hosts. For an H100 in
another region, copy or explicitly fetch the same pinned cache on that host.
Canonical workflow artifacts stay under the separately configured artifact root;
the model cache and artifact cache remain disposable instance storage.

## 3. Prepare the 24-article source corpus explicitly

```bash
make WV_TARGET=a10 smoke-fetch
```

The reviewed pins are in `configs/phase5-smoke-sources.json`. They cover eight
primary AI topics, thirteen supporting topics and three unrelated controls.
Examples include generative AI, transformers, large language models, attention,
BERT, retrieval-augmented generation, GANs, diffusion models, embeddings,
tokenization, backpropagation, gradient descent, linear algebra and vector spaces.
Harbor, Sourdough and Photosynthesis supply controls.

The downloader requests exact revision IDs. It checks page/revision identity,
timestamp, complete main-slot UTF-8 size and SHA-256. It retains the reviewed title
if a page later moves, and rejects inaccessible or suppressed content. Every
source row retains the exact revision URL, contributor attribution, license and
history URL. The original wikitext is preserved without adding a newline.

Preparation publishes `source.jsonl`, `source-snapshot.json` and
`source-manifest.json`, followed by `fetch-receipt.json` last. A complete existing
corpus is verified and reused without contacting Wikipedia. Retries never replace
conflicting committed bytes. Ordinary tests use synthetic responses; they do not
run this network operation.

The five phrases and explicit thresholds are in `configs/phase5-smoke-query.json`.
Their initial `0.82` thresholds are illustrative smoke settings. They are not
probabilities or a calibrated high-recall operating point.

## 4. Run the complete GPU workflow

```bash
make WV_TARGET=a10 smoke-cli SMOKE_RUN_NAME=phase5-review1
make WV_TARGET=a10 image-info
```

The wrapper first verifies the source corpus and model cache offline. The run then:

1. Verifies every source record and constructs traceable canonical passages with
   the shared pinned tokenizer and input builder.
2. Loads one E5 model for CPU queries and one for CUDA passages. Each instance
   stays loaded across its batches. Stable length bucketing restores original
   input order before publication.
3. Publishes the source, canonical documents, passage records, aligned row
   mappings, float32 NPY shards, stage receipt and verified storage release.
4. Saves the query plan, bound/resolved query, exact rendered query inputs,
   ordered phrase IDs and float32 query vectors.
5. Selects from the **published** release and **saved** query vectors, using the
   exhaustive CPU selector with no top-k or per-document cap.
6. Publishes and verifies JSONL and Parquet exports, including body text, exact
   revision links, every qualifying phrase and the strongest qualifying match.
7. Repeats selection with different blocking and checks identical members and
   phrase evidence before publishing `workflow.json` last.

The wrapper then launches a separate CPU container for another saved-vector
replay and export. This path needs no model/tokenizer cache and imports no model.

Defaults are passage encoder batch 32, query batch 8, shard size 65,536,
selection block 256, phrase batch 32, and export part size 1,000. The smoke wrapper
requires 20–50 source articles. For a smaller CUDA batch or more partitions:

```bash
make WV_TARGET=a10 smoke-cli \
  SMOKE_RUN_NAME=phase5-review2 \
  EMBEDDING_BATCH_SIZE=16 \
  QUERY_BATCH_SIZE=8 \
  SHARD_ROWS=512 \
  PASSAGE_BLOCK_SIZE=128 \
  PHRASE_BATCH_SIZE=2 \
  EXPORT_PART_ROWS=250
```

The CLI also accepts explicit input, chunking and parser policies, resource
bounds, and `--cpu-threads`. Its help is available from the host:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool wikivector workflow run --help
```

`SMOKE_PASSAGE_DEVICE=cpu` runs the same pipeline on CPU. Its report records that
device. Actual A10 CUDA model tests and the default CUDA smoke remain the hardware
acceptance gate. GPU scoring is a separate future qualification.

## 5. Locate and inspect results

`/data/...` paths exist **inside the container**. On the host, use the artifact and
report roots from `deploy/a10.env`; the shell wrappers print the actual paths.

| Output | Container | Host |
|---|---|---|
| Source corpus | `/data/artifacts/phase5/sources/smoke-v1/` | `<WV_ARTIFACT_HOST_PATH>/phase5/sources/smoke-v1/` |
| Complete run | `/data/artifacts/phase5/phase5-review1/` | `<WV_ARTIFACT_HOST_PATH>/phase5/phase5-review1/` |
| Final completion record | Run directory's `workflow.json` | Same relative path under the host run |
| Independent replay export | `/data/artifacts/phase5/phase5-review1-replay/` | `<WV_ARTIFACT_HOST_PATH>/phase5/phase5-review1-replay/` |
| Run report | `/data/reports/smoke-phase5-review1.json` | `<WV_REPORT_HOST_PATH>/smoke-phase5-review1.json` |
| Replay report | `/data/reports/smoke-phase5-review1-replay.json` | `<WV_REPORT_HOST_PATH>/smoke-phase5-review1-replay.json` |

For the previously used artifact root, the host run would be:

```text
/home/ubuntu/wikivector-data/a10/artifacts/phase5/phase5-review1/
```

The run has this logical inventory:

| Relative location | Contents |
|---|---|
| `workflow.json` | Content-identified completion manifest; all stages verified |
| `configuration.json` and policy files | Full source, embedding, chunking, query and execution configuration |
| `source/source.jsonl` | Original source revisions, text and attribution |
| `store/` | Immutable source/document/passage/vector artifacts and release |
| `query.json`, `resolved-query.json` | Phrase IDs, texts, thresholds, filters and exact embedding space |
| `rendered-queries.json` | Full formatted strings, exact input IDs and token counts |
| `query-vectors.npy`, `query-vector-ids.json` | Saved query coordinates and ordered phrase binding |
| `selection/` | Verified JSONL/Parquet parts and final selection manifest |
| `model-cache.json` | Actual pinned model/tokenizer checksums used for inference |
| `passage-execution.json`, `query-execution.json` | Actual device, versions, batches, numeric policy and row accounting |
| `environment.json` | Package/Python/platform versions and available image/source/lock identity |
| `commands.json` | Argument vectors for regeneration and model-free replay |

To inspect a small page, use the selection manifest key printed in the run report:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector selection page \
  --output /data/artifacts/phase5/phase5-review1/selection \
  --manifest-key manifests/REPLACE_WITH_REPORTED_HASH.json \
  --limit 3 --json
```

Each member contains `passage.text`, source occurrences with revision URLs,
`matches` with phrase IDs/scores/thresholds, and `best_phrase_id`/`best_score`.
The complete source run preserves parsing quality flags and original wikitext.
Unsupported templates are still explicitly audited raw fallbacks, as in Phase 2.

## 6. Replay and regenerate

```bash
make WV_TARGET=a10 smoke-replay SMOKE_RUN_NAME=phase5-review1
```

Replay checks all referenced bytes, the source release and complete export,
reconstructs the selection input, recomputes exhaustive membership, and requires
the same selection ID, member digest, rows and phrase evidence. Changing replay
blocking or export part size does not change the logical member set.

The recorded regeneration command runs from the completed workflow directory.
Replace the explicit `NEW_RUN_ROOT` and `PINNED_MODEL_CACHE` placeholders with
separate output/cache paths. Its source and policy files are already present in
the run. Regeneration performs model inference again; independent hardware may
produce slightly different coordinates. Exact replay uses the saved coordinates.

An identical completed `workflow run` verifies and reuses the existing output.
An incomplete directory has no `workflow.json`; retain it for inspection and use
a new run name for a retry. Successfully published intermediate objects are not
misrepresented as a completed workflow.

## 7. Evidence and promotion

Keep the CPU/CUDA model XML reports, smoke and replay JSON reports, final workflow
manifest, immutable run tree, GPU preflight and image report. The normal CI gate
remains model-free. The manually dispatched `wikivector-cached-model` workflow
separates model fetch from offline CPU integration and optionally runs the full
CPU smoke after explicit source fetch.

On H100, build the same commit and lock under `WV_TARGET=h100`, prepare the pinned
cache and source corpus, then run the model/GPU/smoke checks with that target.
Mutable artifact namespaces remain separate. Published immutable artifacts can
be copied with their logical keys and checked independently. The actual mounted
filesystem's publication qualification remains the Phase 3 storage gate.

See [ENCODER.md](ENCODER.md), [SELECTION.md](SELECTION.md) and
[PHASE5_VALIDATION.md](PHASE5_VALIDATION.md) for the numerical contracts and observed
validation evidence.
