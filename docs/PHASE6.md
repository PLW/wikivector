# Phase 6: dump ingestion and stage recovery

Phase 6 introduced the production input boundary in version **0.7.0** around the
parser, chunker, E5 encoder and immutable artifact store. It accepts one complete current
revision XML document or several such files, including a sequentially read
multistream `.xml.bz2` file. The existing selection implementation and numerical
membership rule are unchanged.

**Current development and deployment use `main`, consolidated through Phase 7
at version 0.8.0.** The Phase 6 workflow and its source-mutation correction are
included there.

The initial scheduler has **one worker**. XML records, staging files and encoder
microbatches have explicit bounds. There is no queue that can accumulate the
whole corpus while the GPU is busy. The run records timings and staging high
water marks so subsequent parallel scheduling can be justified by measurements.

## 1. Update the existing A10 checkout

Run on the **A10 host**, from your repository directory:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

Resolve or preserve intentional local edits if Git reports a conflict. The
historical `phase/06-dump-recovery` branch started from Phase 5 commit
`b11089dee335d1adb982f14bbc965e4f8ca33c27`. Phases 4–7 are merged into `main`
with their commit ancestry preserved. Update through Git; no tarball overlay is
needed.

Keep the existing private `deploy/a10.env` and data. Initialization is unnecessary
on a healthy Phase 5 deployment. Compose adds `/data/state`, bound to the existing
`WV_STATE_HOST_PATH`, for local SQLite recovery indexes. That directory should be
on instance SSD, separate from canonical artifacts. The existing named model
cache and `TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor` remain in place.

Current fresh environments default to image tag `wikivector:phase7`. An existing
private environment may name an earlier phase tag: `dev-build` rebuilds that configured
tag with version 0.8.0. The actual image ID, source revision and package version
establish what ran. The shared dependency lock has not changed.

`make check` runs offline CPU tests, strict markers, Ruff, typing, all earlier
example gates, the new Phase 6 examples, CPU doctor and the weight-free model
runtime check. It requires no model weights, GPU, database or service. A10 GPU
and model preflights from the successful Phase 5 deployment remain prerequisites;
rerun `gpu-doctor` and `model-gpu-check` if the instance, driver or runtime changed.

## 2. Acquire and verify the real dump sample

```bash
make WV_TARGET=a10 dump-fetch DUMP_SOURCE_NAME=sample-v1
make WV_TARGET=a10 dump-sample-verify DUMP_SOURCE_NAME=sample-v1
```

The first command is the explicit network operation. The second verifies retained
bytes, regenerates the sampling decision offline, and runs the actual XML-adapter
integration test with sockets disabled. No weights are downloaded. The previously
qualified model cache is checked again before encoding; use `make model-fetch`
only if this host lacks the pinned assets.

`configs/phase6-dump-sample.json` pins the English Wikipedia **2026-11-01**
`articlesmultistreamdump` inventory and exact download bytes. Sampling proceeds as
follows:

1. Rank all 71 eligible shard filenames by
   `SHA256(seed + NUL + "shard" + NUL + filename)` and choose three.
2. Fetch and verify each chosen shard's complete multistream index. Group entries
   sharing a compressed offset. Rank those unique offsets by a separate seeded
   hash and choose two complete stream units per shard.
3. Retain all six compressed ranges, the original XML header, the full indexes and
   dump status metadata. Their combined downloaded size is **14,671,220 bytes**.
   The six units contain 600 candidate pages.
4. Rank candidate page IDs by `SHA256(seed + NUL + "page" + NUL + page_id)`, take
   64, and emit them in page-ID order as `pilot.xml`.
5. Select a disjoint structural set from remaining candidates, using a recorded
   feature order and seeded ranks. Features are math, tables, lists, Unicode
   titles, long text, redirects and non-main namespaces. The present set contains
   13 pages. The second requested math example was unavailable in the remaining
   frame; `selection.json` records that coverage shortfall.

This is a reproducible clustered engineering sample. It is not a uniform random
sample of all Wikipedia pages, a topical whitelist, or a recall benchmark.
Production admission never consults the sampling configuration.

The downloader insists on exact HTTP range responses and complete bzip2 units;
it does not fall back to downloading a full enormous shard. Complete index bytes
are verified against their published SHA-1 and pinned SHA-256. Each retained
range has its own SHA-256. The parent XML shard's published SHA-1 is recorded as
metadata, **not claimed as verified** when only ranges were fetched.

Derived XML files preserve the selected raw `<page>` fragments with a valid
original header and closing root. Attribution, license, exact revision links,
raw range provenance and the sampling/reordering transformation are retained.
Fixed-date upstream dumps may eventually rotate out. Retain this small verified
source cache in your durable archive; all subsequent verification and reruns can
use it without network access.

## 3. Encode, publish and reconcile the pilot

```bash
make WV_TARGET=a10 dump-pilot \
  DUMP_SOURCE_NAME=sample-v1 DUMP_RUN_NAME=phase6-review1
make WV_TARGET=a10 dump-verify DUMP_RUN_NAME=phase6-review1
make WV_TARGET=a10 image-info
```

The pilot wrapper verifies the source cache and model cache, creates or verifies
an immutable inventory containing both XML files and their expected page counts,
then invokes `wikivector dump run` in the GPU container. One E5 model stays loaded
across encoder batches. `dump-verify` runs in the CPU tool container and loads no
tokenizer or encoder.

For the pinned sample and default policies, expect:

| Accounting item | Pilot | Stress | Combined |
|---|---:|---:|---:|
| XML page entries | 64 | 13 | 77 |
| Accepted source revisions | 18 | 6 | 24 |
| Redirect exclusions | 38 | 3 | 41 |
| Namespace exclusions | 8 | 4 | 12 |
| Failed outcomes | 0 | 0 | 0 |

The shared E5 tokenizer and chunking policy produce **244 passages** across the
24 accepted revisions. The wrapper defaults to 8 source outcomes per staging
batch, 32 encoder rows per microbatch, 2,048 vector rows per partition, 8 MiB of
staged raw JSONL, 64 MiB of staged canonical artifacts, and 4,096 passages per
batch. Those batch and partition limits are explicit run identity inputs. The
encoder uses four CPU threads by default; the thread count is execution metadata.

Override bounded operational sizes when creating a **new run name**:

```bash
make WV_TARGET=a10 dump-pilot \
  DUMP_RUN_NAME=phase6-small-batches \
  DUMP_BATCH_RECORDS=4 EMBEDDING_BATCH_SIZE=16 DUMP_PARTITION_ROWS=256
```

The underlying Python API has its own documented defaults in
`DumpPipelineOptions`; the pilot wrapper chooses the smaller limits above.
Changing batching, input files, extraction/input policy, encoder specification
or package implementation under an already pinned run name is rejected. Changing
only the invocation's `--max-batches` pause limit does not change run identity.

### Host and container paths

The wrappers print resolved host paths. The path prefixes mean:

| Purpose | Container path | Corresponding host path |
|---|---|---|
| Retained real dump sample | `/data/artifacts/dump-sources/sample-v1/` | `<WV_ARTIFACT_HOST_PATH>/dump-sources/sample-v1/` |
| Canonical immutable store | `/data/artifacts/phase6/store/` | `<WV_ARTIFACT_HOST_PATH>/phase6/store/` |
| Local recovery state | `/data/state/dump-pipeline/phase6-review1/` | `<WV_STATE_HOST_PATH>/dump-pipeline/phase6-review1/` |
| Run report | `/data/reports/dump-phase6-review1.json` | `<WV_REPORT_HOST_PATH>/dump-phase6-review1.json` |

The final manifest is at this key **within the immutable store**:

```text
namespaces/dev/dump-runs/phase6-review1/manifest.json
```

Read a result through the tool container directly:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector dump verify \
  --store-root /data/artifacts/phase6/store \
  --state-root /data/state/dump-pipeline/phase6-review1 \
  --run-name phase6-review1 --namespace dev --json
```

## 4. Pause and resume deliberately

```bash
make WV_TARGET=a10 dump-pilot \
  DUMP_RUN_NAME=phase6-pause1 DUMP_MAX_BATCHES=1
make WV_TARGET=a10 dump-pilot DUMP_RUN_NAME=phase6-pause1
make WV_TARGET=a10 dump-verify DUMP_RUN_NAME=phase6-pause1
```

The first command accepts one new batch and reports `status=paused`,
`complete=false`. It exits successfully as an intentional pause. The second
uses the same configuration, finds the durable journal and continues. A run
interrupted by a killed container or host process is resumed the same way.
Do not delete or edit its immutable store to resume it.

At restart the application verifies journal artifacts and reconstructs its local
SQLite index. Committed parse/chunk and vector outputs are reused. A partially
read sequential XML file is read again through its committed prefix; this version
does not promise constant-time seek or resume. File checksums are verified before
records are admitted and reverified from the same unbuffered open descriptor
before the file can be counted as complete. Per-read metadata checks and the
ingestion checksum provide earlier detection, but cannot prove that previously
consumed bytes stayed unchanged. The final check adds one bounded-memory,
sequential checksum pass over the source, including compressed source bytes for
bzip2 input. It detects persistent rewrites even when file timestamps appear
unchanged. This favors correctness before indexed parallel scheduling.

The journal can finish accounting for a file containing a deliberately recorded
record failure. `complete` describes exhaustion without a terminal stream error;
the CLI additionally returns a nonzero status when **any failed outcomes** exist.
Malformed/truncated XML produces a terminal error, an incomplete final accounting
manifest, and a nonzero command status. An absent input or checksum mismatch
fails before processing and is reported as an invocation error.
An in-place rewrite detected after processing begins records terminal
`source_changed`; earlier receipts remain available for audit, and the final
manifest must have `complete=false`. Source files must remain immutable during
ingestion; these checks do not provide a filesystem snapshot or write lock.

## 5. Qualify actual process interruption on the A10

```bash
make WV_TARGET=a10 dump-recovery-check \
  DUMP_SOURCE_NAME=sample-v1 DUMP_RUN_NAME=phase6-recovery1
```

This is a destructive test only of its own freshly created worker process and
qualification state. It leaves your normal `phase6-review1` run intact. Use a new
qualification name for a fresh test; existing qualification directories are not
overwritten.

The harness creates a separate store under
`<WV_ARTIFACT_HOST_PATH>/phase6/recovery/phase6-recovery1/`, then:

1. Starts a real E5 encoder worker and sends itself `SIGKILL` immediately after
   a nonempty accepted batch receipt, before its checkpoint.
2. Verifies that the receipt and vector bytes exist while that checkpoint does
   not. Records checksums of every already published artifact.
3. Starts another process, repairs the missing checkpoint and finishes the sample.
   Its newly encoded row count must equal total rows minus the committed prefix.
4. Independently parses the original XML with a separate standard-library reader
   and reconciles every page ID, revision ID, decoded-text checksum, outcome and
   exact revision URL with the journal. A separate release reader resolves every
   vector row to its correct passage and revision, with no duplicates or omissions.
5. Removes its own local SQLite state and starts another process with an encoder
   that raises if called. The completed manifest must be reused unchanged.

The JSON report is
`<WV_REPORT_HOST_PATH>/dump-phase6-recovery1-recovery.json`.
This test covers process interruption and reconstruction from durable files. It
does not simulate power loss or certify a storage provider's replication. For
`lambda-nfs`, the Phase 3 `storage-check` must also pass on the same actual mount.
For `external-copy`, `storage-check-local` qualifies local publication only;
external archival and checksum-verified transfer remain separate operations.

## 6. Production source admission and bounded processing

`source/inventory.py` pins relative source keys, full file SHA-256, byte counts,
compression, optional upstream URL and optional expected page counts.
`source/xml_reader.py` verifies the open source descriptor before yielding and
checks for changes while reading. It supports MediaWiki export 0.10 and 0.11,
checks configured wiki/language/site origin, and validates declared text byte
counts and revision SHA-1 when present.

The default structural policy admits namespace 0, nonredirect, wikitext pages.
Other namespaces, redirects, unsupported content models and deleted text have
explicit exclusion reasons. Missing text, malformed metadata, unsupported
revision-history pages, and bounded-record failures have explicit failed
outcomes. Empty text is distinguished from missing text and can produce a
successful source record with zero passages. There is no topical seed whitelist.

The reader retains one bounded page plus a bounded parser output buffer. Defaults
limit one raw record to 8 MiB, text to 4 MiB, and the input feed to 64 KiB, with
additional depth, metadata, XML token, attribute and siteinfo bounds. Production
`XmlReadPolicy` can also cap total decompressed bytes. The pipeline independently
checks escaped JSONL line sizes, aggregate staged bytes and passage counts.
Oversized content is recorded as a failure rather than silently truncated.

Raw XML source references use half-open **decompressed UTF-8 byte offsets**.
Canonical passage spans retain the existing Phase 2 coordinate rules. These
coordinate systems are explicitly distinct; compressed bzip2 offsets are not
canonical text offsets.

Repeated identical revisions receive separate source-occurrence journal entries,
but only the first is accepted for vector publication; subsequent entries carry
`duplicate_revision` and `duplicate_of`. Conflicting current revisions or reused
native revision identities fail explicitly. Deduplication uses a disk-backed
SQLite index rebuilt from receipts, not a corpus-sized Python set. Unchanged
revision and passage identities remain stable across snapshots and batch layouts.

## 7. Publication, recovery and selection compatibility

`pipeline.py` exposes the new public APIs lazily; implementation lives in
`dump_pipeline.py`, and additive v1 journal schemas live in `pipeline_records.py`.
The earlier `build_passages` interface and records remain readable.

Each bounded batch follows this order:

1. Stage source, canonical documents, traceable passages and all source outcomes.
2. Publish immutable prepared artifacts and their guarded preparation receipt.
3. Encode bounded microbatches, publish exact vector/row-ID files, then publish
   the guarded encoded receipt.
4. Reuse the Phase 3 Parquet/NPY shard publisher and verified storage release;
   publish the ingest stage receipt.
5. Publish the accepted numbered batch receipt, then its checkpoint.
6. After every input has a terminal disposition, publish the final run manifest.

The accepted receipt chain is authoritative. SQLite is disposable, and a
checkpoint cannot acknowledge work without an accepted receipt. Guarded
configuration and numbered preparation/encoding/acceptance keys reject divergent
retries. POSIX publication still copies to a target-side temporary file, syncs,
verifies, publishes without replacement and syncs its directory. An SSD-to-NFS
move is never treated as the atomic publication step.

The final manifest records the journal head and totals, not an array that grows
with every source page. `verify_dump_run` scans receipts, checks predecessor and
cursor continuity, reconstructs source counts, verifies releases and independently
joins every vector row. `iter_dump_outcomes`, `iter_dump_receipts` and
`iter_dump_releases` stream journal entries after validation. No automatic garbage
collector is introduced; unfinished prepared/encoded work is kept for recovery.

Each nonempty accepted batch is an ordinary Phase 3 `StorageRelease`, consumable
by the existing selection adapter. The reviewed XML example demonstrates two
manually assigned vectors yielding exactly one selected passage, with identical
membership under multiple batchings and the exact source revision URL. This
proves compatibility with the existing Phase 4 rule. The current selection
adapter still materializes an explicitly bounded input; this phase does not turn
that adapter into a whole-Wikipedia streaming selector.

Use `--namespace prod` and a separate local state root for production ingestion.
The pilot wrappers intentionally use `dev`. The same image and cache pins work
on the H100 profile; changing `WV_TARGET` selects its existing host configuration.
Immutable releases can be archived/copied and checksum-verified across regions;
mutable state and private environment files remain host-specific.

## 8. Why multistream offsets are not scheduled individually yet

The [Wikimedia dump format](https://meta.wikimedia.org/wiki/Data_dumps/Dump_format)
defines a multistream file as concatenated bzip2 streams within one XML document.
Many index rows can name the same compressed stream offset. The new
`iter_multistream_units` helper groups those rows once and declares
`standalone_xml=false`: a compressed unit can decompress successfully while
still lacking the document's opening/header or closing XML.

Phase 6 ingestion therefore reads a complete valid document sequentially. The
pilot preparation step creates explicitly derived valid XML documents with full
provenance. Parallel execution is deferred until the A10 profile identifies the
bottleneck and a scheduler can assign distinct valid XML work units without
double-counting a shared stream boundary.
