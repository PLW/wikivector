# Extract an article pilot from one compressed Wikipedia shard

This runbook starts with a **complete, locally available English Wikipedia
current-revision XML shard**, for example
`enwiki-2026-11-01-p10p1108870.xml.bz2`. The filename may have been renamed;
the helper uses its contents and SHA-256, not the filename as proof of origin.

The first deliverable is **up to 500 complete article revisions sampled across
the entire shard**, with original wikitext, exact revision URLs, attribution and
source references. A separate CPU command then creates readable canonical
article text and tokenizer-bounded passages. This is a practical first test set,
not a topical subset or a claim of whole-Wikipedia coverage.

The extractor reads `.bz2` directly. It does not materialize the expanded XML,
stop after the first 500 pages, download anything, load an encoder or require
PostgreSQL/Qdrant. It scans and validates the complete input before reporting
success. Use a current-revision articles dump, not a history dump containing
multiple revisions per page.

All commands below run **on the A10 host, from the repository checkout**. There
is no need to enter a container interactively. Commands after `tool` or `gpu`
run inside a short-lived container; mounted output survives its removal.

## 1. Obtain the helper and retain the working Phase 8 environment

Until the extraction-helper PR is merged:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch ops/single-shard-extraction
git pull --ff-only origin ops/single-shard-extraction
make WV_TARGET=a10 config-check

bash scripts/compose.sh a10 run --rm --no-deps tool \
  python -c 'import wikivector; print(wikivector.__version__)'
```

Preserve local changes if Git reports a conflict. Do not reset or clean them.
After merge, use `main` instead of the helper branch. The existing Phase 8 image
must contain version **0.9.0**. Step 3 can mount the extraction helper into the
original Phase 8 image. The subsequent canonical-JSONL read-budget correction
changes core reader code: **rebuild the image before using its new override**.
Use `make WV_TARGET=a10 dev-build` and `make WV_TARGET=a10 check` to package and
verify the current branch. Dependencies and the image definition are unchanged.

Keep the current private `deploy/a10.env`, artifact directories and model cache.
Do not reinitialize a working deployment.

## 2. Identify the archive and prepare temporary storage

Replace the value on the first line with the **actual absolute host path**:

```bash
WV_SHARD="$HOME/wikipedia/enwiki-2026-11-01-p10p1108870.xml.bz2"
test -f "$WV_SHARD"
WV_SHARD_DIR="$(dirname -- "$WV_SHARD")"
WV_SHARD_NAME="$(basename -- "$WV_SHARD")"
ls -lh "$WV_SHARD"

bash scripts/compose.sh a10 run --rm --no-deps tool \
  mkdir -p /data/state/shard-pilot-tmp
```

Run the following steps in the same host shell, so those variables remain set.
Leave the archive unchanged throughout extraction. If its publisher supplied a
checksum, verify that checksum separately. The helper computes and rechecks a
local SHA-256; that pins the file used but does not authenticate its download.

The state directory holds a temporary disk-backed SQLite index. It tracks seen
document IDs and at most the requested number of candidate articles. `TMPDIR`
below places it on the configured state filesystem instead of the container's
1 GiB `/tmp` tmpfs. Allow space for that index and the selected records; the full
expanded XML need not fit on disk or in RAM.

## 3. Extract a reproducible 500-article pilot

```bash
bash scripts/compose.sh a10 run --rm --no-deps \
  --volume "$WV_SHARD_DIR:/input:ro" \
  --volume "$PWD/scripts/extract_dump_articles.py:/opt/extract_dump_articles.py:ro" \
  -e TMPDIR=/data/state/shard-pilot-tmp \
  tool python /opt/extract_dump_articles.py \
  --input "/input/$WV_SHARD_NAME" \
  --output /data/artifacts/shard-pilot/source-500-v1 \
  --articles 500 \
  --seed wikivector-single-shard-v1 \
  --name enwiki-20261101-p10p1108870-pilot-500-v1
```

`/input` is the host archive directory mounted read-only. The second mount adds
only the new helper script to the existing image. Neither mount copies the
archive into the image.

The command first hashes the compressed input, then prints progress every 10,000
page outcomes. It must reach the end even after finding 500 candidate articles;
this catches a damaged tail and permits sampling throughout the file. Source
integrity checks require additional sequential reads of the compressed bytes.
Do not infer runtime from the selected article count.

The default XML policy admits namespace-0, nonredirect wikitext revisions. It
records namespace, redirect, deleted/suppressed-text and other deliberate
exclusions by reason. Short definitions and present-but-empty wikitext are not
excluded merely for their length. A missing text element, malformed record,
duplicate admitted document ID or stream failure prevents successful publication.
There is no title, keyword or topic admission filter.

Each eligible document gets this deterministic rank:

```text
SHA256(UTF-8(seed) + NUL + UTF-8(document_id))
```

The 500 smallest ranks are retained, with document ID breaking a tie. The output
is ordered by rank then document ID. The same source, seed and requested count
produce the same records regardless of XML page ordering; the original byte
references and inventory appropriately change if the input file is reordered.
When fewer than 500 articles are eligible, all eligible articles are retained.

Sampling is useful for checking the machinery and estimating passage volume.
It cannot establish topical recall. An arbitrary shard or 500-article pilot may
contain few articles about generative AI. For maximal topical selection, encode
all admitted articles in the intended corpus and apply phrase selection later.

## 4. Inspect the extracted articles and completion record

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  python -m json.tool /data/artifacts/shard-pilot/source-500-v1/extraction.json

bash scripts/compose.sh a10 run --rm --no-deps tool \
  head -n 16 /data/artifacts/shard-pilot/source-500-v1/articles.tsv

bash scripts/compose.sh a10 run --rm --no-deps tool \
  python -m json.tool /data/artifacts/shard-pilot/source-500-v1/COMPLETE.json
```

Successful extraction reports `status: "complete"`, `source_complete: true`,
zero `failed`, `stream_failures` and `duplicates`, and a nonzero
`selected_articles` count. Page accounting is:

```text
pages = records + excluded + failed
selected_articles <= records
```

The output contains:

| File | Meaning |
|---|---|
| `source.jsonl` | Complete selected source records, including raw decoded wikitext, revision IDs/URLs and attribution. |
| `source-snapshot.json` | The typed JSONL snapshot consumed by `wikivector passages` and `workflow run`. |
| `articles.tsv` | Human-readable title, page ID, revision ID and exact source URL. |
| `selected-pages.jsonl` | Output row, selection rank and original XML source reference for each article. |
| `source-inventory.json` | Input archive path, size, checksum and source identity. |
| `read-policy.json` | The exact XML admission and resource-bound policy. |
| `extraction.json` | Full source counts, exclusions, selection policy and output checksum. |
| `COMPLETE.json` | Written last; binds the source snapshot/hash and extraction-report hash. |

Source references use half-open byte offsets in the **decompressed UTF-8 XML**.
They do not support seeking directly to that byte position in the compressed
file. Preserve the complete extraction directory, including its sidecars, and
retain or durably archive the original compressed source.

### Where the files are on the host

The corresponding host directory is:

```text
<WV_ARTIFACT_HOST_PATH>/shard-pilot/source-500-v1/
```

Read that single setting without sourcing the private environment file:

```bash
rg '^WV_ARTIFACT_HOST_PATH=' deploy/a10.env
```

For example, if it prints
`WV_ARTIFACT_HOST_PATH=/home/ubuntu/wikivector-data/a10/artifacts`, inspect:

```bash
ls /home/ubuntu/wikivector-data/a10/artifacts/shard-pilot/source-500-v1/
```

`/data/artifacts/...` is a container path; it need not exist at the same absolute
path on the host. This explains the earlier "path not found" confusion.

## 5. Produce readable article text and passages on CPU

This step uses the already-cached pinned tokenizer, but does not load encoder
weights or use the GPU. If the tokenizer cache is absent, explicitly run
`make WV_TARGET=a10 tokenizer-fetch` first; extraction itself needs no cache.

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector passages \
  --source-root /data/artifacts/shard-pilot/source-500-v1 \
  --snapshot /data/artifacts/shard-pilot/source-500-v1/source-snapshot.json \
  --output /data/artifacts/shard-pilot/passages-500-v1 \
  --json

bash scripts/compose.sh a10 run --rm --no-deps tool \
  python -m json.tool /data/artifacts/shard-pilot/passages-500-v1/run.json
```

This creates canonical text, sections/blocks, quality flags, traceable spans and
passages. The existing defaults aim for 384 content tokens with about 48 overlap
tokens, bound title/section metadata to 96 tokens, and verify the complete E5
input against its 512-token limit. The parser's template and other extraction
limitations remain visible in quality flags and exclusions; this is not a full
MediaWiki page-rendering engine.

| File under `passages-500-v1/` | How to use it |
|---|---|
| `documents.jsonl` | Parsed source records and canonical article text in `document.text`; `document` can be null for empty material. |
| `passages.jsonl` | Passage records, body text in `passage.text`, source spans, IDs, neighbor links and complete embedding inputs. |
| `run.json` | Completion receipt, identities/checksums, document/passages counts, coverage and maximum input tokens. |
| `source/` and `source-snapshot.json` | Retained JSONL source and its snapshot. |

Print a short preview of readable article text:

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T tool python - <<'PY'
import json
from pathlib import Path

path = Path('/data/artifacts/shard-pilot/passages-500-v1/documents.jsonl')
shown = 0
with path.open(encoding='utf-8') as source:
    for line in source:
        row = json.loads(line)
        document = row['document']
        if document is None:
            continue
        print(document['title'])
        print(document['text'][:1200])
        print()
        shown += 1
        if shown == 3:
            break
PY
```

The first acceptance gate is: source completion is valid, all eligible canonical
blocks are covered, maximum input tokens are at most 512, and manual review of
several articles confirms readable text, sensible passages and correct revision
links. Record the actual passage count before selecting GPU or service limits.

## 6. Optional: encode this pilot and run topical selection

For this bounded pilot, the existing Phase 5 workflow supplies the complete
source-to-selection route. It reparses/chunks from the saved JSONL source;
`passages-500-v1` is the prior inspection gate, not a reusable CLI input here.

This example reuses the saved generative-AI phrase plan. Its `0.82` thresholds
are the existing smoke configuration, **not calibrated recall thresholds** for
the new shard. Empty selection is a legitimate result; do not change thresholds
merely to force a successful topical example. A phrase grounded in an inspected
article can be used in a separately versioned plumbing query.

After confirming that the passage count is within 25,000 and the actual model
cache/GPU preflight already passes:

```bash
bash scripts/compose.sh a10 run --rm --no-deps \
  -e TMPDIR=/data/state/shard-pilot-tmp \
  gpu wikivector workflow run \
  --source-root /data/artifacts/shard-pilot/source-500-v1 \
  --snapshot /data/artifacts/shard-pilot/source-500-v1/source-snapshot.json \
  --query /app/configs/phase5-smoke-query.json \
  --output /data/artifacts/phase5/shard-pilot1 \
  --passage-device cuda \
  --minimum-documents 1 \
  --maximum-documents 500 \
  --maximum-passages 25000 \
  --embedding-batch-size 32 \
  --query-batch-size 8 \
  --cpu-threads 4 \
  --shard-rows 4096 \
  --passage-block-size 256 \
  --phrase-batch-size 32 \
  --part-rows 1000 \
  --report /data/reports/shard-pilot1-workflow.json \
  --json
```

`--maximum-passages` is a rejection bound, not a sampler or truncation setting.
If exceeded, choose a smaller article pilot or deliberately revise the bounded
run plan. The workflow writes canonical Parquet/NPY artifacts, saved query
vectors, selection evidence, exports and `workflow.json`.

Verify exact membership from the saved vectors with different batch sizes:

```bash
bash scripts/compose.sh a10 run --rm --no-deps \
  -e TMPDIR=/data/state/shard-pilot-tmp \
  tool wikivector workflow replay \
  --manifest /data/artifacts/phase5/shard-pilot1/workflow.json \
  --output /data/artifacts/shard-pilot/replay-v1 \
  --passage-block-size 127 \
  --phrase-batch-size 2 \
  --part-rows 500 \
  --json
```

To activate this completed pilot for HTTP search, use the existing Phase 8
bootstrap. Activation changes the active application release; pinned jobs retain
their prior release. Run it when you are ready to switch the pilot service:

```bash
make WV_TARGET=a10 http-services-up
make WV_TARGET=a10 http-bootstrap \
  HTTP_WORKFLOW_ROOT=/data/artifacts/phase5/shard-pilot1
make WV_TARGET=a10 http-up
make WV_TARGET=a10 http-status
```

`http-bootstrap` imports all corpus passages from this workflow, validates the
physical Qdrant collection and then activates its release. The exported topical
selection is a separate artifact. A follow-up `smoke-http` with the same
`HTTP_WORKFLOW_ROOT` expects a nonempty search result for its saved query, so
check the query's relevance to this pilot before treating that smoke gate as a
retrieval-quality test. See [Phase 8](PHASE8.md) for the service commands.

## 7. Limits, failure recovery and the next scale step

- Canonical `documents.jsonl` and `passages.jsonl` have a separate **256 MiB
  per-file read limit** by default. A successful passage build can exceed this
  importer limit because structured provenance is larger than the raw source.
  For a measured larger pilot, see [the canonical JSONL recovery guide](CANONICAL_JSONL_LIMIT.md).
  The explicit `WV_MAX_CANONICAL_JSONL_BYTES` budget reaches publication,
  selection/replay, catalog verification, index import and source hydration.
  It bounds serialized bytes, not peak process RAM; individual canonical lines
  remain limited to 16 MiB and raw source bounds are unchanged.
- The JSONL adapter has a **64 MiB total**, **4 MiB per record** and **10,000
  revision** limit. `--articles` must be between 1 and 10,000. A 500-article set
  can still exceed a byte bound when its articles are unusually large.
- The helper refuses an existing output directory. Change `source-500-v1` to a
  new name for another attempt. It never merges, overwrites or truncates selected
  articles. Reduce the requested count if the total JSONL cap is exceeded; a
  single overlarge serialized record requires a changed selection or a different
  source-adapter path, not silent loss of its text.
- A failed run has no `COMPLETE.json`; `failure.json` contains the error and
  source counts when the process can report them. A killed process may leave an
  incomplete directory without that report. Do not consume either as a finished
  source snapshot. Fix the cause and rerun into a fresh directory.
- This small extraction helper restarts the scan after interruption. For a
  complete shard's production ingestion, use the existing resumable
  `wikivector dump inventory`, `dump run` and `dump verify` path, whose committed
  batches survive interruption. Do not raise the pilot's JSONL caps to fit an
  entire shard. [Phase 6](PHASE6.md) describes that path and its recovery model.
- The raw XML input, canonical text/passages, vector artifacts and Qdrant index
  are different stages. The dump runner publishes canonical artifacts; a dump
  run is not a Phase 5 `workflow.json` and cannot simply be supplied as
  `HTTP_WORKFLOW_ROOT`. The bounded JSONL pilot above deliberately uses the
  existing complete workflow-to-service path.

For the RAG-versus-fine-tuning experiment, retain one named source snapshot and
corpus release, then derive both retrieval inputs and training candidates from
that same provenance. Selecting useful training examples and measuring topical
coverage come after validating this extraction and passage build. The random
pilot alone does not supply a representative AI training set.

## Validation of this addition

The helper's offline tests independently specify the selected IDs and verify
reordering invariance, exact wikitext/attribution preservation, raw XML spans,
duplicate detection outside the sample, whole-file tail corruption, strict
adapter limits, existing-output protection and execution without model/service
clients or network access. The existing source-reader and JSONL-adapter tests
remain in the same test suite. The user's multi-gigabyte archive must still be
run and reviewed on the A10; generated XML test files are not evidence of its
contents or elapsed time.

Observed local validation: **80 offline tests passed** across the new extractor,
existing XML reader and JSONL adapter; Ruff lint and formatting passed. A separate
offline CLI canary converted four retained, attributed Wikipedia revisions
(Harbor, Large language model, Transformer (deep learning), Vector space) into
a complete XML.bz2 fixture. Extraction preserved all four revisions and source
spans. The cached real tokenizer produced **236 passages**, covered **644/644
eligible canonical blocks**, reached a maximum complete input of **406 tokens**,
and passed all four passage-receipt artifact checksums. Unsupported-template and
other quality flags remained visible. This exercised extraction and CPU passage
construction; it did not run GPU encoding or use the user's shard.

Reference: [Wikimedia's XML and multistream dump format](https://meta.wikimedia.org/wiki/Data_dumps/Dump_format).
