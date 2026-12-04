# Phase 4 — establish selection correctness

Phase 4 introduced exhaustive CPU selection and verified exports in package
version **0.5.0**. Its historical implementation branch is
`phase/04-selection-correctness`, based on the consolidated Phase 3 main commit
`720c9ae3e52be89de888d5a18c8500777cd29be0`.
**Current development and deployment use `main`, consolidated through Phase 7
at version 0.8.0.** This guide describes the Phase 4 workflow within that code.

The detailed arithmetic, records and export contract is [SELECTION.md](SELECTION.md).
Observed checks are recorded separately in [PHASE4_VALIDATION.md](PHASE4_VALIDATION.md).

## 1. Update the existing A10 checkout

Run these commands **on the A10 host**, from your existing repository. The normal
location used in this project is `~/dev/wikivector`.

```bash
cd ~/dev/wikivector
git status --short --branch
```

Preserve any local source changes before switching branches. With a clean
checkout, update the authoritative branch:

```bash
git fetch origin
git switch main
git pull --ff-only origin main
```

The first `git switch` automatically creates a tracking branch when only the
remote branch exists. The private `deploy/a10.env` and existing artifacts remain
the environment configuration. There is no need to initialize storage again or
replace that file. Its existing application-image tag can be reused: `dev-build`
rebuilds the selected tag with the consolidated source. Current fresh environment
templates use `wikivector:phase7`.

## 2. Build and run the offline gate

Still **on the A10 host**:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

These wrappers invoke the shared Linux image. `make check` runs Ruff, formatting,
strict mypy, the original fixture and Phase 1–3 example gates, the new Phase 4
example gate, all offline CPU unit/property tests, and CPU doctor. No GPU,
PostgreSQL, Qdrant, model weights, or tokenizer download is required. A missing
optional model cache remains independent of selection correctness.

To run only the new reviewed example gate:

```bash
make WV_TARGET=a10 selection-examples-check
```

It checks **26 schemas, seven hand-authored cases, four exact batching choices,
and JSONL/Parquet readback**. The original `requirements.lock` is retained.

Confirm the installed package inside the image:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool wikivector --version
```

Expected output is `wikivector 0.5.0`. The image installs the package normally;
tests do not depend on a development `PYTHONPATH` override.

## 3. Run the synthetic-vector selection gate

Run both commands **on the A10 host**:

```bash
make WV_TARGET=a10 selection-demo \
  SELECTION_RUN_NAME=phase4-review1 \
  PASSAGE_BLOCK_SIZE=2 PHRASE_BATCH_SIZE=1 EXPORT_PART_ROWS=2

make WV_TARGET=a10 selection-demo \
  SELECTION_RUN_NAME=phase4-review2 \
  PASSAGE_BLOCK_SIZE=5 PHRASE_BATCH_SIZE=3 EXPORT_PART_ROWS=3

make WV_TARGET=a10 image-info
```

Each run reads the same handwritten vectors and expected scores from
[`oracle.json`](../examples/phase4/oracle.json), checks the independent scalar
reference, checks the blocked implementation against it, exports both formats,
and verifies the committed result independently.

Expected unique passage counts:

| Case | Selected passages | Purpose |
|---|---:|---|
| `inclusive_union` | 4 | Union across phrases, inclusive 0.5 boundaries, equal-score tie |
| `different_thresholds` | 3 | Every phrase uses its own threshold |
| `empty_result` | 0 | Valid empty JSONL and schema-correct empty Parquet parts |
| `all_match` | 6 | Exhaustive inclusion without top-k or document caps |
| `zero_boundary` | 5 | Exactly zero qualifies at a zero threshold |
| `negative_direction` | 1 | Negative vector direction and threshold 1 |
| `best_qualifying_regression` | 1 | A fails 0.95; B passes 0.85 and supplies the best score |

Both runs must have identical `selection_id` values per case. Physical export
IDs can differ because part layout and the complete execution ledger are bound
into the export. A repeated identical invocation is idempotent.

### Host paths versus container paths

The script prints the actual host locations from `deploy/a10.env`.

| Content | Inside `tool` | On the A10 host |
|---|---|---|
| Case exports | `/data/artifacts/phase4/<run>/<case>/` | `<WV_ARTIFACT_HOST_PATH>/phase4/<run>/<case>/` |
| Run report | `/data/reports/selection-<run>.json` | `<WV_REPORT_HOST_PATH>/selection-<run>.json` |
| Image report | `/data/reports/image.json` | `<WV_REPORT_HOST_PATH>/image.json` |

Do not use the `/data/...` path in a host `ls` command unless you deliberately
mounted your host storage there. Use the **host path printed by the script**.
For the earlier A10 configuration, the artifact root was
`/home/ubuntu/wikivector-data/a10/artifacts`; the script confirms the current value.

To inspect the reports without needing to translate paths, run on the host:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool python -c '
import json
from pathlib import Path
reports = []
for name in ("phase4-review1", "phase4-review2"):
    report = json.loads(Path(f"/data/reports/selection-{name}.json").read_text())
    cases = report["demo"]["cases"]
    reports.append({case["name"]: case["selection_id"] for case in cases})
    print(name, {case["name"]: case["selected_passages"] for case in cases})
assert reports[0] == reports[1], "Batching changed a logical selection"
print("Both batching choices produced identical logical selections.")
'
```

These are arithmetic fixtures with synthetic `example.org` source URLs. They do
not measure semantic recall or fetch web content.

## 4. Run one explicit dataset

The initial CLI accepts a strict `SelectionDataset` JSON record with complete
passages, source occurrences, precomputed passage/phrase vectors, and a resolved
query. The reviewed input below is generated from the hand-authored oracle.

Run **on the host**:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool wikivector selection run \
  --input /app/examples/phase4/selection-input.json \
  --output /data/artifacts/phase4/single-review \
  --passage-block-size 2 --phrase-batch-size 1 --part-rows 2 \
  --json --report /data/reports/selection-single-review.json
```

The report contains `publication.artifact.path`, the final manifest key relative
to that output store. To verify it, replace `MANIFEST_HASH` with the reported hash:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool wikivector selection verify \
  --output /data/artifacts/phase4/single-review \
  --manifest-key manifests/MANIFEST_HASH.json --json

bash scripts/compose.sh a10 run --rm --no-deps tool wikivector selection page \
  --output /data/artifacts/phase4/single-review \
  --manifest-key manifests/MANIFEST_HASH.json --limit 2 --format parquet --json
```

`page` returns ordered members and an optional `next_cursor`. Save only that
cursor object as a JSON file outside the immutable output store, then supply
`--cursor /data/reports/selection-cursor.json` on the next call. The cursor is
exclusive and tied to the selection identity, passage ID and row ordinal.
Before returning a page, the reader verifies the complete result and both
export formats, so corrupt later parts cannot hide behind a valid first page.

Using `--engine reference` with `selection run` invokes the independent scalar
implementation. The default `blocked` engine implements the same numerical rule.

## 5. Select from an existing Phase 3 release

`selection release` uses the independently verified Phase 3 reader. It accepts
one or more `--release-key` arguments, preserves repeated snapshot occurrences,
and rejects incompatible embedding spaces or conflicting duplicate passages.

For the six-vector Phase 3 storage demo, first run `make storage-demo` if needed.
Read `release.path` from `/data/reports/storage-demo.json`. Substitute that key
for `releases/RELEASE_HASH.json` below. The committed three-dimensional query
vectors deliberately match the handwritten storage-oracle embedding space.

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool wikivector selection release \
  --store-root /data/artifacts/store \
  --release-key releases/RELEASE_HASH.json \
  --query /app/examples/phase4/storage-query.json \
  --query-vectors /app/examples/phase4/storage-query-vectors.npy \
  --query-vector-ids /app/examples/phase4/storage-query-vector-ids.json \
  --output /data/artifacts/phase4/from-storage \
  --passage-block-size 2 --phrase-batch-size 1 --part-rows 2 \
  --json --report /data/reports/selection-from-storage.json
```

The expected result is the first two positive-basis storage rows. Full original
source URLs/revisions are retained. The exported binding references the original
canonical documents and traceable-passage artifacts, preserving the path back
to Phase 2 raw/canonical spans.

For other precomputed vectors, supply their actual full embedding specification
and aligned phrase IDs. A versioned threshold policy can be supplied with
repeatable `--threshold-policy POLICY.json`. No query embedding is inferred or
downloaded by this phase. Source and output stores must be separate; keep reports
outside both immutable stores.

## 6. H100 and deployment scope

Use the same source, dependency lock and shared Dockerfile on H100. With its
existing `deploy/h100.env`, replace `WV_TARGET=a10` with `WV_TARGET=h100` in the
Make commands. The Phase 4 gate is a CPU correctness gate on either host.

Current defaults bound an adapter to one million input rows and synthetic input
JSON to 256 MiB. Export readers also bound serialized result/part bytes and
declared uncompressed Parquet payload sizes. These are explicit pilot limits; metadata,
input vectors and selected results remain in RAM. Exceeding a limit fails rather
than truncating the selected set. They are not a hard process-memory budget.
Full-dump streaming/external sorting, high-throughput BLAS/GPU scoring, Qdrant
serving, real encoder inference and semantic recall evaluation remain later work.

Publication uses the existing Phase 3 target-filesystem temporary files,
fsync, checksum verification and no-overwrite publication. Tests qualify local
process interruption. The earlier Lambda network-mount qualification remains a
separate target-host deployment gate; successful Phase 4 arithmetic does not
change that report.
