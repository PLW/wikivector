# Capacity planning for 10,000–20,000 articles and 200,000–400,000 passages

Treat these as **aggregate corpus targets**, not a request to put the whole
corpus into one JSONL file or one Phase 5 workflow. The vectors themselves are
relatively compact; canonical text, provenance, repeated validation, source
hydration and result exports require separate budgets.

Workload limits are supplied through the shared
[`configs/resource-limits.yaml`](../configs/resource-limits.yaml). These limits
control admissible input/output sizes. They do **not** reserve RAM or disk, prove
that a workload fits in memory, or change model/tokenizer/schema constraints.

## 1. What the measured pilot establishes

The A10 operator reported:

| Quantity | Measured value |
|---|---:|
| Source articles | 1,500 |
| Passages | 28,679 |
| Covered / eligible blocks | 86,182 / 86,182 |
| Canonical document JSONL | 295,022,391 bytes / 281.4 MiB |
| Traceable passage JSONL | 429,519,237 bytes / 409.6 MiB |

The raw-source JSONL size was not included in that diagnostic. The estimator
below obtains it from the existing passage receipt and checks its file size.
No new extraction or encoding is needed to estimate capacity.

These observations imply roughly 19.1 passages per article, 192 KiB of canonical
document JSONL per article, and 14.6 KiB of traceable JSONL per passage. The latter
contains passage text, embedding-input information and provenance; it is not
just the plain passage body.

The pilot was sampled from one shard. A topical mathematics/computer-science
corpus can have a different distribution of article lengths, tables, formulas
and source spans. Linear projections are a planning baseline, not measured
whole-corpus requirements or evidence of topical completeness.

## 2. Projections from those measurements

Document JSONL is scaled by article count; passage JSONL is scaled independently
by passage count. All binary units below use `1 GiB = 1,073,741,824 bytes`.

| Representation | 10,000 articles / 200,000 passages | 20,000 articles / 400,000 passages | Basis |
|---|---:|---:|---|
| Canonical document JSONL | 1.83 GiB | 3.66 GiB | Pilot bytes per article |
| Traceable passage JSONL | 2.79 GiB | 5.58 GiB | Pilot bytes per passage |
| Float32, 768-dimensional vector payload | 0.572 GiB | 1.144 GiB | Exact payload arithmetic |
| One v1 JSON passage-ID mapping | 14.88 MiB | 29.75 MiB | Exact current serialization |
| **Subtotal of these representations** | **5.21 GiB** | **10.42 GiB** | Excludes the items listed below |

Vector payload size is:

```text
passages × embedding dimension × bytes per coordinate
400,000 × 768 × 4 = 1,228,800,000 bytes
```

NPY headers add a small amount per shard; the formula counts vector payload
only. It does not count an additional copy of those vectors in Qdrant.

The current `VectorRowIds` JSON record has this exact compact serialized size:

```text
78 × passage_count + 68 bytes
```

The formula follows the current v1 record envelope and fixed-width passage IDs,
including the final newline. It is regression-tested against actual record
serialization. At 28,679 passages the mapping is **2,237,030 bytes**, explaining
the original failure through a 2 MiB configuration reader. At 400,000 passages
it is **31,200,068 bytes**: even a fixed 16 MiB artifact limit would be too small.

The subtotal excludes raw source JSONL, Parquet representations, source/metadata
copies, Qdrant payload/index storage, selection-result JSON, JSONL/Parquet exports,
scratch files, retained earlier releases, dump archives and model caches. The
current workflow also retains source bytes at both its root and in its artifact
store. Content addressing deduplicates equal objects **within one store**; it
does not make separate inspection directories, separate stores or source copies
consume no space.

## 3. Obtain a report from the actual A10 receipt

After updating and rebuilding the shared image, run from the A10 checkout:

```bash
bash scripts/compose.sh a10 run --rm --no-deps -T \
  tool python scripts/estimate_capacity.py \
  --passage-run /data/artifacts/shard-pilot/passages-1500-v1 \
  --scenario 10000:200000 \
  --scenario 20000:400000 \
  --check-current \
  --json
```

Omit `--json` for a compact human-readable report. The two scenarios above are
also the defaults. `--receipt /path/to/run.json` can replace `--passage-run`.
The default vector dimension is 768; a different explicitly supplied
`--dimension` changes vector payload arithmetic only.

`--check-current` returns exit code 1 if a listed byte/row bound is exceeded by
the **current measured pilot**. Larger future projections can exceed monolithic
bounds without failing that gate, because they describe an aggregate corpus
that can use multiple bounded work units. Without this option, the command is
informational. Invalid/missing receipts or size mismatches return exit code 2.

The command:

- validates the `PassageBuildReceipt` schema and checks the sizes of its four
  artifacts;
- reads no large JSONL records and loads no encoder;
- reports the current run's exact projected vector/mapping bytes and compares
  them with the active resource limits;
- estimates the requested corpus scenarios and identifies which bounds a
  **single monolithic run** would exceed;
- explicitly lists unmeasured quantities, including peak RAM and output sizes
  that depend on selected passages and phrase evidence.

This is **not a provenance check**. It intentionally does not recompute artifact
checksums. A same-size corrupted file can pass a size estimate, which is why the
report includes `checksums_verified: false`. Keep the normal passage/release
validation gates.

`known_monolithic_bounds_fit: true` means only that the listed size/row checks
fit. It does not certify line limits, schema compatibility, peak RAM, selected
result size or a successful future run.

## 4. Distinguish batch limits from corpus totals

The reviewed resource profile permits larger artifact metadata while keeping
small source and canonical working units:

| Limit | Scope | Implication for the larger corpus |
|---|---|---|
| `configuration_json_bytes` | A configuration record | Small plans and policies remain bounded independently of corpus data. |
| `artifact_json_bytes` | One metadata/mapping JSON artifact | A 128 MiB profile admits the 29.75 MiB mapping for 400,000 passages. |
| `source_jsonl_bytes`, `source_revisions` | One bounded JSONL source | These are not global Wikipedia corpus limits. |
| `canonical_jsonl_bytes` | One canonical/provenance file | A 512 MiB profile fits the measured pilot, but not its projected multi-GiB monolithic files. |
| `source_line_bytes`, `canonical_line_bytes` | One serialized record | Increasing an artifact total does not increase a single-record allowance. |
| `reader_rows` | A verified reader/corpus bound | Row count and bytes are independent admission checks. |
| `selection_result_bytes` | One complete selection-result JSON record | Depends on actual matching bodies, all source occurrences and phrase evidence. |
| `selection_part_bytes` | One exported part | Part size is separate from the complete result size. |

The established Phase 6 path ingests XML in bounded batches and publishes
multiple immutable storage releases with recovery checkpoints. Its defaults
bound prepared artifacts by bytes as well as source/passages counts. This is
the appropriate ingestion structure for the aggregate target. Preserve a
recorded source inventory and complete outcome accounting across batches.

The frozen Phase 5 workflow contract still allows at most 10,000 source
documents in one invocation. A larger resource YAML value does not bypass that
contract. A 20,000-article corpus therefore needs multiple valid work units;
it is not enabled simply by setting `--maximum-documents 20000`.

Bounded ingestion does not by itself make all downstream operations streaming.
The current reference selection adapter and committed-corpus hydration still
materialize metadata/rows. Qualify their combined-corpus memory and performance
before adopting a 400,000-passage release for the API or an exhaustive job.
Changing a size guard does not implement partitioned result construction,
streaming joins or a bounded-memory service cache.

## 5. Plan physical disk from retained representations

Use the estimator's subtotal as an inventory baseline, then add the actual
copies the deployment retains:

```text
required working disk =
  retained raw sources and canonical artifacts
  + Parquet and vector shard representations
  + retained inspection/workflow copies
  + Qdrant data
  + selected-result and export files
  + peak concurrent scratch
  + previous releases kept for rollback
  + dump archives, model cache and logs on the same filesystem
```

For orientation, two retained copies of the listed 400,000-passage
representations alone account for about **20.8 GiB**, before these additions.
That is arithmetic for an explicit retention choice, not a prediction of the
application's exact disk usage. Shared content-addressed objects can reduce
duplication within a store; separate directories and stores generally cannot
rely on that reduction.

Reserve disk based on the larger of the publication/copy peak and the final
retained inventory. Do not wait until a final manifest is written to check free
space: publication may temporarily hold both input and target-side temporary
files. The useful next measurement is the completed pilot's durable inventory,
its largest scratch footprint, and Qdrant's disk use after import. Scale those
separately and apply an explicit operational headroom policy.

## 6. RAM and time require additional measurements

The 400,000-passage projection contains approximately **9.24 GiB of canonical
document and traceable-passage JSONL**. Deserialized Python records do not occupy
the same number of bytes. Lists, strings, validation structures, temporary
decoded buffers, repeated reader passes and retained copies determine peak RAM.
Neither the observed 3 GiB at an early stage nor a file-size multiplier can
establish the eventual peak on a 200 GiB host.

Record peak process/container memory for these stages separately:

1. Parse/chunk and canonical-file construction.
2. Canonical import, provenance validation and prepared-input checks.
3. GPU encoding, including host vectors and actual maximum token lengths.
4. Publication and independent release verification.
5. Combined-release CPU selection, export and replay.
6. Qdrant import and API source hydration.

Measure the worker/container, not only the host-side Docker CLI. Retain the
passage count, token-length distribution, largest document/record and resource
profile with the measurements. A second larger representative batch helps
identify nonlinear validation behavior before increasing corpus size again.

GPU memory depends primarily on the model, batch size, sequence lengths and
execution policy. The whole vector corpus need not reside on the GPU at once.
For 400,000 rows, the output vector payload is about 1.14 GiB, but that says
nothing about the model's intermediate GPU allocations.

Likewise, the observed GPU-active interval is not the total workflow runtime.
Separate CPU preparation, GPU forward time and publication/selection time. Use
measured passages or tokens per second for the encoding stage; do not extrapolate
the duration of a whole workflow from a short GPU-utilization excerpt.

## 7. Retrieval and training selections add content-dependent output

An all-match selection may approach the whole corpus. Output includes body
text, source occurrences, qualifying phrase IDs and scores, so its size depends
on both the passages and the query plan. A complete result JSON, JSONL export
and Parquet export can each retain related content. Their byte requirements
cannot be inferred from the float32 vector payload.

Measure or conservatively preflight the result envelope and planned part sizes
before relying on a complete all-match export. A 1 GiB configured result budget
is an admission policy, not a guarantee that 400,000 matches fit. If the result
requires larger bounds, configure them consistently for publication, replay and
job readers, or move to a partitioned result representation with an explicit
compatibility plan.

The RAG-versus-fine-tuning comparison should keep one declared corpus release
and source provenance for both uses. Corpus size alone does not establish
coverage of generative AI or the quality of training examples; those require
separate sampling and evaluation.
