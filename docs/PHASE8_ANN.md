# Phase 8: Qdrant correctness and ANN recall

Qdrant is a derived search index. The committed passage, provenance, row-mapping,
and float32 vector artifacts remain authoritative. An interactive search returns
a bounded candidate set; an exhaustive selection continues to scan the saved
vectors under the Phase 4 numerical policy.

## Import and validation contract

`CommittedCorpus.load` verifies the complete committed source graph before the
index is touched. It enforces the combined row limit, embedding-space identity,
declared row count, and consistent passage/vector bytes. An unchanged passage
appearing in two source releases becomes one Qdrant point with both source
occurrences retained. Conflicting bytes under the same passage ID fail.

The physical collection name contains the complete catalog-release digest. Point
UUIDs are deterministic functions of passage IDs, and UUID collisions are checked
before import. The payload contains typed filter metadata, release/embedding
identities, content checksums, and source occurrence references. Passage bodies
are hydrated from the canonical artifacts.

Import validates any existing partial inventory before writing. Repeating an
already complete import verifies and reuses the collection without rewriting its
points. An interrupted import can resume with the same point IDs; incompatible
configuration, unknown points, conflicting payloads, and misaligned vectors fail
instead of being silently replaced. A successful import produces a content-
identified validation record for the catalog activation step. The adapter does
not change the active release pointer or delete prior serving collections.

Validation checks the exact point count and every point through a bounded scroll,
including UUID, typed payload, source mapping, and vector coordinates. It also
requires the configured payload indexes, a green collection, a successful
optimizer state, and the required vector-index coverage. A segment smaller than
the recorded indexing threshold can remain unindexed. Runtime readiness checks
configuration, index state, and exact count; each returned search hit also has its
payload and vector checked against its canonical source. Full inventory
validation remains a separate operation.

Qdrant normalizes vectors for cosine distance during upload, as documented in
[Collections](https://qdrant.tech/documentation/manage-data/collections/). The
adapter sends the original float32 coordinates and preserves the original bytes
in the artifact store. For index alignment only, retrieved coordinates must match
normalization of those originals under the named policy
`qdrant-cosine-f32-normalized-atol2e-6-rtol2e-6-v1`. This tolerance does not change
exhaustive selection thresholds or its inclusion rule.

## Why the tiny collection is a separate test

The live integration fixture has six reviewed passages with hand-specified
vectors. It checks import idempotency, counts, source reconstruction, filters,
duplicate source occurrences, embedding mismatches, corruption detection, and
interrupted imports. Such a collection can be searched by a full scan even when
the request uses `exact: false`.

Qdrant's [ANN recall guidance](https://qdrant.tech/documentation/tutorials-search-engineering/ann-recall/)
explicitly warns that perfect recall can indicate an unbuilt index or a scan over
a small segment. Therefore these correctness tests make no claim about ANN
quality. The larger benchmark below requires fully indexed vectors and checks
the live HNSW search counters.

## Recorded larger benchmark

Both recorded runs used Qdrant **1.17.0**, **10,000 vectors**, **768 dimensions**,
**32 query vectors**, cosine distance, float32 storage without quantization, and
`k=10`. The vectors and queries were generated from seed **87301** using NumPy
**2.5.5**, normalized in float64, then stored as float32. The HNSW build settings
were `m=16`, `ef_construct=128`, and `full_scan_threshold=10` KiB. Qdrant 1.17.0
rejects thresholds below 10; the benchmark does not assume that setting it to
zero is supported.

| Measurement | `hnsw_ef=256` | `hnsw_ef=1024` |
| --- | ---: | ---: |
| Exact point count | 10,000 | 10,000 |
| Indexed vector count | 10,000 | 10,000 |
| Mean recall@10 against exact search | 0.768750 | 0.996875 |
| Lowest individual-query recall@10 | 0.2 | 0.9 |
| Observed HNSW searches during measurement | 32 | 32 |
| Observed plain/exact searches during ANN measurement | 0 / 0 | 0 / 0 |
| Mean ANN request time, including local HTTP | 3.894 ms | 7.235 ms |
| Mean exact request time, including local HTTP | 3.245 ms | 2.421 ms |
| Maximum independent float64 score error | 1.940e-8 | 1.940e-8 |
| Meets the declared mean-recall criterion of 0.9 | **No** | **Yes** |

The complete, machine-readable evidence is in
[phase8_ann_ef256.json](phase8_ann_ef256.json) and
[phase8_ann_ef1024.json](phase8_ann_ef1024.json). The unsuccessful lower-effort
measurement is retained. Both reports contain the input-array and NPY-file
checksums, per-query recall, returned IDs, resolved collection configuration,
and search-counter deltas. They contain no machine-specific artifact paths.

These runs used identical generated inputs but independently rebuilt HNSW
collections; graph construction is not assumed deterministic. The measurements
support these two observed operating points. They do not establish semantic
coverage of Wikipedia, filtered-query recall, or performance on a different
corpus distribution. Exact search was faster in these measurements, so they also
provide no evidence of a speed advantage at this corpus size.

The independent score diagnostic uses `math.fsum` over the saved float32
coordinates with float64 normalization. It is compared with exact-search scores
under an explicit `2e-6` diagnostic bound. Recall is the overlap of the ANN top-k
IDs with Qdrant's exact top-k IDs; no score tolerance is used to count an absent
neighbor as retrieved.

## Run the benchmark on the A10

After building the shared image and starting the services:

```bash
make http-services-up WV_TARGET=a10
make ann-benchmark WV_TARGET=a10 ANN_RUN_NAME=phase8-ann1
```

The defaults match the recorded higher-effort configuration: 10,000 points, 768
dimensions, 32 queries, `k=10`, `hnsw_ef=1024`, and minimum mean recall 0.9. This
does not change the interactive API's independently declared search parameters.
The target runs in `tool-http`, without an API process or model download. It
writes `vectors.npy`, `queries.npy`, and `report.json` under the configured host
report directory's `ann-benchmark/phase8-ann1/` subdirectory. The script prints
the host location. Choose a new run name for another measurement: an existing
output directory is never overwritten.

For a lower-effort comparison:

```bash
make ann-benchmark WV_TARGET=a10 ANN_RUN_NAME=phase8-ann-ef256 ANN_HNSW_EF=256
```

A nonzero exit means the declared recall/diagnostic criterion failed, indexing
did not finish, or actual HNSW execution was not proven. Inspect the saved report;
do not reinterpret a failed quality criterion as an infrastructure failure. The
benchmark creates a unique `wv_ann_benchmark_...` collection and deletes only
that collection when it finishes. It does not alter a serving release.

Additional controls are `ANN_POINTS`, `ANN_DIMENSION`, `ANN_QUERIES`, `ANN_LIMIT`,
and `ANN_MINIMUM_RECALL`. Re-evaluate the desired operating point on representative
corpus/query distributions and filters before making production recall claims.
Exhaustive selection remains the path when every qualifying passage must be
considered.

## Primary references

- [Qdrant collections and cosine normalization](https://qdrant.tech/documentation/manage-data/collections/)
- [Qdrant indexing and payload indexes](https://qdrant.tech/documentation/manage-data/indexing/)
- [Measuring ANN recall](https://qdrant.tech/documentation/tutorials-search-engineering/ann-recall/)
- [Qdrant 1.17 telemetry API](https://api.qdrant.tech/v-1-17-x/api-reference/service/telemetry)

The benchmark requests telemetry with `details_level=8` and restricts its counter
evidence to its own unique collection. Missing or ambiguous segment telemetry
fails qualification. Small correctness collections and the larger recall
benchmark are run separately.
