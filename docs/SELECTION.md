# Selection correctness and export contract

Phase 4 establishes an exhaustive CPU oracle over explicitly supplied, normalized
float32 passage and phrase vectors. Its result is suitable for comparing later
GPU and serving implementations. The synthetic fixtures exercise arithmetic,
provenance and completion; they do not measure semantic retrieval quality.

Deployment commands and host/container paths are in [PHASE4.md](PHASE4.md).
The implementation lives in [`selection/`](../src/wikivector/selection/).

## Membership and qualifying reasons

For an eligible passage `p`, the selected set is the union of the independently
thresholded phrases:

```text
selected(p) = any(score(p, phrase_i) >= threshold_i for every phrase_i)
```

Every phrase has a unique ID and an explicit threshold, or a threshold resolved
from a versioned policy. Selection validates the complete embedding-space
specification, including the encoder and input specification. Matching dimensions
alone do not establish compatibility. Existing Phase 1 metadata filters decide
eligibility before scoring.

The implementation retains every qualifying phrase ID, its policy score and its
resolved threshold. The strongest qualifying score determines `best_score`.
Equal scores are resolved by the lexicographically smallest phrase ID. Members
are sorted by passage ID, matches by phrase ID, and source occurrences by
`(source_id, snapshot_id, row_index)`.

For the regression specified in Phase 4:

| Phrase | Score, displayed | Threshold | Qualifies? |
|---|---:|---:|---|
| A | 0.92 | 0.95 | No |
| B | 0.87 | 0.85 | Yes |

The passage is selected through **B**, and B supplies its best qualifying score.
A's higher unqualified score is not an inclusion reason. The actual stored
float32 coordinates give scores close to these decimal displays; the serialized
binary64 policy score is preserved without decimal rounding. Fixtures at exact
boundaries use representable values such as `0`, `0.5` and `1`.

There is no top-k truncation or per-document cap. Repeated matches consolidate by
passage ID while retaining all validated source occurrences.

## Numerical policy: `f32-dot-f64-ordered-clamp-gte-v1`

The policy specifies the computation, not just an approximate error tolerance:

1. Accept finite, nonzero, normalized float32 vectors in the declared embedding
   space. The existing float32 norm tolerance (`1e-5`) is an input representation
   check. It does not enlarge any selection threshold.
2. Convert each stored coordinate to binary64.
3. Starting with `+0.0`, visit coordinates in increasing coordinate index. For
   each coordinate, perform one binary64 multiplication and then a separate
   binary64 addition to the accumulator. A fused multiply-add or reordered
   reduction is a different computation.
4. Clamp the completed dot product to `[-1, 1]`, then canonicalize either signed
   zero to `+0.0`. This handles the small representational norm deviations that
   can occur in stored float32 unit vectors.
5. Compare the resulting score with the resolved binary64 threshold using
   inclusive `>=`. No epsilon, decimal rounding, `isclose`, or test tolerance
   changes membership.

[`reference.py`](../src/wikivector/selection/reference.py) implements this rule
with scalar loops and its own inclusion decision. It does not call the blocked
scorer's membership code or numerical kernel.

[`numerics.py`](../src/wikivector/selection/numerics.py) uses two separate NumPy
operations for each coordinate: elementwise `multiply`, then elementwise `add`.
It vectorizes across the passage/phrase tile, while preserving coordinate order
within each score. This makes passage block size and phrase batch size
independent of the numerical result. The implementation does not use a BLAS dot
reduction. NumPy documents the elementwise and output-buffer semantics of
[`multiply`](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html)
and [`add`](https://numpy.org/doc/stable/reference/generated/numpy.add.html).

The supported scalar runtime is IEEE binary64 with round-to-nearest arithmetic.
An unsupported NumPy representation, an unimplemented kernel, or a detected
floating-point failure selects the scalar authoritative fallback. Callers can
also request the reference path explicitly. An unsupported scalar runtime raises
an error. Later optimized implementations must preserve this named rule or
return to the authoritative implementation; passing approximate score tests
alone is insufficient.

### Independent higher-precision diagnostic

Random-score tests construct exact rational products and sums from the stored
float32 values using Python `Fraction`. They compare the policy's rounding error
with the sequential-summation bound

```text
u = 2^-53
k = dimension - 1
gamma_k = k*u / (1 - k*u)
absolute error <= gamma_k * sum(abs(exact coordinate products))
```

Float32 products are exactly representable in binary64, so this diagnostic
accounts for the additions. The rational diagnostic is independent of both
production scoring implementations. It does not replace the named boundary
rule or forgive differing membership. Tests separately require exact score bits
and identical selected sets from the scalar and blocked implementations.

A cancellation fixture deliberately has a small positive exact rational dot
product while the declared ordered binary64 computation produces zero. A zero
threshold includes it; the next representable threshold above zero excludes it.
That distinction is expected and tested.

Python's documentation explains
[binary floating-point representation](https://docs.python.org/3/tutorial/floatingpoint.html)
and [exact rational conversion from floats](https://docs.python.org/3/library/fractions.html).
A decimal display such as `0.87` is not a claim that its stored binary value is
exactly the rational number `87/100`.

## Inputs, identities and provenance

[`inputs.py`](../src/wikivector/selection/inputs.py) validates and copies accepted
vectors into arrays backed by immutable bytes. Mutating caller-owned arrays
later cannot change an accepted selection input.

A `CorpusBinding` declares a source identity, snapshot identity and complete row
count. A durable binding also carries the immutable storage-release reference,
canonical-document artifact and traceable-passage artifact. The storage adapter
uses Phase 3's independent `ReleaseReader`; it validates the release before
accepting its rows. Synthetic bindings are explicitly labelled `synthetic`.

Every row contains a `Passage`, vector and `SourceOccurrence`. Occurrences retain
the source/snapshot position and the full `SourceRevision`, including the source
URL, revision identity, timestamp, title and content hash. Input validation
requires unique, in-range source row positions whose counts exactly cover the
bindings. A repeated passage ID must retain identical passage metadata and
vector bytes. Conflicting duplicates are rejected.

An unchanged passage can occur in multiple snapshots. Its selected member keeps
all those occurrences. Text equality does not merge passages with different
passage IDs. The complete source-revision records and source links survive both
export formats. Full canonical/raw span provenance remains reachable through the
binding's existing document and traceable-passage artifacts in the source store.

The input fingerprint binds the complete embedding specification, resolved query,
source bindings, phrase-vector bytes, passage metadata, occurrence metadata and
passage-vector bytes. Sorting occurrence keys makes this fingerprint independent
of passage iteration order. Query phrase order remains part of the query
configuration; changing it can change an identity even though the selected set
is invariant.

The logical `selection_id` binds the result content and input fingerprint. It
excludes execution coverage partitioning, so changing only block/batch sizes can
retain the same identity. Coverage is still validated and serialized. The
export's result-artifact checksum and physical `export_id` bind that exact ledger.
All Phase 4 records are additive; the frozen Phase 1 `SelectionManifest` schema
has not been redefined to mean a Phase 3 storage release.

## Exhaustive completion accounting

[`scorer.py`](../src/wikivector/selection/scorer.py) accumulates qualifying matches
across every phrase batch for every passage block. Completion is constructed
only after the full scan.

Each block records a contiguous input-row interval, eligible and filtered row
counts, and contiguous phrase-batch intervals. Each phrase batch records the
number of eligible rows it compared. Validators require:

- Contiguous passage intervals starting at zero and ending at the input row
  count, with no omitted or duplicated interval.
- Eligible plus filtered rows equal every block's physical row count.
- Contiguous phrase intervals covering the entire phrase list for every block.
- Every phrase batch compared all eligible rows in its block, including an
  explicit zero when the whole block was filtered out.
- Global totals equal the sum of the block ledger and the declared source counts.

`eligible_rows * phrase_count` is the comparison count. Input rows count source
occurrences, while selected members count unique passage IDs; those counts need
not be equal. Empty sources and empty selected sets are valid. An empty phrase
list is invalid.

The result declares `exact` and `exhaustive-for-inputs`. This is a statement about
the supplied vectors and filters, not a guarantee that an embedding retrieves
all semantically useful Wikipedia material.

## Standalone immutable export

[`export.py`](../src/wikivector/selection/export.py) publishes into a dedicated
output artifact store, separate from Phase 3's source-release inventory.

| Object | Purpose |
|---|---|
| Complete `SelectionResult` JSON artifact | Pins the resolved query, provenance bindings, members, input fingerprint and complete coverage ledger. |
| JSONL parts | Canonical UTF-8 records, one complete selected passage per line. |
| Parquet parts | Explicit typed passage/match/source columns plus complete canonical `record_json`. |
| Final `SelectionExportManifest` | Identifies the result and every part, counts, ordered boundaries, member digests and physical partitioning. |

Payloads use immutable `objects/sha256/...` keys. A final manifest is stored at
`manifests/<export-id-digest>.json`. Its existence at the correct key is the
completion root; a directory containing only payload objects is incomplete.
The CLI's separate report is an operator convenience, not a substitute for that
root manifest.

Members have one global passage-ID order across both formats. Each part records
its format, index, global row start/count, first/last passage IDs, member digest
and byte checksum. Both formats must cover the same rows with matching
partitions. Empty selections produce one empty JSONL part and one schema-correct
empty Parquet part.

Parquet uses physical format 2.6, Zstandard compression, page checksums and an
explicit Arrow schema. Typed columns include `row_index`, passage/document/revision
IDs, text, best qualifying phrase/score, qualifying matches and source occurrence
links. `record_json` preserves every nested field from the strict selected-member
schema. The reader re-derives and checks the typed columns against that full
record, so inconsistent projections cannot silently discard or change provenance.

The writer round-trips every staged part, publishes it using Phase 3's target-side
immutable publication primitive, and independently verifies all stored parts
against the complete `SelectionResult`. It writes the final manifest last. A
repeated identical export is idempotent. Different output part sizes can produce
a different physical export identity while preserving the logical selection ID.

### Failures and verification guarantees

An error while writing, publishing or verifying a result/part prevents completion
manifest publication. Unreferenced content objects can remain after an interrupted
attempt. A failure after the final manifest has been linked is an uncertain
acknowledgement: a valid completion root may already exist. Reading or retrying
the same export resolves that outcome. This matches Phase 3's publication model
and does not imply rollback after durable publication.

`SelectionExportReader` verifies the complete result and **both** output formats
before returning a page or yielding its first row. It checks byte sizes/checksums,
record schemas, part layout, ordered IDs, row counts, source links and member
digests, then compares every row to the pinned result. Duplicated, omitted or
changed rows fail even if a corrupted part's byte checksum has been recomputed.
A corrupt final part prevents an apparently valid first page.

The verifier validates the result identity, ledger structure and all export
copies, and binds the declared input fingerprint through that result identity.
It does not recompute the fingerprint or rerun scoring from external source
vectors or prove that an independently supplied, consistently forged result was
computed correctly. Correct computation is established by the validated input
adapter, scorer and independent reference tests; the immutable export then binds
that result to its serialized copies.

### Ordered cursors

A `SelectionCursor` contains the logical selection ID, last returned passage ID
and its global ordinal. The next page starts strictly after that member. A cursor
must match all three fields in the verified selection; a foreign identity,
changed ordinal or inconsistent passage ID is rejected.

Because a cursor does not encode a part number, it works across different
physical partition sizes for the same logical selection. Every page still
performs full verification in this pilot. Cursor validation is a correctness
check, not a cryptographic authorization mechanism.

## Pilot limits and later optimizations

Metadata, accepted passage vectors, matches and the complete selected result are
held in memory. Blocking bounds the score tile; it does not yet make the complete
pipeline a streaming Wikipedia-scale implementation. Storage adapters and export
readers have explicit row/byte bounds. The export reader defaults to one million
selected rows, 256 MiB per result/part and 16 MiB per manifest; it also checks
Parquet's declared uncompressed column sizes before decoding. Python/Arrow object
overhead can exceed serialized byte counts.

Future work includes a streaming scanner/exporter, external sorting, service and
GPU implementations, and performance qualification at corpus scale. Those
implementations should reuse the query/provenance contracts and must reproduce
the Phase 4 arithmetic and membership oracle before claiming the same numerical
policy. Actual network-filesystem publication behavior remains subject to the
separate Phase 3 deployment qualification.
