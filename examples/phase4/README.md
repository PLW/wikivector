# Reviewed Phase 4 selection oracle

`oracle.json` is hand-authored. Its six normalized passage vectors, six phrase
vectors, thresholds and seven expected result sets are arithmetic fixtures.
Their content labels include useful and unrelated passages, but no semantic
encoder or retrieval-quality claim is involved.

The basis/half-coordinate vectors reuse the initial Phase 0 oracle's arithmetic
design. The A/B regression uses normalized float32 query vectors with first
coordinates 0.92 and 0.87. The exact stored-coordinate scores are
`0.9200000166893005` and `0.8700000047683716`. A fails its 0.95 threshold; B passes
0.85 and is the only inclusion reason. Comparisons never use rounded displays.

`selection-input.json` is a complete, strictly typed synthetic input for the
`inclusive_union` case. Each `*.selection.json` has all qualifying matches,
source occurrences and a complete 2-row/1-phrase coverage ledger. Each
`*.export.json` records the two-format, 2-row-part export, and each verification
record shows independent readback. The content references describe bytes
reproduced by the CLI; the ephemeral example-builder store is not committed.

`storage-query.json`, its phrase-ID/embedding sidecar, and the small NPY query
matrix are a separate hand-written basis query for the existing Phase 3 storage
oracle. Its three-dimensional test embedding space is intentionally distinct
from the four-dimensional Phase 4 selection oracle.

`scripts/phase4_examples.py` verifies all expected members/scores, exact equality
with the independent reference under four batchings, both export formats, JSON
record round trips, schemas and checksums. `--write` refreshes derived examples
and schemas after review. It never changes `oracle.json`.

The vector and textual fixtures here are project-authored and licensed CC0-1.0,
as with the original hand-authored test fixtures. Synthetic source URLs use
`example.org`; they are traceability labels and are never fetched.
