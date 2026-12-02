# Synthetic contract examples

These examples are hand-authored source content plus deterministic test vectors.
`fixturewiki` and `example.invalid` are explicit fixture identifiers; they do not
claim to identify real Wikipedia pages or downloaded model revisions. The two
texts cover attention and an unrelated harbor. Real attributed Wikipedia fixtures
remain under `tests/fixtures/wikipedia/`.

Start with `source_revision.json`, `canonical_document.json`, and `passage.json`.
Then read `embedding_spec.json`, `query_spec.json`, `threshold_policy.json`, and
`resolved_query.json`. Finally inspect the shard manifests, `release.json`, and
`selection_manifest.json`. `catalog.json` maps every example to its record class.

Two distinct snapshot memberships refer to the same source revision. The example
release references shard-manifest JSON by logical path, byte hash, byte count and
shard ID. Payloads are small local files, so the example gate verifies them all.

The example selection scans only its two-row synthetic corpus and uses the fake
encoder's numerical vectors. It demonstrates record linkage and inclusive
threshold semantics; it measures no topical or semantic retrieval quality. Its
thresholds are not recommendations for a real encoder.

From the project root, run `python scripts/contract_examples.py` to verify the
committed examples, exported schemas, cross-record links and artifact checksums.
Use the shared container via `make contracts-check` on the A10. Regeneration is a
separate explicit `--write` operation, followed by review.
