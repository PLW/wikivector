# Phase 5 examples

`model-cache.json`, `source-snapshot.json` and `smoke-fetch-receipt.json` record
the explicitly fetched immutable E5 assets and 24-article smoke corpus. The
corresponding source pins and query plan live in `configs/phase5-smoke-*.json`.
Weights and the additional raw article texts are prepared by explicit fetch
commands, rather than bundled into the repository.

`controlled-configuration.json`, `controlled-selection.json` and
`controlled-replay.json` exercise the complete application with three authored
definitions and manually assigned three-dimensional basis vectors. Exactly the
Vector and Harbor passages qualify through their respective query phrases. This
is a plumbing/arithmetic example, with no semantic retrieval claim.

`e5-embedding-spec.json` and `query.json` describe the actual E5 baseline and the
five smoke phrases bound to it. The initial thresholds are illustrative.

Run `python scripts/phase5_examples.py` to verify the schemas, reviewed input
checksums, complete controlled workflow, exact membership and three replay
batchings offline. `--write` regenerates derived records and schemas, leaving the
reviewed model/source pins untouched. The script uses the installed application
package and imports only the test doubles from the repository's `tests` package.
