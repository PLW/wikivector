# Phase 4 validation record

## Observed local results

Validated package **wikivector 0.5.0** as an installed wheel on Linux x86_64,
Python **3.12.16**, without a development `PYTHONPATH` override. The package import
resolved to the virtual environment's `site-packages` directory.

| Gate | Observed result |
|---|---|
| Entire offline CPU suite | **1,095 passed**, zero failures, errors or skips |
| New Phase 4 tests | **357** |
| Ruff lint and format | Passed; **93 Python files** |
| Strict mypy | Passed; **38 source files** including the protocol checks |
| Bash syntax | Passed; **18 scripts** |
| Original fixture verification | **8 verified files**, zero downloads |
| Phase 1–3 schema/example gates | Passed; their committed schemas/examples are unchanged |
| Phase 4 schema/example gate | **26 schemas**, **7 handwritten cases**, **4 batching choices** |
| Installed CLI selection/export | Two different passage/phrase/part partitions produce identical logical selections |
| Shared dependency lock | Byte-for-byte unchanged from the consolidated main |

The exact local environment, resolved dependency versions, counts, elapsed test
time and limits are in [phase4_validation.json](phase4_validation.json).
The installed CLI's two complete seven-case reports are preserved in
[phase4_cli_review.json](phase4_cli_review.json).

## What the tests establish

The independent scalar implementation was written before the blocked scorer.
It uses its own accumulation loop and inclusive comparison. The blocked path
performs separate float64 multiply/add operations in the same coordinate order.
The implementations agree exactly on member sets and scores; membership checks
do not use an approximate tolerance.

Tests cover empty and all-match selections, different per-phrase thresholds,
inclusive and adjacent-float boundaries, phrase addition and threshold
monotonicity, passage and phrase permutations, arbitrary blocking choices,
metadata filters, source-occurrence merging, absence of top-k/document caps,
qualifying-only best matches, and deterministic lexicographic ties.

The explicit A/B regression retains only B as the inclusion reason. Its stored
float32 coordinate produces the exact policy score `0.8700000047683716`, displayed
as 0.87; the higher A score `0.9200000166893005` fails A's 0.95 threshold.

Independent rational diagnostics use `Fraction` and an exact summation-error
bound on random vectors through 768 dimensions. Diagnostic error bounds do not
modify inclusion. Handwritten basis and half-coordinate expectations are checked
with exact equality.

Independent review found two runtime arithmetic hazards: active non-nearest
rounding and subnormal flushing. Both were fixed and independently reproduced
against the new rejection guards. Six isolated, compiler-free Linux subprocess
cases exercise upward, downward, toward-zero, DAZ, FTZ, and combined DAZ/FTZ
environments. Each restores the original environment; no arithmetic state leaks
into the parent test process.

Input tests reject nonfinite/zero/wrong-dimension/wrong-dtype vectors, incompatible
embedding spaces, misaligned phrase IDs, duplicate or omitted source slots,
conflicting duplicate passages, malformed JSON and corrupted later source
partitions. Accepted arrays are snapshots backed by immutable bytes. Actual
Phase 3 published releases are joined through the independent reader, including
multiple releases with repeated passage identities and preserved source links.

Coverage validators reject omitted or duplicated passage intervals, missing
phrase batches, incomplete comparisons, and inconsistent totals. A late scan
failure cannot yield a completed result.

Export tests cover full JSONL/Parquet readback, complete source occurrences,
empty exports, stable ordered cursors across repartitioning, strict checksums,
forged/recomputed part checksums, duplicate/omitted members, inconsistent Parquet
projections, corrupt later parts, and output failures. Final manifests are
published only after both formats match the pinned complete selection result.
Tests also preserve the existing uncertain-acknowledgement behavior when an error
occurs after an immutable manifest has already been linked durably.

## Shared-image and deployment evidence

The Linux GitHub Actions workflow builds the same CUDA-capable image used on the
A10/H100, executes the installed-package checks with networking disabled, runs
the Phase 3 local interruption qualification and storage inventory, then executes
the seven-case selection CLI twice with different batching and part sizes.

The image gives Hypothesis an explicit writable `/tmp/hypothesis` cache, alongside
the existing temporary Ruff/mypy/pytest caches. This resolves the first CI run's
warning about the read-only `/app/.hypothesis` default without changing test logic.

The workflow uploads `phase4-cpu-reports`, containing the image identity, resolved
environment versions, test reports, storage reports, both selection reports and
the synthetic selection artifacts. The observed run URL, conclusion and image
identity are recorded in the pull request after the workflow finishes. This
committed local report does not substitute a prediction for that CI result.

No A10 or H100 host was accessed during local validation. The Phase 4 arithmetic
gate is CPU-only. GPU selection, real encoder quality, full-Wikipedia streaming,
and qualification of the user's actual Lambda network mount remain outside this
gate. Run [the deployment commands](PHASE4.md) on the target instance.

## Deliberate compatibility and scope decisions

All Phase 1 records and Phase 1–3 golden schemas/examples are preserved. Phase 4
uses additive result/export envelopes because the frozen Phase 1 release ID and
the Phase 3 storage-release ID belong to distinct identity domains. The historical
Phase 3 golden-example generator explicitly pins its original 0.4.0 receipt
version; normal live demo runs record the current installed package version.

This initial oracle retains bounded input metadata, vectors and results in RAM.
Row and serialized-byte limits fail explicitly; they never truncate a successful
selection. Export verification independently checks all serialized rows and the
completed ledger against the pinned result, but it does not rerun scoring against
external source vectors. The [selection contract](SELECTION.md) documents these
boundaries and the authoritative numerical rule in full.
