# Phase 2 validation: version 0.3.0

Validation recorded on 2026-11-30. The package was built as a normal wheel and
installed on Linux x86_64 with Python 3.12.14. The final commands imported the
installed package from `site-packages`, with no `PYTHONPATH` override. The
environment contained the 47 non-CUDA distributions used from the shared lock,
plus WikiVector. Torch/CUDA distributions were not installed for this CPU check.

The shared dependency lock adds `mwparserfromhell==0.7.2`; all existing version
pins are retained. The existing `tokenizers==0.22.2` pin is now also a direct
package dependency. No Phase 1 record schema or golden example was changed.

## Observed checks

| Check | Result |
|---|---|
| Installed-package offline unit suite | **512 passed**, zero failures/errors/skips; strict markers and sockets disabled |
| Cached actual E5 tokenizer integration | **14 passed**, zero failures/errors/skips; sockets disabled |
| Ruff lint and formatting | Passed across 54 Python files |
| Strict mypy and protocol conformance | Passed across 19 checked files |
| Bash syntax | All 14 shell scripts passed |
| Phase 1 examples | 25 records, 21 schemas and nine artifact references verified |
| Phase 2 reviewed examples | Two documents, six passages, 12 covered blocks, 18 JSON records, 18 verified artifacts and 29 schemas |
| Original fixture inventory | Eight files verified; zero downloads |
| Installed dependency compatibility | All 48 installed distributions compatible |
| CPU doctor | Exit 0; expected missing full-model-cache and unverified external-storage warnings |
| Installed-package Wikipedia fixture pipeline | Four complete article revisions; 236 passages; all 644 eligible blocks covered |

The original 315 Phase 1 unit tests remain in the suite. New cases cover parsing,
the small source adapter, strict tokenizer cache validation, input construction,
chunking, immutable example verification and end-to-end artifact publication.
Tests include source/hash corruption, duplicate documents, strict JSON failures,
Unicode span reconstruction, whole-input overflow, metadata changes, stable
snapshot-independent passage IDs, neighbors, overlap, coverage gaps, incomplete
receipt rejection and a simulated storage-flush failure before publication.

The ordinary unit gate neither downloads a tokenizer nor loads the real cached
tokenizer. The explicit integration gate opens the verified pinned snapshot
from local storage and makes no network requests or model-weight loads.

## Actual-tokenizer boundary evidence

Repository: `intfloat/e5-base-v2`.
Revision: `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`.
Both tokenizer metadata and model configuration declare capacity 512.

| Controlled case | Observed result |
|---|---|
| Reviewed short passage with title/section metadata | 17 complete tokens, including two special tokens; exact IDs asserted |
| Unicode query | 10 complete tokens; offsets index the original Unicode string |
| Query at capacity | 512 complete tokens admitted |
| One token beyond capacity | 513 complete tokens rejected with an explicit split instruction |
| 384 content tokens and 96 metadata tokens | 484 complete tokens for the controlled repeated-word case |
| Default chunk windows over 900 repeated tokens | Content counts 384, 384, 228; measured overlaps 48, 48 |
| Complete-input capacity reduced to 480 | Rechunked content counts 380, 380, 136; first complete input exactly 480 |
| Reviewed short definition | 12 complete tokens with exact IDs asserted |
| Stored golden examples | Re-tokenized and re-chunked exactly; explicit regeneration reproduced their bytes |

These component sums describe particular controlled strings. Production
admission never assumes additivity: a separate actual WordPiece test demonstrates
that token counts can change at a concatenation boundary.

A further real-tokenizer regression uses a deliberately tight custom policy:
prefix `inter`, content `netsection`, and a three-token complete-input budget.
The feasible pieces `net` and `section` produce `internet` and `intersection`,
respectively. The chunker now recovers the later fitting boundary instead of
rejecting the second piece. Two constructed-protocol regressions cover the same
class of nonmonotone count behavior. This custom-prefix test is not a recommended
retrieval configuration; the default `passage: ` policy is unchanged.

The separate hand-authored review oracle in
`examples/phase2/reviewed_expectations.json` specifies canonical text, block kinds,
section paths, source URLs, representative raw spans, passage spans and token
counts. `scripts/phase2_examples.py --write` does not modify this oracle or the
two original wikitext sources. Default verification reparses and validates the
stored records without opening a tokenizer cache; the explicit integration gate
also recomputes token IDs and passage boundaries.

## Real article smoke run

The exporter used the original attributed fixture bytes and exact revision pins.
The installed `wikivector passages` command produced:

| Article | Eligible blocks | Passages | Largest complete input |
|---|---:|---:|---:|
| Harbor | 29 | 6 | 322 tokens |
| Large language model | 187 | 71 | 404 tokens |
| Transformer (deep learning) | 172 | 64 | 399 tokens |
| Vector space | 256 | 95 | 406 tokens |
| **Total** | **644** | **236** | **406 tokens** |

All passage spans reconstruct from canonical documents, and their source
references reconstruct from original wikitext. The output receipt names and
hashes the retained source JSONL, source snapshot, parsed documents and passages.
All four final artifact sizes and checksums were independently read back and
verified. `phase2_fixture_run.json` preserves this receipt; the larger generated
JSONL outputs are reproduced by `make passages-demo`, not committed to Git.

The run records 599 retained unsupported-template occurrences, 41 unrendered
media occurrences, one unsupported-tag occurrence and one unparsed-markup
occurrence. Chunking also records 36 token-based overlap fallbacks, 28 atomic
block splits and one sentence split. These are audit results, not parsing errors
silently discarded from the corpus. In particular, the 457 template flags in
Vector space make clear that local wikitext parsing is not template expansion.

The fixture run establishes traceability and token-budget correctness for these
inputs. It does not establish semantic retrieval quality, corpus-wide recall,
full Wikipedia throughput, or training-data fitness.

## Deployment checks still required on the target host

Docker is not installed in the implementation environment, and no A10/H100
driver/container qualification was performed here. The environment report leaves
`image_digest` and `driver` unset rather than inventing target-host evidence.

On the already qualified A10, after fetching the Phase 2 branch:

```bash
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 tokenizer-fetch
make WV_TARGET=a10 tokenizer-check
make WV_TARGET=a10 passages-demo RUN_NAME=phase2-review1
make WV_TARGET=a10 gpu-doctor
make WV_TARGET=a10 image-info
```

Retain `image.json`, `doctor-cpu.json`, GPU reports, `unit-tests.xml`,
`tokenizer-tests.xml` and the passage run's `run.json` in the configured report
and artifact roots. The host reports supply the actual image identity, driver
and complete resolved package versions. Use the corresponding H100 profile for
its later deployment gate.

`phase2_validation.json` records the implementation environment and observed
checks. The automatic GitHub CPU workflow builds the shared image and runs the
offline gate; its result must be checked separately. The added manual tokenizer
workflow separates cache preparation from offline integration. Neither workflow
claims GPU qualification.
