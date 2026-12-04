# Phase 6 validation record

The implementation is version **0.7.0**, based on the validated Phase 5 commit
`b11089dee335d1adb982f14bbc965e4f8ca33c27`. Validation used a normal installed wheel
with `PYTHONPATH` removed, Linux x86_64, Python 3.12.16 and the unchanged shared
dependency lock. The wheel's Python modules were checked byte-for-byte against
the source checkout. The Docker base remains pinned to Python 3.12.14; the
repository's shared-image CI is the separate check of that packaged runtime.

## Source mutation correction

The A10 failure in
`test_initial_checksum_and_midstream_mutation_are_detected` exposed a real
completion-check gap. If timestamps appear unchanged after a same-size rewrite,
the running ingestion checksum can still match the inventory: it describes the
bytes already read, including bytes retained by Python or the decompressor.
Disabling Python buffering alone cannot detect edits behind the read cursor.

The reader now uses an unbuffered source descriptor and performs a fresh bounded
SHA-256 verification of that same descriptor before successful file exhaustion.
It retains the earlier metadata and ingestion-digest checks. A failed final
verification produces terminal `source_changed`, and the pipeline records an
incomplete manifest while retaining earlier receipts for audit. This adds one
sequential source-byte pass; schemas, identities and model pins are unchanged.

Nine new regression cases cover unchanged and rewritten plain/bzip2 inputs,
small feeds and already queued pages, and a rewrite after a durable batch
receipt. Only timestamp fields are held constant; inode and size checks remain
real. Before the correction, all four rewritten-reader cases and the new
pipeline case failed. The four unchanged-reader controls passed. No sleeps or
timestamp-resolution assumptions are used.

Follow-up checks included focused source tests and the full unit suite against
a normally installed wheel with `PYTHONPATH` removed. All pytest runs disabled
sockets:

| Check | Observed result |
|---|---|
| Reader, inventory and pipeline tests | **98 passed** |
| Complete offline unit suite | **1,479 passed**, zero failures/errors/skips |
| Cached genuine dump integration | **1 passed**; all 77 outcomes reconcile |
| Ruff checks and formatting | Passed; 127 Python files |
| Strict mypy | Passed; 50 source/interface files |
| Installed Python modules versus checkout | All 49 files match byte-for-byte |

The [source mutation validation record](phase6_source_mutation_validation.json)
records the before/after results, source and wheel checksums, resolved versions
and commands. The exact GitHub check for the corrected branch records the shared
Docker image result separately. The earlier evidence below remains the original
Phase 6 implementation qualification.

## Initial implementation checks

| Check | Observed result |
|---|---|
| Offline unit tests, sockets disabled, strict markers | **1,470 passed**, zero failures/errors/skips |
| Added since Phase 5 | **153 unit tests** |
| Cached genuine dump integration, sockets disabled | **1 passed**; all 77 source outcomes reconcile |
| Ruff checks and formatting | Passed, 127 Python files |
| Strict mypy | Passed, 50 source/interface files |
| Bash syntax | Passed, 27 scripts |
| Installed dependency consistency | Passed, all 69 packages compatible |
| Bundled fixture verification | 9 files verified; zero downloads |
| Phase 1–6 schema/example gates | All passed offline |
| Weight-free real-library runtime probe | Passed; actual AutoModel/BertModel imports, writable `/tmp/torchinductor` |
| Official Docker Compose 2.39.4 schema/interpolation | A10 and H100 both passed |
| Real pinned E5 dump ingestion and process recovery | Passed on CPU |
| Complete artifact inventory reconciliation | 203 reachable files; zero missing, corrupt, temporary or unreferenced files |

The XML tests include concatenated bzip2 streams, shared-offset index grouping,
namespaces, redirects, duplicate source occurrences, conflicting revisions,
missing/deleted/empty text, Unicode titles and byte spans, text byte/SHA-1 checks,
malformed records/streams, source mutation, DTD rejection and parser bounds.
A 5,000-page generated stream stays below the test's 6 MiB bound for
`tracemalloc`-tracked allocations.

Pipeline tests cover interruption after preparation, encoding, release, ingest
stage, accepted receipt and checkpoint publication; uncertain publication
acknowledgements; local SQLite loss; pending-work reuse; exact EOF accounting;
configuration mismatch; corrupted or oversized artifacts; duplicate/current
revision conflicts; and reconciliation of both committed and resumable files.

The handwritten example has seven source outcomes, three accepted revisions
(including one empty revision), two stored vectors and **one selected passage**.
The independent reference and blocked scorer agree under three batching choices.
Its score is exactly 1.0 and its source link resolves revision 101. JSONL/Parquet
export and fresh-state replay pass. Controlled vectors establish contracts and
plumbing; they do not measure semantic retrieval quality.

## Genuine dump source evidence

The pinned **English Wikipedia 2026-11-01** dump sample retains 14,671,220 bytes
of original download material: dump status, complete indexes, six complete
compressed page units and the XML header. Three shard names were selected from
the full 71-shard inventory by a recorded seed/hash rule. Six unique stream
offsets contain 600 candidates, yielding a deterministic 64-page pilot and a
disjoint 13-page structural stress set.

The 77 source page entries reconcile as:

- **24 accepted revisions**, producing **244 passages** with the real pinned E5
  tokenizer and shared chunker.
- **41 redirect exclusions** and **12 namespace exclusions**.
- **Zero failed page or stream outcomes**.

The candidates cover several namespaces and diverse article subjects. The
structural set records its missing second math example explicitly. This clustered
engineering sample supports ingestion/recovery qualification; it is not a uniform
Wikipedia sample or a topical recall benchmark.

Derived XML checksums:

| File | Bytes | SHA-256 |
|---|---:|---|
| `pilot.xml` | 176,579 | `010bfd6dc295dc89b4efddc4863d977704a8680b72bfdb120804549a85dbe763` |
| `stress.xml` | 87,499 | `fd5b3f52cd3e533776ecc95098c3570d9ff1cdb48910b5728ec9908ad3b15868` |

Index files were verified against their official whole-file SHA-1 and pinned
SHA-256. Compressed ranges were checked against exact HTTP 206 range/size and
SHA-256 pins; the unfetched parent shard checksum is not claimed as verified.
Offline verification regenerates sampling decisions and both derived XML files
from retained raw material. Preserve that cache because upstream dated URLs can
eventually rotate out.

## Actual process kill and recovery

The final qualification executed the installed package with the actual cached
`intfloat/e5-base-v2` model, revision
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, on CPU. Model and tokenizer downloads
were disabled. Encoder microbatches contained at most 16 rows and source batches
at most eight outcomes.

The worker was killed by **SIGKILL after the first nonempty accepted batch receipt
and before its checkpoint**. Its committed prefix contained eight page outcomes,
four accepted revisions and **106 vector rows**. The checkpoint was confirmed
absent.

A fresh process repaired the missing checkpoint and encoded exactly **138 new
rows**, completing 244 total rows. All 21 previously published artifacts retained
their checksums. The final journal contains 11 accepted batches and nine ordinary
Phase 3 vector releases.

A separate standard-library XML reader reconciled each original page ID, title,
revision ID, decoded-text checksum, admission outcome and exact revision URL.
The independent release reader resolved all 244 unique vector rows to the correct
passage and source revision and checked each revision's passage count.

The harness then removed its own disposable local state and started another
process with an encoder that raises if used. Recovery reused the same final
manifest with **zero new encoded rows and no model load**. A subsequent installed
`wikivector dump run` invocation also reported `reused=true`, `complete=true`,
`status=pass` and zero new encoded rows.

The legacy storage inventory now validates Phase 6 journal roots and resumable
head work explicitly. The completed qualification store has **203 files, all
203 reachable**, 20 accepted stage receipts, nine storage releases and no
reconciliation problems. No automatic cleanup is implemented.

## Evidence files

- [Resolved environment and results](phase6_validation.json)
- [Real-model crash/recovery qualification](phase6_recovery_qualification.json)
- [Final artifact inventory](phase6_artifact_inventory.json)
- [Installed CLI reuse report](phase6_cli_reuse.json)
- [Actual-library CPU startup probe](phase6_model_runtime.json)
- [Both resolved Compose profiles](phase6_compose_validation.json)
- [All example/fixture gate outputs](phase6_example_validation.json)
- [Reviewed Phase 6 schema/example catalog](../examples/phase6/catalog.json)

Paths in these JSON reports identify the validation workspace. Use the host-path
mapping and wrapper output in [the deployment guide](PHASE6.md) to locate results
on your A10.

The GitHub PR's `wikivector-cpu` job builds the one shared CUDA-capable image,
runs packaged tests without network/GPU/models/services, and retains the actual
image and environment reports as `phase6-cpu-reports`. Consult that exact PR
check and artifact for the image ID and source revision used by CI. No registry
image is published by this phase.

## Remaining target-host gate

This workspace has no Docker daemon, NVIDIA device or Lambda network mount.
Compose resolution is not evidence that those resources work on the A10. After
updating and rebuilding the shared image, execute:

```bash
make WV_TARGET=a10 check
make WV_TARGET=a10 dump-fetch
make WV_TARGET=a10 dump-sample-verify
make WV_TARGET=a10 dump-pilot DUMP_RUN_NAME=phase6-review1
make WV_TARGET=a10 dump-verify DUMP_RUN_NAME=phase6-review1
make WV_TARGET=a10 dump-recovery-check DUMP_RUN_NAME=phase6-recovery1
make WV_TARGET=a10 image-info
```

The pilot and recovery wrappers default to CUDA. They reuse the successful Phase
5 model cache, start no services and print host paths for their reports.
The actual configured artifact mount must retain its Phase 3 publication
qualification. External-copy mode additionally needs its separately verified
durable archive. Process interruption does not simulate host power loss.

Independent hardware encoders need not generate bit-identical new coordinates.
Recovery preserves already committed vector bytes; future selection continues
to use the same authoritative CPU numerical rule over saved vectors. Parallel
source scheduling, whole-corpus streaming selection and GPU scoring remain
separate subsequent milestones.
