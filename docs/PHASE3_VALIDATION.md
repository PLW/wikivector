# Phase 3 validation

Validated on **December 1, 2026, America/Los_Angeles**, using the installed
`wikivector-0.4.0` wheel on Linux x86_64 / Python **3.12.16**. The run did not use
a `PYTHONPATH` source override. The shared Docker image continues to use its
previously pinned Python base; the local wheel check is recorded separately.

Machine-readable results and actual installed versions are in
[`phase3_validation.json`](phase3_validation.json). The complete local
interruption report is [`phase3_local_qualification.json`](phase3_local_qualification.json).

## Observed checks

| Check | Result |
|---|---|
| Offline CPU unit suite, strict markers, sockets disabled | **738 passed**, 0 failures/errors/skips |
| Ruff lint and formatting | Passed, 71 Python files formatted |
| Strict mypy and protocol conformance | Passed, 27 checked files |
| Bash syntax | 17 scripts passed |
| Installed distribution compatibility | 49 packages compatible |
| Existing Phase 1 contracts/examples | 25 records, 21 schemas, 9 references verified |
| Existing Phase 2 examples | 2 documents, 6 passages, 12 eligible blocks, 18 records, 29 schemas |
| Original fixture hashes | 8 files verified, 0 downloads |
| Phase 3 examples | 17 schemas, all six vector/passage/source rows independently reconciled |
| Installed CLI demo and inventory | Passed; one stage, one release, 26 reachable files, no orphans or temporary files |
| CPU doctor | Exit 0; expected missing-model-cache and external-copy durability warnings |
| Basic doctor/help dependency isolation | No storage, PyArrow or Torch import |

All frozen Phase 1 contracts and Phase 1/2 golden examples remain byte-for-byte
unchanged. The dependency lock adds only `pyarrow==26.0.1`; previous pins remain
unchanged. No GPU, PostgreSQL, Qdrant, tokenizer fetch or model download was used.

## Independent alignment oracle

The reviewed Phase 2 attention and harbor fixtures provide two source revisions
and six passages. The manually written vectors are signed coordinate axes in
three dimensions. They are deliberately not an embedding-quality benchmark.

The resulting release has one document shard, three passage shards and three
embedding shards. A separate reader reopens stored bytes, verifies every hash
and physical schema, checks all mapping row positions, and joins every vector
to the exact expected passage, source revision and source URL. Repeating the
publication leaves the same 26 files and the same accepted stage/release.
Development/production receipt isolation reuses the identical object set.

Tests reject duplicate IDs, row-order/count mismatches, wrong dimensions/dtypes,
nonfinite or zero/nonunit vectors, invalid schemas, truncated files, appended
NPY bytes, changed checksums, incompatible policies and missing source records.

## Actual interruption and cross-filesystem exercise

The installed package was qualified with an **ext4** target and a distinct
**tmpfs** scratch/cache root under `/dev/shm`. The report records their different
device IDs and confirms a real cross-device copy with the source retained.
This is local filesystem evidence; **`network_mount_qualified` is false**.

Ten real subprocess `SIGKILL` cases passed: each of five publication boundaries
for a payload and each of five boundaries for its acceptance receipt. Before
receipt publication there was no accepted receipt; after the receipt link,
the complete result could be present with an uncertain acknowledgment. Two
identical retries resolved every case to exactly one accepted receipt.

Two writers were synchronized immediately before publication. Conflicting bytes
produced one winner and one immutable-key conflict; identical bytes produced one
stored result and two idempotent successes. Cache reads and eviction respected
the configured eight-byte test budget without changing durable objects.

The final fault-test inventory reconciled **62 files**: **47 reachable**, **5
unreferenced**, and **10 interrupted temporary files**, with **11 accepted stages**
and **1 release**. There were no missing/corrupt committed artifacts. The extra
objects and attempt files are deliberately retained evidence, not a cleanup
failure. The separate clean demo store has no such leftovers.

## Defects caught during independent review

- **Mutable input after archival:** the importer previously retained the caller's
  vector memory map after archiving it. A caller edit could then change derived
  shards. The importer now restores verified immutable vector/ID inputs and
  derives output only from those copies. Regression tests mutate the original
  files at the publication boundary.
- **Incomplete preflight audit reconciliation:** excluded-block, raw-exclusion
  and quality-flag counts now fail before publication, using the same complete
  validator as the independent reader.
- **Shared missing-input inventory:** a second receipt cannot be counted as valid
  merely because another receipt already encountered the same missing/corrupt
  input. Reconciliation tracks those failures across all roots.

## CI and remaining deployment gate

The GitHub workflow builds the one shared CUDA-capable image, runs `make check`
without network/GPU/services, runs `storage-check-local`, and publishes and
reconciles the oracle in that image. It retains `phase3-cpu-reports`, including
the image identity, actual package versions, unit results and storage reports.
The pull request checks record the observed remote CI result after publication.

This implementation environment has **no access to the user's A10/H100 or its
Lambda Filesystem**. The deployment gate therefore remains:

```bash
# Run on the A10 host, from ~/dev/wikivector.
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 storage-demo
make WV_TARGET=a10 storage-inventory
make WV_TARGET=a10 storage-check
make WV_TARGET=a10 image-info
```

`storage-check` requires the observed NFS/NFS4 target plus a separate local cache.
For an external-copy SSD setup, `storage-check-local` is appropriate and explicitly
leaves the network gate open. The checks qualify single-client process interruption;
they do not prove storage-server power-loss behavior or a second client's visibility.
The [deployment guide](PHASE3.md) explains the exact scope and host/container paths.
