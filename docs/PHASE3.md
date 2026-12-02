# Phase 3: publish immutable artifacts

Version **0.4.0** implements the first artifact backend and an independently
verifiable release format. The backend runs on a POSIX filesystem; an attached
Lambda Filesystem is the durable deployment target and instance SSD holds the
bounded, disposable cache. Existing `external-copy` staging remains usable.

This branch is based on Phase 2 commit
`570b24c1b47aac9a00723fd38793fd77aaf2fca1`. It changes no frozen Phase 1 record
or Phase 1/2 golden example. The shared dependency lock adds
`pyarrow==26.0.1` and preserves every existing pin. There is one shared image.

## Implemented modules

| Module | Responsibility |
|---|---|
| `storage/base.py` | Logical keys, typed failures, artifact references, checked reads and the backend protocol |
| `storage/fs.py` | Target-side publication, guarded restore, checksums and a bounded pinned cache |
| `storage/shards.py` | Explicit Parquet schemas, NPY validation, row mappings and partition preparation |
| `storage/manifests.py` | Accepted-stage receipts, release publication, independent readers and inventory reconciliation |
| `storage/importer.py` | Import a verified Phase 2 run plus explicitly ordered precomputed vectors |
| `storage/demo.py` | Six hand-constructed vectors joined to reviewed Phase 2 passages |
| `storage/qualification.py` | Actual subprocess interruption, contention and mount observations |

Importing or using CPU/GPU `doctor` remains independent of Arrow, storage readers,
encoders and databases. The storage commands themselves never download weights
or tokenizer assets and never start services.

## Keys, records and namespaces

| Logical key | Meaning |
|---|---|
| `objects/sha256/ab/<full-sha256>` | Verified immutable bytes, shared across namespaces |
| `namespaces/dev/stages/<logical-stage-hash>.json` | One accepted development output set |
| `namespaces/prod/stages/<logical-stage-hash>.json` | One accepted production output set |
| `releases/<storage-release-hash>.json` | Shared immutable release root |
| `.wv-*.tmp` in a destination directory | Uncommitted attempt; never a release reference |

The stage key hashes the stage name, implementation/version, configuration hash
and ordered inputs. It excludes outputs. Thus repeating the same successful
operation produces the same receipt; a different output set for that logical
stage conflicts rather than becoming a second accepted result. Dev and prod
have distinct receipt paths even when they reuse identical object bytes.

A10 configuration selects `dev`; H100 selects `prod`. There is no mutable
`latest` pointer. A production reader can explicitly select an existing release
whose provenance includes a development receipt; it need not republish that
release merely to read it. A deliberate acceptance in another namespace creates
its own receipt and release identity while reusing identical payload objects.

The original `ArtifactRef`, `ShardManifest` and `StageReceipt` retain their exact
meaning. New `ShardDescriptor` records embed the frozen `ShardManifest` and add
physical layout/configuration information under the `storage-shard:v1` identity
domain. New `StorageRelease` uses `storage-release:v1`, binding complete source
provenance and descriptor references. It is an explicit new envelope, not a
silently changed Phase 1 `Release` schema. Its v1 scope is **one Phase 2 build and
one source snapshot**. Multiple builds require a future additive release format.

## Publication protocol

For every payload, descriptor, stage receipt and release root:

1. Create a unique temporary file in the final destination directory.
2. Copy input bytes there, even when the source is on another filesystem.
3. Flush, set read-only file permissions and `fsync` the file.
4. Verify its complete size and SHA-256. Shard publication additionally checks
   Parquet/NPY format, row counts, IDs, values and declared layout before accepting it.
5. Publish the closed file with `link(2)`. An existing destination is never
   overwritten. Identical verified bytes make the operation idempotent;
   conflicting bytes raise `ArtifactConflictError`.
6. `fsync` the containing directory. Newly created and existing ancestor
   directories are synchronized too, covering an interrupted `mkdir` retry.
7. Remove the attempt name and synchronize the directory after successful cleanup.

All output objects precede the guarded stage receipt. All accepted receipts and
their referenced data precede the release manifest. `publish_release` independently
validates the complete source-to-vector read path before exposing a release root.
A scratch-to-archive move is never the publication boundary.

An interrupted operation **before the receipt link** has no accepted receipt.
An interruption **after the receipt link** can leave a complete visible receipt
whose durable acknowledgment was lost. That is an uncertain outcome, not a
rollback. Re-reading or retrying the identical operation verifies the bytes and
resolves it. Tests cover both cases; no code claims every interruption leaves
an absent receipt.

Uncommitted objects can remain after a failed attempt. Readers follow verified
release/receipt references, never a directory listing of payloads. Inventory
reports orphans and attempt files separately. It performs **no deletion**.
Future cleanup needs quiescent publishers or a coordinated grace/lease policy;
a concurrently changing or corrupt inventory is not a safe deletion plan.

This backend assumes cooperating processes and a stable directory hierarchy.
It rejects symlinks and nonregular files. Read-only mode bits and checksums
protect the application contract; they are not a WORM storage system against
an administrator modifying files. Synchronization failures propagate.

## Shard formats and alignment

Canonical `Passage` and `CanonicalDocument` records use Parquet 2.6 with explicit,
nonnullable Arrow schemas. Lists, Unicode, strict scalar types, source IDs and
text hashes survive round trips. Page checksums are written and checked on read;
whole-file SHA-256 and byte count remain the portable integrity boundary.

Vectors use NPY **1.0**, dtype **`<f4`** (little-endian float32), shape
`(row_count, dimension)` and **C order**. The reader checks the raw header,
including the order flag, and exact file length; truncation and trailing bytes
both fail. Object arrays/pickle, float16/float64, nonfinite values, zero vectors,
wrong dimensions and nonnormalized rows are rejected. Float32 L2 norm tolerance
is `1e-5`, matching the frozen encoder boundary. No vector is silently normalized
or downcast. Lossless float32 byte-order/contiguous-layout conversion is allowed
when preparing a new shard.

Each mapping row records:

- Local row index and global row index.
- Passage, document, revision and canonical-document IDs.
- Exact passage text SHA-256.

Partition boundaries preserve the declared input order. Duplicate passage IDs
are rejected across the complete input before any partition is prepared; readers
also reject duplicates across committed partitions. Every descriptor records
configuration identity and its global starting row. Embedding descriptors bind
dimension, row count, dtype, byte order, layout, mapping format and both checksums.

The independent reader verifies the entire release before yielding its first
row. It checks source revision bytes, canonical text, all passage spans, coverage,
neighbor links, policies, audit counts, Parquet records, mappings and vector
shape/values. Each returned vector is an independent read-only copy. Recorded
tokenization structure is verified without loading a tokenizer; real-tokenizer
validation remains the separate Phase 2 gate.

The high-level importer requires `VectorRowIds` containing the exact ordered
passage IDs. It rejects a permutation instead of guessing a realignment. It
archives the inputs, restores verified private copies of the vector and ID
artifacts, and derives shards from those copies. Changes to the caller's original
vector file after publication cannot change derived output.

## Cache and current scale boundary

The default artifact cache budget is **20 GiB of file payload bytes**, independent
of the tokenizer cache. A cache lease verifies the content hash, repairs a corrupt
disposable copy, reserves incoming space and evicts least-recently-used entries.
Oversized objects fail rather than silently exceeding the limit. Metadata and
filesystem allocation overhead are not part of the payload-byte limit.

The first cache implementation holds one SSD-local `flock` for the complete
read lease. This serializes readers and prevents eviction of an active file.
Nested same-root leases are rejected. No cache lock provides publication
coordination on NFS; immutable publication uses the filesystem's no-replace link.

The pilot importer/reader is bounded, not a full Wikipedia XML worker. Source
limits remain Phase 2's 64 MiB / 10,000 revisions. Provenance JSONL has a 256 MiB
per-file limit, the reader has an explicit 1,000,000-row limit, and the CLI's
ordered vector-ID record has the general 2 MiB JSON configuration limit.
Passage/provenance metadata are held in memory; vectors are read one partition
at a time. Scratch preparation is separate from the bounded artifact cache and
requires its own free space. Default partitions contain at most 65,536 rows.

Idempotent publication currently recopies the payload to a target-side temporary
file before accepting the existing key. This favors a simple uniform protocol
but consumes extra temporary space and I/O on a large retry. Streaming ingestion,
concurrent cache leases and optimization of that path are later work.

## Update and run on the A10

All commands in this section run **on the A10 host**, from the checkout. They
invoke the container through the supplied wrapper; no interactive Docker shell
is needed.

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch --track origin/phase/03-immutable-artifacts
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

If the local branch already exists, use `git switch phase/03-immutable-artifacts`
and `git pull --ff-only origin phase/03-immutable-artifacts` instead. Preserve
local changes before switching; no command above resets or removes work.

Existing private `deploy/a10.env` and data remain in use. A previously generated
image tag can still say `phase2`; `dev-build` rebuilds that configured tag with
the new source. Confirm the actual installed version:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool wikivector --version
# wikivector 0.4.0
```

Publish the manually specified six-vector oracle, then reconcile it:

```bash
make WV_TARGET=a10 storage-demo
make WV_TARGET=a10 storage-inventory
```

Repeating `storage-demo` is safe and should identify the same accepted stage and
release. This demo uses the `dev` namespace even on H100. It contains useful and
unrelated example passages, but its vectors test storage alignment only.

| Location | Container path | Host path |
|---|---|---|
| Immutable store, default | `/data/artifacts/store/` | `<WV_ARTIFACT_HOST_PATH>/store/` |
| Artifact cache, A10 | `/data/cache/artifact-cache/dev/` | `<WV_CACHE_HOST_PATH>/artifact-cache/dev/` |
| Demo report | `/data/reports/storage-demo.json` | `<WV_REPORT_HOST_PATH>/storage-demo.json` |
| Inventory | `/data/reports/storage-inventory.json` | `<WV_REPORT_HOST_PATH>/storage-inventory.json` |
| Qualification report | `/data/reports/storage-qualification.json` | `<WV_REPORT_HOST_PATH>/storage-qualification.json` |

The demo script prints both container and host paths. Discover the release key
and verify it without copying any files out of Docker:

```bash
WV_RELEASE_KEY="$(
  bash scripts/compose.sh a10 run --rm --no-deps tool python -c \
    'import json; print(json.load(open("/data/reports/storage-demo.json"))["release"]["path"])'
)"

bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector storage verify --release-key "$WV_RELEASE_KEY" --json \
  --output /data/reports/storage-release-verification.json
```

The committed receipt/release keys live under `store`; the human-readable reports
live outside it and can be refreshed. No PostgreSQL or Qdrant service is needed.

## Qualify the actual mount

For an attached Lambda NFS Filesystem and local SSD cache:

```bash
make WV_TARGET=a10 storage-check
make WV_TARGET=a10 image-info
```

The wrapper records host `findmnt` evidence and runs the qualification in the
same image against the actual bind mount. The Python report records kernel
mount IDs/root fields, filesystem type, devices, image identity and installed
versions. It creates a unique isolated evidence directory under
`/data/artifacts/phase3-qualification/`; it does not touch existing releases.

The qualification performs ten actual subprocess `SIGKILL` cases: five payload
boundaries and five receipt boundaries. It verifies precommit absence and
postcommit uncertain acknowledgment separately, then retries twice to establish
one accepted receipt. Two synchronized writers test both identical and
conflicting publication. It also checks cross-device copying, cache eviction,
the independent vector/source oracle and reconciliation after the failures.

If your established setup uses `external-copy` on instance SSD:

```bash
make WV_TARGET=a10 storage-check-local
```

That can pass local publication checks, but `network_mount_qualified` remains
false. Do not relabel an SSD directory as persistent to satisfy the gate.
Full network qualification requires the actual NFS target and a separate local
cache. A local CI pass does not establish the NFS gate. These process-crash tests
do not simulate server power loss or validate another host's visibility. Before
multi-host use, verify the same selected release independently from the other
instance; storage-service durability remains a provider guarantee.

## Publish real precomputed vectors

Phase 3 accepts vectors but does not compute semantic embeddings. The next
encoder phase can call the Python API directly. The CLI takes a completed Phase
2 passage run, a normalized float32 NPY matrix, a strict `VectorRowIds` JSON record
and the complete compatible `EmbeddingSpec` JSON. The IDs must be in precisely
the same order as the Phase 2 traceable passage records.

Example **run on the A10 host**, using input paths visible inside the container:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector storage publish \
  --passage-run /data/artifacts/phase2/phase2-review1/passages \
  --vectors /data/artifacts/precomputed/vectors.npy \
  --vector-ids /data/artifacts/precomputed/vector-ids.json \
  --embedding-spec /data/artifacts/precomputed/embedding-spec.json \
  --namespace dev --partition-rows 65536 --json \
  --output /data/reports/storage-publication.json
```

Those three precomputed files must actually exist; the storage oracle does not
create semantic vectors for the 236-passage real-article run. Publication returns
the release reference and accepted receipt reference. Use the returned release
key with `storage verify` and retain the complete reachable object set.

## H100, regions and future backends

The same commands use `WV_TARGET=h100`, with production acceptance selected by
`configs/h100.yaml`. Use a separate mutable workspace/cache and requalify the
actual destination filesystem. A shared durable root can reuse immutable objects
when both instances can access it; different regions need a verified transfer
or a future direct object-store backend. Lambda's region constraint has not
been removed by this code.

An externally copied store retains logical keys and manifests unchanged.
Copy into a new staging root, keep it separate from the active store, then run
`storage inventory` and independently verify the explicitly selected release
at that root. Never assume copying live directories is a multi-file transaction.
This increment does not implement an S3 adapter or transfer scheduler.

The draft Phase 3 PR is stacked on `phase/02-traceable-passages`. Merge/rebase
the earlier phases before retargeting it to `main`. If earlier changes are
squashed, replay only the Phase 3 commit on the new base; do not merge or copy
an old complete tarball over the checkout.

## Primary technical references

- [Linux link(2): no replacement and cross-filesystem restriction](https://man7.org/linux/man-pages/man2/link.2.html)
- [Linux fsync(2): file and directory synchronization](https://man7.org/linux/man-pages/man2/fsync.2.html)
- [NumPy NPY layout, dtype, byte order and memory mapping](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html)
- [Apache Arrow Parquet serialization and page checksums](https://arrow.apache.org/docs/python/parquet/parquet.html)
- [Lambda Filesystems: regional scope and attachment](https://docs.lambda.com/public-cloud/filesystems/)
