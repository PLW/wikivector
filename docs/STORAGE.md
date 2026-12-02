# Storage across GPU regions

## Phase 3 implementation

Version 0.4.0 implements the POSIX artifact store described in
[Phase 3](PHASE3.md): target-side temporary files, guarded immutable publication,
Parquet/NPY shards, receipts, shared releases, a bounded local cache, and verified
inventory. `external-copy` remains supported for staging, while
`make storage-check` qualifies an attached NFS mount. `make storage-check-local`
exercises local semantics and explicitly leaves the network durability gate open.

Logical keys and manifests remain independent of their root. A complete copied
store can be independently verified at its new root. There is still **no direct
object-store adapter or automatic transfer scheduler** in this increment.
Region-separated A10/H100 instances can retain their established external-copy
workflow; attaching a local SSD path does not turn it into durable NFS storage.
The version 0.1.1 notes below describe the earlier bootstrap behavior.

## Decision and scope

GPU-local working storage and the durable archive are separate roles. Either
GPU instance can use its SSD for parsing, embedding, vector scans, PostgreSQL,
Qdrant and temporary files. Completed immutable artifacts can be archived in
an external object store or on a MacBook/external disk and restored to another
instance in any region.

For full-corpus work, the recommended archive is managed S3-compatible object
storage. Cloudflare R2 Standard is a candidate when repeated downloads to GPU
hosts are common; Amazon S3 is another sound option. Select after measuring
representative upload/download throughput from the actual Lambda region.
Provider prices, transfer charges and API capabilities should be checked at
selection time. Region-independent access does not imply identical performance
from every region or a copy physically stored in every region.

For a small initial pilot, the MacBook can hold the primary verified archive.
The Mac initiates an SSH pull from A10 and an SSH push to H100. The two GPU
instances can be used sequentially, and the Mac does not need a public server
endpoint. Its disk capacity and sustained upload bandwidth determine whether
this remains practical as the corpus grows. Keep another independent verified
copy of valuable releases.

## What version 0.1.1 implements

```bash
bash scripts/01_init_environment.sh \
  --target a10 \
  --storage-mode external-copy \
  --artifact-root /home/ubuntu/wikivector-data/a10/artifacts
```

The same mode works with `--target h100` and its own local working directory.
The generated environment records `WV_STORAGE_MODE=external-copy`. The doctor
warns that external durability has not been verified. CPU/GPU checks remain
independent of remote archive access.

This increment **does not implement an S3 adapter, a transfer scheduler, or a
release publication/verification client**. It removes the unnecessary NFS-only
bootstrap constraint and accurately labels the local state. A working local
path is not proof of a recoverable backup. Do not pass an S3 URI into the POSIX
`--artifact-root` field; a future remote archive URI is separate configuration.

`lambda-nfs` mode preserves the existing verified-mount behavior. CI scratch
mode remains separate and cannot be selected for H100. Existing environment
files and credentials are preserved; conflicting rerun requests fail rather
than silently selecting different storage.

## Publication contract for the next artifact-storage increment

1. Finish and close a local immutable shard or application-consistent backup.
2. Record its logical path, byte count and SHA-256 in a release manifest.
3. Transfer payloads under a unique release or content-addressed prefix.
4. Verify the uploaded objects using supported provider checksums. Retain the
   application SHA-256 and verify downloaded bytes against it.
5. Publish the release manifest only after all referenced payloads are committed.
6. Restore into temporary local files, verify, then make the local release
   available. Select releases explicitly at first; a shared mutable pointer is
   a later operation with its own concurrency control.

A directory copy is not a multi-file transaction. Multipart ETags are not a
portable full-file content hash. Qualify the provider's actual conditional-write
and checksum operations rather than assuming every S3-compatible service
implements every AWS S3 feature.

Keep live PostgreSQL and Qdrant data on the GPU's working disk. Archive a valid
PostgreSQL backup and a Qdrant snapshot or rebuildable canonical data. Copying
the live database directories does not by itself produce a consistent backup.
Completed exports, passages, vectors, manifests and chosen checkpoints are
archive candidates; disposable caches and temporary files need not be copied.

## Mac relay example

The following commands illustrate the future completed-release convention.
They assume a source release named `r001` already exists and contains a complete
`SHA256SUMS` manifest. Phase 0 does not yet generate these releases.
Use an existing disk with enough space, verify the SSH host identity through
your normal SSH setup, and run both transfers on the Mac.

```bash
mkdir -p "$HOME/WikiVectorArchive/incoming/r001"

rsync -rt --partial-dir=.rsync-partial --progress -e ssh \
  ubuntu@A10_HOST:/home/ubuntu/wikivector-data/releases/r001/ \
  "$HOME/WikiVectorArchive/incoming/r001/"

cd "$HOME/WikiVectorArchive/incoming/r001"
shasum -a 256 -c SHA256SUMS
```

After successful verification, publish that directory as a completed local
release under `releases/r001`, with a same-filesystem rename to a previously
unused destination. Until then, consumers must ignore the incoming directory.
Only terminate the source instance after the external copy and manifest have
been verified. Then create the destination staging directory and transfer:

```bash
ssh ubuntu@H100_HOST \
  'mkdir -p /home/ubuntu/wikivector-data/incoming/r001'

rsync -rt --partial-dir=.rsync-partial --progress -e ssh \
  "$HOME/WikiVectorArchive/releases/r001/" \
  ubuntu@H100_HOST:/home/ubuntu/wikivector-data/incoming/r001/

ssh ubuntu@H100_HOST \
  'cd /home/ubuntu/wikivector-data/incoming/r001 && sha256sum -c SHA256SUMS'
```

Verify and publish the destination release before opening it for computation.
The Mac only needs to be powered, awake and connected during transfers; the GPU
can compute independently after its required working copy is present.
Inspect `rsync --version` on both machines. The example uses `--progress` rather
than assuming support for the newer `--info=progress2` flag. No destructive
mirror or delete operation is part of this workflow.

## Primary references

- [Lambda Filesystems and remote access](https://docs.lambda.com/public-cloud/filesystems/)
- [Lambda imports and exports](https://docs.lambda.com/public-cloud/importing-exporting-data/)
- [R2 pricing](https://developers.cloudflare.com/r2/pricing/)
- [R2 S3 compatibility](https://developers.cloudflare.com/r2/api/s3/api/)
- [R2 data location](https://developers.cloudflare.com/r2/reference/data-location/)
- [Amazon S3 pricing](https://aws.amazon.com/s3/pricing/)
- [S3 object integrity](https://docs.aws.amazon.com/AmazonS3/latest/userguide/checking-object-integrity-upload.html)
- [rsync manual](https://download.samba.org/pub/rsync/rsync.1)
- [shasum](https://perldoc.perl.org/shasum)
- [PostgreSQL filesystem backups](https://www.postgresql.org/docs/16/backup-file.html)
- [Qdrant snapshots](https://qdrant.tech/documentation/snapshots/)
