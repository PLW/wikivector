# Catalog and durable selection jobs

Phase 7 adds PostgreSQL coordination to the existing immutable artifact workflow.
Workers select from saved passage and query vectors using the authoritative CPU
selector. They preserve the Phase 4 membership, numerical, filtering, and export
contracts. They do not encode queries again or require Qdrant or an HTTP server.
Deployment commands and host qualification are described in [PHASE7.md](PHASE7.md).

## Authorities and records

| Component | Authoritative responsibility |
| --- | --- |
| Source artifact store | Canonical revisions, passages, row mappings, vectors, storage releases, and the `CatalogRelease` descriptor. |
| Result artifact store | Saved query NPY and `PreparedJobQuery`, selection/export parts, `JobCompletion`, and a guarded candidate pointer for each job. |
| PostgreSQL catalog | Immutable release/policy references, active pointers, pinned job inputs, current lease, and accepted completion. |
| Worker | Read and verify artifacts, compute outside transactions, publish durable candidates, and request fenced catalog acceptance. |

The [catalog records](../src/wikivector/catalog/records.py) and
[job records](../src/wikivector/jobs/records.py) are frozen, versioned schemas.
`CatalogRelease` binds an embedding specification to nonempty, unique storage
release references and their total vector row count. `PreparedJobQuery` binds a
`QuerySpec` to saved little-endian float32 NPY bytes and exact phrase-row order.
Both use canonical content identities. Passage bodies and vector coordinates
remain in artifacts; PostgreSQL stores their metadata and references.

Schema version 1 has seven tables: `schema_migrations`, `artifact_references`,
`releases`, `policies`, `active_releases`, `jobs`, and `job_completions`.
The schema also owns the `fencing_tokens` sequence. The
[migration](../src/wikivector/catalog/migrations/0001_catalog.sql) rejects ordinary
updates/deletes of immutable registry rows, freezes job inputs, prevents decreasing
tokens, and prevents changes to a completed job. Constraints require complete
acceptance fields together and allow at most one `job_completions` row per job.

## Explicit migration and startup compatibility

[`Catalog(dsn, schema="wikivector")`](../src/wikivector/catalog/repository.py)
is inert at construction. `Catalog.migrate()` is the sole migration entry point;
the operator invokes it with `wikivector catalog migrate`. An advisory transaction
lock serializes migrations for the chosen schema. Existing version or checksum
mismatches fail rather than being repaired. Published migration bytes must remain
unchanged; future schema changes require a new migration/version implementation.

`Catalog.check_schema()` requires PostgreSQL 16 or newer and exactly the expected
migration ledger version and SHA-256. It checks that ledger, not a full fingerprint
of every live SQL object. The migration checksum is available through
`wikivector.catalog.repository.migration_checksum()` and catalog check reports.
`JobQueue`, `SelectionWorker`, and repository operations check compatibility.

A future API startup hook should use the same helper and fail startup on an
incompatible schema. It must not call `migrate()` automatically:

```python
from wikivector.catalog.repository import Catalog
from wikivector.jobs.queue import JobQueue

catalog = Catalog(config.services.postgres_dsn.get_secret_value(), schema=schema)
status = catalog.check_schema()  # Compatibility only; no DDL.
queue = JobQueue(catalog)
```

The schema name is validated and SQL identifiers are quoted. DSNs are omitted
from catalog diagnostics. Core configuration and CPU/GPU doctor checks remain
usable without connecting to the catalog.

## Releases, policies, and active pointers

`publish_catalog_release()` in [jobs/artifacts.py](../src/wikivector/jobs/artifacts.py)
verifies the referenced storage graph before publishing its descriptor.
`Catalog.register_release(record, artifact)` verifies the descriptor reference
and registers immutable metadata; it performs no filesystem reads. Direct callers
must publish and verify durable bytes first. Workers independently verify them.

An active pointer is separate from its release. `Catalog.activate(namespace,
label, release_id, expected_generation=...)` provides compare-and-swap updates:
generation `0` means the label must be absent, creation produces generation `1`,
and changing the release increments it. Repeating the current release does not
increment the generation. Omitting the expected generation permits an ordinary
serialized update. Existing release records remain unchanged.

`Catalog.register_policy()` keys an immutable `ThresholdPolicy` by policy ID and
version. Repeating identical content succeeds; different content at the same key
raises `CatalogConflict`. Use a new policy version for changed thresholds.

## Submission identity and permanent input pins

[`JobQueue.enqueue(request)`](../src/wikivector/jobs/queue.py) serializes concurrent
submissions for the same logical key, including when no job row exists yet.
The job ID derives from `(namespace, idempotency_key)`; `request_sha256` hashes the
entire canonical request, including selector, prepared query, and batching options.

On the first submission, the queue resolves the explicit release or active label,
loads any versioned policies, validates embedding compatibility, and saves the
release descriptor/reference and complete `ResolvedQuery` in one transaction.
Actual query vector bytes and their descriptor must already be published. The job
pins both through its prepared query; the queue registers both artifact references.

An identical retry returns the existing job **before resolving the active label
again**. A changed request with the same idempotency key raises `CatalogConflict`.
An active-release switch or a new policy version cannot change a queued, running,
paused, or completed job. Submit a new key for new intent; retrying an old key does
not resume failed work or rerun completed work. `resume()` is an explicit action.

The [application helpers](../src/wikivector/jobs/application.py) import a verified
saved workflow or publish supplied query vectors. The [CLI](../src/wikivector/jobs/cli.py)
provides `prepare-query`, `submit`, `submit-vectors`, and `submit-workflow`.

## Claims, database time, and fencing

`claim(worker_id, namespace=..., lease_seconds=..., job_id=None)` selects a queued
job or an expired running job in a short transaction using `FOR UPDATE SKIP LOCKED`.
It assigns a new sequence token, records the worker ID, and establishes a lease
using PostgreSQL time. Optional `job_id` restricts the claim to that job.
Worker processes should use unique IDs; the CLI generates them by default.

PostgreSQL documents `SKIP LOCKED` for competing queue consumers; skipping locked
rows does not provide a general consistent read or strict FIFO guarantee. See
[PostgreSQL 16 SELECT: locking clauses](https://www.postgresql.org/docs/16/sql-select.html#SQL-FOR-UPDATE-SHARE).
Tokens increase across claims/reclaims within a schema; sequence gaps are valid.

`heartbeat(claim, lease_seconds=...)` locks the job and renews only the matching
running worker/token while the existing lease is still unexpired. An expired
worker cannot revive its lease even if nobody has reclaimed the job yet.
Completion and state changes apply the same ownership rule after locking.
Lease equality with the current database time counts as expired.

The queue uses `clock_timestamp()`, which advances during a statement, rather than
a timestamp fixed at transaction start. This matters after waiting for a lock.
See [PostgreSQL 16 current date/time functions](https://www.postgresql.org/docs/16/functions-datetime.html#FUNCTIONS-DATETIME-CURRENT).
The injectable `Clock` in [jobs/leases.py](../src/wikivector/jobs/leases.py) supports
pure tests; worker-local time never authorizes SQL completion.

Artifact verification, CPU scoring, and publication happen outside the
claim transaction. Heartbeats use separate short connections/transactions. Current
connection limits are 10 seconds to connect/acquire locks, 60 seconds per statement,
and 30 seconds idle in a transaction. Expiry and fencing still decide authority.

## Durable output and acceptance

[`SelectionWorker.run_once()`](../src/wikivector/jobs/worker.py) loads the pinned
artifact graph, runs complete CPU selection, and publishes export parts followed
by deterministic completion bytes and a guarded job candidate pointer. Existing
Phase 3 filesystem synchronization, checksum, and immutable-key rules apply.
`JobCompletion` binds job/request/release/query identities to the export; worker
IDs, lease tokens, and acceptance timestamps are deliberately absent from it.

Before acceptance, `verify_candidate()` checks the complete artifact graph,
export coverage, and equality with authoritative CPU selection. On recovery the
worker replays CPU selection from saved vectors and can reuse identical candidate
bytes. Checksums alone cannot establish membership completeness.

`JobQueue.complete(claim, candidate)` assumes that durable verification has already
occurred. It locks the row, requires the current worker/token, running state, and
unexpired lease, and atomically writes the completed job plus its unique immutable
completion row. It checks database time again before leaving the transaction.
Only this committed transaction accepts the output. File presence is insufficient.

Exact replay with the accepted worker, token, and candidate returns the original
acceptance. A different token, worker, or candidate is rejected.
`acceptance_count(job_id)` must be `1` for a completed job.

| Failure point | Durable interpretation and next step |
| --- | --- |
| Before output | No candidate is required; reclaim an expired running job and recompute. |
| After durable output, before successful commit | Candidate remains unaccepted; reclaim, verify/reuse it, then complete under the new claim. |
| Commit may have succeeded but acknowledgement was lost | `CommitUncertain`; read `queue.get(job_id)` and recognize only the exact accepted candidate/worker/token. |
| After a confirmed commit | Job is completed and cannot be claimed again; no second acceptance or output publication is needed. |
| Lease lost or heartbeat access uncertain | The worker cannot authorize completion; inspect durable state and allow lease recovery. |

Fault hooks exist at `before_output`, `after_output`, `before_catalog_commit`, and
`after_catalog_commit`. A failed commit cannot roll back already published files.
Unaccepted candidates/objects need future reachability-aware cleanup; this phase
adds no automatic artifact garbage collection.

## Cancellation, resume, and capacity

`cancel(job_id)` clears ownership and prevents the current worker from completing;
it does not synchronously kill the process. Repeated cancellation is idempotent.
`resume(job_id)` changes paused, failed, or cancelled work to queued while keeping
all input pins; the next claim receives a higher token. Resuming queued work is a
no-op. Running work recovers through lease expiry. Completed work cannot be
cancelled or resumed. Candidate bytes may be reused after a valid resume.

This phase materializes a bounded corpus and result in CPU memory. Passage/phrase
batch sizes bound score blocks, not total resident corpus memory. `WorkerOptions`
defaults to at most 1,000,000 rows and 512 MiB of total output; deployment wrappers
use a smaller 100,000-row default. Metadata/query-vector reads have 16 MiB limits;
the export reader additionally caps each bounded read at 256 MiB. Queries contain
at most 256 phrases. These limits do not establish whole-Wikipedia throughput.

Workers can enforce minimum free disk and smaller row/output budgets. Capacity
exhaustion, including detected `ENOSPC`, `EDQUOT`, or memory exhaustion, produces
an incomplete paused job when the lease permits that transition. Invalid artifacts
produce an incomplete failed job. Catalog uncertainty leaves work recoverable;
it must not be reported as a successful completion. Raise the appropriate resource
budget or correct the underlying failure before explicit resume.

## Store routing, permissions, and qualification scope

**Operator contract: every `(catalog schema, namespace)` uses one logical source
store and one logical result store.** All its submitters and workers must see those
same immutable keys/bytes. Physical mount paths may differ between machines.
Source/result roots must be separate and nonoverlapping. Current constructors
check that local separation; they do not register or enforce a cross-worker store
binding in PostgreSQL. A worker pointed at another store can claim unreadable work.

Keep development and production mutable namespaces separate. Shared immutable
release bytes are useful when consistently visible to their consumers. Validation
runs with isolated stores require isolated, explicitly migrated schemas; do not
place their jobs in a queue consumed by ordinary workers using different roots.

Namespaces provide routing, not database authorization. Schema/role grants must
provide any required security boundary. The development Compose setup does not
provision separate migration and runtime roles. A production runtime role should
have required schema/table/sequence access without migration ownership, DDL,
trigger-disabling, or blanket deletion privileges. Never put DSNs in job payloads,
reports, command-line arguments, or committed configuration.

Real PostgreSQL tests exercise contention, expiry, fencing, idempotency, alias
changes, commit ambiguity, and cancellation. Recovery qualification kills known
worker subprocesses at explicit boundaries and compares membership with the saved
fixture baseline. It covers worker interruption while PostgreSQL and storage remain
available. Database backup/restore, failover, host power loss, and network-filesystem
durability require separate operational qualification; persistence alone is not a
backup. Preserve both the catalog and its referenced immutable artifact graph.
