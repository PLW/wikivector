# Phase 7 validation record

The implementation is version **0.8.0**, based on validated Phase 6 commit
`f0d0ae1a84deeb5b4d044d0c49718101db219335`. Local verification uses a normal
installed wheel with `PYTHONPATH` removed, Linux x86_64, Python 3.12.16 and all
68 distributions from the unchanged dependency lock. The installed 62 Python
files and packaged SQL migration match the checkout byte-for-byte.

PostgreSQL tests use the actual **16.14** server, built from the official source
archive after verification against its published SHA-256. `fsync`,
`synchronous_commit` and `full_page_writes` are enabled. The local build omits
optional readline, zlib and ICU support; it does not substitute SQLite or mock
PostgreSQL locking. The shared-image CI separately uses the pinned PostgreSQL
16.14 container and Python 3.12.14 application image.

## Observed checks

| Check | Result |
|---|---|
| Complete offline unit suite, sockets disabled, strict markers | **1,626 passed**, zero failures/errors/skips; 147 added since Phase 6 |
| Live PostgreSQL tests against the installed package | **39 passed**, zero failures/errors/skips |
| Ruff checks and formatting | Passed |
| Strict mypy | Passed; 63 source/interface files |
| Bash syntax | Passed; 29 scripts |
| Bundled fixture verification | Nine files verified; zero downloads |
| Phase 1–7 frozen schema/example gates | Passed; 144 schemas |
| Real model-library CPU startup with empty model cache | Passed; no weights loaded or downloads |
| Installed package versus checkout | 63 Python/SQL files match |
| Official Compose 2.39.4 configuration/interpolation | A10 and H100 pass |
| Controlled six-vector live worker demo and same-run repeat | Expected two members, one accepted completion, unchanged output bytes |
| Real E5/Wikipedia worker interruption qualification | All three actual `SIGKILL` boundaries pass |
| Simulated `ENOSPC`, explicit resume and replay | Paused/incomplete with zero acceptance, then exact baseline with one acceptance |

The [machine-readable validation record](phase7_validation.json) contains exact
test counts, resolved dependencies, checksums and commands. The local workspace
has no Docker daemon, NVIDIA device or Lambda mount; Compose resolution and a
staged image-filesystem check are not presented as container execution.

## Live catalog coverage

The PostgreSQL tests exercise concurrent explicit migrations; missing/newer or
checksum-incompatible schemas; two consumers competing for one or multiple jobs;
actual `SKIP LOCKED` behavior while another connection owns a row lock; lease
expiry and reclaim; stale workers; expired workers before reclaim; and expiry
after waiting for a lock. Lease timestamps are controlled through SQL in isolated
test schemas. Pure clock tests cover the exact inclusive expiry boundary. No
long sleeps approximate the lease protocol.

Additional cases cover concurrent idempotency-key reuse, changed payload conflicts,
versioned policy resolution, immutable release/policy/query references, direct SQL
attempts to alter frozen pins or decrease fencing tokens, cancellation/resume,
and an active-release change after a job is pinned.

Failure tests include an actual deferred PostgreSQL constraint trigger rejecting
the completion transaction at commit, while the previously published candidate
remains durable. Another test commits successfully and then loses the response;
reading the catalog resolves the ambiguous acknowledgement without publishing a
second accepted result. The accepted-completion table has one immutable row per
job, checked independently of candidate-file presence.

CLI tests exercise the complete installed application path: explicit migration,
workflow import, repeated submission, incomplete verification, one-shot worker,
successful verification, an idle retry, and exactly one accepted completion.
They compare body text, exact revision URLs, phrase evidence and membership with
the baseline. Encoder execution is prohibited while processing saved vectors.

## Real article and encoder evidence

The real fixture uses the four complete, attributed bundled revisions:
**Harbor**, **Large language model**, **Transformer (deep learning)** and
**Vector space**. Harbor is an unrelated control. The existing source exporter,
parser, shared input builder and chunker produce **236 passages**. The actual
pinned `intfloat/e5-base-v2` model and tokenizer are both revision
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`.

Model acquisition was a separate explicit step. Baseline passage/query execution
used CPU float32 with the existing 768-dimensional E5 specification and no
tokenizer truncation. Five phrases from the Phase 5 smoke query, each with the
declared 0.82 threshold, select **25 passages and 25 source occurrences**.
This is an engineering recovery fixture, not a topical recall benchmark or an
A10 encoder qualification.

The [fixture workflow evidence](phase7_fixture_workflow.json) retains source
revision identities and attribution, complete configuration, environment, artifact
references/checksums, the baseline workflow manifest and regeneration/replay
commands. Recovery uses the exact saved corpus and query vectors.

| Identity | Value |
|---|---|
| Workflow | `workflow:v1:733fe2aedeb29fddeee381b74ae362cbf08e707eaa1c05ea0ac109158405e7be` |
| Selection | `selection-result:v1:6ef90152ec04e74735e1a6a94beb04343477d110fb1449ae483afe5ed3a83c03` |
| Membership SHA-256 | `8db4c278de85ac99a0cc660603e71f89148605eba2936762478b540d10bc3e7a` |
| Saved query NPY SHA-256 | `a2302077b8ef55ed989741099c92f2e505bb67792926d2aec7024560d9648a38` |

## Actual process termination and recovery

The final qualification runs the installed package against live PostgreSQL and
imports the real fixture into separate immutable source/result stores. It waits
for a child-worker boundary handshake, sends `SIGKILL`, and verifies return code
`-9` before any test lease manipulation. A new worker then recovers the job.
The original workflow and imported source inventory stay unchanged.

| Interrupted boundary | State after kill | Recovery | Accepted completions |
|---|---|---|---:|
| Before output | Running; no candidate | Fence 2 → 3; recompute from pinned vectors | 1 |
| After durable output | Running; candidate present | Fence 4 → 5; verify and reuse identical bytes | 1 |
| After catalog commit | Completed | Fence remains 6; another worker finds no claim | 1 |

Every case retains the exact 25-member baseline and all revision links. Reuse
cases require the full durable result inventory to be unchanged across recovery.
The model runtime is not imported in killed workers, and recovery makes **zero
encoder calls**.

A separate injected disk-full error occurs before output. The job becomes
`paused`, remains incomplete and has zero accepted completions. Explicit resume
keeps all pins and finishes with the same 25 members and one acceptance. Across
the baseline, three interruption cases and capacity case, the report counts
**five accepted completions for five distinct jobs**.

The complete [recovery qualification](phase7_recovery_qualification.json) records
fences, states, completion references, checksums, source links and the verification
scope. It tests process interruption with the database and mounted storage still
available. It does not simulate a PostgreSQL crash, host power loss or loss of a
Lambda filesystem.

## Review corrections included before publication

The workflow importer now verifies the actual source-release row bound before
replaying selection. A schema-valid manifest can still misstate counts; tests
recompute such a manifest's content identity and require rejection before replay
or publication. Both the bounded reader and the comparison with recorded source
verification are exercised.

Validation jobs use a dedicated schema for each isolated store pair. The normal
worker schema remains separate, preventing ordinary workers from claiming demo
or qualification jobs whose artifacts they cannot read. The deployment tests
execute the documented Make commands with a recording Docker substitute and
check that the explicitly migrated schema matches the validation command.

The image includes the public Makefile, templates, CI definition and Phase 7
guide needed by those packaged tests, plus pinned Debian GNU Make. It never
copies private target environment files. Shared-image CI performs the actual
container build and runtime checks.

## Evidence and A10 gate

- [Resolved runtime and test results](phase7_validation.json)
- [Real fixture workflow and configuration](phase7_fixture_workflow.json)
- [Real-article process recovery](phase7_recovery_qualification.json)
- [Offline fixtures and examples](phase7_example_validation.json)
- [Weight-free model-library runtime](phase7_model_runtime.json)
- [A10/H100 Compose configuration](phase7_compose_validation.json)
- [Exact Make binary and packaged test inputs](phase7_packaging_validation.json)
- [Live controlled demo and identical retry](phase7_demo_validation.json)
- [Frozen Phase 7 examples](../examples/phase7/catalog.json)

The PR's `wikivector-cpu` workflow builds the shared image, runs packaged offline
checks, then explicitly starts and migrates PostgreSQL for live tests and the
controlled demo. Its `phase7-cpu-reports` artifact records the actual image ID,
source revision, dependency lock and test reports. Inspect the workflow run for
the exact PR head. No registry image is published by this phase.

On the A10, follow the complete [Phase 7 deployment sequence](PHASE7.md). The
target-host acceptance requires `make check`, `catalog-test`, the controlled demo,
and `jobs-recovery-check` using the existing actual-encoder Phase 5 workflow.
The wrappers print the actual host report paths; `/data/...` belongs to containers.
Retain the Phase 3 qualification for the configured artifact filesystem and a
verified preservation plan for PostgreSQL as well as immutable artifacts.
