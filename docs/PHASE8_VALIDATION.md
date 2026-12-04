# Phase 8 validation record

This records observed local qualification of package **0.9.0**. The final
pull-request checks and PR body record the separate shared-image GitHub Actions
run and image ID. No local Docker daemon, GPU instance, or Lambda network mount
was available for this execution.

Machine-readable evidence: [phase8_validation.json](phase8_validation.json).
Deployment and reproduction commands: [PHASE8.md](PHASE8.md).

## Environment and package identity

The test environment used Python **3.12.16**, real PostgreSQL **16.14**, and real
Qdrant **1.17.0**. PostgreSQL ran with `fsync`, synchronous commits and full-page
writes enabled. Each live-server qualification owned an isolated temporary
cluster; no SQLite or embedded Qdrant substitute was used.

The source was built as a normal wheel and installed without dependencies or an
editable source path. **All 80 Python/SQL package files matched the installed
wheel byte-for-byte.** Final tests and smoke runs used that installed package
with `PYTHONPATH` unset.

| Identity | SHA-256 |
| --- | --- |
| Shared dependency lock | `d2b0ba03aabf8bdbb1519ccd7baf43abaec8f7db10b3437ca6dea77b14c10e75` |
| Locally qualified normal wheel | `45b8641553caf31311e7334fc2a9622555f871b8e25bb6bfbd76ecc74dcba227` |
| Canonical map of Python/SQL source hashes | `08a8d011366f7191ab4fdbb28c27df092c11cc0ec87ce97e02560dd0dbbd8272` |
| Unchanged migration 1 | `47d6baba1c16a283c47443aa8ddf8975ceacfba3e3dbfe33a898655c48535d33` |
| New migration 2 | `911b14e93dea11ae6a37ec5aeaed0c5e43503489db99ebc67843ed82401f1fc9` |

All **68 previous dependency pins remain unchanged**. Ten web-stack dependencies
were added, for 78 dependencies plus the project itself. The lock pins FastAPI
0.165.0, Uvicorn 0.55.0, Starlette 1.10.0 and HTTPX 0.29.0. The complete resolved
version inventory is in the JSON record. The Qdrant release archive was checked
against its published asset digest; archive and executable checksums are recorded.

## Final gates

| Gate | Observed result |
| --- | --- |
| Ruff and formatting | Pass; 221 Python files formatted |
| Strict mypy | Pass; 79 checked source/interface files |
| Frozen Phase 1–8 schemas and examples | Pass; Phase 8 adds 9 schemas and 4 reviewed JSON examples |
| Offline CPU unit tests | **1,766 passed; zero failures/skips**, 119.165 seconds |
| Real PostgreSQL/Qdrant integration | **63 passed; zero failures/skips**, 32.368 seconds |
| A10 and H100 Compose rendering | Pass; matching API/worker stores and namespaces |
| Explicit CLI bootstrap of real E5 corpus | Pass; migrate → import → validate → activate |
| Controlled live HTTP smoke | Pass; 6 vectors → 2 selected passages |
| Cached real-E5 live HTTP smoke | Pass; 236 vectors → 25 selected passages |
| Repeated real HTTP smoke | Same job, saved query vectors, completion manifest and member checksum; one acceptance |

Offline tests used `--disable-socket --allow-unix-socket`. Asyncio's internal
Unix socketpair is allowed; an explicit regression verifies that AF_INET/TCP
socket creation remains prohibited. Model and tokenizer downloads are absent
from the test path. One nonfatal upstream Starlette warning concerns its test
client's supported HTTPX compatibility; it is not a production API warning.

The 63 service tests comprise the existing **39** PostgreSQL catalog/worker tests
and **24** new live tests: 9 Qdrant, 11 HTTP and 4 serving-catalog/migration cases.
The real-service wrapper additionally rejects an empty or skipped acceptance
suite. Existing worker fault tests still exercise actual process interruption,
lease fencing, lost commit responses, capacity pause and accepted-output recovery.

## Real source-to-HTTP evidence

The saved real workflow contains four attributed articles: **Harbor**, **Large
language model**, **Transformer (deep learning)** and **Vector space**. Its 236
passages were encoded by the actual pinned E5 model. This local fixture's passage
encoding used CPU; it is not represented as an A10 CUDA run.

The Phase 8 smoke reused those committed 768-dimensional float32 vectors and
encoded five query phrases through the cached real E5 CPU adapter. No weights
were downloaded. It used four CPU threads and a query batch size of 32, checked
against the immutable release query profile.

The full HTTP run exercised a real loopback Uvicorn server, not only an ASGI test
client. Search returned qualifying evidence, body text and exact revision URLs.
Document lookup reconstructed a passage with its Unicode character offsets.
A CLI worker then completed the HTTP-submitted exhaustive job.

The result contained **25 passages**, reconstructed through **9 ordered HTTP
pages** and **4 JSONL plus 4 Parquet parts**. Every downloaded part matched its
manifest byte count and checksum. Both export formats reconstructed the same
ordered records as the pages and authoritative CLI replay.

| Saved identity | Value |
| --- | --- |
| Corpus release | `catalog-release:v1:2eabeedbe2c9c03872a1ea6f282b35a9e29a524a1c2d9707afa7e34690cde815` |
| Saved query-vector SHA-256 | `a2302077b8ef55ed989741099c92f2e505bb67792926d2aec7024560d9648a38` |
| Member SHA-256 | `8db4c278de85ac99a0cc660603e71f89148605eba2936762478b540d10bc3e7a` |
| Export-manifest SHA-256 | `87a6679e112f6c590abfa06219dbc6683efacce368c8eb00e0c65a795c9aa3ca` |

A second complete HTTP smoke, including a new API/encoder lifetime, reused the
same job and query artifact. It produced the identical completion manifest and
member checksum, and PostgreSQL contained exactly one accepted completion.
The JSON evidence retains its configuration, query profile, artifact references,
coverage ledger, final manifest and acceptance count.

## Specific correctness cases

The new tests establish idempotent import, exact point counts, payload/vector
alignment, source reconstruction and CPU/Qdrant filter agreement. Duplicate
passage occurrences collapse into one point while preserving their source links.
Missing/corrupt catalog descriptors, changed vectors, typed payload corruption,
unexpected points, and interrupted imports are detected or recovered explicitly.

HTTP tests cover invalid embedding spaces/profiles, body/result limits, duplicate
phrase hits, readiness before/after activation, concurrent idempotent submissions,
changed-payload conflicts, cancel/resume, pinned releases across alias changes,
rollback, cursor binding, incomplete-output rejection, and corrupted export bytes.
Accepted result retrieval still succeeds with Qdrant unavailable and the query
encoder closed.

The qualifying-reason regression supplies a candidate only through phrase A:
its score is approximately 0.92 against threshold 0.95. Re-scoring the complete
candidate union against all phrases finds B at approximately 0.87 against 0.85.
Only B is retained as qualifying evidence and as the best match. Assertions use
the exact saved float32 coordinates under the declared CPU arithmetic rule.

The schema upgrade test starts from the actual unchanged migration 1, preserves
an existing corpus release and active-pointer generation, rejects implicit
startup migration, and explicitly upgrades to migration 2. HTTP submission pins
and prepared-query attachment are guarded by real PostgreSQL transactions and
immutability triggers.

## ANN quality is a separate measurement

See [PHASE8_ANN.md](PHASE8_ANN.md) and both retained JSON reports. Each primary run
used 10,000 vectors, 768 dimensions, 32 queries and `k=10`; all vectors were indexed,
and telemetry proved that each measured approximate query used HNSW.

Mean recall@10 was **0.768750 at `hnsw_ef=256`** and **0.996875 at `1024`**. The first
run failed the declared 0.9 mean-recall criterion; its evidence is preserved.
These synthetic numerical measurements establish neither semantic recall over
Wikipedia nor filtered-query quality. Exact search was faster at this benchmark
size, so no speed advantage is claimed. They do not change exhaustive membership
semantics or qualify GPU scoring.

## Shared-image CI and target-host boundaries

The GitHub workflow builds the shared CUDA-capable image on a CPU-only Linux
runner, runs the complete offline gate, then starts real PostgreSQL/Qdrant and
executes the controlled HTTP smoke. Reports are uploaded as `phase8-cpu-reports`.
Its final run and image ID are recorded in the pull-request checks/body so that
those observations can refer to the exact published commit.

The local qualification above does not substitute for running `make smoke-http`
on the user's A10 with its saved CUDA-encoded corpus and actual mounts. The A10
guide supplies that command, `image-info`, persistent API/worker startup and the
host/container path mapping. H100 deployment, Lambda network-mount behavior,
whole-Wikipedia capacity, public-service authentication and GPU scorer
qualification remain separate explicit gates.
