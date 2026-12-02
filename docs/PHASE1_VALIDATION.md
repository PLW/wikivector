# Phase 1 validation: version 0.2.0

The package was built offline as a normal wheel and installed on Linux x86_64,
Python 3.12.14. Final tests imported that installed package without a PYTHONPATH
override. The environment used the exact hashes/versions of 46 non-CUDA packages
from the shared dependency lock, plus WikiVector. CUDA packages were not installed
for this CPU-only implementation check. The lock and pinned base/service image
references are byte-for-byte unchanged from version 0.1.1.

| Check | Observed result |
|---|---|
| Installed-package unit suite | **315 passed**, zero failures/errors/skips; strict markers and sockets disabled |
| Phase 0 regression tests | All original 63 retained and passed |
| Phase 1 identity cases | 50 passed |
| Phase 1 contract cases | 60 passed |
| Phase 1 filter cases | 82 passed |
| Query/configuration cases | 43 passed |
| Protocol/output-boundary cases | 11 passed |
| Connected-example cases | 6 passed |
| Ruff lint and formatting | Passed across 30 Python files |
| Strict mypy and protocol conformance | Passed across 10 checked files |
| Bash syntax | All 11 shell scripts passed |
| Frozen JSON example gate | 25 records, 21 exported schemas and nine artifact references verified |
| Original fixtures | Eight files verified; zero downloads |
| Installed distribution compatibility | All 47 distributions compatible |
| CPU doctor | Exit 0; expected missing-cache and unverified external-storage warnings |

The examples validate both individual schemas and connected source, document,
passage, shard, release, resolved-query and selection records. Checks include
actual local artifact bytes, vector shape/dtype/norms, passage-row order, source
membership, receipt IDs, threshold resolution and eligible/selected counts.
Corruption and unsupported-filter cases are tested separately. Golden canonical
hash and document-ID vectors were also independently checked with OpenSSL before
being frozen into the identity tests.

The examples use hand-authored content and deterministic test vectors. Their
successful validation is not a semantic retrieval-quality result. Qdrant filter
translation was checked against literal reviewed REST examples and independent
CPU truth tables; no live Qdrant service comparison was run.

## Target-host gate

This execution environment has neither Docker nor an exposed NVIDIA GPU, so the
new Docker image was not built or executed here. The Phase 1 changes add no CUDA
or service requirement. On the already qualified A10, run:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

The same shared image now includes the examples/schemas, and `make check` runs
the example gate alongside lint, type checks, fixtures, unit tests and CPU doctor
with networking disabled. Service/model/GPU checks remain separate operations.

No external archive publication/restore, real encoder execution, live database
integration, full Wikipedia ingestion or corpus-wide selection was executed.
Those are subsequent implementation and qualification steps.

`phase1_validation.json` records actual versions and results for this run.
`VALIDATION.md` and `validation.json` retain the earlier Phase 0 evidence.
