# Phase 5 validation record

## Initial Phase 5 validation

The installed **WikiVector 0.6.0 wheel** completed the offline CPU gate, actual
cached E5 CPU integration, and a complete source-to-selection run over the 24
pinned Wikipedia articles. A separate process reproduced the stored-vector
selection with networking and model/tokenizer imports explicitly blocked.
The subsequent numeric-UID deployment correction is recorded below; these
initial counts and checksums remain historical evidence for the original run.

| Check | Observed result |
|---|---|
| Offline CPU unit tests | **1,307 passed**, zero failures/errors/skips |
| Added offline tests since Phase 4 | **212** |
| Actual cached E5 CPU integration | **11 passed**; two CUDA tests deliberately deselected |
| Ruff lint and format | Passed; **109 Python files** formatted consistently |
| Strict mypy | Passed; **44 files** including core protocol conformance |
| Bash syntax | Passed for **22 shell scripts** |
| Deployment wrappers on a `noexec` temporary filesystem | **8 passed** in an isolated mount namespace |
| Original fixture integrity | **8 verified**, zero downloads |
| Phase 1–4 examples | Passed; prior golden files and schemas unchanged |
| Phase 5 example gate | **12 additive schemas**, 24 article pins, five phrases, exact controlled workflow and three replay batchings |
| Actual model fetch | Six pinned files fetched explicitly; both cache receipts verified |
| Actual source fetch | All 24 pinned revisions fetched and checked; offline recheck passed |
| Complete real CPU workflow | **24 documents → 1,001 passages → 54 selected passages** |
| Exhaustive comparisons | **5,005** eligible passage–phrase pairs |
| Standalone saved-vector replay | Exact selection/member digest and phrase evidence preserved |
| Real Compose parser | Both A10 and H100 configurations passed with official Compose v2.39.4 |

Machine-readable evidence is in [phase5_validation.json](phase5_validation.json),
[phase5_cli_review.json](phase5_cli_review.json),
[phase5_cpu_workflow_manifest.json](phase5_cpu_workflow_manifest.json), and
[phase5_compose_validation.json](phase5_compose_validation.json). The copied
workflow manifest is an audit record of the local run; the full immutable run
tree is produced by `make smoke-cli` on the deployment host.

## Exact dependencies and packaged-code checks

The local environment used Linux x86_64, Python 3.12.16 and the **unchanged shared
dependency lock**, including Torch 2.11.0+cu128, Transformers 4.57.6, tokenizers
0.22.2, NumPy 2.5.5 and PyArrow 26.0.1. No separate CPU dependency lock was used.
The model tests exercised CPU inference from the CUDA-capable Torch installation.

The package was built as a normal wheel and installed, without an editable source
overlay. Test commands removed `PYTHONPATH`; imports resolved to `site-packages`.
The installed source inventory was compared with the repository's 43 package
source files. All earlier examples and the complete offline suite passed using
the installed package. The Phase 5 example harness imports controlled doubles
from `tests/fakes.py`, without adding `src/` to the import path.

The dependency lock SHA-256 is:

```text
838737a39585d7356fc4339be426937a7d0148b2c2a0ec574c69acdae7a29300
```

## Real-model and replay evidence

Both model/tokenizer are pinned to E5 commit
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. The six-file receipt records the
437,955,512-byte safetensors file and its SHA-256:

```text
d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693
```

The final CPU smoke used encoder batches 8/3 for passages/queries, four CPU
threads, shard size 256, selection blocks 128, phrase batches 2, and export parts
128. The command first published source/vector artifacts, then selected using
the published release and saved query vectors. It verified both export formats
and an internal replay before writing the final workflow manifest.

The separate replay used passage blocks **73**, phrase batches **3** and export
parts **17**. Model and tokenizer imports were rejected by an import guard,
cache environment variables pointed to unavailable paths, and pytest-socket
disabled sockets. Replay completed and verified all 54 members.

Observed matches by phrase were:

| Phrase ID | Qualifying passages |
|---|---:|
| `generative-ai` | 11 |
| `transformers` | 28 |
| `language-models` | 4 |
| `retrieval` | 6 |
| `foundations` | 6 |

These counts overlap: 55 qualifying phrase matches yield 54 unique passages
from 11 articles. The thresholds are illustrative smoke settings. This is
execution, provenance and replay evidence; it does not establish topical recall
or threshold calibration.

The exact stored-vector member digest is:

```text
08c7da126498d1b1a418df26005270098c3c16d185a86ad3ba7cf9a32e753178
```

The selection identity is:

```text
selection-result:v1:69751ceb671d78a1b23cb298ad5b52e58930297e594786e60d14d0b32ebbbd23
```

Cross-hardware inference compares coordinates with `atol=2e-5`, `rtol=2e-4`.
Stored-vector membership still follows the exact named Phase 4 boundary rule.
The observed CPU count is not an exact-coordinate requirement for a separately
executed A10/H100 encoder.

## Issues found and resolved during review

- A preexisting Torch `medium` precision setting exposed inconsistent restoration
  when legacy TF32 switches were mixed with current precision APIs. The encoder
  now scopes the new APIs, restores effective caller settings on success and
  failure, and covers CPU BF16/global TF32 settings in real integration tests.
- Workflow reports now protect resolved default cache/configuration paths as
  well as explicitly supplied paths. Output/cache containment is checked in both
  directions before loading models.
- Execution receipts now bind actual batch/thread settings and per-workflow row
  counts, supporting reuse of already loaded encoder instances without confusing
  lifetime counters with current-run counts.
- Replay checks the actual writer configuration, original selection blocking and
  export part size against the declared workflow. Complete selection records use
  the established bounded result limit rather than the smaller metadata limit.
- Source download tests reject explicit hidden/suppressed revision flags, even
  in contradictory payloads, and verify recovery around receipt-last publication.
- Named-cache preparation occurs when starting containers; stopping optional
  services and inspecting configuration do not require an available SSD cache.
- The shared image includes the reviewed Compose file and image lock used by
  the new offline deployment tests. Private target environment files are excluded.
- The deployment wrapper test double runs through an explicit interpreter, so
  the offline tests also work on the shared image's `noexec` temporary mount.
  The production container settings and deployment scripts remain unchanged.

## Shared-image and A10 evidence

The ordinary GitHub Actions check builds the one shared image and runs the
model-free gate without a GPU or databases. Its observed result and downloadable
`phase5-cpu-reports` artifact are linked from the Phase 5 pull request. The separate
manual `wikivector-cached-model` workflow performs explicit fetching followed by
offline real-model CPU integration and an optional full CPU smoke.

No Docker daemon or NVIDIA device was available in the local validation
environment. Actual Docker execution belongs to CI; actual Lambda A10 CUDA
execution remains the target-host acceptance gate. Run on the A10 host:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
make WV_TARGET=a10 gpu-doctor
make WV_TARGET=a10 model-runtime-check
make WV_TARGET=a10 model-fetch
make WV_TARGET=a10 model-check
make WV_TARGET=a10 model-gpu-check
make WV_TARGET=a10 smoke-fetch
make WV_TARGET=a10 smoke-cli SMOKE_RUN_NAME=phase5-review1
make WV_TARGET=a10 image-info
```

Retain the image/preflight reports, model CPU/CUDA XML reports, smoke/replay JSON
reports and complete immutable workflow tree. The named cache volume preserves
the existing host cache but is not cross-host storage. Network-mount publication
qualification and GPU scorer qualification remain their separate gates.

## Numeric-UID runtime correction

The first A10 model-test attempt exposed a deployment gap that the initial local
model tests had not exercised. Compose runs as the host's numeric UID/GID, while
the image may have no matching passwd entry or username environment variable.
During Transformers model-class import, pinned Torch 2.11 initializes a Dynamo
cache and derives its default directory through `getpass.getuser()`. This failed
with `KeyError: getpwuid(): uid not found: 1000` before encoder inference. The
shared fixture repeated that error across ten CPU cases. Retrying the partially
initialized import in the GPU test process also raised the duplicate `precompile`
artifact registration assertion.

Both errors were reproduced in a Linux user namespace with an actual UID/EUID
of **65432**, no passwd entry, and all four username environment variables
removed. With only an explicit `TORCHINDUCTOR_CACHE_DIR` added, all **11 actual
cached CPU model tests passed**; the two GPU cases remained deselected.

The Docker image and all Compose application services now declare
`TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor`. A weight-free `model-runtime-check`
imports the actual `AutoModel` and `BertModel` classes, verifies cache writability
and the effective cache path, and executes a small CPU operation. It is part of
ordinary `make check` and runs before cached-model pytest in both model wrappers.
This closes the model-library import gap in the shared-image CPU gate while
keeping CPU doctor checks independent of Torch imports.

The correction keeps the model/tokenizer pins, dependency lock, numerical policy,
process UID, and container mount settings unchanged. Its separate evidence record
is [phase5_runtime_validation.json](phase5_runtime_validation.json). The latest
Phase 5 pull request links the corrected image's CI result and runtime JSON.
