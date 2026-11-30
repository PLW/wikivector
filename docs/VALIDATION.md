# Validation record: version 0.1.1

The Phase 0 implementation was validated on Linux amd64 with Python 3.12.14.
The complete shared dependency lock, including **PyTorch 2.11.0+cu128**, was
installed with hash verification into a clean environment. The application was
built and installed as a normal wheel without dependency resolution or build
isolation. These Python checks ran outside Docker because the execution
workspace has no Docker daemon or exposed NVIDIA GPU.

| Check | Observed result |
|---|---|
| Shared dependency installation | 66 locked packages installed; application adds the 67th distribution |
| Installed dependency compatibility | All 67 installed distributions compatible |
| Unit tests | 63 passed with strict markers and sockets disabled |
| Ruff lint and formatting | Passed across source, tests and Python scripts |
| Strict mypy | Passed for all five Python source modules |
| Bash syntax | Passed for all 11 Bash scripts |
| Fixture integrity | Eight bundled payloads verified; zero downloads during verification |
| Wikipedia restoration | One missing fixture restored by pinned revision into a temporary copy; expected checksum matched |
| Bootstrap behavior | Reruns preserve settings/credentials; conflicting reruns rejected; ordinary working disks accepted in explicit external-copy mode for both GPU profiles; lambda-nfs mount checks and rejection of H100 scratch mode retained |
| Actual Compose parser | Both A10/H100 external-copy configurations validated with SHA-verified Docker Compose v2.40.3; initial NFS configuration checks also passed |
| Torch CPU execution | CUDA-enabled package imported and produced the independently expected FP32 matrix product on CPU |
| CPU doctor | Exit 0 with expected missing-model-cache and unverified external-durability warnings; probe files removed |
| GPU absence behavior | Exit 1 with structured missing-driver/unavailable-CUDA checks, as expected here |

The default unit suite also exercises invalid configuration, configuration
inheritance and cycles, secret redaction, incomplete caches, low disk space,
write-probe cleanup, CLI exit/report behavior, mocked CUDA success/failure,
fixture provenance/checksums, hand-vector membership, deterministic fake
encoding across processes, explicit pinned model-fetch behavior, cache
corruption detection and rejection of unregistered pytest markers.

Version 0.1.1 adds 15 storage-mode and doctor regression cases to the original
48-test suite. The installed wheel was rebuilt offline and the complete suite,
Ruff checks, strict mypy and Bash syntax checks were rerun. A CPU CLI smoke check
confirmed that external-copy mode reports unverified external durability while
leaving GPU and service probes optional. No archive was uploaded or restored;
the external transfer and publication workflow remains a subsequent increment.

## Gates that remain on the target host

- Building and executing the Docker image on the Lambda A10.
- Actual host/container NVIDIA driver access and CUDA execution.
- Publication, checksum verification and restore from the selected external
  archive, or write/sync behavior on an attached Lambda Filesystem if chosen.
- Optional live PostgreSQL/Qdrant startup and readiness.
- Actual encoder snapshot download and model execution, when those are requested.
- H100 portability, numerical, recovery and full-corpus capacity qualification.

The repository provides the commands for these checks. None of the unexecuted
gates is represented as passed. A successful Compose parse does not prove a
container starts, and a mocked GPU test does not qualify GPU hardware.

`validation.json` records the result summary and installed versions, with the
original GPU-absence smoke check retained as historical evidence.
New host runs generate their own environment and unit-test reports in the
configured report directory; preserve them with the exact image/release being
qualified.
