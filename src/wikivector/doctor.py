"""Independent configuration, storage, dependency and optional GPU/service diagnostics.

Neither importing this module nor running the basic doctor imports Torch, loads model
weights, downloads files, or contacts a database. CUDA and service checks are opt-in.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, JsonValue

from wikivector.config import AppConfig
from wikivector.identity import config_hash
from wikivector.resources import load_resource_limits

CheckStatus = Literal["pass", "warn", "fail", "skip"]
Device = Literal["cpu", "cuda"]


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    status: CheckStatus
    message: str
    details: dict[str, JsonValue] = {}


class DoctorReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    timestamp_utc: str
    target: str | None
    device: Device
    status: Literal["pass", "warn", "fail"]
    platform: dict[str, str]
    provenance: dict[str, str | None]
    packages: dict[str, str]
    checks: list[CheckResult]

    @property
    def exit_code(self) -> int:
        """Missing optional caches/provenance warn; required failed checks fail the gate."""
        return 1 if self.status == "fail" else 0


def installed_versions() -> dict[str, str]:
    """Read distribution metadata without importing the associated packages."""
    found = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            found[name] = distribution.version
    return dict(sorted(found.items(), key=lambda item: item[0].lower()))


def _path_check(name: str, path: Path, minimum_free_gib: float) -> CheckResult:
    details: dict[str, JsonValue] = {"path": str(path)}
    if not path.is_dir():
        return CheckResult(
            name=name,
            status="fail",
            message="Directory is missing; prepare the host roots and mounts first",
            details=details,
        )
    probe_path: Path | None = None
    try:
        usage = shutil.disk_usage(path)
        details.update(
            total_bytes=usage.total,
            free_bytes=usage.free,
            minimum_free_bytes=math.ceil(minimum_free_gib * 1024**3),
        )
        # Actually exercise write, flush, read and delete instead of trusting access bits.
        with tempfile.NamedTemporaryFile(prefix=".wikivector-doctor-", dir=path, delete=False) as f:
            probe_path = Path(f.name)
            f.write(b"wikivector-doctor\n")
            f.flush()
            os.fsync(f.fileno())
        if probe_path.read_bytes() != b"wikivector-doctor\n":
            raise OSError("Temporary write/read probe disagreed")
        probe_path.unlink()
        probe_path = None
        if usage.free < math.ceil(minimum_free_gib * 1024**3):
            return CheckResult(
                name=name,
                status="fail",
                message="Writable directory has less free space than the configured minimum",
                details=details,
            )
    except OSError as error:
        return CheckResult(
            name=name,
            status="fail",
            message=f"Directory write/read/delete or free-space check failed ({type(error).__name__})",
            details=details,
        )
    finally:
        if probe_path is not None:
            try:
                probe_path.unlink(missing_ok=True)
            except OSError:
                # Failure is already recorded above. Never delete anything except our own probe.
                pass
    return CheckResult(
        name=name,
        status="pass",
        message="Directory is writable; temporary probe removed; minimum free space available",
        details=details,
    )


def _cache_check(config: AppConfig, required: bool) -> CheckResult:
    model = config.model
    cache = config.paths.cache_root / model.cache_subdir
    details: dict[str, JsonValue] = {
        "path": str(cache),
        "repository": model.repository,
        "revision": model.revision,
        "downloads_attempted": False,
    }
    incomplete_status: CheckStatus = "fail" if required else "warn"
    if model.revision is None:
        return CheckResult(
            name="model_cache",
            status=incomplete_status,
            message="No immutable model revision configured; model cache is optional in Phase 0",
            details=details,
        )
    snapshot = (
        cache / ("models--" + model.repository.replace("/", "--")) / "snapshots" / model.revision
    )
    required_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    )
    details["snapshot_path"] = str(snapshot)
    try:
        missing = [
            filename
            for filename in required_files
            if not (snapshot / filename).is_file() or (snapshot / filename).stat().st_size == 0
        ]
    except OSError as error:
        return CheckResult(
            name="model_cache",
            status=incomplete_status,
            message=f"Unable to inspect model cache ({type(error).__name__})",
            details=details,
        )
    details["missing_files"] = list(missing)
    if missing:
        return CheckResult(
            name="model_cache",
            status=incomplete_status,
            message="Pinned snapshot is incomplete or absent; run the explicit model-fetch command when needed",
            details=details,
        )
    return CheckResult(
        name="model_cache",
        status="pass",
        message="Required pinned-snapshot files exist; this does not validate model inference",
        details=details,
    )


def _nvidia_check() -> CheckResult:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return CheckResult(
            name="nvidia_smi",
            status="fail",
            message="nvidia-smi is unavailable in the selected environment",
        )
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        rows: list[JsonValue] = [
            line.strip() for line in result.stdout.splitlines() if line.strip()
        ]
        if not rows:
            raise ValueError("No GPU rows")
        return CheckResult(
            name="nvidia_smi",
            status="pass",
            message="NVIDIA management interface reports GPU and driver information",
            details={"columns": ["name", "uuid", "driver_version", "memory_mib"], "rows": rows},
        )
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return CheckResult(
            name="nvidia_smi",
            status="fail",
            message=f"NVIDIA management query failed ({type(error).__name__})",
        )


def _cuda_check() -> CheckResult:
    try:
        torch = importlib.import_module("torch")
    except Exception as error:
        return CheckResult(
            name="cuda", status="fail", message=f"Torch cannot be imported ({type(error).__name__})"
        )
    details: dict[str, JsonValue] = {
        "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else None,
    }
    try:
        if not torch.cuda.is_available():
            return CheckResult(
                name="cuda",
                status="fail",
                message="Torch reports CUDA unavailable",
                details=details,
            )
        torch.cuda.set_device(0)
        properties = torch.cuda.get_device_properties(0)
        details.update(
            device_name=str(properties.name),
            total_memory_bytes=int(properties.total_memory),
            compute_capability=f"{properties.major}.{properties.minor}",
            visible_devices=int(torch.cuda.device_count()),
        )
        # Explicit FP32 operands, no model weights. Small exact integer values avoid a
        # tolerance check masking a bad result. The run is deliberately independent of TF32 tuning.
        with torch.inference_mode():
            left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device="cuda:0")
            right = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32, device="cuda:0")
            actual = left @ right
            torch.cuda.synchronize(0)
            if actual.device.type != "cuda" or actual.dtype != torch.float32:
                raise ValueError("CUDA FP32 output required")
            values = actual.cpu().tolist()
            if values != [[19.0, 22.0], [43.0, 50.0]]:
                raise ValueError("Matrix product disagrees with independent expected values")
        details["matmul_result"] = [[19.0, 22.0], [43.0, 50.0]]
        details["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(0))
        return CheckResult(
            name="cuda",
            status="pass",
            message="CUDA FP32 allocation, matrix multiplication and synchronization passed",
            details=details,
        )
    except Exception as error:
        # CUDA and extension failures can contain environment-specific text; retain their type.
        return CheckResult(
            name="cuda",
            status="fail",
            message=f"CUDA execution check failed ({type(error).__name__})",
            details=details,
        )


def _postgres_check(config: AppConfig) -> CheckResult:
    try:
        psycopg = importlib.import_module("psycopg")
        timeout = math.ceil(config.services.timeout_seconds)
        with psycopg.connect(
            config.services.postgres_dsn.get_secret_value(),
            connect_timeout=timeout,
            options=f"-c statement_timeout={timeout * 1000}",
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                if cursor.fetchone() != (1,):
                    raise ValueError("Unexpected query result")
        return CheckResult(name="postgres", status="pass", message="PostgreSQL SELECT 1 succeeded")
    except Exception as error:
        # Never include the DSN or exception text: drivers may repeat passwords in errors.
        return CheckResult(
            name="postgres",
            status="fail",
            message=f"PostgreSQL connection/query failed ({type(error).__name__}); DSN omitted",
        )


def _qdrant_check(config: AppConfig) -> CheckResult:
    endpoint = config.services.qdrant_url
    parsed = urlsplit(endpoint)
    details: dict[str, JsonValue] = {"scheme": parsed.scheme, "host": parsed.hostname}
    headers = {}
    if config.services.qdrant_api_key is not None:
        headers["api-key"] = config.services.qdrant_api_key.get_secret_value()
    try:
        request = urllib.request.Request(endpoint + "/readyz", headers=headers)
        with urllib.request.urlopen(request, timeout=config.services.timeout_seconds) as response:
            if response.status != 200:
                raise ValueError("Readiness returned non-200 status")
        return CheckResult(
            name="qdrant",
            status="pass",
            message="Qdrant readiness endpoint returned HTTP 200",
            details=details,
        )
    except Exception as error:
        return CheckResult(
            name="qdrant",
            status="fail",
            message=f"Qdrant readiness probe failed ({type(error).__name__}); credentials omitted",
            details=details,
        )


def _storage_durability_check(environment: Mapping[str, str]) -> CheckResult:
    """Describe the declared storage mode without claiming remote verification."""
    mode = environment.get("WV_STORAGE_MODE")
    details: dict[str, JsonValue] = {"storage_mode": mode, "external_durability_verified": False}
    if mode == "external-copy":
        return CheckResult(
            name="storage_durability",
            status="warn",
            message=(
                "Local working files use external-copy mode; external durability is unverified. "
                "Publish and verify an external copy before relying on it for recovery"
            ),
            details=details,
        )
    if mode == "scratch-ci":
        return CheckResult(
            name="storage_durability",
            status="warn",
            message="CI scratch files are temporary; external durability is not established",
            details=details,
        )
    return CheckResult(
        name="storage_durability",
        status="skip",
        message=(
            "Storage durability is not verified by this diagnostic; "
            "filesystem write probes do not establish external backup or mount durability"
        ),
        details=details,
    )


def make_report(
    *,
    target: str | None,
    device: Device,
    checks: list[CheckResult],
    environ: Mapping[str, str] | None = None,
) -> DoctorReport:
    environment = os.environ if environ is None else environ
    status: Literal["pass", "warn", "fail"] = "pass"
    if any(check.status == "fail" for check in checks):
        status = "fail"
    elif any(check.status == "warn" for check in checks):
        status = "warn"
    return DoctorReport(
        timestamp_utc=datetime.now(UTC).isoformat(),
        target=target,
        device=device,
        status=status,
        platform={
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "release": platform.release(),
        },
        provenance={
            "image_id": environment.get("WV_IMAGE_ID"),
            "image_digest": environment.get("WV_IMAGE_DIGEST"),
            "source_revision": environment.get("WV_SOURCE_REVISION"),
            "dependency_lock_sha256": environment.get("WV_LOCK_SHA256"),
            "storage_mode": environment.get("WV_STORAGE_MODE"),
        },
        packages=installed_versions(),
        checks=checks,
    )


def run_doctor(
    config: AppConfig,
    *,
    device: Device = "cpu",
    services: bool = False,
    require_cache: bool = False,
    environ: Mapping[str, str] | None = None,
) -> DoctorReport:
    """Run requested probes only; CPU and CUDA checks have no database dependency."""
    environment = os.environ if environ is None else environ
    checks = [
        CheckResult(name="configuration", status="pass", message="Configuration schema is valid"),
        CheckResult(
            name="platform",
            status="pass"
            if platform.system() == "Linux" and platform.machine() in {"x86_64", "AMD64"}
            else "fail",
            message="The shared deployment target is Linux amd64",
        ),
        CheckResult(
            name="python",
            status="pass" if sys.version_info[:2] == (3, 12) else "fail",
            message="The shared application requires Python 3.12",
        ),
    ]
    checks.append(_storage_durability_check(environment))
    try:
        limits = load_resource_limits(environ=environment).model_dump(mode="json")
        checks.append(
            CheckResult(
                name="resource_limits",
                status="pass",
                message="Operational resource policy is valid; file caps do not bound process RAM",
                details={
                    "policy_path": environment.get("WV_RESOURCE_LIMITS"),
                    "configuration_sha256": config_hash(limits),
                    "limits": limits,
                },
            )
        )
    except ValueError as error:
        checks.append(CheckResult(name="resource_limits", status="fail", message=str(error)))
    for name in ("artifact_root", "cache_root", "report_root"):
        checks.append(
            _path_check(name, getattr(config.paths, name), config.runtime.minimum_free_disk_gib)
        )
    checks.append(_cache_check(config, require_cache))
    if device == "cuda":
        checks.extend([_nvidia_check(), _cuda_check()])
    else:
        checks.append(
            CheckResult(
                name="cuda", status="skip", message="CUDA not requested; Torch was not imported"
            )
        )
    if services:
        checks.extend([_postgres_check(config), _qdrant_check(config)])
    else:
        checks.append(
            CheckResult(name="services", status="skip", message="Service access not requested")
        )
    return make_report(target=config.target, device=device, checks=checks, environ=environ)


if __name__ == "__main__":
    from wikivector.cli import main

    raise SystemExit(main(["doctor", *sys.argv[1:]]))
