from __future__ import annotations

import importlib
import types
from collections import namedtuple
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from wikivector import doctor
from wikivector.config import AppConfig, load_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def config_at(tmp_path: Path) -> AppConfig:
    roots = {}
    for name in ("artifact", "cache", "report"):
        directory = tmp_path / name
        directory.mkdir()
        roots[f"WV_{name.upper()}_ROOT"] = str(directory)
    config = load_config(CONFIGS / "a10.yaml", environ=roots)
    # Unit tests must not depend on the runner's remaining disk quota.
    return config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"minimum_free_disk_gib": 0.0})}
    )


def by_name(report: doctor.DoctorReport, name: str) -> doctor.CheckResult:
    return next(check for check in report.checks if check.name == name)


def test_default_doctor_has_no_import_model_or_service_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_at(tmp_path)

    def unexpected(*args: object, **kwargs: object) -> Any:
        raise AssertionError("Optional import, process or network attempted")

    monkeypatch.setattr(importlib, "import_module", unexpected)
    monkeypatch.setattr(doctor.subprocess, "run", unexpected)
    monkeypatch.setattr(doctor.urllib.request, "urlopen", unexpected)
    report = doctor.run_doctor(config, environ={})
    assert report.status == "warn"  # Missing weights are expected in Phase 0.
    assert report.exit_code == 0
    assert by_name(report, "cuda").status == "skip"
    assert by_name(report, "services").status == "skip"
    assert by_name(report, "model_cache").status == "warn"
    for directory in (
        config.paths.artifact_root,
        config.paths.cache_root,
        config.paths.report_root,
    ):
        assert list(directory.iterdir()) == []


def test_missing_cache_only_fails_when_explicitly_required(tmp_path: Path) -> None:
    report = doctor.run_doctor(config_at(tmp_path), require_cache=True, environ={})
    assert report.exit_code == 1
    assert by_name(report, "model_cache").status == "fail"


def test_doctor_reports_configured_resource_limits_without_model_access(tmp_path: Path) -> None:
    policy = tmp_path / "limits.yaml"
    policy.write_text("artifact_json_bytes: 134217728\n")
    report = doctor.run_doctor(config_at(tmp_path), environ={"WV_RESOURCE_LIMITS": str(policy)})
    check = by_name(report, "resource_limits")
    assert check.status == "pass"
    assert check.details["limits"]["artifact_json_bytes"] == 128 * 1024**2
    assert len(check.details["configuration_sha256"]) == 64
    policy.write_text("artifact_json_bytes: false\n")
    (tmp_path / "second").mkdir()
    failed = doctor.run_doctor(
        config_at(tmp_path / "second"), environ={"WV_RESOURCE_LIMITS": str(policy)}
    )
    assert failed.exit_code == 1
    assert by_name(failed, "resource_limits").status == "fail"


def test_version_inventory_includes_http_distributions_without_importing_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ("fastapi", "uvicorn", "starlette", "httpx")
    distributions = [
        types.SimpleNamespace(metadata={"Name": name}, version=f"1.0.{index}")
        for index, name in enumerate(names)
    ]
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: distributions)

    def unexpected(*args: object, **kwargs: object) -> Any:
        raise AssertionError("Distribution inventory imported a runtime library")

    monkeypatch.setattr(importlib, "import_module", unexpected)
    assert doctor.installed_versions() == {name: f"1.0.{index}" for index, name in enumerate(names)}


def test_only_complete_pinned_cache_passes(tmp_path: Path) -> None:
    config = config_at(tmp_path)
    snapshot = (
        config.paths.cache_root
        / config.model.cache_subdir
        / "models--intfloat--e5-base-v2"
        / "snapshots"
        / str(config.model.revision)
    )
    snapshot.mkdir(parents=True)
    for filename in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ):
        (snapshot / filename).write_text("fixture")
    assert by_name(doctor.run_doctor(config, require_cache=True), "model_cache").status == "fail"
    (snapshot / "model.safetensors").write_bytes(b"fixture-only")
    check = by_name(doctor.run_doctor(config, require_cache=True), "model_cache")
    assert check.status == "pass"
    assert "does not validate model inference" in check.message
    (snapshot / "model.safetensors").write_bytes(b"")
    assert by_name(doctor.run_doctor(config, require_cache=True), "model_cache").status == "fail"


def test_missing_roots_are_not_silently_created(tmp_path: Path) -> None:
    root = tmp_path / "missing"
    check = doctor._path_check("artifacts", root, 0)
    assert check.status == "fail"
    assert not root.exists()


def test_disk_budget_is_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    disk_usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda _: disk_usage(100, 99, 1))
    check = doctor._path_check("artifacts", tmp_path, 2.0)
    assert check.status == "fail"
    assert check.details["free_bytes"] == 1
    assert list(tmp_path.iterdir()) == []


def test_probe_is_removed_after_read_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"wrong")
    check = doctor._path_check("artifacts", tmp_path, 0)
    assert check.status == "fail"
    assert list(tmp_path.iterdir()) == []


def test_write_denial_is_reported_without_raw_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: object, **kwargs: object) -> Any:
        raise PermissionError("secret path and text")

    monkeypatch.setattr(doctor.tempfile, "NamedTemporaryFile", denied)
    check = doctor._path_check("artifacts", tmp_path, 0)
    assert check.status == "fail"
    assert "PermissionError" in check.message
    assert "secret path" not in check.message


def test_requested_cuda_cannot_pass_with_missing_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    assert doctor._cuda_check().status == "fail"


def test_requested_cuda_cannot_pass_with_cpu_only_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.SimpleNamespace(
        __version__="test-cpu",
        version=types.SimpleNamespace(cuda=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setattr(importlib, "import_module", lambda _: fake)
    check = doctor._cuda_check()
    assert check.status == "fail"
    assert check.details["cuda_runtime"] is None


@pytest.mark.parametrize("result_is_correct", [True, False])
def test_cuda_gate_checks_calculation_and_synchronizes(
    monkeypatch: pytest.MonkeyPatch, result_is_correct: bool
) -> None:
    synchronized = []

    class Tensor:
        dtype = "float32"
        device = types.SimpleNamespace(type="cuda")

        def __init__(self, values: list[list[float]]) -> None:
            self.values = values

        def __matmul__(self, other: Tensor) -> Tensor:
            result = [
                [
                    sum(a * b for a, b in zip(row, column, strict=True))
                    for column in zip(*other.values, strict=True)
                ]
                for row in self.values
            ]
            if not result_is_correct:
                result[0][0] += 1
            return Tensor(result)

        def cpu(self) -> Tensor:
            return self

        def tolist(self) -> list[list[float]]:
            return self.values

    def tensor(values: list[list[float]], *, dtype: str, device: str) -> Tensor:
        assert dtype == "float32"
        assert device == "cuda:0"
        return Tensor(values)

    fake = types.SimpleNamespace(
        __version__="test-cu128",
        version=types.SimpleNamespace(cuda="12.8"),
        float32="float32",
        tensor=tensor,
        inference_mode=nullcontext,
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            set_device=lambda _: None,
            get_device_properties=lambda _: types.SimpleNamespace(
                name="A10", total_memory=24 * 1024**3, major=8, minor=6
            ),
            device_count=lambda: 1,
            synchronize=synchronized.append,
            max_memory_allocated=lambda _: 48,
        ),
    )
    monkeypatch.setattr(importlib, "import_module", lambda _: fake)
    check = doctor._cuda_check()
    assert check.status == ("pass" if result_is_correct else "fail")
    assert synchronized == [0]
    assert check.details["device_name"] == "A10"


def test_gpu_failure_is_independent_of_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_at(tmp_path)
    monkeypatch.setattr(
        doctor,
        "_nvidia_check",
        lambda: doctor.CheckResult(name="nvidia_smi", status="fail", message="absent"),
    )
    monkeypatch.setattr(
        doctor,
        "_cuda_check",
        lambda: doctor.CheckResult(name="cuda", status="fail", message="absent"),
    )
    report = doctor.run_doctor(config, device="cuda", environ={})
    assert report.exit_code == 1
    assert by_name(report, "services").status == "skip"


def test_service_failures_remain_independent_and_redact_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_at(tmp_path)
    called = []

    def broken_import(name: str) -> Any:
        called.append(name)
        raise RuntimeError("postgresql://user:password@host/db")

    def broken_http(*args: object, **kwargs: object) -> Any:
        called.append("http")
        raise RuntimeError("api-key: another-secret")

    monkeypatch.setattr(importlib, "import_module", broken_import)
    monkeypatch.setattr(doctor.urllib.request, "urlopen", broken_http)
    report = doctor.run_doctor(config, services=True, environ={})
    assert called == ["psycopg", "http"]
    assert by_name(report, "postgres").status == "fail"
    assert by_name(report, "qdrant").status == "fail"
    assert "password" not in report.model_dump_json()
    assert "another-secret" not in report.model_dump_json()
    assert report.exit_code == 1


def test_report_records_allowed_provenance_without_dumping_environment(tmp_path: Path) -> None:
    report = doctor.run_doctor(
        config_at(tmp_path),
        environ={
            "WV_IMAGE_ID": "sha256:local",
            "WV_IMAGE_DIGEST": "registry/image@sha256:remote",
            "WV_STORAGE_MODE": "scratch",
            "TOKEN": "hidden-token",
        },
    )
    assert report.provenance["image_id"] == "sha256:local"
    assert report.provenance["image_digest"] == "registry/image@sha256:remote"
    assert report.provenance["source_revision"] is None
    assert report.provenance["storage_mode"] == "scratch"
    assert "hidden-token" not in report.model_dump_json()
    assert report.packages


@pytest.mark.parametrize("mode", ["external-copy", "scratch-ci"])
def test_local_storage_mode_warns_without_claiming_remote_durability(
    tmp_path: Path, mode: str
) -> None:
    report = doctor.run_doctor(config_at(tmp_path), environ={"WV_STORAGE_MODE": mode})
    check = by_name(report, "storage_durability")
    assert check.status == "warn"
    assert check.details["external_durability_verified"] is False
    assert check.details["storage_mode"] == mode
    assert report.exit_code == 0
    assert by_name(report, "services").status == "skip"
    assert by_name(report, "cuda").status == "skip"


@pytest.mark.parametrize("mode", [None, "persistent", "unknown"])
def test_other_storage_modes_do_not_claim_durability_verification(
    tmp_path: Path, mode: str | None
) -> None:
    environment = {} if mode is None else {"WV_STORAGE_MODE": mode}
    report = doctor.run_doctor(config_at(tmp_path), environ=environment)
    check = by_name(report, "storage_durability")
    assert check.status == "skip"
    assert check.details["external_durability_verified"] is False


def test_storage_mode_defaults_to_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WV_STORAGE_MODE", "external-copy")
    check = by_name(doctor.run_doctor(config_at(tmp_path)), "storage_durability")
    assert check.status == "warn"
    assert check.details["storage_mode"] == "external-copy"
