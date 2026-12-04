"""Check cache sharing and executable host wrappers without Docker or downloads."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def host_checkout(tmp_path: Path) -> tuple[Path, dict[str, str], Path]:
    checkout = tmp_path / "checkout"
    scripts = checkout / "scripts"
    scripts.mkdir(parents=True)
    (checkout / "deploy").mkdir()
    for name in (
        "common.sh",
        "01_init_environment.sh",
        "03_check.sh",
        "05_services.sh",
        "14_model_check.sh",
        "15_smoke_fetch.sh",
        "16_smoke_cli.sh",
        "17_smoke_replay.sh",
    ):
        shutil.copy2(REPO / "scripts" / name, scripts / name)
    shutil.copy2(REPO / "deploy/images.lock.json", checkout / "deploy/images.lock.json")
    (checkout / "requirements.lock").write_text("# test-only lock\n")
    storage = tmp_path / "host-data"
    init = subprocess.run(
        ["bash", str(scripts / "01_init_environment.sh"), "--scratch", str(storage)],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert init.returncode == 0, init.stderr
    log = tmp_path / "docker.jsonl"
    docker = tmp_path / "docker.py"
    docker.write_text(
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['image', 'inspect']:\n"
        " print(json.dumps({'Id': 'sha256:test-image', 'Config': {'Labels': {}}}))\n"
        "else:\n"
        " with pathlib.Path(os.environ['WV_TEST_DOCKER_LOG']).open('a') as out:\n"
        "  out.write(json.dumps(args) + '\\n')\n"
        " fail = os.environ.get('WV_TEST_DOCKER_FAIL')\n"
        " if fail and fail in args:\n"
        "  raise SystemExit(73)\n"
    )
    # The shared image's temporary filesystem may be mounted noexec. Supply a
    # Bash function that reads the fake through this test's Python interpreter;
    # never execute a temporary file or change production mount permissions.
    env = dict(
        os.environ,
        WV_TEST_DOCKER_LOG=str(log),
        WV_TEST_DOCKER_SCRIPT=str(docker),
        WV_TEST_DOCKER_PYTHON=sys.executable,
    )
    env["BASH_FUNC_docker%%"] = '() { "$WV_TEST_DOCKER_PYTHON" "$WV_TEST_DOCKER_SCRIPT" "$@"; }'
    return checkout, env, storage


def run_wrapper(
    host_checkout: tuple[Path, dict[str, str], Path], name: str, *arguments: str
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    checkout, env, _ = host_checkout
    result = subprocess.run(
        ["bash", str(checkout / "scripts" / name), "a10", *arguments],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    log = Path(env["WV_TEST_DOCKER_LOG"])
    commands = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result, commands


def test_named_cache_reuses_host_directory_for_every_application_service() -> None:
    compose = yaml.safe_load((REPO / "deploy/compose.yaml").read_text())
    cache = compose["volumes"]["model-cache"]
    assert cache["driver"] == "local"
    assert cache["driver_opts"] == {
        "type": "none",
        "o": "bind",
        "device": "${WV_CACHE_HOST_PATH:?Set cache path}/huggingface",
    }
    for name in ("dev", "tool", "gpu", "model-fetch", "tokenizer-fetch", "smoke-fetch"):
        service = compose["services"][name]
        mount = next(v for v in service["volumes"] if v["target"] == "/data/cache/huggingface")
        assert mount["source"] == "model-cache"
        assert mount["volume"]["nocopy"] is True
        assert service["environment"]["WV_MODEL_CACHE"] == "/data/cache/huggingface/hub"
        assert service["environment"]["TORCHINDUCTOR_CACHE_DIR"] == "/tmp/torchinductor"
    for name in ("dev", "tool", "gpu"):
        assert compose["services"][name]["network_mode"] == "none"
    for name in ("model-fetch", "tokenizer-fetch", "smoke-fetch"):
        assert compose["services"][name]["profiles"] == ["download"]
        assert "network_mode" not in compose["services"][name]


@pytest.mark.parametrize(
    "device,service,markers",
    [
        ("cpu", "tool", "model and not gpu"),
        ("cuda", "gpu", "model and gpu"),
    ],
)
def test_model_check_verifies_cache_without_invoking_a_download(
    host_checkout: tuple[Path, dict[str, str], Path], device: str, service: str, markers: str
) -> None:
    _, _, storage = host_checkout
    existing = storage / "cache/huggingface/existing-cache-byte"
    existing.write_bytes(b"unchanged")
    result, commands = run_wrapper(host_checkout, "14_model_check.sh", device)
    assert result.returncode == 0, result.stderr
    assert len(commands) == 3
    assert commands[0][-4:] == ["tool", "python", "scripts/fetch_model.py", "--verify-only"]
    assert commands[1][-5:] == [
        "tool",
        "python",
        "scripts/check_model_runtime.py",
        "--report",
        "/data/reports/model-runtime.json",
    ]
    assert service in commands[2] and "--disable-socket" in commands[2]
    assert commands[2][commands[2].index("-m") + 1] == "pytest"
    assert markers in commands[2]
    assert all("--no-deps" in command for command in commands)
    assert not any("model-fetch" in command for command in commands)
    assert existing.read_bytes() == b"unchanged"
    assert str(storage / "reports") in result.stdout


def test_existing_environment_gets_cache_directory_without_changing_settings(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    checkout, _, storage = host_checkout
    model_cache = storage / "cache/huggingface"
    model_cache.rmdir()
    env_path = checkout / "deploy/a10.env"
    settings = env_path.read_bytes()
    result, _ = run_wrapper(host_checkout, "14_model_check.sh", "cpu")
    assert result.returncode == 0, result.stderr
    assert model_cache.is_dir()
    assert model_cache.stat().st_uid == os.getuid()
    assert env_path.read_bytes() == settings


def test_service_shutdown_does_not_depend_on_a_present_model_cache(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    _, _, storage = host_checkout
    (storage / "cache/huggingface").rmdir()
    (storage / "cache").rmdir()
    result, commands = run_wrapper(host_checkout, "05_services.sh", "down")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    assert commands[0][-3:] == ["stop", "postgres", "qdrant"]
    assert not (storage / "cache").exists()


def test_smoke_run_uses_gpu_then_replays_saved_vectors_on_cpu(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    _, _, storage = host_checkout
    result, commands = run_wrapper(host_checkout, "16_smoke_cli.sh", "review-one")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 4
    assert "--verify-only" in commands[0] and "scripts/fetch_smoke_sources.py" in commands[0]
    assert "--verify-only" in commands[1] and "scripts/fetch_model.py" in commands[1]
    assert commands[2][commands[2].index("--no-deps") + 1] == "gpu"
    assert commands[2][commands[2].index("--passage-device") + 1] == "cuda"
    assert commands[2][commands[2].index("--minimum-documents") + 1] == "20"
    assert commands[2][commands[2].index("--maximum-documents") + 1] == "50"
    assert commands[3][commands[3].index("--no-deps") + 1] == "tool"
    assert "replay" in commands[3]
    assert "--cache-dir" not in commands[3]
    assert all(
        "smoke-fetch" not in command and "model-fetch" not in command for command in commands
    )
    assert str(storage / "artifacts/phase5/review-one/workflow.json") in result.stdout


@pytest.mark.fault
def test_failed_source_verification_does_not_start_model_or_workflow(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, _ = host_checkout
    env["WV_TEST_DOCKER_FAIL"] = "scripts/fetch_smoke_sources.py"
    result, commands = run_wrapper(host_checkout, "16_smoke_cli.sh")
    assert result.returncode == 73
    assert len(commands) == 1
    assert "workflow" not in commands[0]
    assert "Final workflow manifest" not in result.stdout


@pytest.mark.fault
def test_failed_workflow_does_not_claim_or_attempt_replay(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, _ = host_checkout
    env["WV_TEST_DOCKER_FAIL"] = "--passage-device"
    result, commands = run_wrapper(host_checkout, "16_smoke_cli.sh")
    assert result.returncode == 73
    assert len(commands) == 3
    assert not any("replay" in command for command in commands)
    assert "Final workflow manifest" not in result.stdout


def test_runtime_check_uses_only_the_cpu_tool_container_without_fetching_models(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    _, _, storage = host_checkout
    result, commands = run_wrapper(host_checkout, "03_check.sh", "runtime")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    assert commands[0][-5:] == [
        "tool",
        "python",
        "scripts/check_model_runtime.py",
        "--report",
        "/data/reports/model-runtime.json",
    ]
    assert "--no-deps" in commands[0]
    assert str(storage / "reports/model-runtime.json") in result.stdout


@pytest.mark.fault
def test_failed_runtime_probe_stops_before_model_test_execution(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, _ = host_checkout
    env["WV_TEST_DOCKER_FAIL"] = "scripts/check_model_runtime.py"
    result, commands = run_wrapper(host_checkout, "14_model_check.sh", "cuda")
    assert result.returncode == 73
    assert len(commands) == 2
    assert "--verify-only" in commands[0]
    assert "scripts/check_model_runtime.py" in commands[1]
    assert not any("pytest" in command for command in commands)
    assert "Model test report on host" not in result.stdout


def runtime_probe_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "wikivector_runtime_probe_test", REPO / "scripts/check_model_runtime.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("setting", ["missing", "empty", "relative", "regular-file"])
def test_runtime_probe_rejects_bad_cache_before_library_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    module = runtime_probe_module()
    if setting == "missing":
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    elif setting == "empty":
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "")
    elif setting == "relative":
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "relative-cache")
    else:
        path = tmp_path / "a-file"
        path.write_bytes(b"existing data")
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(path))
    calls = []

    def forbidden_import(name: str) -> None:
        calls.append(name)
        raise AssertionError("cache preflight must precede every model-library import")

    monkeypatch.setattr(module, "import_module", forbidden_import)
    report = module.check_model_runtime()
    assert report["ok"] is False
    assert report["stage"] == "cache-preflight"
    assert "TORCHINDUCTOR_CACHE_DIR" in report["advice"]
    assert calls == []


def fake_runtime_imports(
    module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    cache: Path,
) -> list[str]:
    calls: list[str] = []

    def tensor(values: list[float], *, device: str, dtype: str) -> SimpleNamespace:
        assert values == [1.0, 2.0]
        assert device == "cpu"
        assert dtype == "fake-float32"
        return SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: 3.0))

    libraries = {
        "torch": SimpleNamespace(__version__="unit-torch", float32="fake-float32", tensor=tensor),
        "transformers": SimpleNamespace(
            __version__="unit-transformers",
            AutoModel=type("AutoModel", (), {}),
            BertModel=type("BertModel", (), {}),
        ),
        "torch._inductor.runtime.cache_dir_utils": SimpleNamespace(cache_dir=lambda: str(cache)),
    }

    def imported(name: str) -> Any:
        calls.append(name)
        return libraries[name]

    monkeypatch.setattr(module, "import_module", imported)
    return calls


def test_runtime_probe_records_effective_cache_and_checks_only_a_cpu_operation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = runtime_probe_module()
    cache = tmp_path / "runtime-cache"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache))
    calls = fake_runtime_imports(module, monkeypatch, cache)
    destination = tmp_path / "reports/model-runtime.json"
    assert module.main(["--report", str(destination)]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report == json.loads(destination.read_text())
    assert report["ok"] is True and report["stage"] == "complete"
    assert report["configured_cache"] == report["effective_cache"] == str(cache)
    assert report["cache_writable"] is True
    assert report["imported_classes"] == ["AutoModel", "BertModel"]
    assert report["versions"] == {"torch": "unit-torch", "transformers": "unit-transformers"}
    assert report["model_weights_loaded"] is False
    assert report["downloads_attempted"] is False
    assert report["gpu_requested"] is False
    assert captured.err == ""
    assert calls == ["torch", "transformers", "torch._inductor.runtime.cache_dir_utils"]
    assert list(cache.iterdir()) == []


def test_runtime_probe_rejects_a_different_effective_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = runtime_probe_module()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "configured"))
    different = tmp_path / "effective"
    different.mkdir()
    fake_runtime_imports(module, monkeypatch, different)
    report = module.check_model_runtime()
    assert report["ok"] is False
    assert report["stage"] == "effective-cache"
    assert "differs" in report["error"]


@pytest.mark.fault
def test_runtime_probe_reports_import_failure_once_without_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = runtime_probe_module()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def broken_import(name: str) -> None:
        calls.append(name)
        raise KeyError("numeric UID is absent from passwd")

    monkeypatch.setattr(module, "import_module", broken_import)
    assert module.main([]) == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["stage"] == "library-imports"
    assert report["error_type"] == "KeyError"
    assert "numeric UID" in captured.err
    assert calls == ["torch"]


@pytest.mark.fault
def test_runtime_probe_does_not_claim_success_if_report_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = runtime_probe_module()
    cache = tmp_path / "cache"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache))
    fake_runtime_imports(module, monkeypatch, cache)
    destination = tmp_path / "existing-directory"
    destination.mkdir()
    assert module.main(["--report", str(destination)]) == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["ok"] is False
    assert report["stage"] == "report-write"
    assert destination.is_dir()
    assert not list(tmp_path.glob(".model-runtime-*"))
