"""Check cache sharing and executable host wrappers without Docker or downloads."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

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
    assert len(commands) == 2
    assert commands[0][-4:] == ["tool", "python", "scripts/fetch_model.py", "--verify-only"]
    assert service in commands[1] and "--disable-socket" in commands[1]
    assert commands[1][commands[1].index("-m") + 1] == "pytest"
    assert markers in commands[1]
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
