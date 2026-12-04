"""Exercise the actual Phase 6 host wrappers without Docker, network or weights."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from tests.unit.test_phase5_deployment import host_checkout as host_checkout
from tests.unit.test_phase5_deployment import run_wrapper

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def dump_host(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> tuple[Path, dict[str, str], Path]:
    checkout, _, storage = host_checkout
    for name in (
        "dump_common.sh",
        "18_dump_fetch.sh",
        "19_dump_pilot.sh",
        "20_dump_verify.sh",
        "21_dump_recovery_check.sh",
    ):
        shutil.copy2(REPO / "scripts" / name, checkout / "scripts" / name)
    source = storage / "artifacts/dump-sources/sample-v1"
    source.mkdir(parents=True)
    (source / "selection.json").write_text(json.dumps({"pilot_pages": 64, "stress_pages": 13}))
    return host_checkout


def test_dump_services_separate_downloads_from_execution_and_mount_local_state() -> None:
    compose = yaml.safe_load((REPO / "deploy/compose.yaml").read_text())
    for name in ("dev", "tool", "gpu", "dump-fetch"):
        service = compose["services"][name]
        state = next(v for v in service["volumes"] if v["target"] == "/data/state")
        assert state["source"] == "${WV_STATE_HOST_PATH:?Set state path}"
        assert state["bind"]["create_host_path"] is False
    assert compose["services"]["dump-fetch"]["profiles"] == ["download"]
    assert "network_mode" not in compose["services"]["dump-fetch"]
    for name in ("dev", "tool", "gpu"):
        assert compose["services"][name]["network_mode"] == "none"


@pytest.mark.parametrize("mode,service", [("fetch", "dump-fetch"), ("verify", "tool")])
def test_dump_acquisition_is_explicit_and_verify_mode_is_offline(
    dump_host: tuple[Path, dict[str, str], Path], mode: str, service: str
) -> None:
    result, commands = run_wrapper(dump_host, "18_dump_fetch.sh", "sample-v1", mode)
    assert result.returncode == 0, result.stderr
    assert len(commands) == (2 if mode == "verify" else 1)
    assert commands[0][commands[0].index("--no-deps") + 1] == service
    assert ("--verify-only" in commands[0]) == (mode == "verify")
    assert "scripts/fetch_dump_sample.py" in commands[0]
    if mode == "verify":
        assert "tests/integration/test_real_dump_integration.py" in commands[1]
        assert "--disable-socket" in commands[1]
        assert "WV_DUMP_SAMPLE=/data/artifacts/dump-sources/sample-v1" in commands[1]
    assert str(dump_host[2] / "artifacts/dump-sources/sample-v1") in result.stdout


@pytest.mark.parametrize("device,service", [("cuda", "gpu"), ("cpu", "tool")])
def test_dump_pilot_accounts_for_both_source_files_and_uses_local_recovery_state(
    dump_host: tuple[Path, dict[str, str], Path], device: str, service: str
) -> None:
    result, commands = run_wrapper(dump_host, "19_dump_pilot.sh", "review-one", "sample-v1", device)
    assert result.returncode == 0, result.stderr
    assert len(commands) == 4
    assert "--verify-only" in commands[0]
    assert "inventory" in commands[1]
    assert commands[1].count("--file") == 2
    assert "pilot.xml=64" in commands[1] and "stress.xml=13" in commands[1]
    assert commands[2][-4:] == ["tool", "python", "scripts/fetch_model.py", "--verify-only"]
    run = commands[3]
    assert run[run.index("--no-deps") + 1] == service
    assert run[run.index("--passage-device") + 1] == device
    assert run[run.index("--state-root") + 1] == "/data/state/dump-pipeline/review-one"
    assert run[run.index("--store-root") + 1] == "/data/artifacts/phase6/store"
    assert run[run.index("--namespace") + 1] == "dev"
    assert "--max-batches" not in run
    assert all("--no-deps" in command for command in commands)
    assert not any("dump-fetch" in command or "model-fetch" in command for command in commands)
    assert str(dump_host[2] / "state/dump-pipeline/review-one") in result.stdout


def test_bounded_pilot_stop_flag_is_optional_and_forwarded(
    dump_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(
        dump_host,
        "19_dump_pilot.sh",
        "review-one",
        "sample-v1",
        "cpu",
        "8",
        "16",
        "256",
        "2",
        "8388608",
        "67108864",
        "4096",
        "1",
    )
    assert result.returncode == 0, result.stderr
    run = commands[-1]
    assert run[run.index("--max-batches") + 1] == "1"
    assert run[run.index("--encode-batch-rows") + 1] == "16"
    assert run[run.index("--partition-rows") + 1] == "256"


@pytest.mark.fault
def test_missing_or_invalid_dump_cache_stops_before_inventory_or_encoder(
    dump_host: tuple[Path, dict[str, str], Path],
) -> None:
    dump_host[1]["WV_TEST_DOCKER_FAIL"] = "scripts/fetch_dump_sample.py"
    result, commands = run_wrapper(dump_host, "19_dump_pilot.sh")
    assert result.returncode == 73
    assert len(commands) == 1
    assert "Immutable dump artifacts" not in result.stdout


@pytest.mark.fault
def test_pipeline_failure_is_not_reported_as_success(
    dump_host: tuple[Path, dict[str, str], Path],
) -> None:
    dump_host[1]["WV_TEST_DOCKER_FAIL"] = "--passage-device"
    result, commands = run_wrapper(dump_host, "19_dump_pilot.sh")
    assert result.returncode == 73
    assert len(commands) == 4
    assert "Immutable dump artifacts" not in result.stdout


def test_verification_needs_no_encoder_or_download(
    dump_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(dump_host, "20_dump_verify.sh", "review-one")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    assert "tool" in commands[0] and "verify" in commands[0]
    assert "--cache-dir" not in commands[0]
    assert "--passage-device" not in commands[0]
    assert str(dump_host[2] / "reports/dump-review-one-verify.json") in result.stdout


def test_recovery_qualification_uses_dedicated_artifact_and_state_directories(
    dump_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(
        dump_host, "21_dump_recovery_check.sh", "recovery-one", "sample-v1", "cpu"
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 4
    command = commands[-1]
    assert command[command.index("--no-deps") + 1] == "tool"
    assert "scripts/qualify_dump_recovery.py" in command
    assert command[command.index("--output") + 1] == "/data/artifacts/phase6/recovery/recovery-one"
    assert command[command.index("--state-root") + 1] == "/data/state/dump-recovery/recovery-one"
    assert command[command.index("--report") + 1] == "/data/reports/dump-recovery-one-recovery.json"
    assert not any("dump-fetch" in command or "model-fetch" in command for command in commands)


def test_phase6_examples_are_part_of_the_offline_gate(
    dump_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(dump_host, "03_check.sh", "dump")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    assert commands[0][-3:] == ["tool", "python", "scripts/phase6_examples.py"]
    assert "workflow dump unit" in (REPO / "scripts/03_check.sh").read_text()
