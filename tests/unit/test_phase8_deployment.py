"""Exercise HTTP startup/bootstrap commands without model downloads or services."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from tests.unit.test_phase5_deployment import host_checkout as host_checkout
from tests.unit.test_phase5_deployment import run_wrapper

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def http_host(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> tuple[Path, dict[str, str], Path]:
    checkout, _, _ = host_checkout
    shutil.copy2(REPO / "scripts/24_http.sh", checkout / "scripts/24_http.sh")
    shutil.copy2(REPO / "Makefile", checkout / "Makefile")
    return host_checkout


def test_api_shares_stores_but_has_no_gpu_reservation_or_implicit_bootstrap() -> None:
    compose = yaml.safe_load((REPO / "deploy/compose.yaml").read_text())
    services = compose["services"]
    api = services["api"]
    assert api["image"] == services["tool"]["image"]
    assert api["volumes"] == services["worker"]["volumes"]
    assert api["read_only"] is True
    assert api["ports"] == ["${WV_API_BIND_HOST:-127.0.0.1}:${WV_API_PORT:-8000}:8000"]
    assert api["command"][:3] == ["wikivector", "api", "serve"]
    assert not {"migrate", "model-fetch", "--workers", "--reload", "cuda"}.intersection(
        api["command"]
    )
    assert "deploy" not in api and "NVIDIA_VISIBLE_DEVICES" not in api["environment"]
    assert api["environment"]["HF_HUB_OFFLINE"] == "1"
    assert api["environment"]["OMP_NUM_THREADS"] == "${WV_API_CPU_THREADS:-4}"
    for argument in (
        "--schema",
        "--namespace",
        "--source-store",
        "--result-store",
        "--maximum-rows",
    ):
        assert (
            api["command"][api["command"].index(argument) + 1]
            == services["worker"]["command"][services["worker"]["command"].index(argument) + 1]
        )
    for name in ("postgres", "qdrant", "tool-http"):
        assert services[name]["networks"] == ["catalog"]
        assert not services[name].get("ports")
    assert "http://127.0.0.1:8000/health/ready" in api["healthcheck"]["test"][-1]
    assert {"WV_TEST_QDRANT_URL", "WV_TEST_POSTGRES_DSN"}.issubset(
        services["tool-http"]["environment"]
    )


def test_http_up_routes_same_schema_and_store_pair_to_api(
    http_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(
        http_host,
        "24_http.sh",
        "up",
        "custom_http",
        "/data/artifacts/custom/corpus",
        "/data/artifacts/custom/results",
        "prod",
        "stable",
        "2",
        "16",
        "5000",
        "127.0.0.1",
        "8123",
    )
    assert result.returncode == 0, result.stderr
    assert commands[-1][-5:] == ["--profile", "http", "up", "-d", "api"]
    assert "127.0.0.1:8123" in result.stdout
    assert not any("migrate" in item or "gpu" in item for item in commands)


def test_smoke_forwards_explicit_profile_and_saved_workflow(
    http_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(
        http_host,
        "24_http.sh",
        "smoke",
        "corpus_catalog",
        "/data/artifacts/corpus",
        "/data/artifacts/results",
        "prod",
        "stable",
        "2",
        "16",
        "4000",
        "/data/artifacts/phase5/review",
        "http-review",
    )
    assert result.returncode == 0, result.stderr
    command = commands[-1]
    assert command[command.index("--no-deps") + 1] == "tool-http"
    assert "scripts/smoke_http.py" in command and "--controlled" not in command
    expected = {
        "--schema": "corpus_catalog",
        "--source-store": "/data/artifacts/corpus",
        "--result-store": "/data/artifacts/results",
        "--namespace": "prod",
        "--label": "stable",
        "--cpu-threads": "2",
        "--query-batch-size": "16",
        "--maximum-rows": "4000",
        "--workflow-root": "/data/artifacts/phase5/review",
        "--run-id": "http-review",
    }
    for flag, value in expected.items():
        assert command[command.index(flag) + 1] == value
    assert str(http_host[2] / "reports/http-http-review-smoke.json") in result.stdout


def test_controlled_smoke_uses_separate_schema_and_store_pair(
    http_host: tuple[Path, dict[str, str], Path],
) -> None:
    printed, calls = run_wrapper(http_host, "24_http.sh", "demo-schema", "review")
    assert printed.returncode == 0 and calls == []
    schema = printed.stdout.strip()
    assert schema.startswith("wv_http_a10_review_") and schema != "wikivector"
    result, commands = run_wrapper(http_host, "24_http.sh", "demo", "review")
    assert result.returncode == 0, result.stderr
    command = commands[-1]
    assert command[command.index("--schema") + 1] == schema
    assert (
        command[command.index("--source-store") + 1] == "/data/artifacts/phase8/demo/review/corpus"
    )
    assert (
        command[command.index("--result-store") + 1] == "/data/artifacts/phase8/demo/review/results"
    )
    assert "--controlled" in command
    assert "--workflow-root" not in command and "migrate" not in command


@pytest.mark.parametrize(
    "arguments",
    [
        ("demo", "review", "wikivector"),
        ("demo-schema", "../bad"),
        ("up", "bad-schema"),
        ("up", "valid", "/", "/results"),
        ("up", "valid", "/same", "/same"),
        ("up", "valid", "/src", "/res", "unknown"),
        ("up", "valid", "/src", "/res", "dev", "default", "0"),
    ],
)
def test_invalid_http_deployment_arguments_fail_before_docker(
    http_host: tuple[Path, dict[str, str], Path], arguments: tuple[str, ...]
) -> None:
    result, commands = run_wrapper(http_host, "24_http.sh", *arguments)
    assert result.returncode != 0
    assert commands == []


def test_http_test_gate_executes_real_suites_and_never_bootstraps(
    http_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(http_host, "24_http.sh", "test")
    assert result.returncode == 0
    assert len(commands) == 1
    assert "scripts/check_http_tests.py" in commands[0]
    assert commands[0][commands[0].index("--no-deps") + 1] == "tool-http"
    assert "migrate" not in commands[0]


def test_make_forwards_http_bootstrap_parameters(
    http_host: tuple[Path, dict[str, str], Path],
) -> None:
    checkout, env, _ = http_host
    result = subprocess.run(
        [
            "make",
            "http-bootstrap",
            "CATALOG_SCHEMA=custom_schema",
            "JOBS_NAMESPACE=prod",
            "JOBS_SOURCE_STORE=/data/custom/source",
            "JOBS_RESULT_STORE=/data/custom/results",
            "HTTP_WORKFLOW_ROOT=/data/workflow",
            "HTTP_CPU_THREADS=2",
            "HTTP_QUERY_BATCH_SIZE=7",
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    commands = [
        json.loads(line) for line in Path(env["WV_TEST_DOCKER_LOG"]).read_text().splitlines()
    ]
    command = commands[-1]
    assert "scripts/bootstrap_http.py" in command
    assert command[command.index("--schema") + 1] == "custom_schema"
    assert command[command.index("--namespace") + 1] == "prod"
    assert command[command.index("--source-store") + 1] == "/data/custom/source"
    assert command[command.index("--result-store") + 1] == "/data/custom/results"
    assert command[command.index("--query-batch-size") + 1] == "7"


def _bootstrap() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "phase8_bootstrap_test", REPO / "scripts/bootstrap_http.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "rows,phrases,expected",
    [(100_000, 16, 625), (100_000, 256, 39), (100_000, 5, 1000), (6, 16, 6)],
)
def test_smoke_candidate_limit_respects_total_budget(
    rows: int, phrases: int, expected: int
) -> None:
    spec = importlib.util.spec_from_file_location(
        "phase8_smoke_test", REPO / "scripts/smoke_http.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    limit = module.smoke_candidate_limit(rows, phrases)
    assert limit == expected
    assert 1 <= limit <= 1000
    assert limit * phrases <= 10_000


@pytest.mark.parametrize("fail_validation", (False, True))
def test_bootstrap_order_and_validation_failure_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_validation: bool
) -> None:
    module = _bootstrap()
    release_id = "catalog-release:v1:" + "a" * 64
    commands = []

    def run(command: list[str]) -> dict[str, object]:
        commands.append(command)
        if command[2] == "validate" and fail_validation:
            raise RuntimeError("alignment validation failed")
        return {"release_id": release_id}

    monkeypatch.setattr(module, "run_command", run)
    args = [
        "--workflow-root",
        str(tmp_path / "workflow"),
        "--source-store",
        str(tmp_path / "source"),
        "--result-store",
        str(tmp_path / "results"),
        "--report",
        str(tmp_path / "report.json"),
    ]
    if fail_validation:
        with pytest.raises(RuntimeError, match="alignment"):
            module.main(args)
        assert not (tmp_path / "report.json").exists()
        assert [command[2] for command in commands] == ["migrate", "import-workflow", "validate"]
    else:
        assert module.main(args) == 0
        assert [command[2] for command in commands] == [
            "migrate",
            "import-workflow",
            "validate",
            "activate",
        ]
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["status"] == "pass" and report["release_id"] == release_id
        assert not any("api" in command for command in commands)


def test_ci_runs_service_gate_after_offline_gate_and_before_http_smoke() -> None:
    config = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text())
    steps = config["jobs"]["offline-cpu"]["steps"]
    commands = [step["run"] for step in steps if "run" in step]
    smoke = next(command for command in commands if "make smoke-http-demo " in command)
    assert (
        commands.index("make check")
        < commands.index("make http-services-up")
        < commands.index("make http-test")
        < commands.index(smoke)
    )
    assert (
        smoke.index("make -s smoke-http-demo-schema")
        < smoke.index("make catalog-migrate")
        < smoke.index("make smoke-http-demo HTTP_DEMO_SCHEMA=")
    )
    assert "model-fetch" not in "\n".join(commands)
    assert "--allow-unix-socket" in (REPO / "scripts/03_check.sh").read_text()
    assert "--disable-socket" in (REPO / "scripts/03_check.sh").read_text()
