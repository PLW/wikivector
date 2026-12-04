"""Exercise catalog/worker deployment commands without Docker or PostgreSQL."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.unit.test_phase5_deployment import host_checkout as host_checkout
from tests.unit.test_phase5_deployment import run_wrapper

REPO = Path(__file__).resolve().parents[2]


def test_shared_image_contains_public_make_and_documentation_test_inputs() -> None:
    dockerfile = (REPO / "deploy/Dockerfile").read_text()
    instructions = re.sub(r"\\\n[ \t]*", " ", dockerfile).splitlines()
    copied = {}
    for instruction in instructions:
        if instruction.startswith("COPY "):
            _, *sources, destination = shlex.split(instruction)
            for source in sources:
                path = Path(source)
                target = (
                    Path(destination) / path.name
                    if destination.endswith("/")
                    else Path(destination)
                )
                copied[source] = target.as_posix()
    required = {
        "Makefile",
        "docs/PHASE7.md",
        "deploy/Dockerfile",
        "deploy/compose.yaml",
        "deploy/images.lock.json",
        "deploy/a10.env.example",
        "deploy/h100.env.example",
        ".github/workflows/ci.yml",
    }
    for path in required:
        assert (REPO / path).is_file()
        assert copied[path] == f"/app/{path}"
    assert "apt-get install --no-install-recommends -y make=4.3-4.1" in dockerfile
    assert "dpkg-query -W" in dockerfile
    assert "deploy" not in copied and "." not in copied
    assert not any(path.endswith(".env") or "*" in path for path in copied)


@pytest.fixture
def catalog_host(
    host_checkout: tuple[Path, dict[str, str], Path],
) -> tuple[Path, dict[str, str], Path]:
    checkout, _, _ = host_checkout
    for name in ("22_catalog.sh", "23_jobs.sh", "image_info.sh"):
        shutil.copy2(REPO / "scripts" / name, checkout / "scripts" / name)
    shutil.copy2(REPO / "Makefile", checkout / "Makefile")
    return host_checkout


def test_catalog_network_is_internal_and_worker_startup_never_migrates() -> None:
    compose = yaml.safe_load((REPO / "deploy/compose.yaml").read_text())
    assert compose["networks"]["catalog"]["internal"] is True
    services = compose["services"]
    for name in ("postgres", "tool-catalog", "worker"):
        assert services[name]["networks"] == ["catalog"]
        assert not services[name].get("ports")
    assert set(services["postgres"]["profiles"]) == {"catalog", "services", "workers", "http"}
    assert services["tool"]["network_mode"] == "none"
    assert set(services["tool-services"]["networks"]) == {"catalog", "default"}
    assert "WV_QDRANT_URL" in services["tool-services"]["environment"]
    for name in ("tool-catalog", "worker"):
        service = services[name]
        assert service["image"] == services["tool"]["image"]
        assert service["environment"]["HF_HUB_OFFLINE"] == "1"
        assert service["environment"]["TRANSFORMERS_OFFLINE"] == "1"
        assert "WV_POSTGRES_DSN" in service["environment"]
        assert "WV_QDRANT_URL" not in service["environment"]
        assert "NVIDIA_VISIBLE_DEVICES" not in service["environment"]
        assert "deploy" not in service
        assert "migrate" not in service["command"]
        assert "model-fetch" not in service["command"]
    assert "WV_TEST_POSTGRES_DSN" in services["tool-catalog"]["environment"]
    worker = services["worker"]
    assert worker["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    assert "--worker-id" not in worker["command"]
    assert "--once" not in worker["command"]
    assert worker["command"][:3] == ["wikivector", "jobs", "worker"]


def test_catalog_up_needs_no_model_cache_or_application_container(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    _, _, storage = catalog_host
    (storage / "cache/huggingface").rmdir()
    (storage / "cache").rmdir()
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", "up")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    assert commands[0][-8:] == [
        "--profile",
        "catalog",
        "up",
        "-d",
        "--wait",
        "--wait-timeout",
        "120",
        "postgres",
    ]
    assert "qdrant" not in commands[0] and "migrate" not in commands[0]
    assert not (storage / "cache").exists()
    assert "catalog-migrate" in result.stdout


@pytest.mark.parametrize("action", ["migrate", "check"])
def test_catalog_schema_operations_are_explicit_and_use_only_catalog_service(
    catalog_host: tuple[Path, dict[str, str], Path], action: str
) -> None:
    checkout, _, storage = catalog_host
    before = (checkout / "deploy/a10.env").read_bytes()
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", action, "custom_catalog")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    index = command.index("--no-deps")
    assert command[index + 1 : index + 5] == ["tool-catalog", "wikivector", "catalog", action]
    assert command[command.index("--config") + 1] == "/app/configs/a10.yaml"
    assert command[command.index("--schema") + 1] == "custom_catalog"
    assert command[command.index("--report") + 1] == f"/data/reports/catalog-{action}.json"
    assert str(storage / f"reports/catalog-{action}.json") in result.stdout
    assert (checkout / "deploy/a10.env").read_bytes() == before


@pytest.mark.parametrize("schema", ["bad;schema", "Upper", "one.two", "a" * 64])
def test_invalid_schema_stops_before_database_commands(
    catalog_host: tuple[Path, dict[str, str], Path], schema: str
) -> None:
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", "migrate", schema)
    assert result.returncode != 0 and commands == []
    assert "Catalog schema" in result.stderr


@pytest.mark.fault
@pytest.mark.parametrize("action", ["up", "migrate", "check"])
def test_catalog_failure_is_propagated_without_a_success_report(
    catalog_host: tuple[Path, dict[str, str], Path], action: str
) -> None:
    catalog_host[1]["WV_TEST_DOCKER_FAIL"] = action
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", action)
    assert result.returncode == 73 and len(commands) == 1
    assert "Catalog report on host" not in result.stdout
    assert "PostgreSQL is ready" not in result.stdout


def test_live_catalog_gate_runs_all_real_database_suites_and_rejects_skips(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", "test")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 2
    command, report = commands
    assert command[command.index("--no-deps") + 1] == "tool-catalog"
    assert all(
        f"tests/integration/{name}" in command
        for name in (
            "test_catalog_postgres.py",
            "test_job_worker_postgres.py",
            "test_job_recovery_postgres.py",
            "test_jobs_cli_postgres.py",
        )
    )
    assert "--strict-markers" in command and "--strict-config" in command
    assert "--disable-socket" not in command
    assert "--junitxml=/data/reports/catalog-tests.xml" in command
    assert report[report.index("--no-deps") + 1] == "tool"
    assert "no skips" in report[-1]
    assert not any("migrate" in item or "qdrant" in item or "gpu" in item for item in commands)


@pytest.mark.parametrize(
    "cases,success",
    [
        ('<testcase name="one"/>', True),
        ("", False),
        ('<testcase name="one"><skipped/></testcase>', False),
        ('<testcase name="one"><failure/></testcase>', False),
        ('<testcase name="one"><error/></testcase>', False),
    ],
)
def test_live_junit_guard_evaluates_actual_results(
    catalog_host: tuple[Path, dict[str, str], Path],
    tmp_path: Path,
    cases: str,
    success: bool,
) -> None:
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", "test")
    assert result.returncode == 0
    path = tmp_path / "catalog-tests.xml"
    path.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    code = commands[-1][-1].replace(
        'Path("/data/reports/catalog-tests.xml")', f"Path({str(path)!r})"
    )
    checked = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=10
    )
    assert (checked.returncode == 0) is success
    report = json.loads(path.with_name("catalog-tests-summary.json").read_text())
    assert (report["status"] == "pass") is success


@pytest.mark.fault
def test_failed_live_tests_stop_before_report_acceptance(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    catalog_host[1]["WV_TEST_DOCKER_FAIL"] = "pytest"
    result, commands = run_wrapper(catalog_host, "22_catalog.sh", "test")
    assert result.returncode == 73 and len(commands) == 1
    assert "Catalog test report on host" not in result.stdout


def test_job_demo_uses_controlled_vectors_without_starting_services_or_fetching(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(catalog_host, "23_jobs.sh", "demo", "demo-one", "demo_catalog")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    assert command[command.index("--no-deps") + 1] == "tool-catalog"
    assert "scripts/phase7_demo.py" in command
    assert command[command.index("--output") + 1] == "/data/artifacts/phase7/demo/demo-one"
    assert command[command.index("--schema") + 1] == "demo_catalog"
    assert "migrate" not in command and "up" not in command and "gpu" not in command
    assert "Controlled-vector" in result.stdout


def test_recovery_copies_a_saved_workflow_into_isolated_job_stores(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(
        catalog_host, "23_jobs.sh", "recovery", "recovery-one", "recovery_catalog", "smoke-two"
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    assert "scripts/qualify_jobs_recovery.py" in command
    assert command[command.index("--workflow-root") + 1] == "/data/artifacts/phase5/smoke-two"
    assert (
        command[command.index("--source-store") + 1]
        == "/data/artifacts/phase7/recovery/recovery-one/corpus"
    )
    assert (
        command[command.index("--result-store") + 1]
        == "/data/artifacts/phase7/recovery/recovery-one/results"
    )
    assert command[command.index("--run-name") + 1] == "recovery-one"
    assert command[command.index("--schema") + 1] == "recovery_catalog"
    assert command[command.index("--report") + 1] == "/data/reports/jobs-recovery-one-recovery.json"
    assert not any(word in command for word in ("gpu", "model-fetch", "smoke-fetch", "migrate"))
    assert str(catalog_host[2] / "artifacts/phase7/recovery/recovery-one") in result.stdout


@pytest.mark.parametrize("action", ["demo", "recovery"])
def test_validation_default_schema_is_dedicated_to_its_store_pair(
    catalog_host: tuple[Path, dict[str, str], Path], action: str
) -> None:
    named, no_commands = run_wrapper(catalog_host, "23_jobs.sh", f"schema-{action}", "Run-One")
    assert named.returncode == 0 and no_commands == []
    schema = named.stdout.strip()
    assert re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema)
    assert schema.startswith(f"wv_{action}_a10_run_one_")
    executed, commands = run_wrapper(catalog_host, "23_jobs.sh", action, "Run-One")
    assert executed.returncode == 0 and len(commands) == 1
    assert commands[0][commands[0].index("--schema") + 1] == schema
    assert schema != "wikivector"
    assert "migrate" not in commands[0]


def test_schema_helpers_are_stable_bounded_and_distinguish_kind_target_and_run(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    checkout, env, _ = catalog_host
    (checkout / "deploy/a10.env").unlink()

    def schema(target: str, action: str, name: str) -> str:
        result = subprocess.run(
            ["bash", str(checkout / "scripts/23_jobs.sh"), target, f"schema-{action}", name],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        value = result.stdout.strip()
        assert re.fullmatch(r"[a-z][a-z0-9_]{0,62}", value)
        return value

    first = schema("a10", "demo", "Review-One")
    assert schema("a10", "demo", "Review-One") == first
    variants = {
        first,
        schema("h100", "demo", "Review-One"),
        schema("a10", "recovery", "Review-One"),
        schema("a10", "demo", "review-one"),
        schema("a10", "demo", "Review_One"),
        schema("a10", "recovery", "a" * 79 + "1"),
        schema("a10", "recovery", "a" * 79 + "2"),
    }
    assert len(variants) == 7
    assert not Path(env["WV_TEST_DOCKER_LOG"]).exists()


@pytest.mark.parametrize("action", ["demo", "recovery"])
def test_make_exposes_separate_validation_schema_overrides(
    catalog_host: tuple[Path, dict[str, str], Path], action: str
) -> None:
    checkout, env, _ = catalog_host
    result = subprocess.run(
        ["make", "-s", f"jobs-{action}-schema", f"JOBS_{action.upper()}_SCHEMA=custom_{action}"],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"custom_{action}"
    target = "jobs-demo" if action == "demo" else "jobs-recovery-check"
    dry_run = subprocess.run(
        [
            "make",
            "-n",
            target,
            f"JOBS_{action.upper()}_SCHEMA=custom_{action}",
            "CATALOG_SCHEMA=canonical",
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert dry_run.returncode == 0, dry_run.stderr
    assert f'"custom_{action}"' in dry_run.stdout and '"canonical"' not in dry_run.stdout
    assert not Path(env["WV_TEST_DOCKER_LOG"]).exists()


@pytest.mark.parametrize("kind", ["demo", "recovery"])
def test_documented_validation_commands_migrate_their_matching_dedicated_schema(
    catalog_host: tuple[Path, dict[str, str], Path], kind: str
) -> None:
    checkout, env, _ = catalog_host
    blocks = re.findall(r"```bash\n(.*?)\n```", (REPO / "docs/PHASE7.md").read_text(), re.DOTALL)
    command = next(block for block in blocks if f"jobs-{kind}-schema" in block)
    result = subprocess.run(
        ["bash", "-eu", "-o", "pipefail", "-c", command],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = [
        json.loads(line) for line in Path(env["WV_TEST_DOCKER_LOG"]).read_text().splitlines()
    ]
    migration = next(call for call in invocations if "migrate" in call)
    executable = "phase7_demo.py" if kind == "demo" else "qualify_jobs_recovery.py"
    validation = next(call for call in invocations if f"scripts/{executable}" in call)
    migrated_schema = migration[migration.index("--schema") + 1]
    assert migrated_schema == validation[validation.index("--schema") + 1]
    assert migrated_schema.startswith(f"wv_{kind}_a10_")
    assert migrated_schema != "wikivector"
    assert invocations.index(migration) < invocations.index(validation)


@pytest.mark.parametrize("action", ["demo", "recovery"])
@pytest.mark.parametrize("canonical", ["wikivector", "canonical_custom"])
def test_validation_cannot_use_the_canonical_worker_queue(
    catalog_host: tuple[Path, dict[str, str], Path], action: str, canonical: str
) -> None:
    catalog_host[1]["CATALOG_SCHEMA"] = canonical
    result, commands = run_wrapper(catalog_host, "23_jobs.sh", action, "run-one", canonical)
    assert result.returncode != 0 and commands == []
    assert "own schema/store pair" in result.stderr


@pytest.mark.fault
@pytest.mark.parametrize(
    "action,script", [("demo", "phase7_demo.py"), ("recovery", "qualify_jobs_recovery.py")]
)
def test_validation_failure_retains_status_and_prints_explicit_migration_guidance(
    catalog_host: tuple[Path, dict[str, str], Path], action: str, script: str
) -> None:
    catalog_host[1]["WV_TEST_DOCKER_FAIL"] = f"scripts/{script}"
    result, commands = run_wrapper(catalog_host, "23_jobs.sh", action, "run-one", "isolated_run")
    assert result.returncode == 73 and len(commands) == 1
    assert "make WV_TARGET=a10 catalog-migrate CATALOG_SCHEMA=isolated_run" in result.stderr
    assert "does not apply migrations" in result.stderr
    assert "migrate" not in commands[0]
    assert "report on host" not in result.stdout


def test_single_worker_forwards_limits_namespace_and_optional_identity(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(
        catalog_host,
        "23_jobs.sh",
        "worker-once",
        "job_catalog",
        "/data/artifacts/corpus-v1",
        "/data/artifacts/jobs-v1",
        "prod",
        "worker-a",
        "40",
        "4",
        "1234",
    )
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    command = commands[0]
    for option, value in {
        "--schema": "job_catalog",
        "--source-store": "/data/artifacts/corpus-v1",
        "--result-store": "/data/artifacts/jobs-v1",
        "--namespace": "prod",
        "--worker-id": "worker-a",
        "--lease-seconds": "40",
        "--heartbeat-seconds": "4",
        "--maximum-rows": "1234",
    }.items():
        assert command[command.index(option) + 1] == value
    assert "--once" in command and "--json" in command
    assert "migrate" not in command and "gpu" not in command


def test_default_worker_lets_the_application_generate_its_identity(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(catalog_host, "23_jobs.sh", "worker-once")
    assert result.returncode == 0, result.stderr
    assert "--worker-id" not in commands[0]
    assert commands[0][commands[0].index("--schema") + 1] == "wikivector"
    assert commands[0][commands[0].index("--source-store") + 1] == "/data/artifacts/catalog/corpus"
    assert commands[0][commands[0].index("--result-store") + 1] == "/data/artifacts/catalog/jobs"


@pytest.mark.parametrize(
    "arguments",
    [
        ("worker-once", "bad.schema"),
        ("worker-once", "wikivector", "relative"),
        ("worker-once", "wikivector", "/"),
        ("worker-once", "wikivector", "/source", "/results", "unknown"),
        ("worker-once", "wikivector", "/source", "/results", "dev", "", "0"),
        ("worker-once", "wikivector", "/source", "/results", "dev", "", "30", "-1"),
        ("worker-once", "wikivector", "/source", "/results", "dev", "", "30", "5", "many"),
        ("recovery", "../unsafe"),
    ],
)
def test_invalid_job_arguments_stop_before_container_execution(
    catalog_host: tuple[Path, dict[str, str], Path], arguments: tuple[str, ...]
) -> None:
    result, commands = run_wrapper(catalog_host, "23_jobs.sh", *arguments)
    assert result.returncode != 0 and commands == []


def test_worker_service_start_uses_its_own_profile_and_never_migrates(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(catalog_host, "23_jobs.sh", "workers-up")
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1
    assert commands[0][-5:] == ["--profile", "workers", "up", "-d", "worker"]
    assert "migrate" not in commands[0] and "qdrant" not in commands[0]


@pytest.mark.parametrize(
    "script,action,service",
    [("23_jobs.sh", "workers-down", "worker"), ("22_catalog.sh", "down", "postgres")],
)
def test_shutdown_preserves_data_and_needs_no_model_cache(
    catalog_host: tuple[Path, dict[str, str], Path], script: str, action: str, service: str
) -> None:
    (catalog_host[2] / "cache/huggingface").rmdir()
    (catalog_host[2] / "cache").rmdir()
    result, commands = run_wrapper(catalog_host, script, action)
    assert result.returncode == 0, result.stderr
    assert len(commands) == 1 and commands[0][-2:] == ["stop", service]
    assert "down" not in commands[0] and "rm" not in commands[0]


def test_catalog_record_examples_remain_in_the_offline_gate(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    result, commands = run_wrapper(catalog_host, "03_check.sh", "all")
    assert result.returncode == 0, result.stderr
    assert any("scripts/phase7_examples.py" in command for command in commands)
    assert all(command[command.index("--no-deps") + 1] == "tool" for command in commands)
    assert not any("migrate" in command or "tool-catalog" in command for command in commands)


def test_fresh_environments_use_current_image_without_rewriting_existing_private_settings(
    catalog_host: tuple[Path, dict[str, str], Path],
) -> None:
    checkout = catalog_host[0]
    assert "WV_APP_IMAGE=wikivector:phase8" in (checkout / "deploy/a10.env").read_text()
    for target in ("a10", "h100"):
        assert (
            "WV_APP_IMAGE=wikivector:phase8" in (REPO / f"deploy/{target}.env.example").read_text()
        )


def test_ci_orders_offline_checks_before_explicit_catalog_migration_and_live_tests() -> None:
    config = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text())
    steps = config["jobs"]["offline-cpu"]["steps"]
    commands = [step["run"] for step in steps if "run" in step]
    offline = commands.index("make check")
    migration = next(
        index for index, command in enumerate(commands) if "make catalog-migrate" in command
    )
    live = commands.index("make catalog-test")
    demo = next(index for index, command in enumerate(commands) if "make jobs-demo " in command)
    assert offline < migration < live < demo
    assert "make catalog-up\nmake catalog-migrate\nmake catalog-check" in commands[migration]
    assert (
        commands[demo].index("make -s jobs-demo-schema")
        < commands[demo].index('make catalog-migrate CATALOG_SCHEMA="$demo_schema"')
        < commands[demo].index('make jobs-demo JOBS_DEMO_SCHEMA="$demo_schema"')
    )
    assert not any(
        "jobs-recovery-check" in command or "model-fetch" in command for command in commands
    )
    reports = next(
        step["with"] for step in steps if step.get("uses", "").startswith("actions/upload-artifact")
    )
    assert reports["name"] == "phase8-cpu-reports"
    assert "artifacts/phase4/" in reports["path"] and "artifacts/phase7/demo/" in reports["path"]
