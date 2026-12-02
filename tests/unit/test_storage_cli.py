"""Public CLI, strict storage configuration, and lightweight doctor boundaries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from wikivector.cli import main
from wikivector.config import ConfigError, StorageConfig, load_config
from wikivector.storage.demo import prepare_oracle_inputs

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
EXAMPLES = ROOT / "examples"


@dataclass(frozen=True)
class Environment:
    config: Path
    artifacts: Path
    cache: Path
    reports: Path

    @property
    def store(self) -> Path:
        return self.artifacts / "store"


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Environment:
    for key in ("WV_CONFIG", "WV_ARTIFACT_ROOT", "WV_CACHE_ROOT", "WV_REPORT_ROOT"):
        monkeypatch.delenv(key, raising=False)
    artifacts, cache, reports = (tmp_path / name for name in ("artifacts", "cache", "reports"))
    for path in (artifacts, cache, reports):
        path.mkdir()
    config = tmp_path / "test.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "extends": os.path.relpath(CONFIGS / "a10.yaml", tmp_path),
                "paths": {
                    "artifact_root": str(artifacts),
                    "cache_root": str(cache),
                    "report_root": str(reports),
                },
                "storage": {"cache_max_bytes": 1024 * 1024},
                "runtime": {"minimum_free_disk_gib": 0.0},
            }
        ),
        encoding="utf-8",
    )
    return Environment(config, artifacts, cache, reports)


def _args(environment: Environment, operation: str, *arguments: str) -> list[str]:
    return ["storage", operation, "--config", str(environment.config), *arguments]


def _demo(environment: Environment, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    assert main(_args(environment, "demo", "--examples-dir", str(EXAMPLES), "--json")) == 0
    output = capsys.readouterr()
    assert not output.err
    return json.loads(output.out)


def test_demo_verify_inventory_cli_round_trip_and_report_files(
    environment: Environment, capsys: pytest.CaptureFixture[str]
) -> None:
    report_path = environment.reports / "publication.json"
    assert (
        main(
            _args(
                environment,
                "demo",
                "--examples-dir",
                str(EXAMPLES),
                "--output",
                str(report_path),
                "--json",
            )
        )
        == 0
    )
    publication = json.loads(capsys.readouterr().out)
    assert json.loads(report_path.read_text()) == publication
    assert publication["verification"]["vector_rows"] == 6
    assert publication["stage_receipt"]["path"].startswith("namespaces/dev/stages/")
    release_key = publication["release"]["path"]
    assert (environment.store / release_key).is_file()
    assert main(_args(environment, "verify", "--release-key", release_key, "--json")) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["vector_rows"] == verified["passages"] == 6
    assert verified["release_id"] == publication["verification"]["release_id"]
    assert (environment.cache / "artifact-cache/dev").is_dir()
    assert main(_args(environment, "inventory", "--json")) == 0
    inventory = json.loads(capsys.readouterr().out)
    assert inventory["ok"]
    assert inventory["accepted_stages"] == inventory["releases"] == 1
    assert not inventory["unreferenced"] and not inventory["corrupt"]


def test_explicit_store_and_cache_root_overrides_are_used(
    environment: Environment, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    override_store, override_cache = tmp_path / "explicit-store", tmp_path / "explicit-cache"
    assert (
        main(
            _args(
                environment,
                "demo",
                "--store-root",
                str(override_store),
                "--examples-dir",
                str(EXAMPLES),
                "--json",
            )
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert (override_store / result["release"]["path"]).exists()
    assert not environment.store.exists()
    assert (
        main(
            _args(
                environment,
                "verify",
                "--store-root",
                str(override_store),
                "--cache-root",
                str(override_cache),
                "--release-key",
                result["release"]["path"],
                "--json",
            )
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["vector_rows"] == 6
    assert override_cache.is_dir()
    assert not (environment.cache / "artifact-cache/dev").exists()


def test_publish_cli_respects_explicit_production_namespace(
    environment: Environment, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run, vectors, ids, embedding = prepare_oracle_inputs(EXAMPLES, tmp_path / "prepared")
    specification = tmp_path / "embedding-spec.json"
    specification.write_text(embedding.model_dump_json(indent=2), encoding="utf-8")
    assert (
        main(
            _args(
                environment,
                "publish",
                "--passage-run",
                str(run),
                "--vectors",
                str(vectors),
                "--vector-ids",
                str(ids),
                "--embedding-spec",
                str(specification),
                "--namespace",
                "prod",
                "--partition-rows",
                "2",
                "--json",
            )
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["stage_receipt"]["path"].startswith("namespaces/prod/stages/")
    assert result["verification"]["vector_rows"] == 6
    assert not (environment.store / "namespaces/dev").exists()


@pytest.mark.parametrize("partition_rows", ["0", "-1", "1000001"])
def test_invalid_partition_size_is_not_silently_replaced_by_default(
    environment: Environment, capsys: pytest.CaptureFixture[str], partition_rows: str
) -> None:
    assert (
        main(
            _args(
                environment,
                "demo",
                "--examples-dir",
                str(EXAMPLES),
                "--partition-rows",
                partition_rows,
                "--json",
            )
        )
        == 2
    )
    output = capsys.readouterr()
    assert "partition_rows" in output.err
    assert not (environment.store / "namespaces").exists()
    assert not (environment.store / "releases").exists()


@pytest.mark.parametrize("via_symlink", [False, True])
def test_reports_cannot_overwrite_paths_inside_the_immutable_store(
    environment: Environment, tmp_path: Path, capsys: pytest.CaptureFixture[str], via_symlink: bool
) -> None:
    environment.store.mkdir()
    path = environment.store
    if via_symlink:
        path = tmp_path / "store-alias"
        path.symlink_to(environment.store, target_is_directory=True)
    output = path / "release.json"
    assert main(_args(environment, "inventory", "--output", str(output), "--json")) == 2
    assert "reports must be outside" in capsys.readouterr().err
    assert not output.exists()
    assert not list(environment.store.iterdir())


@pytest.mark.parametrize("operation", ["inventory", "verify"])
def test_read_only_commands_do_not_create_a_mistyped_store(
    environment: Environment, tmp_path: Path, capsys: pytest.CaptureFixture[str], operation: str
) -> None:
    missing = tmp_path / "wrong-store"
    options = ["--store-root", str(missing), "--json"]
    if operation == "verify":
        options.extend(["--release-key", "releases/" + "0" * 64 + ".json"])
    assert main(_args(environment, operation, *options)) == 2
    assert "does not exist" in capsys.readouterr().err
    assert not missing.exists()


@pytest.mark.parametrize("option", ["--store-root", "--cache-root"])
def test_relative_roots_fail_cleanly(
    environment: Environment, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    assert main(_args(environment, "inventory", option, "relative-directory")) == 2
    assert "absolute filesystem paths" in capsys.readouterr().err


@pytest.mark.parametrize(
    "key", ["../secret", "/absolute", "objects/sha256/x", "releases/../secret.json"]
)
def test_verify_rejects_unsafe_or_nonrelease_keys(
    environment: Environment, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    environment.store.mkdir()
    assert main(_args(environment, "verify", "--release-key", key, "--json")) == 2
    assert "Storage operation failed" in capsys.readouterr().err
    assert not list(environment.store.iterdir())


def test_inventory_reports_corruption_with_nonzero_exit(
    environment: Environment, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _demo(environment, capsys)
    path = environment.store / result["release"]["path"]
    path.chmod(0o644)
    path.write_text("{broken-json}", encoding="utf-8")
    assert main(_args(environment, "inventory", "--json")) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"]
    assert result["release"]["path"] in report["corrupt"]


def test_verify_rejects_cache_overlapping_durable_store(
    environment: Environment, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _demo(environment, capsys)
    assert (
        main(
            _args(
                environment,
                "verify",
                "--release-key",
                result["release"]["path"],
                "--cache-root",
                str(environment.store / "bad-cache"),
                "--json",
            )
        )
        == 2
    )
    assert "Storage operation failed" in capsys.readouterr().err


def test_publish_parser_requires_explicit_alignment_and_embedding_spec(
    environment: Environment, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(_args(environment, "publish"))
    assert raised.value.code == 2
    error = capsys.readouterr().err
    for option in ("--passage-run", "--vectors", "--vector-ids", "--embedding-spec"):
        assert option in error


def test_targets_select_separate_default_namespaces() -> None:
    a10 = load_config(CONFIGS / "a10.yaml", environ={})
    h100 = load_config(CONFIGS / "h100.yaml", environ={})
    assert a10.storage.namespace == "dev"
    assert h100.storage.namespace == "prod"
    assert a10.storage.store_subdir == h100.storage.store_subdir == "store"
    assert a10.storage.cache_max_bytes == h100.storage.cache_max_bytes == 20 * 1024**3


@pytest.mark.parametrize("field", ["store_subdir", "cache_subdir"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        ".",
        "..",
        "../escape",
        "a/../escape",
        "/absolute",
        "a//b",
        "a\\b",
        "s3:bucket",
        "a\nb",
    ],
)
def test_storage_subdirectories_are_strict_relative_paths(field: str, value: str) -> None:
    with pytest.raises(ValueError):
        StorageConfig.model_validate({field: value})


@pytest.mark.parametrize(
    "values",
    [
        {"cache_max_bytes": 0},
        {"cache_max_bytes": -1},
        {"cache_max_bytes": True},
        {"cache_max_bytes": "1000"},
        {"cache_max_bytes": 1.5},
        {"shard_rows": 0},
        {"shard_rows": 1_000_001},
        {"shard_rows": False},
        {"namespace": "staging"},
        {"unknown": "setting"},
    ],
)
def test_storage_limits_and_unknown_settings_are_strict(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        StorageConfig.model_validate(values)


def test_yaml_storage_validation_is_wrapped_in_config_error(environment: Environment) -> None:
    value = yaml.safe_load(environment.config.read_text())
    value["storage"]["cache_max_bytes"] = "1000"
    environment.config.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(environment.config, environ={})


@pytest.mark.parametrize("operation", ["doctor", "help", "storage-help"])
def test_cpu_doctor_and_help_do_not_import_storage_arrow_or_torch(
    environment: Environment, operation: str
) -> None:
    commands = {
        "doctor": ["doctor", "--device", "cpu", "--json", "--config", str(environment.config)],
        "help": ["--help"],
        "storage-help": ["storage", "--help"],
    }
    code = """
import contextlib
import io
import json
import sys
from wikivector.cli import main
capture = io.StringIO()
with contextlib.redirect_stdout(capture):
    try:
        status = main(json.loads(sys.argv[1]))
    except SystemExit as error:
        status = error.code
blocked = [name for name in sys.modules if
    name == 'torch' or name.startswith('torch.') or
    name == 'pyarrow' or name.startswith('pyarrow.') or
    name == 'wikivector.storage' or name.startswith('wikivector.storage.')]
print(json.dumps({'status': status, 'blocked_imports': blocked, 'output': capture.getvalue()}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, json.dumps(commands[operation])],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    report = json.loads(completed.stdout)
    assert report["status"] == 0, report["output"]
    assert report["blocked_imports"] == []
    if operation == "doctor":
        doctor = json.loads(report["output"])
        assert doctor["device"] == "cpu"
        assert (
            next(check for check in doctor["checks"] if check["name"] == "cuda")["status"] == "skip"
        )
