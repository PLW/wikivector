from __future__ import annotations

from pathlib import Path

import pytest

from wikivector.config import ConfigError, load_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_targets_share_model_and_numerics_but_keep_separate_budgets() -> None:
    a10 = load_config(CONFIGS / "a10.yaml", environ={})
    h100 = load_config(CONFIGS / "h100.yaml", environ={})
    assert a10.model == h100.model
    assert a10.runtime == h100.runtime
    assert (a10.hardware.vcpus, h100.hardware.vcpus) == (30, 26)
    assert (a10.hardware.ssd_tib, h100.hardware.ssd_tib) == (1.4, 1.0)
    assert a10.hardware.ram_gib == h100.hardware.ram_gib == 200
    assert (a10.hardware.gpu_memory_gib, h100.hardware.gpu_memory_gib) == (24, 80)


def test_environment_overrides_roots_and_protects_secrets(tmp_path: Path) -> None:
    environment = {
        "WV_CONFIG": str(CONFIGS / "a10.yaml"),
        "WV_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "WV_CACHE_ROOT": str(tmp_path / "cache"),
        "WV_REPORT_ROOT": str(tmp_path / "reports"),
        "WV_POSTGRES_DSN": "postgresql://user:very-secret@database/db",
        "WV_QDRANT_API_KEY": "another-secret",
    }
    config = load_config(environ=environment)
    assert config.paths.artifact_root == tmp_path / "artifacts"
    assert config.paths.cache_root == tmp_path / "cache"
    assert config.paths.report_root == tmp_path / "reports"
    assert config.services.postgres_dsn.get_secret_value().endswith("@database/db")
    assert "very-secret" not in repr(config)
    assert "another-secret" not in config.model_dump_json()
    assert not (tmp_path / "artifacts").exists()


def test_configuration_is_frozen() -> None:
    config = load_config(CONFIGS / "a10.yaml", environ={})
    with pytest.raises(ValueError, match="frozen"):
        config.target = "h100"  # type: ignore[misc]


@pytest.mark.parametrize(
    "override",
    [
        "unexpected: true\n",
        "runtime:\n  gpu_workers: 2\n",
        "runtime:\n  cpu_threads: 0\n",
        "model:\n  revision: main\n",
        "model:\n  cache_subdir: ../escape\n",
        "model:\n  repository: ../secret\n",
        "paths:\n  artifact_root: ./relative\n",
        "hardware:\n  ram_gib: '200'\n",
    ],
)
def test_invalid_configuration_is_rejected(tmp_path: Path, override: str) -> None:
    (tmp_path / "base.yaml").write_text((CONFIGS / "base.yaml").read_text())
    (tmp_path / "target.yaml").write_text((CONFIGS / "a10.yaml").read_text())
    (tmp_path / "bad.yaml").write_text("extends: target.yaml\n" + override)
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.yaml", environ={})


def test_invalid_service_url_does_not_echo_password() -> None:
    with pytest.raises(ConfigError) as error:
        load_config(
            CONFIGS / "a10.yaml",
            environ={"WV_QDRANT_URL": "http://person:top-secret@qdrant:6333"},
        )
    assert "top-secret" not in str(error.value)
    assert "person" not in str(error.value)


def test_inheritance_cycle_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "one.yaml").write_text("extends: two.yaml\n")
    (tmp_path / "two.yaml").write_text("extends: one.yaml\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(tmp_path / "one.yaml", environ={})


def test_yaml_object_construction_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "unsafe.yaml"
    config.write_text("!!python/object/apply:builtins.str [unexpected]\n")
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config(config, environ={})


def test_non_mapping_config_and_missing_files_fail_cleanly(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(config, environ={})
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config(tmp_path / "missing.yaml", environ={})
