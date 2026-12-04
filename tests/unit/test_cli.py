from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path

import pytest

from wikivector import doctor
from wikivector.cli import main

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_cli_invalid_config_returns_json_and_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = main(["doctor", "--config", str(tmp_path / "absent.yaml"), "--json"])
    assert result == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "fail"
    assert report["checks"][0]["name"] == "configuration"


def test_cli_json_report_and_file_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda _: usage(10 * 1024**3, 0, 10 * 1024**3))
    for name in ("ARTIFACT", "CACHE", "REPORT"):
        root = tmp_path / name.lower()
        root.mkdir()
        monkeypatch.setenv(f"WV_{name}_ROOT", str(root))
    output = tmp_path / "reports" / "environment.json"
    result = main(
        ["doctor", "--config", str(CONFIGS / "a10.yaml"), "--json", "--output", str(output)]
    )
    assert result == 0
    stdout = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text()) == stdout
    assert stdout["schema_version"] == 1
    assert stdout["device"] == "cpu"
    assert stdout["status"] == "warn"
    assert not list(output.parent.glob(".doctor-*"))


def test_cli_require_cache_fails_and_human_output_explains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("ARTIFACT", "CACHE", "REPORT"):
        root = tmp_path / name.lower()
        root.mkdir()
        monkeypatch.setenv(f"WV_{name}_ROOT", str(root))
    result = main(["doctor", "--config", str(CONFIGS / "a10.yaml"), "--require-cache"])
    assert result == 1
    assert "[FAIL] model_cache" in capsys.readouterr().out


def test_cli_version_does_not_load_configuration(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == "wikivector 0.8.0"
