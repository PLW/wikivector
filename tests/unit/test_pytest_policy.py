"""The checked-in test policy rejects misspelled or unregistered markers."""

import subprocess
import sys
from pathlib import Path


def test_unknown_marker_fails_collection(tmp_path):
    path = tmp_path / "test_unknown.py"
    path.write_text("import pytest\n@pytest.mark.not_a_registered_marker\ndef test_case(): pass\n")
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(root / "pyproject.toml"),
            str(path),
            "--collect-only",
            "--disable-socket",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'cache'}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "not_a_registered_marker" in result.stdout + result.stderr
