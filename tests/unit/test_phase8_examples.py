from __future__ import annotations

import runpy
from pathlib import Path


def test_reviewed_http_contracts_and_examples_round_trip():
    script = Path(__file__).resolve().parents[2] / "scripts/phase8_examples.py"
    result = runpy.run_path(str(script))["check"]()
    assert result["status"] == "pass"
    assert result["schemas"] == 9 and result["examples"] == 4
