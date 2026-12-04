#!/usr/bin/env python3
"""Run the real-service suites and reject a skipped or empty acceptance gate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tests = sorted(
        set().union(
            *(
                root.glob(f"tests/integration/{pattern}")
                for pattern in (
                    "test_qdrant*.py",
                    "test_api*.py",
                    "test_service*.py",
                    "test_serving*.py",
                    "test_http*.py",
                    "test_index*.py",
                )
            )
        )
    )
    if not tests:
        raise SystemExit("No Phase 8 service integration suites are packaged")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    # Remove only this command's stale report so an interrupted pytest cannot
    # accidentally reuse a previous passing test inventory.
    args.report.unlink(missing_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *map(str, tests),
            "--strict-markers",
            "--strict-config",
            "-m",
            "integration and not model and not gpu and not slow",
            "-o",
            "cache_dir=/tmp/pytest",
            f"--junitxml={args.report}",
        ],
        check=False,
        cwd=root,
    )
    if not args.report.is_file():
        raise SystemExit("Service tests did not produce a report")
    cases = list(ElementTree.parse(args.report).getroot().iter("testcase"))
    skipped = sum(case.find("skipped") is not None for case in cases)
    failed = sum(
        case.find("failure") is not None or case.find("error") is not None for case in cases
    )
    summary = {
        "tests": len(cases),
        "skipped": skipped,
        "failed": failed,
        "status": "pass"
        if cases and not skipped and not failed and result.returncode == 0
        else "fail",
    }
    args.report.with_name(args.report.stem + "-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
