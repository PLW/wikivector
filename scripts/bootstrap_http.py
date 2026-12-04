#!/usr/bin/env python3
"""Explicit CLI bootstrap; PostgreSQL/Qdrant readiness never depends on the API."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def run_command(arguments: list[str]) -> dict[str, Any]:
    result = subprocess.run(arguments, capture_output=True, text=True, check=False)
    if result.returncode:
        # The CLI sanitizes database credentials. Preserve its actionable error
        # instead of marking a partially bootstrapped release as activated.
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "CLI command failed")
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise ValueError("CLI output is not a JSON object")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow-root", type=Path, required=True)
    parser.add_argument("--source-store", type=Path, required=True)
    parser.add_argument("--result-store", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--schema", default="wikivector")
    parser.add_argument("--namespace", choices=("dev", "prod"), default="dev")
    parser.add_argument("--label", default="default")
    parser.add_argument("--cpu-threads", type=positive, default=4)
    parser.add_argument("--query-batch-size", type=positive, default=32)
    parser.add_argument("--maximum-rows", type=positive, default=100_000)
    parser.add_argument("--expected-generation", type=int)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    report_path = args.report.resolve()
    for path in (args.source_store, args.result_store, args.workflow_root):
        if report_path.is_relative_to(path.resolve()):
            raise ValueError("bootstrap report must be outside source, result and workflow stores")
    if args.config is not None and report_path == args.config.resolve():
        raise ValueError("bootstrap report must not overwrite its configuration")
    report_path.unlink(missing_ok=True)
    common = ["--schema", args.schema, "--json"]
    if args.config is not None:
        common += ["--config", str(args.config)]
    stores = [
        "--source-store",
        str(args.source_store),
        "--result-store",
        str(args.result_store),
        "--maximum-rows",
        str(args.maximum_rows),
    ]
    commands: list[list[str]] = []
    results: dict[str, dict[str, Any]] = {}

    def invoke(name: str, command: list[str]) -> dict[str, Any]:
        commands.append(command)
        results[name] = run_command(command)
        return results[name]

    invoke("migration", ["wikivector", "catalog", "migrate", *common])
    imported = invoke(
        "import",
        [
            "wikivector",
            "index",
            "import-workflow",
            *common,
            *stores,
            "--workflow-root",
            str(args.workflow_root),
            "--cpu-threads",
            str(args.cpu_threads),
            "--query-batch-size",
            str(args.query_batch_size),
        ],
    )
    release_id = imported.get("release_id")
    if not isinstance(release_id, str) or not re.fullmatch(
        r"catalog-release:v1:[0-9a-f]{64}", release_id
    ):
        raise ValueError(
            "import did not return a valid catalog release ID; activation was not attempted"
        )
    invoke(
        "validation",
        ["wikivector", "index", "validate", *common, *stores, "--release-id", release_id],
    )
    activation = [
        "wikivector",
        "index",
        "activate",
        *common,
        *stores,
        "--release-id",
        release_id,
        "--namespace",
        args.namespace,
        "--label",
        args.label,
    ]
    if args.expected_generation is not None:
        activation += ["--expected-generation", str(args.expected_generation)]
    invoke("activation", activation)
    report = {
        "schema_version": 1,
        "record_type": "http_bootstrap_report",
        "status": "pass",
        "release_id": release_id,
        "schema": args.schema,
        "namespace": args.namespace,
        "label": args.label,
        "commands": commands,
        "results": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=report_path.parent, mode="w", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(report, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, report_path)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
