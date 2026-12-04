#!/usr/bin/env python3
"""Qualify PostgreSQL worker recovery using a saved real-encoder workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wikivector.catalog.errors import CatalogError
from wikivector.cli import _write_report
from wikivector.config import ConfigError, load_config
from wikivector.jobs.qualification import qualify_jobs_recovery


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-store", "result-store", "workflow-root", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--schema", required=True, help="Dedicated, explicitly migrated test schema"
    )
    arguments = parser.parse_args()
    try:
        if arguments.schema == "wikivector":
            raise ValueError("recovery qualification requires a dedicated queue schema")
        report = arguments.report.resolve()
        roots = (arguments.source_store, arguments.result_store, arguments.workflow_root)
        if any(report.is_relative_to(root.resolve()) for root in roots):
            raise ValueError("report must be outside source, workflow and result stores")
        if arguments.config is not None and report == arguments.config.resolve():
            raise ValueError("report must not overwrite configuration")
        config = load_config(arguments.config)
        result = qualify_jobs_recovery(
            dsn=config.services.postgres_dsn.get_secret_value(),
            schema=arguments.schema,
            workflow_root=arguments.workflow_root,
            source_store=arguments.source_store,
            result_store=arguments.result_store,
            run_name=arguments.run_name,
        )
        payload = result.model_dump_json(indent=2)
        _write_report(arguments.report, payload)
        print(payload)
        return 0
    except (CatalogError, ConfigError, ValueError, OSError, RuntimeError) as error:
        print(
            f"Job recovery qualification failed ({type(error).__name__}): {error}", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
