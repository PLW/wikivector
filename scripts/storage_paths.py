#!/usr/bin/env python3
"""Print explicit container/host storage paths without exposing private dotenv data."""

from __future__ import annotations

import argparse
from pathlib import Path

from wikivector.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-artifacts", type=Path, required=True)
    parser.add_argument("--host-cache", type=Path, required=True)
    parser.add_argument("--host-reports", type=Path, required=True)
    arguments = parser.parse_args()
    config = load_config()
    print(f"Configured stage namespace: {config.storage.namespace}")
    print(f"Store inside container: {config.paths.artifact_root / config.storage.store_subdir}")
    print(
        f"Store on {config.target.upper()} host: {arguments.host_artifacts / config.storage.store_subdir}"
    )
    suffix = Path(config.storage.cache_subdir) / config.storage.namespace
    print(f"Bounded cache inside container: {config.paths.cache_root / suffix}")
    print(f"Bounded cache on host: {arguments.host_cache / suffix}")
    print(f"Artifact cache limit: {config.storage.cache_max_bytes} bytes")
    print(f"Reports inside container: {config.paths.report_root}")
    print(f"Reports on host: {arguments.host_reports}")


if __name__ == "__main__":
    main()
