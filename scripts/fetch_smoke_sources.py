#!/usr/bin/env python3
"""Explicitly prepare the pinned Phase 5 articles; inference never downloads them."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from wikivector.config import ConfigError, load_record
from wikivector.source.smoke import (
    DEFAULT_USER_AGENT,
    SmokeSourceManifest,
    fetch_smoke_sources,
    verify_smoke_sources,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/phase5-smoke-sources.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Never access the network")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    arguments = parser.parse_args(argv)
    try:
        manifest = load_record(arguments.manifest, SmokeSourceManifest)
        output = arguments.output.absolute()
        cached = (output / "fetch-receipt.json").exists()
        if arguments.verify_only:
            receipt = verify_smoke_sources(output, expected_manifest=manifest)
        else:
            receipt = fetch_smoke_sources(manifest, output, user_agent=arguments.user_agent)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "source_root": str(output),
                    "snapshot": str(output / "source-snapshot.json"),
                    "receipt": str(output / "fetch-receipt.json"),
                    "documents": receipt.documents,
                    "configuration_sha256": receipt.configuration_sha256,
                    "downloads_requested": not (arguments.verify_only or cached),
                    "source_snapshot": receipt.source_snapshot.model_dump(mode="json"),
                },
                allow_nan=False,
            )
        )
        return 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"Smoke source preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
