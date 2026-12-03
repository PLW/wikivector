#!/usr/bin/env python3
"""Explicitly download the pinned real-dump pilot, or verify its complete cache offline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from wikivector.config import ConfigError, load_record
from wikivector.source.dump_sample import (
    DEFAULT_USER_AGENT,
    DumpSampleManifest,
    fetch_dump_sample,
    verify_dump_sample,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/phase6-dump-sample.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Never access the network")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    arguments = parser.parse_args(argv)
    try:
        manifest = load_record(arguments.manifest, DumpSampleManifest)
        output = arguments.output.absolute()
        cached = (output / "fetch-receipt.json").exists()
        if arguments.verify_only:
            receipt = verify_dump_sample(output, expected_manifest=manifest)
        else:
            receipt = fetch_dump_sample(manifest, output, user_agent=arguments.user_agent)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "source_root": str(output),
                    "pilot_xml": str(output / "pilot.xml"),
                    "stress_xml": str(output / "stress.xml"),
                    "receipt": str(output / "fetch-receipt.json"),
                    "candidate_pages": receipt.candidates,
                    "pilot_pages": receipt.pilot_pages,
                    "stress_pages": receipt.stress_pages,
                    "configuration_sha256": receipt.configuration_sha256,
                    "downloads_requested": not (arguments.verify_only or cached),
                    "parent_xml_sha1_verified": receipt.parent_xml_sha1_verified,
                },
                allow_nan=False,
            )
        )
        return 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"Dump sample preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
