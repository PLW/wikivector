#!/usr/bin/env python3
"""Export bundled, attributed article fixtures as a pinned JSONL source.

This is strictly offline. Existing fixture checksums and revision provenance are
verified before the source is written. The four complete Wikipedia revisions
include three related articles and the unrelated Harbor control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from wikivector.contracts import SourceRevision
from wikivector.identity import document_id, revision_id
from wikivector.source.fixtures import JsonlSourceRecord, SourceAttribution, write_jsonl_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New source directory")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tests/fixtures/manifest.json",
    )
    arguments = parser.parse_args()
    created = False
    try:
        manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))
        root = arguments.manifest.parent.resolve()
        records = []
        for entry in manifest["fixtures"]:
            if entry["group"] != "wikipedia":
                continue
            path = (root / entry["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("fixture path resolves outside manifest directory")
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != entry["sha256"] or len(data) != entry["size_bytes"]:
                raise ValueError(f"fixture checksum/size mismatch: {entry['path']}")
            provenance = entry["provenance"]
            document = document_id(provenance["wiki"], provenance["page_id"])
            revision = SourceRevision(
                document_id=document,
                revision_id=revision_id(document, provenance["revision_id"], digest),
                wiki=provenance["wiki"],
                page_id=provenance["page_id"],
                source_revision_id=provenance["revision_id"],
                content_sha256=digest,
                timestamp=datetime.fromisoformat(provenance["revision_timestamp"]),
                source_url=provenance["permalink"],
                title=provenance["title"],
                language=provenance["language"],
                namespace=0,
            )
            records.append(
                JsonlSourceRecord(
                    revision=revision,
                    text=data.decode("utf-8"),
                    attribution=SourceAttribution(
                        attribution=provenance["attribution"],
                        license=provenance["license"],
                        license_url=provenance["license_url"],
                        history_url=provenance["history_url"],
                        modifications=provenance["modifications"],
                    ),
                )
            )
        if not records:
            raise ValueError("no Wikipedia revisions in fixture manifest")
        arguments.output.mkdir(parents=True, exist_ok=False)
        created = True
        snapshot = write_jsonl_snapshot(
            arguments.output / "source.jsonl",
            records,
            wiki="enwiki",
            name="phase2-attributed-wikipedia-fixtures.v1",
        )
        (arguments.output / "source-snapshot.json").write_text(
            snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "revisions": len(records),
                    "output": str(arguments.output),
                    "snapshot_id": snapshot.snapshot_id,
                }
            )
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        if created:
            shutil.rmtree(arguments.output)
        print(f"Fixture export failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
