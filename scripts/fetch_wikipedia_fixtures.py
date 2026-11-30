#!/usr/bin/env python3
"""Restore bundled Wikipedia fixtures by pinned revision; verify all offline.

Normal tests never invoke the download path. This command never follows a
moving article title, changes a revision pin, or accepts unverified bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "manifest.json"
API_URL = "https://en.wikipedia.org/w/api.php"


def manifest_entries(manifest: Path) -> tuple[Path, list[dict[str, Any]]]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported fixture manifest schema")
    entries = data.get("fixtures")
    if not isinstance(entries, list) or not entries:
        raise ValueError("fixture manifest must contain a nonempty fixtures list")
    root = manifest.parent.resolve()
    seen: set[str] = set()
    for entry in entries:
        relative = entry.get("path", "")
        if not isinstance(relative, str) or not relative:
            raise ValueError("fixture path is required")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path == root or relative in seen:
            raise ValueError(f"unsafe or duplicate fixture path: {relative!r}")
        seen.add(relative)
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            raise ValueError(f"invalid checksum for {relative}")
        if not isinstance(entry.get("size_bytes"), int) or entry["size_bytes"] < 1:
            raise ValueError(f"invalid size for {relative}")
    return root, entries


def verify_bytes(data: bytes, entry: dict[str, Any]) -> None:
    if len(data) != entry["size_bytes"]:
        raise ValueError(f"size mismatch: {entry['path']}")
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {entry['path']}")


def restore(entry: dict[str, Any], destination: Path, user_agent: str) -> None:
    provenance = entry["provenance"]
    revision_id = provenance["revision_id"]
    query = urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "revisions",
            "revids": str(revision_id),
            "rvslots": "main",
            "rvprop": "ids|timestamp|content",
        }
    )
    request = Request(f"{API_URL}?{query}", headers={"User-Agent": user_agent})
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "error" in payload:
        raise ValueError(f"Wikipedia API error: {payload['error'].get('code')}")
    pages = payload["query"]["pages"]
    if len(pages) != 1:
        raise ValueError("expected exactly one page for pinned revision")
    page = pages[0]
    revision = page["revisions"][0]
    if page["pageid"] != provenance["page_id"] or revision["revid"] != revision_id:
        raise ValueError("source identity does not match fixture pin")
    if revision["timestamp"] != provenance["revision_timestamp"]:
        raise ValueError("source timestamp does not match fixture pin")
    data = revision["slots"]["main"]["content"].encode("utf-8")
    verify_bytes(data, entry)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--verify-only", action="store_true", help="Never access network")
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Restore missing or corrupt Wikipedia files; authored files remain untouched",
    )
    parser.add_argument(
        "--user-agent",
        default="WikiVector/0.1 (Phase 0 fixture restoration; Python urllib)",
    )
    args = parser.parse_args()
    if args.verify_only and args.repair:
        parser.error("--verify-only and --repair are mutually exclusive")
    try:
        root, entries = manifest_entries(args.manifest)
        downloaded = 0
        for entry in entries:
            path = root / entry["path"]
            try:
                verify_bytes(path.read_bytes(), entry)
            except (FileNotFoundError, ValueError):
                is_wikipedia = entry.get("group") == "wikipedia"
                if args.verify_only or not is_wikipedia or (path.exists() and not args.repair):
                    raise
                if downloaded:
                    time.sleep(2)
                restore(entry, path, args.user_agent)
                downloaded += 1
        print(f"Verified {len(entries)} fixture files; downloaded {downloaded} pinned revisions.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Fixture verification failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
