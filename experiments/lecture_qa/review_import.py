"""Import browser judgments into verified review CSVs without changing a QA bank."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from . import generation_review as review
from .common import canonical, fingerprint, write_bytes

BROWSER_REVIEW_VERSION = "lecture-qa-browser-review.v1"
IMPORT_VERSION = "lecture-qa-browser-review-import.v1"
UI_MARKER = "lecture-qa-browser-review-ui.v1"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate review JSON field: {key}")
        result[key] = value
    return result


def _ordered_judgments(
    value: Any,
    originals: list[dict],
    *,
    identifier: str,
    editable: tuple[str, ...],
    label: str,
) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError(f"Browser review {label} must be an array")
    expected = {row[identifier] for row in originals}
    fields = {identifier, *editable}
    judgments = {}
    for row in value:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError(f"Browser review {label} fields differ from the review template")
        if any(not isinstance(item, str) for item in row.values()):
            raise ValueError(f"Browser review {label} values must be strings, including scores")
        key = row[identifier]
        if key not in expected or key in judgments:
            raise ValueError(f"Unknown or duplicate browser review {identifier}: {key}")
        judgments[key] = row
    if set(judgments) != expected:
        raise ValueError(f"Browser review must retain every {label} row, including unreviewed rows")
    return [
        {identifier: row[identifier], **{key: judgments[row[identifier]][key] for key in editable}}
        for row in originals
    ]


def _read_judgments(path: Path, packet: dict) -> dict:
    exported = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
    if not isinstance(exported, dict) or set(exported) != {
        "version",
        "packet_identity",
        "sources",
        "qa",
    }:
        raise ValueError("Browser review must contain version, packet_identity, sources, and qa")
    if exported["version"] != BROWSER_REVIEW_VERSION:
        raise ValueError("Unsupported browser review version")
    if exported["packet_identity"] != packet["identity"]:
        raise ValueError("Browser review packet identity differs from the selected review packet")
    return {
        "version": BROWSER_REVIEW_VERSION,
        "packet_identity": packet["identity"],
        "sources": _ordered_judgments(
            exported["sources"],
            packet["sources"],
            identifier="source_id",
            editable=review.SOURCE_EDITABLE,
            label="sources",
        ),
        "qa": _ordered_judgments(
            exported["qa"],
            packet["proposals"],
            identifier="proposal_id",
            editable=review.QA_EDITABLE,
            label="qa",
        ),
    }


def _judged_csv(
    originals: list[dict],
    judgments: list[dict],
    fixed: tuple[str, ...],
    editable: tuple[str, ...],
) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=(*fixed, *editable))
    writer.writeheader()
    by_id = {row[fixed[0]]: row for row in judgments}
    for row in originals:
        writer.writerow(
            {
                **{key: review._safe_csv(row.get(key, "")) for key in fixed},
                **{key: by_id[row[fixed[0]]][key] for key in editable},
            }
        )
    return buffer.getvalue().encode("utf-8")


def _same_publication(destination: Path, files: dict[str, bytes]) -> None:
    if not destination.is_dir() or any(
        not (destination / name).is_file() or (destination / name).read_bytes() != data
        for name, data in files.items()
    ):
        raise ValueError(
            f"Review import output contains different or incomplete files; choose a new output: {destination}"
        )


def _publish_import(destination: Path, files: dict[str, bytes]) -> None:
    if destination.exists() and not (destination.is_dir() and not any(destination.iterdir())):
        _same_publication(destination, files)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".qa-review-import-", dir=destination.parent))
    try:
        for name, data in files.items():
            write_bytes(temporary / name, data)
        try:
            os.rename(temporary, destination)
        except OSError:
            if not destination.exists():
                raise
            _same_publication(destination, files)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def import_browser_review(
    packet_dir: Path, judgments_path: Path, *, output: Path | None = None
) -> dict[str, Any]:
    """Validate a browser export and publish a new, complete pair of review CSVs."""
    directory = Path(packet_dir).expanduser().resolve()
    packet = review._verified_packet(directory)
    judgments = _read_judgments(Path(judgments_path).expanduser().resolve(), packet)
    sources = _judged_csv(
        packet["sources"], judgments["sources"], review.SOURCE_FIXED, review.SOURCE_EDITABLE
    )
    proposals = _judged_csv(
        packet["proposals"], judgments["qa"], review.QA_FIXED, review.QA_EDITABLE
    )

    # Reuse the assessor as the single authority for valid values and acceptance
    # gates. No output is published until all rows have passed that validation.
    with tempfile.TemporaryDirectory(prefix="qa-review-validate-") as temporary:
        staging = Path(temporary)
        source_csv, qa_csv = staging / "sources.csv", staging / "qa.csv"
        write_bytes(source_csv, sources)
        write_bytes(qa_csv, proposals)
        assessment = review.summarize_review(
            directory,
            source_csv=source_csv,
            qa_csv=qa_csv,
            output=staging / "assessment.json",
        )

    identity = fingerprint({"version": IMPORT_VERSION, "judgments": judgments})
    destination = Path(output or directory / "imports" / identity).expanduser().resolve()
    files = {
        "judgments.json": canonical(judgments),
        "sources.csv": sources,
        "qa.csv": proposals,
        "assessment.json": canonical(assessment),
    }
    report = {
        "operation": "import-qa-browser-review",
        "version": IMPORT_VERSION,
        "identity": identity,
        "packet_identity": packet["identity"],
        "output": str(destination),
        "source_csv": str(destination / "sources.csv"),
        "qa_csv": str(destination / "qa.csv"),
        "assessment": str(destination / "assessment.json"),
        "manifest": str(destination / "manifest.json"),
        "counts": assessment["counts"],
        "review_complete": assessment["review_complete"],
        "generation_complete": assessment["generation_complete"],
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "note": (
            "Imported judgments refer to the verified review packet. Original packet files and "
            "CSV templates are preserved. Blank judgments remain pending. The assessment records "
            "human decisions without filtering or changing the frozen QA bank. No API calls or "
            "training were performed."
        ),
    }
    files["manifest.json"] = canonical(report)
    _publish_import(destination, files)
    return report


def render_review_ui(packet_dir: Path, *, output: Path | None = None) -> dict[str, Any]:
    """Render an interactive companion page without replacing hashed packet files."""
    from .review_ui import render_review_html

    directory = Path(packet_dir).expanduser().resolve()
    packet = review._verified_packet(directory)
    destination = Path(output or directory / "review.html").expanduser().resolve()
    protected = {
        (directory / name).resolve()
        for name in (
            "index.html",
            "packet.json",
            "rubric.json",
            "manifest.json",
            "sources.csv",
            "qa.csv",
        )
    }
    if destination in protected or destination.suffix.casefold() != ".html":
        raise ValueError("Review UI output must be a separate .html file, not a packet artifact")
    marker = f"<!-- {UI_MARKER} packet={packet['identity']} -->\n".encode()
    if destination.exists() and (
        not destination.is_file() or not destination.read_bytes().startswith(marker)
    ):
        raise ValueError("Review UI output contains an unrelated file; choose a new output")
    payload = marker + render_review_html(packet).encode("utf-8")
    write_bytes(destination, payload, replace=True)
    return {
        "operation": "render-qa-review-ui",
        "packet_identity": packet["identity"],
        "packet_dir": str(directory),
        "output": str(destination),
        "index": str(destination),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "local_only": True,
        "note": (
            "Open this page in the browser, score the sample, and export its review JSON. "
            "The download is saved on the browser computer. Import it with review-import to "
            "create validated sources.csv and qa.csv. Existing packet artifacts are unchanged."
        ),
    }
