#!/usr/bin/env python3
"""Extract a reproducible, bounded article pilot from one complete English dump.

The complete input is validated before publishing a JSONL source. Selection uses
whole namespace-0, nonredirect wikitext records, with no text-length or topic
filter. This is source extraction only; article counts are not passage counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter
from contextlib import closing, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from wikivector.resources import runtime_limits
from wikivector.source.fixtures import (
    JsonlSource,
    JsonlSourceRecord,
    write_jsonl_snapshot,
)
from wikivector.source.inventory import inventory_files
from wikivector.source.xml_reader import XmlReadPolicy, XmlSource


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _progress(counts: dict[str, int], selected: int) -> None:
    print(
        f"Scanned {counts['pages']:,} pages: records={counts['records']:,}, "
        f"excluded={counts['excluded']:,}, failed={counts['failed']:,}, "
        f"stream_failures={counts['stream_failures']:,}, "
        f"duplicates={counts['duplicates']:,}, selected={selected:,}",
        file=sys.stderr,
        flush=True,
    )


def extract_articles(
    input_path: Path,
    output: Path,
    *,
    articles: int = 500,
    seed: str = "wikivector-single-shard-v1",
    name: str = "single-shard-pilot",
    progress_every: int = 10_000,
) -> dict[str, object]:
    """Create a new source directory, or raise without publishing COMPLETE.json."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists; choose a new directory: {output}")
    output = output.resolve()
    limits = runtime_limits()
    if type(articles) is not int or not 1 <= articles <= limits.source_revisions:
        raise ValueError(f"--articles must be between 1 and {limits.source_revisions:,}")
    if type(progress_every) is not int or progress_every < 0:
        raise ValueError("--progress-every must be a nonnegative integer (0 disables progress)")
    if not isinstance(seed, str) or not isinstance(name, str) or not name.strip():
        raise ValueError("--seed must be a string and --name must be nonblank")
    input_path = Path(input_path).resolve()
    output.mkdir(parents=True, exist_ok=False)
    counts = dict.fromkeys(
        ("pages", "records", "excluded", "failed", "stream_failures", "duplicates"), 0
    )
    excluded: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    examples: list[str] = []
    report: dict[str, object] = {
        "schema_version": 1,
        "status": "incomplete",
        "source_complete": False,
        "requested_articles": articles,
        "selected_articles": 0,
        "counts": counts,
        "reasons": {"excluded": excluded, "failed": failed},
        "failure_examples": examples,
        "selection": {
            "method": "sha256-bottom-k",
            "seed": seed,
            "key": "UTF-8(seed) + NUL + UTF-8(document_id)",
            "order": "rank, document_id",
        },
    }
    try:
        if progress_every:
            print(f"Hashing input: {input_path}", file=sys.stderr, flush=True)
        inventory = inventory_files(
            input_path.parent,
            [input_path.name],
            wiki="enwiki",
            language="en",
            base_url="https://en.wikipedia.org",
            name=f"{name}/input",
        )
        item = inventory.files[0]
        policy = XmlReadPolicy()
        report["input"] = {
            "path": str(input_path),
            "sha256": item.snapshot.dump.sha256,
            "size_bytes": item.snapshot.dump.size_bytes,
            "snapshot_id": item.snapshot.snapshot_id,
            "inventory_id": inventory.inventory_id,
        }
        report["read_policy_id"] = policy.policy_id
        _write_json(output / "source-inventory.json", inventory.model_dump(mode="json"))
        _write_json(output / "read-policy.json", policy.model_dump(mode="json"))
        reader = XmlSource(
            input_path.parent,
            wiki="enwiki",
            language="en",
            base_url="https://en.wikipedia.org",
            policy=policy,
        )
        with (
            TemporaryDirectory(prefix="wikivector-extract-") as temporary,
            closing(sqlite3.connect(Path(temporary) / "selection.sqlite")) as db,
        ):
            db.executescript("""
                PRAGMA cache_size=-8192;
                PRAGMA temp_store=FILE;
                CREATE TABLE seen (document_id TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE selected (
                    document_id TEXT PRIMARY KEY, rank TEXT NOT NULL,
                    payload BLOB NOT NULL, source_ref TEXT NOT NULL
                ) WITHOUT ROWID;
                CREATE INDEX selected_rank ON selected(rank, document_id);
            """)
            selected = 0
            terminal = False
            for outcome in reader.iter_outcomes(item):
                if outcome.scope == "page":
                    counts["pages"] += 1
                if outcome.status == "excluded":
                    counts["excluded"] += 1
                    excluded[str(outcome.reason)] += 1
                elif outcome.status == "failed":
                    counts["failed" if outcome.scope == "page" else "stream_failures"] += 1
                    failed[str(outcome.reason)] += 1
                    terminal |= outcome.terminal
                    if len(examples) < 10:
                        examples.append(
                            f"{outcome.scope} {outcome.ordinal}: {outcome.reason}: {outcome.message}"
                        )
                else:
                    counts["records"] += 1
                    record = outcome.record
                    assert record is not None
                    document_id = record.revision.document_id
                    inserted = db.execute(
                        "INSERT OR IGNORE INTO seen VALUES (?)", (document_id,)
                    ).rowcount
                    if not inserted:
                        counts["duplicates"] += 1
                        failed["duplicate_document"] += 1
                        if len(examples) < 10:
                            examples.append(
                                f"duplicate document at page {outcome.ordinal}: {document_id}"
                            )
                    else:
                        rank = hashlib.sha256(f"{seed}\0{document_id}".encode()).hexdigest()
                        worst = (
                            db.execute(
                                "SELECT rank, document_id FROM selected "
                                "ORDER BY rank DESC, document_id DESC LIMIT 1"
                            ).fetchone()
                            if selected == articles
                            else None
                        )
                        if worst is None or (rank, document_id) < tuple(worst):
                            if worst is not None:
                                db.execute("DELETE FROM selected WHERE document_id=?", (worst[1],))
                            else:
                                selected += 1
                            db.execute(
                                "INSERT INTO selected VALUES (?, ?, ?, ?)",
                                (
                                    document_id,
                                    rank,
                                    record.model_dump_json().encode("utf-8"),
                                    outcome.source_ref.model_dump_json(),
                                ),
                            )
                            report["selected_articles"] = selected
                if counts["pages"] and counts["pages"] % 1000 == 0:
                    db.commit()
                if (
                    progress_every
                    and outcome.scope == "page"
                    and counts["pages"] % progress_every == 0
                ):
                    _progress(counts, selected)
            db.commit()
            report["source_complete"] = not terminal
            if progress_every:
                _progress(counts, selected)
            if counts["failed"] or counts["stream_failures"] or counts["duplicates"]:
                raise ValueError(
                    "Source validation failed; no source published. " + "; ".join(examples)
                )
            if not selected:
                raise ValueError("No eligible articles found under the default XML read policy")
            total, maximum = db.execute(
                "SELECT SUM(LENGTH(payload) + 1), MAX(LENGTH(payload)) FROM selected"
            ).fetchone()
            if maximum > limits.source_line_bytes:
                raise ValueError(
                    f"Selected JSONL record exceeds {limits.source_line_bytes:,} bytes; choose a smaller "
                    "--articles or another --seed. Whole articles cannot be truncated."
                )
            if total > limits.source_jsonl_bytes:
                raise ValueError(
                    f"Selected JSONL is {total:,} bytes, above {limits.source_jsonl_bytes:,}; "
                    "choose a smaller --articles. Whole articles cannot be truncated."
                )
            rows = db.execute("SELECT payload FROM selected ORDER BY rank, document_id")
            records = [JsonlSourceRecord.model_validate_json(row[0]) for row in rows]
            snapshot = write_jsonl_snapshot(
                output / "source.jsonl", records, wiki="enwiki", name=name
            )
            for expected, observed in zip(
                records, JsonlSource(output).iter_records(snapshot), strict=True
            ):
                if expected != observed:
                    raise ValueError(
                        "Published JSONL record differs from the selected source record"
                    )
            with (output / "source.jsonl").open("rb") as stream:
                os.fsync(stream.fileno())
            with (
                (output / "selected-pages.jsonl").open("x", encoding="utf-8") as selected_file,
                (output / "articles.tsv").open("x", encoding="utf-8", newline="") as titles,
            ):
                table = csv.writer(titles, delimiter="\t", lineterminator="\n")
                table.writerow(("title", "page_id", "revision_id", "source_url"))
                metadata = db.execute(
                    "SELECT rank, source_ref FROM selected ORDER BY rank, document_id"
                )
                for number, (record, (rank, source_ref)) in enumerate(
                    zip(records, metadata, strict=True), 1
                ):
                    revision = record.revision
                    selected_file.write(
                        json.dumps(
                            {
                                "row": number,
                                "document_id": revision.document_id,
                                "revision_id": revision.revision_id,
                                "rank": rank,
                                "source_ref": json.loads(source_ref),
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    table.writerow(
                        (
                            revision.title,
                            revision.page_id,
                            revision.source_revision_id,
                            revision.source_url,
                        )
                    )
                for stream in (selected_file, titles):
                    stream.flush()
                    os.fsync(stream.fileno())
        _write_json(output / "source-snapshot.json", snapshot.model_dump(mode="json"))
        report.update(
            status="complete",
            output={**snapshot.dump.model_dump(mode="json"), "snapshot_id": snapshot.snapshot_id},
        )
        _write_json(output / "extraction.json", report)
        _write_json(
            output / "COMPLETE.json",
            {
                "status": "complete",
                "source_snapshot_id": snapshot.snapshot_id,
                "source_sha256": snapshot.dump.sha256,
                "extraction_sha256": hashlib.sha256(
                    (output / "extraction.json").read_bytes()
                ).hexdigest(),
            },
        )
        descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return report
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        for filename in ("COMPLETE.json", "source-snapshot.json", "extraction.json"):
            with suppress(OSError):
                (output / filename).unlink(missing_ok=True)
        with suppress(Exception):
            _write_json(output / "failure.json", report)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Complete XML or XML.bz2 file")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--articles", type=int, default=500)
    parser.add_argument("--seed", default="wikivector-single-shard-v1")
    parser.add_argument("--name", default="single-shard-pilot")
    parser.add_argument("--progress-every", type=int, default=10_000)
    arguments = parser.parse_args()
    try:
        report = extract_articles(
            arguments.input,
            arguments.output,
            articles=arguments.articles,
            seed=arguments.seed,
            name=arguments.name,
            progress_every=arguments.progress_every,
        )
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"Article extraction failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
