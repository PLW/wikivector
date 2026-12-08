#!/usr/bin/env python3
"""Browse a screened article archive without rerunning extraction or embedding.

Python 3.10+; the standard library is sufficient. If WikiVector's parser is
installed, --render auto uses it for a local text rendering. Otherwise the full
original wikitext is displayed, together with the already-cleaned screening lead.
Only candidate parts referenced by final shard manifests are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

STYLE = """
body{max-width:76rem;margin:2rem auto;padding:0 1.5rem;font:17px/1.6 system-ui,sans-serif;
color:#192731;background:#fbfcfc}a{color:#075f92}h1,h2,h3,h4{line-height:1.25}
code,pre,.source{overflow-wrap:anywhere;white-space:pre-wrap}pre{font-size:.9rem}
.source{font:16px/1.65 ui-monospace,monospace}.meta{color:#465965;font-size:.92rem}
table{border-collapse:collapse;width:100%;margin:1rem 0}td,th{padding:.6rem;
border-bottom:1px solid #d8e1e6;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:#eaf0f4}blockquote{border-left:3px solid #8bb3c8;margin:1rem 0;
padding:.5rem 1rem;background:#f0f5f7}details{margin:1rem 0}summary{cursor:pointer}
nav{margin:1.2rem 0;display:flex;gap:1.2rem;flex-wrap:wrap}.notice{padding:.75rem;
background:#fff3d8;border-radius:.3rem}.list-item{margin:.3rem 0 .3rem 1.2rem}
"""


def escaped(value: object) -> str:
    return html.escape(str(value), quote=True)


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def json_hash(value: object) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def within(root: Path, relative: str) -> Path:
    path = Path(relative)
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"Archive reference resolves outside the screening root: {relative}")
    return resolved


def verified_path(root: Path, ref: dict) -> Path:
    path = within(root, ref["path"])
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    if size != ref["size_bytes"] or digest.hexdigest() != ref["sha256"]:
        raise ValueError(f"Artifact size/checksum mismatch: {path}")
    return path


def archive_inventory(root: Path, shards: list[str] | None) -> tuple[dict, list[dict]]:
    policy = read_json(within(root, "screening-policy.json"))
    options = read_json(within(root, "screening-options.json"))
    directories = sorted(path for path in (root / "shards").iterdir() if path.is_dir())
    known = {path.name for path in directories}
    wanted = set(shards or known)
    if "first" in wanted:
        if len(wanted) != 1 or not directories:
            raise ValueError("--shard first must be used alone and needs a shard directory")
        wanted = {directories[0].name}
    if wanted - known:
        raise ValueError(f"Unknown shard directories: {', '.join(sorted(wanted - known))}")
    manifests = []
    missing = []
    plan_ids = set()
    for directory in directories:
        if directory.name not in wanted:
            continue
        path = within(root, f"shards/{directory.name}/manifest.json")
        if not path.exists():
            missing.append(directory.name)
            continue
        manifest = read_json(path)
        if manifest.get("implementation") != "wikivector.campaign-screen.v1":
            raise ValueError(f"Unsupported screening manifest: {path}")
        if manifest["shard_id"] != directory.name or manifest["source_exhausted"] is not True:
            raise ValueError(f"Not a final manifest for {directory.name}: {path}")
        if manifest["policy_sha256"] != json_hash(policy):
            raise ValueError(f"Saved policy does not match manifest: {path}")
        if manifest["candidate_count"] != manifest["counts"]["candidate_articles"]:
            raise ValueError(f"Manifest candidate counts disagree: {path}")
        plan_ids.add(manifest["plan_sha256"])
        manifests.append(manifest)
    # A bounded pilot may not have any final manifests yet. Its saved configuration
    # still explains its directory ID, without reading the receipt chain or XML.
    if not plan_ids:
        for directory in directories:
            configuration = within(root, f"shards/{directory.name}/configuration.json")
            if configuration.exists():
                plan_ids.add(read_json(configuration)["plan_sha256"])
    if len(plan_ids) > 1:
        raise ValueError("Shard manifests/configurations disagree about the campaign plan")
    plan_id = next(iter(plan_ids), None)
    computed_id = (
        json_hash(
            {
                "implementation": "wikivector.campaign-screen.v1",
                "plan_sha256": plan_id,
                "policy": policy,
                "options": options,
            }
        )
        if plan_id
        else None
    )
    summary = {
        "screened_root": str(root),
        "screening_id": root.name,
        "computed_screening_id": computed_id,
        "directory_name_matches_configuration": root.name == computed_id,
        "plan_sha256": plan_id,
        "policy": policy,
        "policy_sha256": json_hash(policy),
        "options": options,
        "shards": [
            {key: item[key] for key in ("shard_id", "candidate_count", "source_complete", "counts")}
            for item in manifests
        ],
        "shards_without_manifest": missing,
        "source_incomplete_shards": [m["shard_id"] for m in manifests if not m["source_complete"]],
        "candidates_in_manifests": sum(m["candidate_count"] for m in manifests),
        "coverage": "Only discovered shard directories; absent campaign shards are not inferred.",
    }
    return summary, manifests


def inspect_archive(root: Path, shards: list[str] | None = None) -> dict:
    """Describe saved configuration and final manifests without reading article parts."""
    return archive_inventory(Path(root).expanduser().resolve(), shards)[0]


def document(title: str, body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="referrer" content="no-referrer">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        f"<title>{escaped(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>\n"
    )


def details(label: str, value: object) -> str:
    return f"<details><summary>{escaped(label)}</summary><pre>{escaped(json_text(value))}</pre></details>"


def source_link(url: object, label: str) -> str:
    if isinstance(url, str):
        try:
            parsed = urlsplit(url)
            if parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username:
                return f'<a href="{escaped(url)}" rel="noreferrer">{escaped(label)}</a>'
        except ValueError:
            pass
    return escaped(label)


def renderer_for(mode: str) -> tuple[str, Callable[[dict], str]]:
    if mode not in {"auto", "parsed", "wikitext"}:
        raise ValueError(f"Unknown renderer: {mode}")
    if mode != "wikitext":
        try:
            from wikivector.source.fixtures import JsonlSourceRecord
            from wikivector.source.parse import parse_source
        except ImportError as error:
            if mode == "parsed":
                raise ValueError(
                    "--render parsed needs the installed WikiVector CPU parser"
                ) from error
        else:

            def render(record: dict) -> str:
                parsed = parse_source(
                    JsonlSourceRecord.model_validate_json(json_text(record)).to_source_item()
                )
                parts = ["<h3>Article text · local text rendering</h3>"]
                for block in parsed.blocks:
                    text = escaped(block.span.text)
                    if block.kind == "heading":
                        level = min(6, 2 + len(block.section_path))
                        parts.append(f"<h{level}>{text}</h{level}>")
                    elif block.kind == "table-row":
                        headers = "".join(f"<th>{escaped(v)}</th>" for v in block.table_headers)
                        cells = "".join(f"<td>{escaped(v)}</td>" for v in block.table_cells)
                        parts.append(f"<table><tr>{headers}</tr><tr>{cells}</tr></table>")
                    elif block.kind in {"math", "raw"}:
                        parts.append(f"<pre>{text}</pre>")
                    elif block.kind in {"list-item", "definition"}:
                        parts.append(f'<div class="list-item">{text}</div>')
                    else:
                        parts.append(f"<p>{text}</p>")
                if parsed.quality_flags:
                    parts.append(
                        details("Local parser notes", [f.message for f in parsed.quality_flags])
                    )
                parts.append(
                    "<details><summary>Full original wikitext</summary>"
                    f'<div class="source">{escaped(record["text"])}</div></details>'
                )
                return "".join(parts)

            return "parsed", render

    def wikitext(record: dict) -> str:
        return (
            '<h3>Article text · original wikitext</h3><div class="source">'
            f"{escaped(record['text'])}</div>"
        )

    return "wikitext", wikitext


def article_page(row: dict, shard: str, index: str, render: Callable[[dict], str]) -> str:
    outcome, decision = row["outcome"], row["decision"]
    record = outcome["record"]
    title = outcome["title"]
    lead = decision.get("lead", {}).get("text") or "No cleaned lead was saved."
    rules = ", ".join(decision["matched_rule_ids"]) or "None"
    attribution = record.get("attribution") or {}
    body = (
        f'<nav><a href="../{index}">Back to article index</a></nav><h2>{escaped(title)}</h2>'
        f'<p class="meta">{escaped(shard)} · Page {escaped(outcome["page_id"])} · '
        f"Revision {escaped(outcome['source_revision_id'])} · "
        f"{source_link(record['revision']['source_url'], 'Wikipedia source')}</p>"
        f"<p><strong>Admission:</strong> {escaped(decision['reason'])}<br>"
        f"<strong>Matched rules:</strong> {escaped(rules)}</p>"
        f"<h3>Lead used for screening</h3><blockquote>{escaped(lead)}</blockquote>"
        + render(record)
        + details("Screening evidence", decision)
        + details("Source provenance", outcome["source_ref"])
    )
    if attribution:
        body += (
            f"<footer><p>{escaped(attribution.get('attribution', ''))}<br>"
            + source_link(attribution.get("license_url"), attribution.get("license", "License"))
            + " · "
            + source_link(attribution.get("history_url"), "Article history")
            + "</p><p>Display changes: HTML escaping and layout; optional local text parsing. "
            "The full original wikitext is retained.</p></footer>"
            + details("Saved attribution", attribution)
        )
    return document(title, body)


def index_name(number: int) -> str:
    return "index.html" if number == 1 else f"index-{number:04d}.html"


def write_indexes(output: Path, rows: list[str], summary: dict, page_size: int) -> None:
    count = len(rows)
    pages = max(1, (count + page_size - 1) // page_size)
    policy = summary["policy"]
    common = (
        f"<h1>Screened Wikipedia articles</h1><p><code>{escaped(summary['screening_id'])}</code></p>"
        f"<p>{count:,} articles exported from "
        f"{summary['candidates_in_manifests']:,} candidates in the chosen final manifests. "
        f"Renderer: <strong>{escaped(summary['renderer'])}</strong>.</p>"
        "<p>This is the article-screen corpus, before embedding-based passage selection. "
        "Local rendering does not expand Wikipedia templates or fetch images.</p>"
        f"<p>Policy: <strong>{escaped(policy['implementation'])}</strong>; "
        f"unknown leads: <strong>{escaped(policy.get('unknown_lead_action', 'keep (v1)'))}"
        "</strong>.</p>"
        + details(
            "Article quality minimums", policy.get("quality", "No quality gate in this policy")
        )
        + details("Saved screening policy (including regex rules)", policy)
        + details("Saved screening options", summary["options"])
        + details("Shard coverage and counts", summary["shards"])
    )
    if summary["limited_prefix"]:
        common += (
            '<p class="notice">First-N prefix preview; not a random or representative sample.</p>'
        )
    if summary["shards_without_manifest"] or summary["source_incomplete_shards"]:
        common += (
            '<p class="notice">Directories without final manifests (not exported): '
            f"{escaped(', '.join(summary['shards_without_manifest']) or 'None')}. "
            "Final manifests reporting source errors: "
            f"{escaped(', '.join(summary['source_incomplete_shards']) or 'None')}.</p>"
        )
    common += (
        f'<p class="meta">{escaped(summary["coverage"])} '
        '<a href="archive.json">Export metadata (JSON)</a></p>'
    )
    for number in range(1, pages + 1):
        links = ['<a href="index.html">First page</a>', f"Page {number:,} of {pages:,}"]
        if number > 1:
            links.append(f'<a href="{index_name(number - 1)}">Previous</a>')
        if number < pages:
            links.append(f'<a href="{index_name(number + 1)}">Next</a>')
        navigation = "<nav>" + " · ".join(links) + "</nav>"
        start = (number - 1) * page_size
        table = (
            "<table><thead><tr><th>Article</th><th>Shard / page</th>"
            "<th>Admission / matched rules</th></tr></thead><tbody>"
            + "".join(rows[start : start + page_size])
            + "</tbody></table>"
        )
        (output / index_name(number)).write_text(
            document("Screened Wikipedia articles", common + navigation + table + navigation),
            encoding="utf-8",
        )


def export_archive(
    root: Path,
    output: Path | None = None,
    *,
    shards: list[str] | None = None,
    limit: int | None = None,
    renderer: str = "auto",
    page_size: int = 500,
) -> dict:
    """Export a new static site, publishing its directory only after successful reads."""
    if (limit is not None and limit < 1) or page_size < 1:
        raise ValueError("limit and page_size must be positive")
    root = Path(root).expanduser().resolve()
    output = Path(output or Path.home() / "web" / root.name).expanduser().resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Output and source archive must be separate directories")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output is not empty; choose another --output directory: {output}")
    summary, manifests = archive_inventory(root, shards)
    if not manifests:
        raise ValueError("No completed shard manifests; use --describe to inspect this partial run")
    actual_renderer, render = renderer_for(renderer)
    summary.update(
        renderer=actual_renderer,
        articles_exported=0,
        limit=limit,
        limited_prefix=limit is not None and limit < summary["candidates_in_manifests"],
        index=str(output / "index.html"),
    )
    # A limit covering the declared corpus is a full export: read to EOF and
    # reconcile counts, including unexpected extra rows in a damaged manifest.
    read_limit = limit if summary["limited_prefix"] else None
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    rows = []
    try:
        (staging / "articles").mkdir()
        for manifest in manifests:
            shard, observed = manifest["shard_id"], 0
            for ref in manifest["candidate_parts"]:
                if read_limit is not None and len(rows) >= read_limit:
                    break
                part = verified_path(root, ref)
                with part.open(encoding="utf-8") as source:
                    for line in source:
                        if read_limit is not None and len(rows) >= read_limit:
                            break
                        row = json.loads(line)
                        outcome, decision = row["outcome"], row["decision"]
                        if outcome["status"] != "record" or decision["admitted"] is not True:
                            raise ValueError(f"Non-admitted source record in {part}")
                        record = outcome["record"]
                        digest = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
                        if digest != record["revision"]["content_sha256"]:
                            raise ValueError(f"Source text checksum mismatch in {part}")
                        filename = json_hash([shard, outcome["occurrence_id"]]) + ".html"
                        destination = staging / "articles" / filename
                        if destination.exists():
                            raise ValueError(f"Duplicate source occurrence in {shard}: {filename}")
                        destination.write_text(
                            article_page(
                                row, shard, index_name(len(rows) // page_size + 1), render
                            ),
                            encoding="utf-8",
                        )
                        rules = ", ".join(decision["matched_rule_ids"]) or "None"
                        rows.append(
                            f'<tr><td><a href="articles/{filename}">{escaped(outcome["title"])}</a>'
                            f"</td><td>{escaped(shard)} / {escaped(outcome['page_id'])}</td>"
                            f"<td>{escaped(decision['reason'])}<br>{escaped(rules)}</td></tr>"
                        )
                        observed += 1
                        if len(rows) % 1000 == 0:
                            print(
                                f"[screened-html] {len(rows):,} articles exported", file=sys.stderr
                            )
            if read_limit is not None and len(rows) >= read_limit:
                break
            if observed != manifest["candidate_count"]:
                raise ValueError(f"Candidate count mismatch in {shard}: read {observed}")
            print(f"[screened-html] {shard}: {observed:,} articles", file=sys.stderr)
        summary["articles_exported"] = len(rows)
        write_indexes(staging, rows, summary, page_size)
        (staging / "archive.json").write_text(json_text(summary) + "\n", encoding="utf-8")
        if output.exists():
            output.rmdir()  # Only an empty directory is acceptable; never delete an existing site.
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screened-root", type=Path, required=True, help="Host archive directory")
    parser.add_argument("--output", type=Path, help="Default: $HOME/web/<screening-directory-ID>")
    parser.add_argument(
        "--shard", action="append", help="Shard ID (repeatable), or first; default all"
    )
    parser.add_argument(
        "--limit", type=int, help="Export only the first N candidates (prefix preview)"
    )
    parser.add_argument(
        "--page-size", type=int, default=500, help="Index rows per page (default 500)"
    )
    parser.add_argument("--render", choices=("auto", "parsed", "wikitext"), default="auto")
    parser.add_argument(
        "--describe", action="store_true", help="Print saved policy/counts; write nothing"
    )
    args = parser.parse_args(argv)
    try:
        if args.describe:
            summary = inspect_archive(args.screened_root, args.shard)
        else:
            summary = export_archive(
                args.screened_root,
                args.output,
                shards=args.shard,
                limit=args.limit,
                renderer=args.render,
                page_size=args.page_size,
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"ERROR: {error}\n")
    print(json_text(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
