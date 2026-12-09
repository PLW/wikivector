"""Render a self-contained browser workspace for an immutable QA review packet."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_ASSETS = Path(__file__).with_name("review_ui_assets")


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _escape(value: Any) -> str:
    return html.escape(_text(value), quote=True)


def _source_link(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
            return ""
    except ValueError:
        return ""
    return (
        f'<a href="{_escape(value)}" target="_blank" rel="noopener noreferrer">'
        "Open Wikipedia article</a>"
    )


def _fallback(packet: dict) -> str:
    """Keep source text readable without JavaScript and printable for inspection."""
    chunks = [
        '<section id="fallback" class="fallback">',
        "<h2>Source passages and proposed answers</h2>",
        "<p>The scoring workspace needs JavaScript. The source material remains below; "
        "the existing CSV review workflow is also available.</p>",
    ]
    grouped: dict[str, list[dict]] = {}
    for proposal in packet["proposals"]:
        grouped.setdefault(proposal["source_id"], []).append(proposal)
    for source in packet["sources"]:
        chunks.extend(
            (
                "<article>",
                f"<h3>{_escape(source.get('title', 'Untitled source'))}</h3>",
                f"<p>Status: {_escape(source.get('status', 'unknown'))}</p>",
                _source_link(source.get("source_url")),
                f'<div class="source-text">{_escape(source.get("text", ""))}</div>',
            )
        )
        if source.get("provider_diagnostic"):
            chunks.append(f"<pre>{_escape(source['provider_diagnostic'])}</pre>")
        for proposal in grouped.get(source["source_id"], []):
            chunks.extend(
                (
                    '<section class="fallback-question">',
                    f"<h4>{_escape(proposal.get('question', ''))}</h4>",
                    f'<p class="source-text">{_escape(proposal.get("answer", ""))}</p>',
                    "<h5>Supplied evidence quotes</h5>",
                    f"<pre>{_escape(proposal.get('evidence_quotes', []))}</pre>",
                    f"<pre>{_escape(proposal.get('automatic_errors', []))}</pre>",
                    "</section>",
                )
            )
        if source.get("raw_output_text"):
            chunks.append(
                "<details><summary>Saved provider text</summary>"
                f"<pre>{_escape(source['raw_output_text'])}</pre></details>"
            )
        chunks.append("</article>")
    chunks.append("</section>")
    return "".join(chunks)


def render_review_html(packet: dict) -> str:
    """Embed a verified packet and local scoring controls; perform no network I/O."""
    if not isinstance(packet.get("identity"), str) or not packet["identity"]:
        raise ValueError("The browser review needs an identified review packet")
    if not isinstance(packet.get("sources"), list) or not isinstance(packet.get("proposals"), list):
        raise ValueError("The browser review needs source and proposal lists")
    # A JSON script is still parsed by the HTML tokenizer. Escape markup delimiters
    # before embedding so even a literal </script> in a source cannot leave it.
    data = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
    for character, replacement in (
        ("&", "\\u0026"),
        ("<", "\\u003c"),
        (">", "\\u003e"),
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
    ):
        data = data.replace(character, replacement)
    css = (_ASSETS / "review.css").read_text(encoding="utf-8")
    javascript = (_ASSETS / "review.js").read_text(encoding="utf-8")
    title = _escape(packet.get("title", "Grounded QA review"))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{title}</title><style id="review-style">{css}</style></head><body>'
        '<header class="page-header"><div class="header-inner">'
        '<div><p class="eyebrow">LECTURE COPILOT / DATASET REVIEW</p>'
        f"<h1>{title}</h1>"
        '<p class="subtitle">Read the evidence. Score the answer. Save your judgments.</p></div>'
        '<div class="header-actions" id="file-actions" hidden>'
        '<button type="button" id="load-review" class="button secondary">Load review file</button>'
        '<input id="review-file" type="file" accept="application/json,.json" hidden>'
        '<button type="button" id="download-review" class="button primary">Download review JSON</button>'
        "</div></div></header>"
        '<main class="page-main"><div id="workspace" hidden>'
        '<section class="overview" aria-label="Review progress">'
        '<div class="overview-top"><p id="review-summary"></p>'
        '<span id="draft-status" class="save-status" role="status"></span></div>'
        '<progress id="review-progress" value="0" max="1" aria-label="Reviewed examples"></progress>'
        '<div class="overview-bottom"><span id="source-summary"></span>'
        '<span id="export-status">Download a JSON file to keep a portable copy.</span></div>'
        "</section>"
        '<p id="storage-warning" class="notice warning" role="status" hidden></p>'
        '<p id="file-message" class="notice" role="status" hidden></p>'
        '<details class="review-help"><summary>Review instructions and scope</summary>'
        '<div id="scope"></div><p>Unscored fields stay blank. A score of 0 is an explicit judgment. '
        "For acceptance, score all four dimensions and review the source and issue flags. "
        "Choose Edit or Reject with notes when an example needs work.</p>"
        "<p>Drafts are stored only in this browser. Download review JSON saves a file on this "
        "computer; import that file with the runbook to produce the reviewed CSVs. "
        "This page does not write to the server or submit API requests.</p>"
        '<div id="rubric-details"></div></details>'
        '<nav class="review-navigation" aria-label="Review items">'
        '<button type="button" id="previous-item" class="button secondary">← Previous</button>'
        '<label class="jump-label" for="jump-item">Review item'
        '<select id="jump-item"></select></label>'
        '<button type="button" id="next-item" class="button secondary">Next →</button>'
        '<button type="button" id="next-unreviewed" class="button secondary">Next unreviewed</button>'
        "</nav>"
        '<div class="review-grid"><aside id="source-panel" class="panel source-panel" '
        'aria-label="Source passage"></aside>'
        '<section id="question-panel" class="panel question-panel" aria-label="Question review"></section></div>'
        '<footer class="workspace-footer"><span id="packet-label"></span>'
        "<span>Review decisions leave the frozen training bank unchanged.</span></footer>"
        "</div>"
        + _fallback(packet)
        + f'<script id="review-packet" type="application/json">{data}</script>'
        + f'<script id="review-app-script">{javascript}</script>'
        + "</main></body></html>"
    )
