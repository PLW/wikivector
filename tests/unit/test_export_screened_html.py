"""Browse real screening manifests without loading an encoder or trusting source HTML."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.unit.test_campaign import MIXED, VECTOR, WATER, make_campaign
from tests.unit.test_campaign_screen import policy
from tests.unit.test_campaign_screen_quality import vector_policy
from tests.unit.test_xml_reader import page
from wikivector.campaign_screen import ScreeningOptions, screen_campaign

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/export_screened_html.py"


class PageContents(HTMLParser):
    """Observe visible text and links without depending on the exporter's CSS/layout."""

    def __init__(self, path: Path):
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str | None]] = []
        self.text: list[str] = []
        self.paragraphs: list[str] = []
        self._paragraph: list[str] | None = None
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)
        if tag == "a":
            self.links.extend(value for name, value in attrs if name == "href" and value)
        if tag == "p":
            self._paragraph = []

    def handle_endtag(self, tag):
        if tag == "p" and self._paragraph is not None:
            self.paragraphs.append("".join(self._paragraph))
            self._paragraph = None

    def handle_data(self, data):
        self.text.append(data)
        if self._paragraph is not None:
            self._paragraph.append(data)


@pytest.fixture
def exporter():
    spec = importlib.util.spec_from_file_location("export_screened_html_unit", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def screened(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    return sample, Path(result["output"])


def read_manifest(root: Path, shard: str = "shard01") -> tuple[Path, dict]:
    path = root / "shards" / shard / "manifest.json"
    return path, json.loads(path.read_text())


def replace_bytes(path: Path, payload: bytes) -> None:
    # Published files can be read-only hardlinks; replace the directory entry only.
    path.unlink()
    path.write_bytes(payload)


def write_manifest(path: Path, payload: dict) -> None:
    replace_bytes(path, (json.dumps(payload) + "\n").encode())


def replace_candidate_rows(root: Path, mutate) -> None:
    """Repin a changed part so row-validation tests get past the object checksum."""
    path, manifest = read_manifest(root)
    ref = manifest["candidate_parts"][0]
    rows = [json.loads(line) for line in (root / ref["path"]).read_text().splitlines()]
    mutate(rows)
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(payload).hexdigest()
    relative = f"objects/sha256/{digest[:2]}/{digest}"
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    manifest["candidate_parts"][0] = {
        **ref,
        "path": relative,
        "sha256": digest,
        "size_bytes": len(payload),
    }
    write_manifest(path, manifest)


def test_real_archive_exports_all_articles_with_text_links_and_attribution(
    exporter, screened, tmp_path
):
    sample, root = screened
    original = {
        path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }
    output = tmp_path / "web"
    result = exporter.export_archive(root, output, renderer="wikitext")
    assert result["articles_exported"] == result["candidates_in_manifests"] == 2
    assert result["renderer"] == "wikitext"
    assert Path(result["index"]) == output / "index.html"
    assert result["shards_without_manifest"] == result["source_incomplete_shards"] == []
    pages = sorted((output / "articles").glob("*.html"))
    assert len(pages) == 2
    assert all(re.fullmatch(r"[0-9a-f]{64}\.html", path.name) for path in pages)
    index = PageContents(output / "index.html")
    assert {path.relative_to(output).as_posix() for path in pages} <= set(index.links)
    text = "\n".join("".join(PageContents(path).text) for path in pages)
    assert VECTOR in text and MIXED in text and WATER not in text
    assert "CC-BY-SA-4.0" in text
    assert all(any("oldid=" in link for link in PageContents(path).links) for path in pages)
    saved = json.loads((output / "archive.json").read_text())
    assert saved["articles_exported"] == 2
    assert saved["policy"] == json.loads((root / "screening-policy.json").read_text())
    assert sample.encoder.encoded_rows == sample.factory_calls == 0
    assert original == {
        path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_describe_reports_saved_v1_and_v2_policies_and_distinct_identities(exporter, tmp_path):
    sample = make_campaign(
        tmp_path,
        [
            [page(1, text=VECTOR), page(2, revision_id=101, text="{{mystery}}")],
            [page(3, revision_id=102, text=WATER)],
        ],
    )
    sample.initialize()
    roots = [
        Path(screen_campaign(sample.plan, vector_policy(version=v), cpu_workers=1)["output"])
        for v in (1, 2)
    ]
    first, second = [exporter.inspect_archive(root) for root in roots]
    assert roots[0] != roots[1]
    assert first["screening_id"] == roots[0].name
    assert second["screening_id"] == roots[1].name
    assert first["policy"]["implementation"] == "wikivector.article-screen.v1"
    assert "quality" not in first["policy"]
    assert second["policy"]["implementation"] == "wikivector.article-screen.v2"
    assert second["policy"]["unknown_lead_action"] == "reject"
    assert second["policy"]["quality"]["min_article_words"] == 4
    assert first["candidates_in_manifests"] == 2
    assert second["candidates_in_manifests"] == 1
    assert first["plan_sha256"] == second["plan_sha256"]
    assert first["options"] == json.loads((roots[0] / "screening-options.json").read_text())


def test_limit_is_a_disclosed_prefix_and_shards_can_have_zero_candidates(
    exporter, screened, tmp_path
):
    _, root = screened
    output = tmp_path / "prefix"
    prefix = exporter.export_archive(root, output, shards=["first"], limit=1, renderer="wikitext")
    assert prefix["articles_exported"] == 1
    assert prefix["candidates_in_manifests"] == 2
    assert [shard["shard_id"] for shard in prefix["shards"]] == ["shard01"]
    [article] = (output / "articles").glob("*.html")
    assert VECTOR in "".join(PageContents(article).text)
    assert MIXED not in "".join(PageContents(article).text)
    empty = exporter.export_archive(
        root, tmp_path / "empty", shards=["shard02"], renderer="wikitext"
    )
    assert empty["articles_exported"] == empty["candidates_in_manifests"] == 0
    assert Path(empty["index"]).is_file()
    assert not list((tmp_path / "empty" / "articles").glob("*.html"))


@pytest.mark.parametrize("limit", [1, 2])
def test_limit_at_or_above_reported_total_still_reconciles_all_rows(
    exporter, screened, tmp_path, limit
):
    _, root = screened
    path, manifest = read_manifest(root)
    # The genuine object still contains two records. A limit covering the reported
    # total must not let incorrect manifest counts masquerade as a complete export.
    manifest["candidate_count"] = manifest["counts"]["candidate_articles"] = 1
    write_manifest(path, manifest)
    output = tmp_path / "incorrect-total"
    with pytest.raises(ValueError):
        exporter.export_archive(root, output, limit=limit, renderer="wikitext")
    assert not output.exists()


def test_default_output_uses_home_and_refuses_existing_files(
    exporter, screened, tmp_path, monkeypatch
):
    _, root = screened
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    result = exporter.export_archive(root, renderer="wikitext")
    expected = home / "web" / root.name
    assert Path(result["index"]) == expected / "index.html"
    sentinel = expected / "keep-me.txt"
    sentinel.write_text("private existing data")
    before = (expected / "index.html").read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        exporter.export_archive(root, expected, renderer="wikitext")
    assert sentinel.read_text() == "private existing data"
    assert (expected / "index.html").read_bytes() == before


def test_paginated_index_and_article_backlinks_stay_in_the_same_page(exporter, screened, tmp_path):
    _, root = screened
    output = tmp_path / "paginated"
    result = exporter.export_archive(root, output, renderer="wikitext", page_size=1)
    assert result["articles_exported"] == 2
    first = PageContents(output / "index.html")
    second = PageContents(output / "index-0002.html")
    assert "index-0002.html" in first.links
    assert "index.html" in second.links
    linked_articles = []
    for index_name, index in (("index.html", first), ("index-0002.html", second)):
        [relative_article] = [link for link in index.links if link.startswith("articles/")]
        linked_articles.append(relative_article)
        article = PageContents(output / relative_article)
        assert f"../{index_name}" in article.links
    assert len(set(linked_articles)) == 2


def test_interrupted_shards_are_described_but_not_exported(exporter, tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    options = ScreeningOptions(batch_records=1)
    partial = screen_campaign(
        sample.plan, policy(), shard_id="first", cpu_workers=1, max_batches=1, options=options
    )
    root = Path(partial["output"])
    described = exporter.inspect_archive(root)
    assert described["shards"] == []
    assert described["shards_without_manifest"] == ["shard01"]
    output = tmp_path / "only-partial"
    with pytest.raises(ValueError):
        exporter.export_archive(root, output, renderer="wikitext")
    assert not output.exists()
    screen_campaign(sample.plan, policy(), shard_id="shard02", cpu_workers=1, options=options)
    result = exporter.export_archive(root, tmp_path / "completed-only", renderer="wikitext")
    assert result["shards_without_manifest"] == ["shard01"]
    assert [shard["shard_id"] for shard in result["shards"]] == ["shard02"]
    assert result["articles_exported"] == 0
    assert "shard01" in "".join(PageContents(Path(result["index"])).text)


def test_completed_manifest_discloses_source_failures(exporter, tmp_path):
    sample = make_campaign(
        tmp_path,
        [
            [
                page(1, text=VECTOR),
                page(2, revision_id=101, text=VECTOR).replace("<id>2</id>", "<id>bad</id>", 1),
            ],
            [page(3, revision_id=102, text=WATER)],
        ],
    )
    sample.initialize()
    root = Path(screen_campaign(sample.plan, policy(), cpu_workers=1)["output"])
    result = exporter.export_archive(root, tmp_path / "source-failure", renderer="wikitext")
    assert result["articles_exported"] == 1
    assert result["source_incomplete_shards"] == ["shard01"]
    assert result["shards"][0]["source_complete"] is False
    index_text = "".join(PageContents(Path(result["index"])).text).lower()
    assert "shard01" in index_text and ("incomplete" in index_text or "failure" in index_text)


@pytest.mark.parametrize("damage", ["checksum", "size"])
def test_corrupt_candidate_objects_never_publish_output(exporter, screened, tmp_path, damage):
    _, root = screened
    _, manifest = read_manifest(root)
    path = root / manifest["candidate_parts"][0]["path"]
    original = path.read_bytes()
    payload = original.replace(b"vector", b"VECTOR", 1) if damage == "checksum" else original + b" "
    assert payload != original
    replace_bytes(path, payload)
    output = tmp_path / "bad-object"
    with pytest.raises(ValueError):
        exporter.export_archive(root, output, renderer="wikitext")
    assert not output.exists()


@pytest.mark.parametrize("damage", ["text_hash", "not_admitted", "count"])
def test_rehashed_invalid_rows_or_counts_never_publish_output(exporter, screened, tmp_path, damage):
    _, root = screened
    if damage == "text_hash":

        def mutate(rows):
            rows[0]["outcome"]["record"]["text"] += " silently changed"

        replace_candidate_rows(root, mutate)
    elif damage == "not_admitted":

        def mutate(rows):
            rows[0]["decision"]["admitted"] = False

        replace_candidate_rows(root, mutate)
    else:
        path, manifest = read_manifest(root)
        manifest["candidate_count"] += 1
        manifest["counts"]["candidate_articles"] += 1
        write_manifest(path, manifest)
    output = tmp_path / "bad-record"
    with pytest.raises(ValueError):
        exporter.export_archive(root, output, renderer="wikitext")
    assert not output.exists()


@pytest.mark.parametrize("escape", ["parent", "symlink"])
def test_candidate_references_cannot_escape_the_archive(exporter, screened, tmp_path, escape):
    _, root = screened
    path, manifest = read_manifest(root)
    ref = manifest["candidate_parts"][0]
    outside = root.parent / "outside.jsonl"
    outside.write_bytes((root / ref["path"]).read_bytes())
    if escape == "parent":
        manifest["candidate_parts"][0]["path"] = "../outside.jsonl"
        write_manifest(path, manifest)
    else:
        object_path = root / ref["path"]
        object_path.unlink()
        object_path.symlink_to(outside)
    output = tmp_path / "escaped"
    with pytest.raises(ValueError):
        exporter.export_archive(root, output, renderer="wikitext")
    assert not output.exists()
    assert outside.is_file()


def test_article_html_escapes_markup_and_omits_unsafe_links(exporter, tmp_path):
    title = '../Vector <img src=x onerror="alert(1)"> & 東京'
    text = (
        'A vector has coordinates.\n\n<script>alert("source")</script><img src=x onerror="evil()">'
    )
    sample = make_campaign(
        tmp_path,
        [
            [page(1, title=title, text=text)],
            [page(2, revision_id=101, text=WATER)],
        ],
    )
    sample.initialize()
    root = Path(screen_campaign(sample.plan, policy(), cpu_workers=1)["output"])

    def mutate(rows):
        record = rows[0]["outcome"]["record"]
        record["revision"]["source_url"] = "javascript:alert(1)"
        record["attribution"]["history_url"] = "data:text/html,<script>alert(2)</script>"

    replace_candidate_rows(root, mutate)
    output = tmp_path / "escaped-html"
    result = exporter.export_archive(root, output, renderer="wikitext")
    assert result["articles_exported"] == 1
    [article] = (output / "articles").glob("*.html")
    assert re.fullmatch(r"[0-9a-f]{64}\.html", article.name)
    for path in (article, output / "index.html"):
        contents = PageContents(path)
        assert "img" not in contents.tags
        assert not any(name.lower().startswith("on") for name, _ in contents.attributes)
        assert all(
            urlsplit(link).scheme.lower() not in {"javascript", "data"} for link in contents.links
        )
        assert '<script>alert("source")</script>' not in path.read_text()
    assert title in "".join(PageContents(article).text)
    assert text in "".join(PageContents(article).text)


def test_cli_runs_with_only_the_standard_library_and_describes_without_export(screened, tmp_path):
    _, root = screened
    output = tmp_path / "isolated-cli"
    command = [sys.executable, "-I", "-S", str(SCRIPT), "--screened-root", str(root)]
    described = subprocess.run(
        [*command, "--describe"], capture_output=True, text=True, timeout=30, check=False
    )
    assert described.returncode == 0, described.stderr
    assert json.loads(described.stdout)["candidates_in_manifests"] == 2
    result = subprocess.run(
        [*command, "--output", str(output)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["articles_exported"] == 2 and report["renderer"] == "wikitext"
    assert Path(report["index"]).is_file()


def test_parsed_renderer_uses_canonical_paragraphs_and_preserves_original_source(
    exporter, tmp_path
):
    text = (
        "A [[vector|coordinate vector]] has useful coordinates.\n\n"
        "== Applications ==\nVectors support <math>x+y</math> and '''geometry'''.\n\n"
        "{{unknown|retained}}"
    )
    sample = make_campaign(
        tmp_path,
        [
            [page(1, title="Vectors", text=text)],
            [page(2, revision_id=101, text=WATER)],
        ],
    )
    sample.initialize()
    root = Path(screen_campaign(sample.plan, policy(), cpu_workers=1)["output"])
    output = tmp_path / "parsed"
    report = exporter.export_archive(root, output, renderer="parsed")
    assert report["renderer"] == "parsed" and report["articles_exported"] == 1
    [article] = (output / "articles").glob("*.html")
    contents = PageContents(article)
    assert "A coordinate vector has useful coordinates." in contents.paragraphs
    assert "Applications" in "".join(contents.text)
    assert "{{unknown|retained}}" in "".join(contents.text)
    assert text in "".join(contents.text)
    assert sample.encoder.encoded_rows == sample.factory_calls == 0


def test_auto_does_not_silently_hide_parser_errors(exporter, screened, tmp_path, monkeypatch):
    _, root = screened

    def broken_parser(*args, **kwargs):
        raise ValueError("deliberate canonical-parser failure")

    monkeypatch.setattr("wikivector.source.parse.parse_source", broken_parser)
    output = tmp_path / "parser-error"
    with pytest.raises(ValueError, match="deliberate canonical-parser failure"):
        exporter.export_archive(root, output, renderer="auto")
    assert not output.exists()
