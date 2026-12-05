"""CPU extraction must preserve provenance and validate the unselected shard tail."""

from __future__ import annotations

import bz2
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_xml_reader import FOOTER, HEADER, page
from wikivector.contracts import SourceSnapshot
from wikivector.source.fixtures import JsonlSource
from wikivector.source.inventory import DumpInventory
from wikivector.source.xml_reader import SourceXmlRef, XmlReadPolicy

ROOT = Path(__file__).resolve().parents[2]
SEED = "hand-checked-selection-v1"
# These ranks are fixed independently of the extractor's selection implementation.
EXPECTED_RANKS = {
    4: "5250fa58d2d1231fc4d875f5f058bfc92bd269d724b0d8bf21524bc8b880ddfa",
    6: "54d6e7e797790f3c3e4b8f8c2e99a638bcb0fa53ec4a0929366a3e5e76348e87",
    1: "5bfa1ab9657cac82208938cdfabde691a0da6b8e88e33639e3e4d1e9360f1ef1",
}


@pytest.fixture
def extractor():
    specification = importlib.util.spec_from_file_location(
        "extract_dump_articles_unit", ROOT / "scripts/extract_dump_articles.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def write_dump(tmp_path: Path, xml: str, *, name: str = "source.xml.bz2") -> Path:
    source = tmp_path / name
    payload = xml.encode("utf-8")
    source.write_bytes(bz2.compress(payload) if name.endswith(".bz2") else payload)
    return source


def read_records(output: Path):
    snapshot = SourceSnapshot.model_validate_json((output / "source-snapshot.json").read_bytes())
    return snapshot, list(JsonlSource(output).iter_records(snapshot))


def assert_incomplete(output: Path) -> None:
    assert not (output / "COMPLETE.json").exists()
    assert not (output / "source-snapshot.json").exists()


def test_bottom_k_matches_fixed_oracle_and_survives_source_reordering(
    extractor, tmp_path: Path
) -> None:
    fragments = {
        number: page(number, title=f"Topic {number} — 東京", revision_id=100 + number)
        for number in range(1, 9)
    }
    xml = HEADER + "".join(fragments.values()) + FOOTER
    source = write_dump(tmp_path, xml)
    output = tmp_path / "selected"
    report = extractor.extract_articles(source, output, articles=3, seed=SEED, progress_every=0)
    snapshot, records = read_records(output)
    assert [record.revision.page_id for record in records] == [4, 6, 1]
    assert report["status"] == "complete" and report["source_complete"] is True
    assert report["requested_articles"] == report["selected_articles"] == 3
    assert report["counts"] == {
        "pages": 8,
        "records": 8,
        "excluded": 0,
        "failed": 0,
        "stream_failures": 0,
        "duplicates": 0,
    }
    assert json.loads((output / "extraction.json").read_text()) == report
    assert snapshot.wiki == "enwiki"
    assert snapshot.dump.path == "source.jsonl"
    assert (
        snapshot.dump.sha256 == hashlib.sha256((output / "source.jsonl").read_bytes()).hexdigest()
    )
    assert report["output"]["snapshot_id"] == snapshot.snapshot_id
    completion = json.loads((output / "COMPLETE.json").read_text())
    assert completion["status"] == "complete"
    assert (
        completion["extraction_sha256"]
        == hashlib.sha256((output / "extraction.json").read_bytes()).hexdigest()
    )
    assert completion["source_snapshot_id"] == snapshot.snapshot_id
    assert completion["source_sha256"] == snapshot.dump.sha256
    inventory = DumpInventory.model_validate_json((output / "source-inventory.json").read_bytes())
    policy = XmlReadPolicy.model_validate_json((output / "read-policy.json").read_bytes())
    assert len(inventory.files) == 1
    assert inventory.files[0].snapshot.snapshot_id == report["input"]["snapshot_id"]
    assert inventory.inventory_id == report["input"]["inventory_id"]
    assert policy == XmlReadPolicy() and report["read_policy_id"] == policy.policy_id

    selected = [
        json.loads(line) for line in (output / "selected-pages.jsonl").read_text().splitlines()
    ]
    for number, (record, evidence) in enumerate(zip(records, selected, strict=True), start=1):
        assert evidence["row"] == number
        assert evidence["document_id"] == record.revision.document_id
        assert evidence["revision_id"] == record.revision.revision_id
        assert evidence["rank"] == EXPECTED_RANKS[record.revision.page_id]
        reference = SourceXmlRef.model_validate_json(json.dumps(evidence["source_ref"]))
        assert reference.path == source.name
        assert reference.file_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
        assert reference.snapshot_id == report["input"]["snapshot_id"]
        assert xml.encode()[reference.decompressed_start : reference.decompressed_end] == (
            fragments[record.revision.page_id].encode()
        )

    reversed_source = write_dump(
        tmp_path, HEADER + "".join(reversed(list(fragments.values()))) + FOOTER, name="reverse.xml"
    )
    reversed_output = tmp_path / "selected-reversed"
    extractor.extract_articles(
        reversed_source, reversed_output, articles=3, seed=SEED, progress_every=0
    )
    _, reordered_records = read_records(reversed_output)
    assert reordered_records == records
    assert (reversed_output / "source.jsonl").read_bytes() == (output / "source.jsonl").read_bytes()
    # Provenance must identify the actual input bytes even when article identities agree.
    assert (reversed_output / "selected-pages.jsonl").read_bytes() != (
        output / "selected-pages.jsonl"
    ).read_bytes()


def test_only_structural_filters_apply_and_exact_text_attribution_survive(
    extractor, tmp_path: Path
) -> None:
    expected = {
        1: ("Neural network", "A neural network learns weights."),
        2: ("Unrelated dessert", "Custard uses eggs."),
        3: ('Café "東京"', "Café 東京 🧠 e\u0301 & <math>x² + y²</math>\n* A list item."),
        4: ("Short definition", "x"),
        5: ("Empty article", ""),
    }
    fragments = [
        page(number, title=title, text=text, revision_id=100 + number)
        for number, (title, text) in expected.items()
    ]
    fragments.extend(
        [
            page(6, namespace=1),
            page(7, redirect=True),
            page(8, model="json"),
        ]
    )
    source = write_dump(tmp_path, HEADER + "".join(fragments) + FOOTER)
    output = tmp_path / "articles"
    report = extractor.extract_articles(source, output, articles=10, progress_every=0)
    _, records = read_records(output)
    assert {row.revision.page_id for row in records} == set(expected)
    assert report["selected_articles"] == 5
    assert report["counts"]["pages"] == 8 and report["counts"]["excluded"] == 3
    assert report["reasons"]["excluded"] == {
        "namespace_excluded": 1,
        "redirect_excluded": 1,
        "content_model_excluded": 1,
    }
    for record in records:
        title, text = expected[record.revision.page_id]
        assert record.text == text and record.revision.title == title
        assert record.revision.content_sha256 == hashlib.sha256(text.encode()).hexdigest()
        assert record.revision.source_url == (
            f"https://en.wikipedia.org/w/index.php?oldid={record.revision.source_revision_id}"
        )
        assert record.attribution is not None
        assert record.attribution.attribution == "Wikipedia contributors"
        assert record.attribution.license == "CC-BY-SA-4.0"
        assert record.attribution.license_url == "https://creativecommons.org/licenses/by-sa/4.0/"
        assert record.attribution.history_url is not None
        assert "action=history" in record.attribution.history_url
        if record.revision.page_id == 3:
            assert "%E6%9D%B1%E4%BA%AC" in record.attribution.history_url
    with (output / "articles.tsv").open(encoding="utf-8", newline="") as stream:
        inventory = list(csv.DictReader(stream, delimiter="\t"))
    assert {int(row["page_id"]): row["title"] for row in inventory} == {
        number: title for number, (title, _) in expected.items()
    }


@pytest.mark.parametrize("damage", ["xml_tail", "failed_page_tail", "compressed_tail", "not_xml"])
def test_no_completed_sample_when_unselected_tail_is_invalid(
    extractor, tmp_path: Path, damage: str
) -> None:
    prefix = HEADER + "".join(page(number, revision_id=100 + number) for number in range(1, 9))
    if damage == "xml_tail":
        xml = prefix + "<page><title>Unfinished"
    elif damage == "failed_page_tail":
        xml = prefix + page(9, text_tag="") + FOOTER
    elif damage == "not_xml":
        xml = "This is not a MediaWiki XML document."
    else:
        xml = prefix + FOOTER
    source = write_dump(tmp_path, xml)
    if damage == "compressed_tail":
        source.write_bytes(source.read_bytes()[:-7])
    output = tmp_path / "invalid-sample"
    with pytest.raises((ValueError, OSError, EOFError)):
        extractor.extract_articles(source, output, articles=1, seed=SEED, progress_every=0)
    assert_incomplete(output)


@pytest.mark.parametrize("duplicate_revision", [101, 999])
def test_duplicates_outside_bottom_k_are_not_hidden_by_sampling(
    extractor, tmp_path: Path, duplicate_revision: int
) -> None:
    # Page 1 is not retained for K=1 with this seed; its duplicate still invalidates the shard.
    xml = (
        HEADER
        + "".join(page(number, revision_id=100 + number) for number in range(1, 9))
        + page(1, revision_id=duplicate_revision)
        + FOOTER
    )
    source = write_dump(tmp_path, xml)
    output = tmp_path / "duplicate-sample"
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        extractor.extract_articles(source, output, articles=1, seed=SEED, progress_every=0)
    assert_incomplete(output)


@pytest.mark.parametrize("articles", [0, -1, 10_001, True, 1.5])
def test_invalid_article_counts_cannot_publish_a_sample(
    extractor, tmp_path: Path, articles
) -> None:
    source = write_dump(tmp_path, HEADER + page() + FOOTER)
    output = tmp_path / "bad-count"
    with pytest.raises((ValueError, TypeError)):
        extractor.extract_articles(source, output, articles=articles, progress_every=0)
    assert_incomplete(output)


def test_existing_output_is_preserved_before_input_is_opened(extractor, tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("existing work must survive")
    with pytest.raises(FileExistsError):
        extractor.extract_articles(tmp_path / "missing.xml.bz2", output, progress_every=0)
    assert list(output.iterdir()) == [sentinel]
    assert sentinel.read_text() == "existing work must survive"


@pytest.mark.parametrize("bound", ["source_line_bytes", "source_jsonl_bytes", "source_revisions"])
def test_adapter_limits_fail_without_shortening_the_requested_sample(
    extractor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    source = write_dump(tmp_path, HEADER + page(1) + page(2, revision_id=102) + FOOTER)
    baseline = tmp_path / "baseline"
    extractor.extract_articles(source, baseline, articles=2, progress_every=0)
    lines = (baseline / "source.jsonl").read_bytes().splitlines()
    limit = {
        "source_line_bytes": min(map(len, lines)) - 1,
        "source_jsonl_bytes": (baseline / "source.jsonl").stat().st_size - 1,
        "source_revisions": 1,
    }[bound]
    policy = tmp_path / "resource-limits.json"
    policy.write_text(json.dumps({bound: limit}))
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    output = tmp_path / "bounded"
    with pytest.raises(ValueError):
        extractor.extract_articles(source, output, articles=2, progress_every=0)
    assert_incomplete(output)


def test_complete_extraction_subprocess_needs_no_model_tokenizer_service_or_network(
    tmp_path: Path,
) -> None:
    source = write_dump(tmp_path, HEADER + page() + FOOTER)
    output = tmp_path / "offline"
    program = """
import importlib.abc
import runpy
import socket
import sys
from pathlib import Path

blocked = {'torch', 'transformers', 'huggingface_hub', 'tokenizers', 'psycopg', 'qdrant_client'}
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in blocked:
            raise AssertionError('CPU extraction imported ' + fullname)
sys.meta_path.insert(0, Forbidden())
def forbidden_network(*args, **kwargs):
    raise AssertionError('CPU extraction attempted network access')
socket.socket = forbidden_network
socket.create_connection = forbidden_network
module = runpy.run_path(sys.argv[1], run_name='extract_dump_articles_offline')
report = module['extract_articles'](Path(sys.argv[2]), Path(sys.argv[3]), articles=1,
                                     progress_every=0)
assert report['status'] == 'complete'
assert report['selected_articles'] == 1
assert not blocked.intersection(name.partition('.')[0] for name in sys.modules)
print('offline extraction passed')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            str(ROOT / "scripts/extract_dump_articles.py"),
            str(source),
            str(output),
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "WV_MODEL_CACHE": "/missing-on-purpose",
            "WV_TOKENIZER_CACHE": "/missing-on-purpose",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "offline extraction passed"
    assert (output / "COMPLETE.json").exists()
