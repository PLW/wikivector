"""The QA smoke can inspect screened sources without re-entering vector extraction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.lecture_qa.common import fingerprint, read_json, read_jsonl
from experiments.lecture_qa.generate import _prepared_corpus
from experiments.lecture_qa.screened_source import SOURCE_SCOPE, prepare_screened
from tests.unit.test_campaign import make_campaign
from tests.unit.test_campaign_screen import policy
from tests.unit.test_xml_reader import page
from wikivector.campaign_screen import screen_campaign


def paragraph(number: int) -> str:
    return (
        (
            f"A vector model for subject {number} learns useful numerical representations "
            "from examples and applies these representations to consistent prediction tasks. "
        ).strip()
        + " "
        + (
            "Its learned weights combine the input coordinates to produce outputs that can "
            "be compared against reliable observations during training. "
            "An optimization method changes the weights after measuring prediction errors, "
            "and a separate validation set helps assess performance on unfamiliar examples. "
            "The resulting representation supports classification and comparison while "
            "preserving information that is relevant to the chosen scientific task."
        )
    )


def screened_archive(tmp_path: Path, texts: list[str]):
    pages = [
        page(index, revision_id=100 + index, title=f"Vector subject {index}", text=text)
        for index, text in enumerate(texts, 1)
    ]
    midpoint = max(1, len(pages) // 2)
    sample = make_campaign(tmp_path, [pages[:midpoint], pages[midpoint:]])
    sample.initialize()
    root = Path(screen_campaign(sample.plan, policy(), cpu_workers=1)["output"])
    config = {
        "output_dir": str(tmp_path / "qa-smoke"),
        "source": {"seed": "screened-smoke-test"},
        "screened_source": {
            "max_candidate_articles": 6,
            "min_passage_words": 60,
            "max_passage_words": 160,
        },
    }
    return sample, root, config


def replace(path: Path, payload: bytes) -> None:
    path.unlink()
    path.write_bytes(payload)


def manifest(root: Path):
    path = root / "shards/shard01/manifest.json"
    return path, read_json(path)


def candidate_rows(root: Path) -> list[dict]:
    return [
        row
        for path in sorted((root / "shards").glob("*/manifest.json"))
        for ref in read_json(path)["candidate_parts"]
        for row in read_jsonl(root / ref["path"])
    ]


def test_real_archive_selects_deterministic_five_and_preserves_screened_provenance(
    tmp_path, monkeypatch
):
    sample, root, config = screened_archive(tmp_path, [paragraph(number) for number in range(12)])
    from wikivector.source import parse

    original = parse.parse_source
    parsed = []

    def tracked(item, spec=None):
        parsed.append(item.revision.document_id)
        return original(item, spec)

    def forbidden(*args, **kwargs):
        pytest.fail("screened preparation must not tokenize, chunk, or embed")

    monkeypatch.setattr(parse, "parse_source", tracked)
    monkeypatch.setattr(
        "wikivector.embedding.input.EmbeddingInputBuilder.render_passage", forbidden
    )
    monkeypatch.setattr("wikivector.dump_pipeline.chunk_document", forbidden)
    report = prepare_screened(config, root)
    rows = read_jsonl(report["corpus"])
    assert len(rows) == len({row["document_id"] for row in rows}) == 5
    assert len(parsed) == report["parsed_articles"] == 5
    assert report["pool_articles"] == 6 and report["candidate_rows_scanned"] == 12
    all_documents = [
        row["outcome"]["record"]["revision"]["document_id"] for row in candidate_rows(root)
    ]
    expected = sorted(
        all_documents, key=lambda doc: (fingerprint([config["source"]["seed"], doc]), doc)
    )[:5]
    assert [row["document_id"] for row in report["selected"]] == expected
    assert report["source_scope"] == SOURCE_SCOPE
    assert report["shards_without_manifest"] == report["source_incomplete_shards"] == []
    prepared = read_json(report["manifest"])
    assert prepared["source_scope"] == SOURCE_SCOPE
    metadata = prepared["source_metadata"]
    assert metadata["embedding_selection_applied"] is False
    assert metadata["screening_id"] == root.name
    evidence = {row["passage_id"]: row for row in metadata["excerpt_provenance"]}
    for row in rows:
        assert 60 <= len(row["text"].split()) <= 160
        assert row["text"].endswith("task.")
        assert row["text_sha256"] == hashlib.sha256(row["text"].encode()).hexdigest()
        assert row["matching_phrase_ids"] == []
        assert row["passage_id"].startswith("screened-excerpt:v1:")
        assert evidence[row["passage_id"]]["block_ids"]
        assert evidence[row["passage_id"]]["source_content_sha256"]
        assert evidence[row["passage_id"]]["parser_spec"]["preserve_math"] is True
        assert evidence[row["passage_id"]]["source_attribution"]["license"] == "CC-BY-SA-4.0"
    assert _prepared_corpus(Path(config["output_dir"])) == Path(report["corpus"])
    before = Path(report["manifest"]).read_bytes()
    repeated = prepare_screened(config, root)
    assert repeated == report
    assert Path(report["manifest"]).read_bytes() == before
    assert sample.encoder.encoded_rows == sample.factory_calls == 0


def test_blocks_remain_complete_contiguous_and_within_one_section(tmp_path):
    texts = []
    for number in range(5):
        intro = (
            f"A vector method for topic {number} represents observations in a numerical space "
            "and compares their coordinates to identify useful relationships between examples."
        )
        tail = (
            "These operations support consistent comparisons across related tasks, and their "
            "results can be checked against measurements collected independently from the "
            "examples that originally motivated the representation."
        )
        texts.append(
            "{{Unknown|vector source}} "
            + paragraph(number)
            + "\n\n"
            + " ".join([paragraph(number)] * 5)
            + "\n\n== Useful section ==\n"
            + intro
            + "\n\n<math>x+y</math>\n\n"
            + "* The coordinates describe different measured features while retaining a common "
            "representation that supports repeatable comparisons between individual observations.\n\n"
            + '{| class="wikitable"\n! Method !! Meaning\n|-\n| Vector || Numerical representation\n|}'
            + "\n\n"
            + tail
        )
    _, root, config = screened_archive(tmp_path, texts)
    report = prepare_screened(config, root)
    prepared = read_json(report["manifest"])
    for evidence in prepared["source_metadata"]["excerpt_provenance"]:
        assert {"paragraph", "math", "list-item", "table-row"} <= set(evidence["block_kinds"])
    for row in read_jsonl(report["corpus"]):
        assert row["section_path"] == ["Useful section"]
        assert row["text"].startswith("A vector method") and row["text"].endswith("representation.")
        assert "{{Unknown" not in row["text"]
        assert "learns useful numerical representations" not in row["text"]
        assert "\\[x+y\\]" in row["text"]
    assert report["skipped_block_counts"]["unsupported_markup_block"] == 5
    assert report["skipped_block_counts"]["overlong_block"] == 5


def test_exact_duplicate_article_text_does_not_take_two_smoke_slots(tmp_path):
    texts = [paragraph(0), paragraph(0), *[paragraph(number) for number in range(1, 8)]]
    _, root, config = screened_archive(tmp_path, texts)
    report = prepare_screened(config, root)
    rows = read_jsonl(report["corpus"])
    assert len(rows) == len({row["text"] for row in rows}) == 5
    assert report["exact_raw_text_duplicates"] == 1


@pytest.mark.parametrize("damage", ["count", "checksum", "path", "source_hash"])
def test_bad_manifest_or_article_bytes_fail_before_any_output(tmp_path, damage):
    _, root, config = screened_archive(tmp_path, [paragraph(number) for number in range(8)])
    path, value = manifest(root)
    ref = value["candidate_parts"][0]
    part = root / ref["path"]
    if damage == "count":
        value["candidate_count"] += 1
        value["counts"]["candidate_articles"] += 1
    elif damage == "checksum":
        replace(part, part.read_bytes() + b" ")
    elif damage == "path":
        outside = root.parent / "outside.jsonl"
        outside.write_bytes(part.read_bytes())
        ref["path"] = "../outside.jsonl"
    else:
        rows = read_jsonl(part)
        rows[0]["outcome"]["record"]["text"] += " Changed without updating its hash."
        payload = b"".join((json.dumps(row) + "\n").encode() for row in rows)
        digest = hashlib.sha256(payload).hexdigest()
        new_part = root / "objects" / "sha256" / digest[:2] / digest
        new_part.parent.mkdir(parents=True, exist_ok=True)
        new_part.write_bytes(payload)
        ref.update(
            path=new_part.relative_to(root).as_posix(), sha256=digest, size_bytes=len(payload)
        )
    replace(path, json.dumps(value).encode())
    with pytest.raises(ValueError):
        prepare_screened(config, root)
    assert not Path(config["output_dir"]).exists()


def test_too_short_candidate_pool_reports_missing_sources_without_publication(tmp_path):
    _, root, config = screened_archive(
        tmp_path, [f"A vector source number {number}." for number in range(8)]
    )
    with pytest.raises(ValueError, match="selected=0, missing=5") as caught:
        prepare_screened(config, root)
    assert '"no_eligible_bounded_passage": 6' in str(caught.value)
    assert not Path(config["output_dir"]).exists()


def test_partial_shards_are_disclosed_without_using_their_uncommitted_articles(tmp_path):
    _, root, config = screened_archive(tmp_path, [paragraph(number) for number in range(10)])
    unfinished = root / "shards" / "shard03"
    unfinished.mkdir()
    (unfinished / "uncommitted.jsonl").write_text("not a candidate artifact")
    report = prepare_screened(config, root)
    assert report["shards_without_manifest"] == ["shard03"]
    assert report["candidate_rows_scanned"] == 10 and report["selected_passages"] == 5
    assert read_json(report["manifest"])["source_metadata"]["shards_without_manifest"] == [
        "shard03"
    ]
