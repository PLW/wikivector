"""A larger screened corpus remains bounded, reproducible, and article-disjoint."""

from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from experiments.lecture_qa import screened_source
from experiments.lecture_qa.common import read_json, read_jsonl, write_jsonl
from experiments.lecture_qa.data import prepare_corpus
from tests.unit.test_lecture_qa_screened_source import paragraph, screened_archive


def article(number: int) -> str:
    body = (
        paragraph(number)
        .replace("A vector model", "A λ optimization method")
        .replace("subject", "training subject")
    )
    return paragraph(number) + "\n\n== Training ==\n" + body


def full_config(config, *, maximum=12, minimum_documents=6, pool=10):
    config["output_dir"] = str(Path(config["output_dir"]).with_name("qa-full"))
    config["source"].update(
        max_passages=maximum, max_per_document=2, min_documents=minimum_documents
    )
    config["screened_source"]["max_candidate_articles"] = pool
    return config


def test_full_corpus_uses_bounded_locators_and_distinct_nonoverlapping_sections(
    tmp_path, monkeypatch, capsys
):
    sample, root, config = screened_archive(tmp_path, [article(n) for n in range(14)])
    config = full_config(config)
    original = screened_source._locator_pool
    retained = []

    def pool(*args):
        candidates, stats = original(*args)
        retained.extend(candidates)
        return candidates, stats

    def forbidden(*args, **kwargs):
        pytest.fail("full screened preparation must not tokenize, chunk, or embed")

    monkeypatch.setattr(screened_source, "_locator_pool", pool)
    monkeypatch.setattr(
        "wikivector.embedding.input.EmbeddingInputBuilder.render_passage", forbidden
    )
    report = screened_source.prepare_screened(config, root)
    rows = read_jsonl(report["corpus"])
    assert report["operation"] == "prepare-lecture-qa-screened-corpus"
    assert len(rows) == report["selected_passages"] == 12
    assert report["selected_documents"] == 6 and report["parsed_articles"] == 6
    assert report["passage_shortfall"] == 0 and report["pool_articles"] == 10
    assert "selected" not in report
    assert len(retained) == 10
    assert all("row" not in dataclasses.asdict(location) for location in retained)
    assert all(location.row_sha256 and location.offset >= 0 for location in retained)
    assert sample.encoder.encoded_rows == sample.factory_calls == 0
    metadata = read_json(report["manifest"])["source_metadata"]
    assert metadata["embedding_selection_applied"] is False
    assert metadata["coverage"].startswith("Only discovered shard directories")
    evidence = {row["passage_id"]: row for row in metadata["excerpt_provenance"]}
    by_document = defaultdict(list)
    for row in rows:
        by_document[row["document_id"]].append(row)
        proof = evidence[row["passage_id"]]
        assert proof["candidate_artifact"]["sha256"]
        assert proof["candidate_row_sha256"]
        assert proof["source_attribution"]["license"] == "CC-BY-SA-4.0"
        assert proof["screening_rule_ids"] == ["vectors"]
    for passages in by_document.values():
        assert len(passages) == 2
        assert {tuple(row["section_path"]) for row in passages} == {(), ("Training",)}
        first, second = [evidence[row["passage_id"]] for row in passages]
        assert set(first["block_ids"]).isdisjoint(second["block_ids"])
        intervals = sorted(
            (span["start"], span["end"])
            for proof in (first, second)
            for span in proof["canonical_spans"]
        )
        assert all(
            left[1] <= right[0] for left, right in zip(intervals, intervals[1:], strict=False)
        )
    assert report["selected_rule_article_counts"] == {"vectors": 6}
    assert report["selected_rule_passage_counts"] == {"vectors": 12}
    log = capsys.readouterr().err
    assert '"event": "screen_inventory_started"' in log
    assert log.count('"event": "screen_shard_scanned"') == 2
    assert '"event": "screened_corpus_prepared"' in log
    before = Path(report["manifest"]).read_bytes()
    repeated = screened_source.prepare_screened(config, root)
    assert repeated == report and Path(report["manifest"]).read_bytes() == before


def test_full_corpus_excludes_every_smoke_article_before_sampling(tmp_path):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(14)])
    smoke = screened_source.prepare_screened(config, root)
    excluded = {row["document_id"] for row in read_jsonl(smoke["corpus"])}
    config = full_config(config, maximum=10, minimum_documents=4, pool=10)
    config["source"]["exclude_corpora"] = [smoke["corpus"]]
    report = screened_source.prepare_screened(config, root)
    rows = read_jsonl(report["corpus"])
    assert len(rows) == 10
    assert excluded.isdisjoint(row["document_id"] for row in rows)
    assert report["excluded_documents"] == report["excluded_document_rows"] == 5
    refs = read_json(report["manifest"])["source_metadata"]["excluded_corpora"]
    assert len(refs) == 1 and refs[0]["path"] == smoke["corpus"]
    assert refs[0]["rows"] == 5 and refs[0]["manifest_sha256"]


def test_minimum_article_count_reserves_passage_slots_and_reports_shortfall(tmp_path):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(9)])
    config = full_config(config, maximum=8, minimum_documents=7, pool=9)
    report = screened_source.prepare_screened(config, root)
    counts = Counter(row["document_id"] for row in read_jsonl(report["corpus"]))
    assert report["selected_passages"] == 8 and len(counts) == 7
    assert max(counts.values()) == 2

    (tmp_path / "shortfall").mkdir()
    _, second_root, second = screened_archive(
        tmp_path / "shortfall", [paragraph(n) for n in range(8)]
    )
    second = full_config(second, maximum=12, minimum_documents=5, pool=6)
    shortfall = screened_source.prepare_screened(second, second_root)
    assert shortfall["selected_passages"] == shortfall["selected_documents"] == 6
    assert shortfall["passage_shortfall"] == 6


def test_document_minimum_failure_does_not_publish_a_partial_corpus(tmp_path):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(6)])
    config = full_config(config, maximum=12, minimum_documents=7, pool=10)
    with pytest.raises(ValueError, match="selected=6, required=7"):
        screened_source.prepare_screened(config, root)
    assert not Path(config["output_dir"]).exists()


def test_excluded_passage_text_is_not_reintroduced_from_a_different_article(tmp_path):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(8)])
    selected_input = tmp_path / "old-input.jsonl"
    write_jsonl(
        selected_input,
        [
            {
                "passage_id": "old-source",
                "document_id": "other-document",
                "revision_id": "other-revision",
                "title": "Old development source",
                "text": paragraph(0),
                "source_url": "https://en.wikipedia.org/wiki/Example",
            }
        ],
    )
    old = tmp_path / "old-corpus"
    prepare_corpus([selected_input], old)
    config = full_config(config, maximum=16, minimum_documents=1, pool=8)
    config["source"]["exclude_corpora"] = [str(old / "corpus.jsonl")]
    report = screened_source.prepare_screened(config, root)
    texts = {row["text"] for row in read_jsonl(report["corpus"])}
    assert paragraph(0) not in texts
    assert report["rejection_counts"]["excluded_excerpt_text"] == 1
    assert report["selected_documents"] == 8
    assert report["selected_passages"] == 15


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_missing_or_changed_exclusion_fails_before_output(tmp_path, damage):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(10)])
    smoke = screened_source.prepare_screened(config, root)
    excluded = Path(smoke["corpus"])
    if damage == "missing":
        excluded.unlink()
    else:
        excluded.write_bytes(excluded.read_bytes() + b"\n")
    config = full_config(config, maximum=8, minimum_documents=2)
    config["source"]["exclude_corpora"] = [str(excluded)]
    with pytest.raises(ValueError, match="Excluded prepared corpus"):
        screened_source.prepare_screened(config, root)
    assert not Path(config["output_dir"]).exists()


def test_candidate_changes_between_inventory_and_parse_are_detected(tmp_path, monkeypatch):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(10)])
    config = full_config(config, maximum=8, minimum_documents=2)
    original = screened_source._locator_pool

    def mutate(*args):
        candidates, stats = original(*args)
        location = candidates[0]
        payload = bytearray(location.path.read_bytes())
        payload[location.offset] ^= 1
        location.path.unlink()
        location.path.write_bytes(payload)
        return candidates, stats

    monkeypatch.setattr(screened_source, "_locator_pool", mutate)
    with pytest.raises(ValueError, match="changed after inventory"):
        screened_source.prepare_screened(config, root)
    assert not Path(config["output_dir"]).exists()


def test_explicit_smoke_contract_retains_legacy_five_source_selection(tmp_path, capsys):
    _, root, config = screened_archive(tmp_path, [article(n) for n in range(10)])
    config["source"].update(max_passages=5, max_per_document=1)
    config["smoke_test"] = {"expected_passages": 5}
    report = screened_source.prepare_screened(config, root)
    assert report["operation"] == "prepare-lecture-qa-screened-smoke"
    assert report["selected_passages"] == 5
    assert len(report["selected"]) == 5
    assert "candidate_storage" not in report
    assert "[lecture-qa-source]" not in capsys.readouterr().err
