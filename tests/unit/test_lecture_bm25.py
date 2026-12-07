"""Numerical and information-access checks for the isolated lexical baseline."""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from experiments.lecture_qa.bm25 import BM25Index, build_context, build_index, main, tokenize


def passage(identifier, text, partition="train", *, article=None, title=""):
    return {
        "passage_id": identifier,
        "document_id": article or "article-" + identifier,
        "title": title,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "source_partition": partition,
        "source_url": "https://example.test/wiki/" + identifier,
    }


def corpus(tmp_path, rows, name="corpus.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def test_handwritten_bm25_scores_and_binary_query_term_frequency(tmp_path):
    source = corpus(
        tmp_path,
        [
            passage("a", "alpha alpha beta"),
            passage("b", "alpha gamma"),
            passage("c", "delta"),
        ],
    )
    target = tmp_path / "index.sqlite"
    metadata = build_index(source, target, include_title=False)
    assert metadata["average_document_length"] == 2
    assert metadata["source_jsonl_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    with BM25Index(target) as index:
        hits = index.search("alpha")
        assert [row["passage_id"] for row in hits] == ["a", "b"]
        expected_idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
        assert hits[0]["score"] == pytest.approx(expected_idf * 4.4 / 3.65)
        assert hits[1]["score"] == pytest.approx(expected_idf)
        assert index.search("alpha alpha ALPHA") == hits
        assert index.search("absent") == [] and index.search("") == []


def test_ties_and_logical_corpus_identity_are_independent_of_input_order(tmp_path):
    rows = [passage("z", "same terms"), passage("a", "same terms")]
    first = build_index(corpus(tmp_path, rows), tmp_path / "first.sqlite")
    second = build_index(corpus(tmp_path, rows[::-1], "reversed.jsonl"), tmp_path / "second.sqlite")
    assert first["indexed_corpus_sha256"] == second["indexed_corpus_sha256"]
    assert first["source_jsonl_sha256"] != second["source_jsonl_sha256"]
    with BM25Index(tmp_path / "first.sqlite") as a, BM25Index(tmp_path / "second.sqlite") as b:
        assert a.search("same") == b.search("same")
        assert [row["passage_id"] for row in a.search("same")] == ["a", "z"]


def test_partition_filters_control_both_retrieval_and_bm25_statistics(tmp_path):
    rows = [
        passage("a", "alpha alpha beta"),
        passage("b", "alpha gamma"),
        passage("c", "heldout alpha", "test"),
        passage("d", "heldout", "test"),
    ]
    source = corpus(tmp_path, rows)
    build_index(source, tmp_path / "train.sqlite")
    build_index(source, tmp_path / "all.sqlite", partitions=("train", "test"))
    with (
        BM25Index(tmp_path / "train.sqlite") as train,
        BM25Index(tmp_path / "all.sqlite") as all_rows,
    ):
        assert train.search("heldout") == []
        assert all_rows.search("alpha", allowed_partitions=("train",)) == train.search("alpha")
        assert {row["source_partition"] for row in all_rows.search("heldout")} == {"test"}
        with pytest.raises(ValueError, match="not included"):
            train.search("heldout", allowed_partitions=("test",))


@pytest.mark.parametrize("kind", ["article_split", "duplicate", "qa", "digest"])
def test_malformed_or_leaking_corpora_never_publish_an_index(tmp_path, kind):
    rows = [passage("a", "alpha", article="same")]
    if kind == "article_split":
        rows.append(passage("b", "heldout", "test", article="same"))
    elif kind == "duplicate":
        rows.append(rows[0])
    elif kind == "qa":
        rows[0]["question"] = "Which answer?"
    else:
        rows[0]["text_sha256"] = "0" * 64
    target = tmp_path / "index.sqlite"
    with pytest.raises(ValueError):
        build_index(corpus(tmp_path, rows), target)
    assert not target.exists()
    assert list(tmp_path.glob("*.building-*")) == []


def test_unicode_stopwords_titles_and_configuration_are_explicit(tmp_path):
    assert tokenize("Straße CAFÉ GPT-OSS") == ["strasse", "café", "gpt", "oss"]
    source = corpus(tmp_path, [passage("a", "the text", title="Café")])
    build_index(source, tmp_path / "index.sqlite", stopwords=("THE",), k1=0, b=0)
    with BM25Index(tmp_path / "index.sqlite") as index:
        assert index.search("THE") == []
        assert len(index.search("CAFÉ")) == 1
        assert index.metadata["stopwords"] == ["the"]
        assert index.metadata["indexed_fields"] == ["title", "text"]
    with pytest.raises(ValueError, match="stopword"):
        build_index(source, tmp_path / "invalid.sqlite", stopwords=("two words",))


@pytest.mark.parametrize("changes", [{"k1": -1}, {"k1": True}, {"b": 1.1}, {"b": math.nan}])
def test_invalid_scoring_parameters_fail_before_publication(tmp_path, changes):
    with pytest.raises(ValueError):
        build_index(corpus(tmp_path, [passage("a", "alpha")]), tmp_path / "bad.sqlite", **changes)
    assert not (tmp_path / "bad.sqlite").exists()


def test_frozen_index_is_not_overwritten_and_empty_corpus_fails(tmp_path):
    source = corpus(tmp_path, [passage("a", "alpha")])
    target = tmp_path / "index.sqlite"
    build_index(source, target)
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        build_index(source, target)
    assert target.read_bytes() == before
    with pytest.raises(ValueError, match="no indexable"):
        build_index(corpus(tmp_path, [], "empty.jsonl"), tmp_path / "empty.sqlite")


def test_context_cap_is_characters_and_records_only_included_sources():
    hits = [
        {**passage("a", "é " * 30, article="one"), "score": 3.0},
        {**passage("b", "hidden duplicate article", article="one"), "score": 2.0},
        {**passage("c", "other source", article="two"), "score": 1.0},
    ]
    bounded = build_context(hits, max_context_chars=25, max_passages_per_document=1)
    assert bounded["characters"] == len(bounded["text"]) == 25
    assert len(bounded["text"].encode()) > 25
    assert bounded["budget_unit"] == "characters"
    assert [row["passage_id"] for row in bounded["sources"]] == ["a"]
    assert bounded["sources"][0]["truncated"]
    larger = build_context(hits, max_context_chars=1000, max_passages_per_document=1)
    assert [row["passage_id"] for row in larger["sources"]] == ["a", "c"]
    assert "hidden duplicate" not in larger["text"]
    assert build_context(hits, max_context_chars=0)["sources"] == []


def test_cli_reports_index_provenance_and_search_context(tmp_path, capsys):
    source = corpus(tmp_path, [passage("a", "neural networks learn")])
    target = tmp_path / "index.sqlite"
    assert main(["build", "--corpus", str(source), "--output", str(target)]) == 0
    assert json.loads(capsys.readouterr().out)["document_count"] == 1
    assert main(["search", "--index", str(target), "--query", "neural"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["hits"][0]["passage_id"] == "a"
    assert output["context"]["sources"][0]["citation"] == "S1"
