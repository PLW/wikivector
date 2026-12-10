"""Offline semantic plumbing is not evidence of real-model relevance accuracy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.lecture_qa import bank_revision, relevance_audit, semantic_audit
from experiments.lecture_qa.common import read_json, read_jsonl, write_json
from experiments.lecture_qa.review_import import import_browser_review
from tests.tokenization_fakes import BoundaryTokenizer, CodepointTokenizer
from tests.unit.test_lecture_qa_bank_revision import _snapshot, revision_case
from tests.unit.test_lecture_qa_review_ui import browser_judgments
from wikivector.embedding.e5 import E5_DIMENSION, e5_specification
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION


class OfflineEncoder:
    """A deterministic role-aware test double, never a semantic quality judge."""

    def __init__(self, policy):
        tokenizer = CodepointTokenizer(repository=E5_REPOSITORY, revision=E5_REVISION)
        self.builder = EmbeddingInputBuilder(tokenizer, policy)
        self.specification = e5_specification(policy)
        self.model_manifest = SimpleNamespace(
            model_dump=lambda **_: {
                "repository": E5_REPOSITORY,
                "revision": E5_REVISION,
                "test_double": True,
            }
        )
        self.seen = []
        self.calls = []

    def encode_prepared(self, items):
        self.calls.append(len(items))
        output = np.zeros((len(items), E5_DIMENSION), dtype=np.float32)
        for index, item in enumerate(items):
            self.builder.validate_prepared(item)
            self.seen.append(item)
            assert item.text.startswith("query: " if item.role == "query" else "passage: ")
            assert not item.title and not item.metadata
            assert "SECRET_TEST_REFERENCE" not in item.text
            # Nonidentical rows expose query-order and averaging mistakes.
            coordinate = sum(item.content.encode()) % 8
            output[index, coordinate] = 1.0
        return output

    def execution_report(self):
        return {
            "backend": "offline-test-double",
            "encoded_rows": len(self.seen),
            "downloads_attempted": False,
        }


@pytest.fixture
def encoder_factory(monkeypatch):
    loaded, parameters = [], []

    def load(cache, **kwargs):
        parameters.append({"cache": cache, **kwargs})
        result = OfflineEncoder(kwargs["input_policy"])
        loaded.append(result)
        return result

    monkeypatch.setattr(semantic_audit.E5Encoder, "from_cache", load)
    return loaded, parameters


def _policy():
    return InputPolicy(include_title=False, include_section_path=False, metadata_max_tokens=0)


def _revised_with_second_review(tmp_path):
    case = revision_case(tmp_path)
    published = bank_revision.revise_bank(case.config, case.bank, case.packet_dir, case.import_dir)
    bank = Path(published["output"])
    lexical = relevance_audit.audit_relevance(case.config, bank, max_examples=8)
    packet = Path(lexical["review_packet"])
    judgments = tmp_path / "second-judgments.json"
    write_json(judgments, browser_judgments(read_json(packet / "packet.json"), accept=True))
    imported = import_browser_review(packet, judgments, output=tmp_path / "second-import")
    return case, bank, lexical, packet, Path(imported["output"])


def test_audit_includes_removed_review_negatives_without_test_text_or_model_downloads(
    tmp_path, monkeypatch, encoder_factory
):
    case, bank, lexical, packet, imported = _revised_with_second_review(tmp_path)
    before = _snapshot(bank)
    corpus = read_jsonl(Path(case.config["output_dir"]) / "corpus/corpus.jsonl")
    heldout = {row["passage_id"] for row in corpus if row["source_partition"] == "test"}
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name not in {"test.jsonl", "all.jsonl"}, "Audit must never open test questions"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    kwargs = {
        "cache_dir": tmp_path / "offline-cache",
        "device": "cpu",
        "batch_size": 8,
        "lexical_audit_dir": Path(lexical["output"]),
        "review_packet_dir": packet,
        "review_import_dir": imported,
        "thresholds": [0.70, 0.82],
    }
    report = semantic_audit.audit_semantic_relevance(case.config, bank, **kwargs)
    directory = Path(report["output"])
    sources, qas = read_jsonl(directory / "passages.jsonl"), read_jsonl(directory / "qas.jsonl")
    assert not heldout & {row["passage_id"] for row in sources}
    assert {
        row["qa_id"] for row in qas if not row["retained_in_current_train_dev"]
    } == case.excluded_ids
    assert report["counts"]["review_packets"] == 2
    assert report["counts"]["reviewed_qa_ids"] == 20
    assert report["counts"]["test_questions_read"] == 0
    assert report["counts"]["inputs_truncated"] == 0
    assert report["bank_filtering_applied"] is False and report["threshold_selected"] is None
    assert len(read_json(directory / "queries.json")) == 40
    assert report["scoring"]["title_in_embedding"] is False
    for path in directory.iterdir():
        assert b"SECRET_TEST_REFERENCE" not in path.read_bytes()
    calibration = read_json(directory / "calibration.json")
    rejected = next(row for row in calibration["qa_judgments"] if row["decision"] == "reject")
    assert rejected["acceptance_label"] == "negative"
    assert "correctness_0_2" in rejected["recorded_quality_defects"]
    assert "not independent" in calibration["note"]
    assert all(len(row["query_scores"]) == 40 for row in sources + qas)
    loaded, parameters = encoder_factory
    assert parameters[0]["cache"] == tmp_path / "offline-cache"
    assert parameters[0]["device"] == "cpu"
    assert parameters[0]["input_policy"] == _policy()
    assert sum(item.role == "query" for item in loaded[0].seen) == 40
    # Short records are batched across article/QA boundaries.
    assert 8 in loaded[0].calls[1:]
    for name, data in before.items():
        if name.name not in {"test.jsonl", "all.jsonl"}:
            assert (bank / name).read_bytes() == data
    assert semantic_audit.audit_semantic_relevance(case.config, bank, **kwargs) == report


@pytest.mark.parametrize("tokenizer", [CodepointTokenizer(), BoundaryTokenizer()])
def test_long_qa_windows_keep_the_entire_answer_and_unicode_without_title_boost(tokenizer):
    builder = EmbeddingInputBuilder(tokenizer, _policy())
    question = "Why do the ab operations matter? " * 30
    answer = "A late explanation αβ 😀 preserves the answer's final evidence. " * 25
    text = f"Question: {question}\nAnswer: {answer}"
    windows = semantic_audit._windows(text, builder, semantic_audit._settings({}, None))
    assert len(windows) > 3
    assert "".join(item.content for item, _ in windows) == text
    assert windows[0][1]["start_char"] == 0
    assert windows[-1][1]["end_char"] == len(text)
    for (item, metadata), following in zip(windows, windows[1:] + [None], strict=True):
        assert item.text == "passage: " + text[metadata["start_char"] : metadata["end_char"]]
        assert item.token_count <= 512 and item.metadata == ""
        if following:
            assert metadata["end_char"] == following[1]["start_char"]


def test_window_aggregation_is_maximum_per_query_not_a_topic_centroid():
    encoder = OfflineEncoder(_policy())
    phrases = semantic_audit._parse_bank(semantic_audit.DEFAULT_QUERY_BANK.read_bytes())
    query_vectors = encoder.encode_prepared(
        [encoder.builder.render_query(row.text) for row in phrases]
    )
    text = "a" * 800 + "b" * 800 + "c" * 80
    scored = semantic_audit._score(
        [({"passage_id": "example"}, text)],
        encoder,
        query_vectors,
        phrases,
        semantic_audit._settings({}, None),
        8,
        "test",
    )[0]
    window_scores = np.asarray([window["query_scores"] for window in scored["windows"]])
    assert len(window_scores) > 1
    assert scored["query_scores"] == window_scores.max(axis=0).tolist()
    assert scored["best_window_by_query"] == window_scores.argmax(axis=0).tolist()
    assert any(
        value != average
        for value, average in zip(scored["query_scores"], window_scores.mean(axis=0), strict=True)
    )
    assert scored["max_score"] == window_scores.max()


@pytest.mark.parametrize(
    "setting,value,error",
    [
        ("max_text_bytes", 8, "max_text_bytes"),
        ("max_windows_per_text", 1, "max_windows_per_text"),
    ],
)
def test_text_bounds_fail_without_truncating(setting, value, error):
    settings = semantic_audit._settings({"semantic_audit": {setting: value}}, None)
    with pytest.raises(ValueError, match=error):
        semantic_audit._windows(
            "many words " * 100, EmbeddingInputBuilder(CodepointTokenizer(), _policy()), settings
        )


@pytest.mark.parametrize("damage", ["train", "review", "lexical", "queries"])
def test_inconsistent_frozen_inputs_fail_before_loading_the_model(
    tmp_path, encoder_factory, damage
):
    case, bank, lexical, packet, imported = _revised_with_second_review(tmp_path)
    kwargs = {
        "cache_dir": tmp_path / "cache",
        "lexical_audit_dir": Path(lexical["output"]),
        "review_packet_dir": packet,
        "review_import_dir": imported,
        "output": tmp_path / "semantic-output",
    }
    if damage == "train":
        path = bank / "train.jsonl"
    elif damage == "review":
        path = imported / "assessment.json"
    elif damage == "lexical":
        path = Path(lexical["output"]) / "qas.jsonl"
    else:
        path = tmp_path / "bad-query-bank.csv"
        path.write_text("phrase_id,group_id,text\nq,g,neural networks\n")
        kwargs["query_bank_path"] = path
    if damage != "queries":
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        semantic_audit.audit_semantic_relevance(case.config, bank, **kwargs)
    assert not encoder_factory[0]
    assert not kwargs["output"].exists()


def test_mutation_during_encoding_leaves_no_partial_publication(
    tmp_path, monkeypatch, encoder_factory
):
    case = revision_case(tmp_path)
    original = OfflineEncoder.encode_prepared
    path = case.bank / "train.jsonl"
    before = path.read_bytes()

    def mutate(encoder, items):
        path.write_bytes(before + b"\n")
        return original(encoder, items)

    monkeypatch.setattr(OfflineEncoder, "encode_prepared", mutate)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="changed"):
        semantic_audit.audit_semantic_relevance(
            case.config, case.bank, cache_dir=tmp_path / "cache", output=output
        )
    assert not output.exists()


def test_existing_publication_and_input_directories_are_never_overwritten(
    tmp_path, encoder_factory
):
    case = revision_case(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    original = output / "audit.json"
    original.write_text("user's existing work")
    with pytest.raises(ValueError):
        semantic_audit.audit_semantic_relevance(
            case.config, case.bank, cache_dir=tmp_path / "cache", output=output
        )
    assert original.read_text() == "user's existing work"
    for destination in (case.bank, case.bank / "audit", Path(case.config["output_dir"])):
        with pytest.raises(ValueError, match="separate"):
            semantic_audit.audit_semantic_relevance(
                case.config, case.bank, cache_dir=tmp_path / "cache", output=destination
            )


def test_calibration_is_explicitly_selected_sample_agreement_not_population_accuracy():
    rows = [
        {"qa_score": 0.9, "label": "positive"},
        {"qa_score": 0.7, "label": "positive"},
        {"qa_score": 0.85, "label": "negative"},
        {"qa_score": 0.6, "label": "negative"},
        {"qa_score": 0.75, "label": "unrated"},
    ]
    result = semantic_audit._grid(rows, [0.8], ("qa_score",), "label")[0]
    assert result == {
        "score": "qa_score",
        "threshold": 0.8,
        "examples": 5,
        "positive_at_or_above": 1,
        "positive_below": 1,
        "negative_at_or_above": 1,
        "negative_below": 1,
        "unrated_at_or_above": 0,
        "unrated_below": 1,
    }
    assert "precision" not in json.dumps(result)


@pytest.mark.parametrize("thresholds", [[], [True], [float("nan")], [0.8, 0.8], [1.01]])
def test_invalid_threshold_grid_is_rejected(thresholds):
    with pytest.raises(ValueError, match="thresholds"):
        semantic_audit._settings({}, thresholds)
