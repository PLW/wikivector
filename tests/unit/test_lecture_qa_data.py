from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from experiments.lecture_qa.data import (
    DEFAULT_SYSTEM_PROMPT,
    canonical_json,
    file_sha256,
    normalize_passage,
    prepare_corpus,
    resolve_stream_manifest,
    validate_qa,
)


def passage(number=1, *, document=None, text=None):
    return {
        "passage_id": f"passage-{number}",
        "document_id": f"document-{document if document is not None else number}",
        "revision_id": f"revision-{document if document is not None else number}",
        "title": "Neural network",
        "text": text
        or f"Neural networks transform inputs through learned weights. Example {number}.",
        "source_url": "https://en.wikipedia.org/wiki/Neural_network",
        "section_path": ["Training"],
        "matching_phrase_ids": ["neural-network"],
    }


def jsonl(path, rows):
    path.write_bytes(b"".join(canonical_json(row) + b"\n" for row in rows))
    return path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def reference(path, root):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
    }


def test_both_existing_selected_export_shapes_normalize_identically():
    flat = passage()
    selected = {
        key: value
        for key, value in flat.items()
        if key not in {"source_url", "matching_phrase_ids"}
    }
    stream = {
        "selected_passage": {
            "traceable_passage": {"passage": selected, "source_url": flat["source_url"]},
            "source_revision": {},
            "matching_phrase_ids": flat["matching_phrase_ids"],
        }
    }
    archive = {
        "selected_passage": {
            "passage": selected,
            "occurrences": [{"revision": {"source_url": flat["source_url"]}}],
            "matches": [{"phrase_id": "neural-network"}],
        }
    }
    expected = normalize_passage(flat)
    assert normalize_passage(stream) == expected
    assert normalize_passage(archive) == expected
    assert expected["text_sha256"] == hashlib.sha256(flat["text"].encode()).hexdigest()


def test_normalization_rejects_changed_text_hash():
    with pytest.raises(ValueError, match="text_sha256"):
        normalize_passage({**passage(), "text_sha256": "0" * 64})


def test_freeze_is_order_independent_grouped_deduplicated_and_bounded(tmp_path):
    source_rows = [
        passage(10 * article + offset, document=article)
        for article in range(10)
        for offset in range(3)
    ]
    first = jsonl(tmp_path / "a.jsonl", source_rows[:15] + [source_rows[0]])
    second = jsonl(tmp_path / "b.jsonl", list(reversed(source_rows[15:])))
    settings = {"seed": "test", "max_passages": 12, "max_per_document": 2}
    manifest = prepare_corpus([first, second], tmp_path / "one", **settings)
    repeated = prepare_corpus([second, first], tmp_path / "two", **settings)
    assert manifest == repeated
    assert (tmp_path / "one/corpus.jsonl").read_bytes() == (
        tmp_path / "two/corpus.jsonl"
    ).read_bytes()
    selected = rows(tmp_path / "one/corpus.jsonl")
    assert len(selected) == 12
    assert max(Counter(row["document_id"] for row in selected).values()) <= 2
    assigned = {}
    for row in selected:
        assert (
            assigned.setdefault(row["document_id"], row["source_partition"])
            == row["source_partition"]
        )
    assert manifest["duplicate_passage_ids"] == 1
    before = {path.name: path.read_bytes() for path in (tmp_path / "one").iterdir()}
    assert prepare_corpus([first, second], tmp_path / "one", **settings) == manifest
    assert before == {path.name: path.read_bytes() for path in (tmp_path / "one").iterdir()}
    with pytest.raises(ValueError, match="different frozen corpus"):
        prepare_corpus([first, second], tmp_path / "one", **{**settings, "seed": "changed"})


def test_duplicate_text_cannot_cross_article_splits(tmp_path):
    source = jsonl(
        tmp_path / "input.jsonl",
        [
            passage(1, text="A  neural network learns useful weights."),
            passage(2, text="A neural network\nlearns useful weights."),
        ],
    )
    manifest = prepare_corpus([source], tmp_path / "out")
    assert manifest["corpus"]["rows"] == 1
    assert manifest["exact_text_duplicates_removed"] == 1


def test_conflicting_ids_and_wrong_expected_source_hash_fail_before_freezing(tmp_path):
    source = jsonl(
        tmp_path / "input.jsonl",
        [passage(1), passage(1, text="A different article text for the same identifier.")],
    )
    with pytest.raises(ValueError, match="conflicting content"):
        prepare_corpus([source], tmp_path / "out")
    assert not (tmp_path / "out").exists()
    jsonl(source, [passage(1)])
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_corpus([source], tmp_path / "out", expected_sha256={str(source): "0" * 64})
    assert not (tmp_path / "out").exists()


def test_stream_manifest_uses_only_pinned_snapshot_and_checks_hashes(tmp_path):
    store = tmp_path / "shards/shard01"
    snapshot = store / "snapshots/chosen"
    snapshot.mkdir(parents=True)
    corpus = jsonl(snapshot / "selected-passages.jsonl", [passage()])
    orphan = store / "snapshots/old"
    orphan.mkdir()
    jsonl(orphan / "selected-passages.jsonl", [passage(2)])
    manifest = snapshot / "manifest.json"
    manifest.write_bytes(
        canonical_json(
            {
                "shard_id": "shard01",
                "query_spec_id": "query-1",
                "prepared_id": "bank-1",
                "corpus": reference(corpus, store),
            }
        )
    )
    run = tmp_path / "runs/run.json"
    run.parent.mkdir()
    run.write_bytes(
        canonical_json(
            {
                "mode": "screened-selected-only-stream",
                "campaign_complete": False,
                "query_spec_id": "query-1",
                "prepared_id": "bank-1",
                "shards": [{"shard_id": "shard01", "manifest": reference(manifest, store)}],
            }
        )
    )
    assert resolve_stream_manifest(tmp_path, run) == [corpus]
    corpus.write_text("changed\n")
    with pytest.raises(ValueError, match="checksum or size"):
        resolve_stream_manifest(tmp_path, run)


def test_stream_reference_cannot_escape_its_store(tmp_path):
    run = tmp_path / "run.json"
    run.write_bytes(
        canonical_json(
            {
                "mode": "selected-only-stream",
                "shards": [
                    {
                        "shard_id": "shard01",
                        "manifest": {
                            "path": "../../secret.json",
                            "sha256": "0" * 64,
                            "size_bytes": 1,
                        },
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="within its store"):
        resolve_stream_manifest(tmp_path, run)


def qa():
    return {
        "question": "What do neural networks learn?",
        "answer": "Neural networks learn weights that transform their inputs.",
        "evidence_quotes": ["Neural networks transform inputs through learned weights."],
    }


def test_qa_keeps_gold_evidence_out_of_the_training_prompt():
    source = {**normalize_passage(passage()), "source_partition": "train"}
    record = validate_qa(qa(), source, known_source_holdout_fraction=0, known_source_dev_fraction=0)
    assert record["qa_split"] == "train" and record["eval_track"] == "known_source"
    assert record["messages"] == [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": qa()["question"]},
        {"role": "assistant", "content": qa()["answer"]},
    ]
    assert "quote_membership_only" in record["grounding_check"]
    for partition in ("dev", "test"):
        heldout = validate_qa(qa(), {**source, "source_partition": partition})
        assert heldout["qa_split"] == partition and heldout["eval_track"] == "heldout_article"


@pytest.mark.parametrize(
    "change",
    [
        {"evidence_quotes": ["Neural networks are guaranteed to generalize."]},
        {"source_ids": ["invented-passage"]},
        {"document_id": "invented-document"},
        {"answer": "Yes"},
    ],
)
def test_invalid_qa_and_fabricated_grounding_are_rejected(change):
    source = {**normalize_passage(passage()), "source_partition": "train"}
    with pytest.raises(ValueError):
        validate_qa({**qa(), **change}, source)


def test_question_normalization_keeps_exact_rephrasings_on_the_same_question_split():
    first = validate_qa(qa(), {**normalize_passage(passage()), "source_partition": "train"})
    second = validate_qa(
        {**qa(), "question": "WHAT do neural networks learn !"},
        {**normalize_passage(passage(2)), "source_partition": "train"},
    )
    assert first["question_sha256"] == second["question_sha256"]
    assert first["qa_split"] == second["qa_split"]
    assert first["qa_id"] != second["qa_id"]


def test_known_source_dev_and_test_buckets_are_separate_and_configurable():
    source = {**normalize_passage(passage()), "source_partition": "train"}
    observed = {}
    for number in range(200):
        item = {**qa(), "question": f"What do neural networks learn in example {number}?"}
        result = validate_qa(item, source)
        observed.setdefault(result["qa_split"], result)
        assert result["eval_track"] == "known_source"
    assert set(observed) == {"train", "dev", "test"}
    for dev, test in ((0.5, 0.5), (-0.1, 0.2), (True, 0.2)):
        with pytest.raises(ValueError):
            validate_qa(
                qa(), source, known_source_dev_fraction=dev, known_source_holdout_fraction=test
            )
