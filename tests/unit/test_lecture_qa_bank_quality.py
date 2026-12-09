"""Full-bank quality controls and review samples keep held-out answers hidden."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from experiments.lecture_qa import bank_quality, generation_review
from experiments.lecture_qa.common import file_sha256, read_json, write_json, write_jsonl
from experiments.lecture_qa.data import validate_qa
from tests.unit.test_lecture_qa_generate import prepared, raw_qa


def frozen_bank(tmp_path, *, complete=True):
    config, passages = prepared(tmp_path, count=40, fractions=(0.6, 0.2, 0.2))
    config["bank_quality"] = {"max_answer_words": 150, "require_category": True}
    config["data_review"] = {"max_examples": 12, "max_per_document": 2, "seed": "review-test"}
    policy = bank_quality.quality_policy(config)
    rows = []
    for passage in passages:
        splits = (
            ("train", "dev", "test")
            if passage["source_partition"] == "train"
            else (passage["source_partition"],)
        )
        for split in splits:
            marker = "SECRET_TEST_REFERENCE" if split == "test" else "development"
            raw = raw_qa(passage, split, label=f"{marker}-{passage['passage_id']}-{split}")
            record = validate_qa(raw, passage, **config["qa"])
            rows.append(bank_quality.apply_quality(raw, record, policy))
    bank = Path(config["output_dir"]) / "qa-banks/test-bank"
    for split in ("train", "dev", "test"):
        write_jsonl(bank / f"{split}.jsonl", [row for row in rows if row["qa_split"] == split])
    manifest = {
        "identity": "test-bank",
        "generation_identity": "test-generation",
        "generation_complete": complete,
        "corpus_sha256": file_sha256(Path(config["output_dir"]) / "corpus/corpus.jsonl"),
        "bank_quality": policy,
        "files": {
            split: file_sha256(bank / f"{split}.jsonl") for split in ("train", "dev", "test")
        },
    }
    write_json(bank / "manifest.json", manifest)
    return config, passages, rows, bank


def test_optional_policy_preserves_legacy_rows_and_enforces_full_bank_limits(tmp_path):
    config, passages = prepared(tmp_path)
    raw = raw_qa(passages[0], "train")
    record = validate_qa(raw, passages[0], **config["qa"])
    assert bank_quality.quality_policy(config) is None
    assert bank_quality.apply_quality(raw, record, None) is record
    policy = bank_quality.quality_policy(
        {"bank_quality": {"max_answer_words": 10, "require_category": True}}
    )
    checked = bank_quality.apply_quality({**raw, "category": " explanation "}, record, policy)
    assert checked["category"] == "explanation"
    assert checked["messages"] == record["messages"] and "category" not in record
    with pytest.raises(ValueError, match="word limit"):
        bank_quality.apply_quality(raw, {**record, "answer": "word " * 11}, policy)
    with pytest.raises(ValueError, match="category"):
        bank_quality.apply_quality({**raw, "category": ""}, record, policy)


@pytest.mark.parametrize(
    "policy", [{"max_answer_words": True}, {"require_category": 1}, {"typo": 150}]
)
def test_invalid_quality_policies_are_rejected(policy):
    with pytest.raises(ValueError, match="bank_quality"):
        bank_quality.quality_policy({"bank_quality": policy})


def test_quality_summary_reports_counts_and_rejects_split_or_duplicate_leaks(tmp_path):
    config, passages, rows, _ = frozen_bank(tmp_path)
    by_id = {row["passage_id"]: row for row in passages}
    arguments = {
        "passages": by_id,
        "selected_passage_ids": list(by_id),
        "responded_passage_ids": list(by_id),
        "policy": bank_quality.quality_policy(config),
    }
    summary = bank_quality.quality_summary(rows, [{"reason": "absent quote"}], **arguments)
    assert summary["retained_examples"] == len(rows)
    assert summary["passages_with_retained_qa"] == len(passages)
    assert summary["teacher_category_counts"] == {"explanation": len(rows)}
    assert summary["rejection_reasons"] == {"absent quote": 1}
    assert summary["training_articles_disjoint_from_heldout_articles"] is True
    assert summary["human_reviewed"] is False
    assert summary["answer_words"]["maximum"] < 150
    assert "not performed" in summary["near_duplicate_detection"]
    with pytest.raises(ValueError, match="duplicates"):
        bank_quality.quality_summary([*rows, rows[0]], [], **arguments)
    heldout = next(row for row in rows if row["source_partition"] == "dev")
    with pytest.raises(ValueError, match="held-out article"):
        bank_quality.quality_summary([{**heldout, "qa_split": "train"}], [], **arguments)


def test_review_is_bounded_deterministic_and_excludes_both_kinds_of_test_qa(tmp_path, monkeypatch):
    config, passages, rows, bank = frozen_bank(tmp_path)
    assert {row["eval_track"] for row in rows if row["qa_split"] == "test"} == {
        "known_source",
        "heldout_article",
    }
    original_read = bank_quality.read_jsonl

    def read_without_test(path):
        assert Path(path).name != "test.jsonl", "Development review must not open test answers"
        return original_read(path)

    monkeypatch.setattr(bank_quality, "read_jsonl", read_without_test)
    report = bank_quality.build_bank_review(config, bank)
    packet_path = Path(report["output"]) / "packet.json"
    packet = read_json(packet_path)
    assert report["counts"]["proposals_total"] == 12
    assert report["counts"]["selected_splits"] == {"train": 6, "dev": 6}
    assert max(Counter(row["raw"]["document_id"] for row in packet["proposals"]).values()) <= 2
    assert all(row["raw"]["qa_split"] != "test" for row in packet["proposals"])
    test_documents = {row["document_id"] for row in passages if row["source_partition"] == "test"}
    assert not test_documents & {row["document_id"] for row in packet["sources"]}
    assert "SECRET_TEST_REFERENCE" not in packet_path.read_text()
    page = Path(report["index"]).read_text()
    assert "Training QA review sample" in page and "SECRET_TEST_REFERENCE" not in page
    assert bank_quality.build_bank_review(config, bank) == report
    one_per_article = bank_quality.build_bank_review(config, bank, max_per_document=1)
    assert (
        one_per_article["counts"]["distinct_articles"]
        == one_per_article["counts"]["proposals_total"]
    )


def test_review_preserves_csv_edits_and_assessment_keeps_whole_generation_status(tmp_path):
    config, _, _, bank = frozen_bank(tmp_path, complete=False)
    report = bank_quality.build_bank_review(config, bank)
    qa_csv = Path(report["qa_csv"])
    with qa_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    rows[0]["notes"] = "Keep this review note."
    with qa_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    before = qa_csv.read_bytes()
    bank_quality.build_bank_review(config, bank)
    assert qa_csv.read_bytes() == before
    summary = generation_review.summarize_review(
        Path(report["output"]),
        source_csv=Path(report["source_csv"]),
        qa_csv=qa_csv,
        output=tmp_path / "assessment.json",
    )
    assert summary["generation_complete"] is False
    assert summary["review_complete"] is False
    assert summary["counts"]["proposals_pending_review"] == 12
    assert summary["training_exported"] is False


@pytest.mark.parametrize("artifact", ["bank", "corpus"])
def test_review_checks_frozen_input_hashes(tmp_path, artifact):
    config, _, _, bank = frozen_bank(tmp_path)
    path = (
        bank / "train.jsonl"
        if artifact == "bank"
        else Path(config["output_dir"]) / "corpus/corpus.jsonl"
    )
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum|manifest"):
        bank_quality.build_bank_review(config, bank)


def test_test_row_cannot_be_smuggled_into_development_review_with_updated_file_hash(tmp_path):
    config, _, rows, bank = frozen_bank(tmp_path)
    contaminated = [row for row in rows if row["qa_split"] == "train"]
    contaminated.append(next(row for row in rows if row["qa_split"] == "test"))
    path = bank / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in contaminated))
    manifest = read_json(bank / "manifest.json")
    manifest["files"]["train"] = file_sha256(path)
    write_json(bank / "manifest.json", manifest, replace=True)
    with pytest.raises(ValueError, match="never test QA"):
        bank_quality.build_bank_review(config, bank)
