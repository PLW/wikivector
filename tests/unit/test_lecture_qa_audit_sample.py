"""An explicit audit sample keeps review limits, provenance, and test isolation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from experiments.lecture_qa import bank_quality, generation_review, review_findings, review_import
from experiments.lecture_qa.common import fingerprint, read_json, write_json
from tests.unit.test_lecture_qa_bank_quality import frozen_bank
from tests.unit.test_lecture_qa_review_ui import browser_judgments, write_judgments

RELEVANCE_RUBRIC = Path(__file__).parents[2] / "configs/lecture-qa-relevance-review-v1.json"


def eligible(rows):
    return [row for row in rows if row["qa_split"] in {"train", "dev"}]


def test_explicit_sample_is_verified_frozen_and_deterministic(tmp_path, monkeypatch):
    config, _, rows, bank = frozen_bank(tmp_path)
    selected = eligible(rows)[:4]
    identifiers = [row["qa_id"] for row in selected]
    metadata = {
        "audit_identity": "audited-inputs",
        "policy_sha256": "policy-digest",
        "strata": {"core": 2, "needs_review": 2},
        # Metadata is nested, so even these names cannot replace actual counts.
        "counts": {"proposals_total": 999},
        "selected_splits": {"test": 999},
    }
    original_read = bank_quality.read_jsonl

    def read_without_test(path):
        assert Path(path).name not in {"test.jsonl", "all.jsonl"}
        return original_read(path)

    monkeypatch.setattr(bank_quality, "read_jsonl", read_without_test)
    arguments = {
        "selected_qa_ids": identifiers,
        "sampling_metadata": metadata,
        "max_examples": 4,
        "seed": "independent-audit-seed",
    }
    report = bank_quality.build_bank_review(config, bank, **arguments)
    directory = Path(report["output"])
    packet = generation_review._verified_packet(directory)
    assert packet["sampling"]["selected_qa_ids"] == identifiers
    assert packet["sampling"]["audit"] == metadata
    assert packet["sampling"]["seed"] == "independent-audit-seed"
    assert packet["counts"]["proposals_total"] == 4
    assert packet["counts"]["selected_splits"] == dict(Counter(row["qa_split"] for row in selected))
    assert packet["counts"]["test_examples_in_packet"] == 0
    assert {row["proposal_id"] for row in packet["proposals"]} == set(identifiers)
    assert "SECRET_TEST_REFERENCE" not in (directory / "packet.json").read_text()
    assert "sampling" not in selected[0]
    assert bank_quality.build_bank_review(config, bank, **arguments) == report

    modified = bank_quality.build_bank_review(
        config, bank, **{**arguments, "sampling_metadata": {**metadata, "audit_identity": "new"}}
    )
    assert modified["identity"] != report["identity"]


def test_audit_packet_uses_existing_browser_import_and_findings(tmp_path):
    config, _, rows, bank = frozen_bank(tmp_path)
    ids = [row["qa_id"] for row in eligible(rows)[:4]]
    report = bank_quality.build_bank_review(
        config,
        bank,
        selected_qa_ids=ids,
        sampling_metadata={"audit_identity": "audit", "policy_sha256": "policy"},
        rubric_path=RELEVANCE_RUBRIC,
    )
    directory = Path(report["output"])
    packet = read_json(directory / "packet.json")
    ui = review_import.render_review_ui(directory)
    assert Path(ui["index"]).is_file()
    document = browser_judgments(packet, accept=True)
    document["qa"][0].update(disposition="reject", notes="The source is outside modern AI.")
    imported = review_import.import_browser_review(directory, write_judgments(tmp_path, document))
    findings = review_findings.summarize_findings(directory, Path(imported["output"]))
    assert imported["review_complete"] is True
    assert imported["counts"]["accepted"] == 3
    assert imported["counts"]["rejected"] == 1
    assert findings["packet_identity"] == packet["identity"]
    assert findings["bank_identity"] == "test-bank"


@pytest.mark.parametrize("selection", [[], "qa-id", [""], [None], [["nested"]]])
def test_invalid_explicit_selection_is_rejected(tmp_path, selection):
    config, _, _, bank = frozen_bank(tmp_path)
    with pytest.raises(ValueError, match="nonempty list of unique IDs"):
        bank_quality.build_bank_review(config, bank, selected_qa_ids=selection)


def test_duplicate_unknown_and_test_ids_are_rejected(tmp_path):
    config, _, rows, bank = frozen_bank(tmp_path)
    identifier = eligible(rows)[0]["qa_id"]
    test_id = next(row["qa_id"] for row in rows if row["qa_split"] == "test")
    with pytest.raises(ValueError, match="unique IDs"):
        bank_quality.build_bank_review(config, bank, selected_qa_ids=[identifier, identifier])
    for foreign_id in ("absent", test_id):
        with pytest.raises(ValueError, match="only frozen train/dev IDs"):
            bank_quality.build_bank_review(config, bank, selected_qa_ids=[identifier, foreign_id])


def test_explicit_selection_cannot_bypass_count_or_article_caps(tmp_path):
    config, _, rows, bank = frozen_bank(tmp_path)
    document = next(row["document_id"] for row in rows if row["qa_split"] == "train")
    pair = [row for row in eligible(rows) if row["document_id"] == document][:2]
    assert len(pair) == 2
    identifiers = [row["qa_id"] for row in pair]
    with pytest.raises(ValueError, match="example limit"):
        bank_quality.build_bank_review(config, bank, selected_qa_ids=identifiers, max_examples=1)
    with pytest.raises(ValueError, match="per-article review cap"):
        bank_quality.build_bank_review(
            config, bank, selected_qa_ids=identifiers, max_per_document=1
        )


@pytest.mark.parametrize("metadata", [[], {"bad": float("nan")}, {"bad": {1, 2}}])
def test_non_json_metadata_is_rejected(tmp_path, metadata):
    config, _, rows, bank = frozen_bank(tmp_path)
    with pytest.raises(ValueError, match="Sampling metadata"):
        bank_quality.build_bank_review(
            config,
            bank,
            selected_qa_ids=[eligible(rows)[0]["qa_id"]],
            sampling_metadata=metadata,
        )


def test_metadata_cannot_relabel_default_sampling(tmp_path):
    config, _, _, bank = frozen_bank(tmp_path)
    with pytest.raises(ValueError, match="requires an explicit QA selection"):
        bank_quality.build_bank_review(config, bank, sampling_metadata={"method": "audit"})


def test_default_review_preserves_existing_sampling_schema(tmp_path):
    config, _, _, bank = frozen_bank(tmp_path)
    report = bank_quality.build_bank_review(config, bank)
    assert report["sampling"] == {
        "method": "round-robin train/dev, seeded QA hash, per-article cap",
        "max_examples": 12,
        "max_per_document": 2,
        "seed": "review-test",
    }


def test_topical_rubric_is_snapshotted_without_losing_development_scope(tmp_path):
    config, _, _, bank = frozen_bank(tmp_path)
    original = bank_quality.build_bank_review(config, bank)
    report = bank_quality.build_bank_review(config, bank, rubric_path=RELEVANCE_RUBRIC)
    packet = read_json(Path(report["output"]) / "packet.json")
    rubric = read_json(RELEVANCE_RUBRIC)
    assert report["identity"] != original["identity"]
    assert packet["title"] == "Topical relevance review"
    assert packet["scope"].startswith(rubric["purpose"])
    assert "test questions are excluded" in packet["scope"]
    assert "held-out test articles are excluded entirely" in packet["scope"]
    assert "useful mathematical or statistical foundations" in packet["scope"]
    assert packet["input_files"]["review_rubric_canonical_sha256"] == fingerprint(rubric)
    assert packet["rubric"]["acceptance_minimums"] == {
        "correctness_0_2": 2,
        "support_0_2": 2,
        "clarity_0_2": 2,
        "usefulness_0_2": 1,
    }
    assert "five source" not in " ".join(packet["rubric"]["review_instructions"])
    assert packet["rubric"]["review_instructions"] == rubric["review_instructions"]


@pytest.mark.parametrize("change", ["purpose", "title", "score_anchors"])
def test_invalid_custom_rubric_is_rejected(tmp_path, change):
    config, _, _, bank = frozen_bank(tmp_path)
    rubric = read_json(RELEVANCE_RUBRIC)
    rubric[change] = {} if change == "score_anchors" else ""
    path = tmp_path / "rubric.json"
    write_json(path, rubric)
    with pytest.raises(ValueError, match="rubric"):
        bank_quality.build_bank_review(config, bank, rubric_path=path)
