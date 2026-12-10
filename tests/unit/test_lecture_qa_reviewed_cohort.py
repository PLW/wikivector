"""Accepted evaluation questions require intact human provenance and no training leakage."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import bank_quality, bank_revision, reviewed_cohort
from experiments.lecture_qa.common import (
    canonical,
    file_sha256,
    fingerprint,
    read_json,
    read_jsonl,
    write_bytes,
    write_json,
)
from experiments.lecture_qa.review_import import import_browser_review
from tests.unit.test_lecture_qa_bank_revision import _revise, revision_case
from tests.unit.test_lecture_qa_review_ui import browser_judgments


def reviewed_case(tmp_path):
    case = revision_case(tmp_path)
    revision = _revise(case, exclude_unusable_sources=True)
    bank = Path(revision["output"])
    root = Path(case.config["output_dir"])
    return SimpleNamespace(
        case=case,
        bank=bank,
        root=root,
        corpus=root / "corpus/corpus.jsonl",
        training={
            "data": {
                "train_jsonl": str(bank / "train.jsonl"),
                "validation_jsonl": str(bank / "validation.jsonl"),
            }
        },
        rows=read_jsonl(bank / "dev.jsonl"),
    )


def build(case, **kwargs):
    return reviewed_cohort.build_reviewed_cohort(
        case.bank, case.training, case.corpus, case.root, **kwargs
    )


def save(case, destination, **kwargs):
    cohort = build(case, **kwargs)
    write_json(destination, cohort)
    return cohort


def test_only_explicit_accepted_heldout_rows_are_frozen_before_generation(tmp_path):
    case = reviewed_case(tmp_path)
    cohort = build(case, max_questions=2)
    decisions = {
        row["proposal_id"]: row
        for row in read_json(case.case.import_dir / "assessment.json")["decisions"]
    }
    by_id = {row["qa_id"]: row for row in case.rows}
    accepted = {
        identifier
        for identifier, decision in decisions.items()
        if decision["disposition"] == "accept"
        and identifier in by_id
        and by_id[identifier]["eval_track"] == "heldout_article"
    }
    assert len(accepted) == cohort["candidate_count"] == 3
    assert cohort["selected_count"] == len(cohort["questions"]) == 2
    assert cohort["qa_split"] == "dev"
    assert cohort["tracks"] == ["heldout_article"]
    assert {row["qa_id"] for row in cohort["questions"]} <= accepted
    assert set(by_id) - accepted, "The fixture must include unreviewed/known-source dev examples"
    assert [row["qa_id"] for row in cohort["questions"]] == sorted(
        accepted, key=lambda identifier: (fingerprint([3407, identifier]), identifier)
    )[:2]
    for selected in cohort["questions"]:
        assert selected["row_sha256"] == fingerprint(by_id[selected["qa_id"]])
        assert selected["review_import_identity"] == case.case.imported["identity"]
    assert build(case, max_questions=2) == cohort
    assert "SECRET_TEST_REFERENCE" not in str(cohort)


def test_cohort_revalidates_original_evidence_and_current_evaluation_rows(tmp_path):
    case = reviewed_case(tmp_path)
    path = tmp_path / "cohort.json"
    cohort = save(case, path)
    assert (
        reviewed_cohort.validate_reviewed_cohort(
            path, bank=case.bank, training=case.training, evaluation_rows=case.rows
        )
        == cohort
    )
    changed = copy.deepcopy(case.rows)
    selected = cohort["questions"][0]["qa_id"]
    next(row for row in changed if row["qa_id"] == selected)["answer"] += " Altered reference."
    with pytest.raises(ValueError, match="current evaluation row"):
        reviewed_cohort.validate_reviewed_cohort(
            path, bank=case.bank, training=case.training, evaluation_rows=changed
        )


def test_rehashed_manifest_cannot_promote_an_unreviewed_question(tmp_path):
    case = reviewed_case(tmp_path)
    path = tmp_path / "cohort.json"
    cohort = build(case)
    reviewed_ids = {
        row["proposal_id"]
        for row in read_json(case.case.import_dir / "assessment.json")["decisions"]
    }
    unreviewed = next(
        row
        for row in case.rows
        if row["qa_id"] not in reviewed_ids and row["eval_track"] == "heldout_article"
    )
    cohort["questions"][0].update(qa_id=unreviewed["qa_id"], row_sha256=fingerprint(unreviewed))
    cohort["identity"] = fingerprint(
        {key: value for key, value in cohort.items() if key != "identity"}
    )
    write_json(path, cohort)
    with pytest.raises(ValueError, match="recomputed human acceptance"):
        reviewed_cohort.validate_reviewed_cohort(
            path, bank=case.bank, training=case.training, evaluation_rows=case.rows
        )


def test_unreviewed_bank_has_no_accepted_fallback(tmp_path):
    case = reviewed_case(tmp_path)
    training = {
        "data": {
            "train_jsonl": str(case.case.bank / "train.jsonl"),
            "validation_jsonl": str(case.case.bank / "validation.jsonl"),
        }
    }
    with pytest.raises(ValueError, match="No explicitly accepted.*unreviewed examples"):
        reviewed_cohort.build_reviewed_cohort(case.case.bank, training, case.corpus, case.root)


@pytest.mark.parametrize("name", ["review-assessment.json", "review-judgments.json"])
def test_altered_human_evidence_is_rejected(tmp_path, name):
    case = reviewed_case(tmp_path)
    path = case.bank / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="provenance checksum"):
        build(case)


@pytest.mark.parametrize("name", ["corpus", "train", "validation", "dev"])
def test_changed_frozen_inputs_are_rejected(tmp_path, name):
    case = reviewed_case(tmp_path)
    path = case.corpus if name == "corpus" else case.bank / f"{name}.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        build(case)


def test_training_files_must_match_the_bank_used_by_acceptance(tmp_path):
    case = reviewed_case(tmp_path)
    different = tmp_path / "different-training.jsonl"
    different.write_bytes((case.bank / "train.jsonl").read_bytes() + b"\n")
    case.training["data"]["train_jsonl"] = str(different)
    with pytest.raises(ValueError, match="Training train file differs"):
        build(case)


def test_rehashed_split_tampering_is_rejected(tmp_path):
    case = reviewed_case(tmp_path)
    altered = copy.deepcopy(case.rows)
    altered[0]["qa_split"] = "train"
    write_bytes(case.bank / "dev.jsonl", b"".join(canonical(row) for row in altered), replace=True)
    manifest = read_json(case.bank / "manifest.json")
    manifest["files"]["dev"] = file_sha256(case.bank / "dev.jsonl")
    write_json(case.bank / "manifest.json", manifest, replace=True)
    with pytest.raises(ValueError, match="inconsistent split"):
        build(case)


def test_edited_accepted_reference_cannot_reuse_the_old_human_decision(tmp_path):
    case = reviewed_case(tmp_path)
    selected = build(case)["questions"][0]["qa_id"]
    altered = copy.deepcopy(case.rows)
    next(row for row in altered if row["qa_id"] == selected)["answer"] += " Changed answer."
    validation = [row for row in altered if row["source_partition"] == "dev"]
    manifest = read_json(case.bank / "manifest.json")
    for split, rows in (("dev", altered), ("validation", validation)):
        write_bytes(
            case.bank / f"{split}.jsonl", b"".join(canonical(row) for row in rows), replace=True
        )
        manifest["files"][split] = file_sha256(case.bank / f"{split}.jsonl")
    write_json(case.bank / "manifest.json", manifest, replace=True)
    with pytest.raises(ValueError, match="Reviewed QA content differs"):
        build(case)


def test_new_rejection_and_portable_ancestry_override_old_acceptance(tmp_path):
    case = reviewed_case(tmp_path)
    first = build(case)
    selected_ids = [row["qa_id"] for row in first["questions"]]
    packet_report = bank_quality.build_bank_review(
        case.case.config,
        case.bank,
        selected_qa_ids=selected_ids,
        max_examples=len(selected_ids),
    )
    packet_dir = Path(packet_report["output"])
    packet = read_json(packet_dir / "packet.json")
    judgments = browser_judgments(packet, accept=True)
    judgments["qa"][0].update(disposition="reject", notes="Reassessment found a factual error.")
    rejected_id = judgments["qa"][0]["proposal_id"]
    judgment_path = tmp_path / "second-judgments.json"
    write_json(judgment_path, judgments)
    imported = import_browser_review(packet_dir, judgment_path, output=tmp_path / "second-import")
    revision = bank_revision.revise_bank(
        case.case.config,
        case.bank,
        packet_dir,
        Path(imported["output"]),
        exclude_unusable_sources=True,
    )
    old_bank = case.bank
    case.bank = Path(revision["output"])
    for split in ("train", "validation"):
        case.training["data"][f"{split}_jsonl"] = str(case.bank / f"{split}.jsonl")
    shutil.rmtree(old_bank)
    cohort = build(case)
    assert cohort["candidate_count"] == first["candidate_count"] - 1
    assert rejected_id not in {row["qa_id"] for row in cohort["questions"]}
    assert len(cohort["review_evidence"]) == 2
    assert all(
        question["review_import_identity"] == imported["identity"]
        for question in cohort["questions"]
    )


@pytest.mark.parametrize("settings", [{"max_questions": 0}, {"max_questions": True}, {"seed": -1}])
def test_sampling_settings_are_explicit_valid_values(tmp_path, settings):
    case = reviewed_case(tmp_path)
    with pytest.raises(ValueError, match="positive integer|nonnegative integer"):
        build(case, **settings)
