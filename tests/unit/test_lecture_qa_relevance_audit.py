"""Saved-data topical audits preserve provenance and the final test boundary."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from experiments.lecture_qa import __main__ as cli
from experiments.lecture_qa import bank_revision, relevance_audit, screened_source
from experiments.lecture_qa.common import file_sha256, read_json, read_jsonl, write_json
from experiments.lecture_qa.data import canonical_json, validate_qa
from experiments.lecture_qa.review_findings import summarize_findings
from experiments.lecture_qa.review_import import import_browser_review
from tests.unit.test_lecture_qa_bank_revision import _publish_rows, _snapshot, revision_case
from tests.unit.test_lecture_qa_full_screened_source import full_config
from tests.unit.test_lecture_qa_review_ui import browser_judgments
from tests.unit.test_lecture_qa_screened_source import paragraph, screened_archive


def revised(tmp_path):
    case = revision_case(tmp_path, backup=False)
    result = bank_revision.revise_bank(
        case.config, case.bank, case.packet_dir, case.import_dir, orphan_policy="exclude"
    )
    return case, Path(result["output"])


def archived(tmp_path):
    _, archive, config = screened_archive(tmp_path, [paragraph(number) for number in range(12)])
    config = full_config(config, maximum=8, minimum_documents=8, pool=10)
    config["qa"] = {"seed": "test"}
    prepared = screened_source.prepare_screened(config, archive)
    passages = read_jsonl(prepared["corpus"])
    rows = []
    for number, passage in enumerate(passages):
        for example in range(3):
            raw = {
                "question": f"How are useful numerical representations learned in example {number}-{example}?",
                "answer": "The vector model learns numerical representations from examples.",
                "evidence_quotes": [passage["text"][:80]],
                "category": "explanation",
            }
            rows.append({**validate_qa(raw, passage, **config["qa"]), "category": "explanation"})
    bank = Path(config["output_dir"]) / "qa-banks" / "archive-bank"
    _publish_rows(
        bank,
        rows,
        {
            "identity": "archive-bank",
            "generation_identity": "archive-generation",
            "generation_complete": False,
            "corpus_sha256": file_sha256(prepared["corpus"]),
        },
    )
    return config, bank, archive


def reseal_corpus(config, bank, edit):
    path = Path(config["output_dir"]) / "corpus/manifest.json"
    manifest = read_json(path)
    edit(manifest)
    manifest["corpus_id"] = hashlib.sha256(
        canonical_json({key: value for key, value in manifest.items() if key != "corpus_id"})
    ).hexdigest()
    write_json(path, manifest, replace=True)


def test_reviewed_bank_audit_is_offline_complete_for_dev_and_hides_test_content(
    tmp_path, monkeypatch
):
    case, bank = revised(tmp_path)
    before = _snapshot(bank)
    original = Path.read_bytes
    source_scorer, qa_scorer = relevance_audit.assess_passage, relevance_audit.assess_example
    corpus = read_jsonl(Path(case.config["output_dir"]) / "corpus/corpus.jsonl")
    hidden_titles = {row["title"] for row in corpus if row["source_partition"] == "test"}

    def guarded_read(path):
        assert path.name not in {"all.jsonl", "test.jsonl"}, "Audit must not read final-test QA"
        return original(path)

    def guarded_source(policy, *, title, text):
        assert title not in hidden_titles
        return source_scorer(policy, title=title, text=text)

    def guarded_qa(policy, **kwargs):
        assert kwargs["title"] not in hidden_titles
        return qa_scorer(policy, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    monkeypatch.setattr(relevance_audit, "assess_passage", guarded_source)
    monkeypatch.setattr(relevance_audit, "assess_example", guarded_qa)
    result = relevance_audit.audit_relevance(case.config, bank, max_examples=10)
    directory = Path(result["output"])
    assert result["bank_filtering_applied"] is False and result["human_reviewed"] is False
    assert result["counts"]["test_questions_audited"] == 0
    assert result["counts"]["train_dev_passages_without_retained_train_dev_qa"] > 0
    assert result["counts"]["audited_train_dev_passages"] == sum(
        row["source_partition"] != "test" for row in corpus
    )
    for path in directory.rglob("*"):
        if path.is_file():
            assert "SECRET_TEST_REFERENCE" not in path.read_text()
    packet = read_json(directory / "review/packet.json")
    assert packet["title"] == "Topical relevance review"
    assert result["sampling"]["previous_review_qa_overlap"] == 0
    assert result["sampling"]["previous_review_document_overlap"] == 0
    assert max(Counter(row["raw"]["document_id"] for row in packet["proposals"]).values()) <= 2
    assert (directory / "review/review.html").is_file()
    assert relevance_audit.audit_relevance(case.config, bank, max_examples=10) == result
    for name, data in before.items():
        assert original(bank / name) == data
    # Machine priorities never become human judgments. The same browser/import
    # workflow produces explicit decisions against the revised bank.
    judgments = tmp_path / "judgments.json"
    write_json(judgments, browser_judgments(packet, accept=True))
    imported = import_browser_review(directory / "review", judgments)
    findings = summarize_findings(directory / "review", Path(imported["output"]))
    assert findings["bank_identity"] == result["bank_identity"]
    assert findings["counts"]["accepted"] == 10


def test_archive_matches_are_verified_by_saved_offset_and_survive_host_relocation(tmp_path):
    config, bank, archive = archived(tmp_path)
    first = relevance_audit.audit_relevance(config, bank, screened_root=archive, max_examples=8)
    sources = read_jsonl(Path(first["output"]) / "passages.jsonl")
    assert sources
    for source in sources:
        evidence = source["original_screening"]
        assert evidence["status"] == "selected_candidate_row_verified"
        assert evidence["matched_rule_ids"] == ["vectors"]
        assert evidence["matches"]
    relocated = tmp_path / "host-archive"
    shutil.copytree(archive, relocated)
    second = relevance_audit.audit_relevance(config, bank, screened_root=relocated, max_examples=8)
    assert second == first


@pytest.mark.parametrize("damage", ["row", "escape", "offset", "revision", "policy", "limit"])
def test_bad_archived_evidence_fails_before_publication(tmp_path, damage):
    config, bank, archive = archived(tmp_path)
    metadata = read_json(Path(config["output_dir"]) / "corpus/manifest.json")["source_metadata"]
    trace = metadata["excerpt_provenance"][0]
    path = archive / trace["candidate_artifact"]["path"]
    if damage == "row":
        raw = bytearray(path.read_bytes())
        raw[trace["candidate_row_offset"]] ^= 1
        path.unlink()
        path.write_bytes(raw)
    elif damage == "policy":
        policy_path = archive / "screening-policy.json"
        policy_path.unlink()
        policy_path.write_text("{}")
    elif damage == "limit":
        config["relevance_audit"] = {"max_candidate_row_bytes": 10}
    else:
        field, value = {
            "escape": ("candidate_artifact", {**trace["candidate_artifact"], "path": "../outside"}),
            "offset": ("candidate_row_offset", True),
            "revision": ("revision_id", "wrong-revision"),
        }[damage]
        reseal_corpus(
            config,
            bank,
            lambda m: m["source_metadata"]["excerpt_provenance"][0].update({field: value}),
        )
    output = tmp_path / "audit"
    with pytest.raises(ValueError):
        relevance_audit.audit_relevance(config, bank, screened_root=archive, output=output)
    assert not output.exists()


@pytest.mark.parametrize("damage", ["train", "corpus_manifest", "prior_review"])
def test_frozen_input_corruption_fails_before_publication(tmp_path, damage):
    case, bank = revised(tmp_path)
    if damage == "train":
        path = bank / "train.jsonl"
    elif damage == "corpus_manifest":
        path = Path(case.config["output_dir"]) / "corpus/manifest.json"
    else:
        path = bank / "review-assessment.json"
    if damage == "corpus_manifest":
        manifest = read_json(path)
        manifest["source_scope"] = "changed provenance"
        write_json(path, manifest, replace=True)
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    output = tmp_path / "audit"
    with pytest.raises(ValueError):
        relevance_audit.audit_relevance(case.config, bank, output=output)
    assert not output.exists()


def test_source_mutation_during_scoring_and_bad_ui_leave_no_partial_audit(tmp_path, monkeypatch):
    case, bank = revised(tmp_path)
    path = bank / "train.jsonl"
    before = path.read_bytes()
    original = relevance_audit.assess_passage

    def mutate(policy, **kwargs):
        path.write_bytes(before + b"\n")
        return original(policy, **kwargs)

    monkeypatch.setattr(relevance_audit, "assess_passage", mutate)
    output = tmp_path / "audit"
    with pytest.raises(ValueError):
        relevance_audit.audit_relevance(case.config, bank, output=output)
    assert not output.exists()
    path.write_bytes(before)
    monkeypatch.setattr(relevance_audit, "assess_passage", original)

    def broken(*args, **kwargs):
        raise ValueError("UI construction failed")

    monkeypatch.setattr(relevance_audit, "render_review_ui", broken)
    with pytest.raises(ValueError, match="UI construction"):
        relevance_audit.audit_relevance(case.config, bank, output=output)
    assert not output.exists()


def test_conflicting_output_preserved_and_protected_paths_refused(tmp_path):
    case, bank = revised(tmp_path)
    output = tmp_path / "audit"
    output.mkdir()
    (output / "index.html").write_text("existing user work")
    with pytest.raises(ValueError):
        relevance_audit.audit_relevance(case.config, bank, output=output)
    assert (output / "index.html").read_text() == "existing user work"
    for protected in (bank, bank / "audit", Path(case.config["output_dir"])):
        with pytest.raises(ValueError, match="separate"):
            relevance_audit.audit_relevance(case.config, bank, output=protected)


def test_cli_resolves_revised_bank_report_and_samples_deterministically(tmp_path, capsys):
    case, bank = revised(tmp_path)
    config_path = tmp_path / "config.json"
    report_path = tmp_path / "revised.json"
    write_json(config_path, case.config)
    write_json(report_path, {"output": str(bank)})
    assert (
        cli.main(
            [
                "relevance-audit",
                "--config",
                str(config_path),
                "--bank-report",
                str(report_path),
                "--max-examples",
                "8",
                "--seed",
                "new-relevance-sample",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["operation"] == "audit-qa-relevance"
    assert report["sampling"]["selected_examples"] == 8
    assert report["settings"]["seed"] == "new-relevance-sample"
