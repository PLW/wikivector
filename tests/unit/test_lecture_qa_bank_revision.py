"""Reviewed exclusions create a new bank without silently changing evaluation scope."""

from __future__ import annotations

import copy
import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import __main__ as cli
from experiments.lecture_qa import (
    bank_quality,
    bank_revision,
    evaluate,
    generation_review,
    review_findings,
)
from experiments.lecture_qa.common import (
    canonical,
    file_sha256,
    fingerprint,
    read_json,
    read_jsonl,
    write_bytes,
    write_json,
)
from experiments.lecture_qa.data import validate_qa
from experiments.lecture_qa.review_import import import_browser_review
from tests.unit.test_lecture_qa_bank_quality import frozen_bank
from tests.unit.test_lecture_qa_generate import raw_qa
from tests.unit.test_lecture_qa_review_ui import browser_judgments


def _snapshot(directory):
    return {
        path.relative_to(directory): path.read_bytes()
        for path in Path(directory).rglob("*")
        if path.is_file()
    }


def _publish_rows(bank, rows, manifest):
    rows = sorted(rows, key=lambda row: row["qa_id"])
    payloads = {"all": rows, "rejected": []}
    payloads.update(
        {
            split: [row for row in rows if row["qa_split"] == split]
            for split in ("train", "dev", "test")
        }
    )
    payloads["validation"] = [
        row for row in rows if row["qa_split"] == "dev" and row["source_partition"] == "dev"
    ]
    for name, values in payloads.items():
        write_bytes(
            bank / f"{name}.jsonl", b"".join(canonical(row) for row in values), replace=True
        )
    manifest.update(
        output=str(bank),
        rows=len(rows),
        splits=dict(Counter(row["qa_split"] for row in rows)),
        validation_rows=len(payloads["validation"]),
        rejected_examples=0,
        eval_tracks=dict(Counter(row["eval_track"] for row in payloads["test"])),
        eval_tracks_by_split={
            split: dict(Counter(row["eval_track"] for row in payloads[split]))
            for split in ("dev", "test")
        },
        files={name: file_sha256(bank / f"{name}.jsonl") for name in payloads},
    )
    write_json(bank / "manifest.json", manifest, replace=True)
    return rows


def revision_case(tmp_path, *, backup=True, pending=False, user_audit=False, source_issue=False):
    """Extend the shared bank fixture into a complete, internally consistent publication."""
    config, passages, rows, bank = frozen_bank(tmp_path, complete=False)
    if backup:
        for passage in passages:
            if passage["source_partition"] == "train":
                raw = raw_qa(passage, "train", label=f"backup-{passage['passage_id']}")
                rows.append(
                    bank_quality.apply_quality(
                        raw,
                        validate_qa(raw, passage, **config["qa"]),
                        bank_quality.quality_policy(config),
                    )
                )
    rows = _publish_rows(bank, rows, read_json(bank / "manifest.json"))
    if user_audit:
        config["data_review"]["max_examples"] = 50
    review = bank_quality.build_bank_review(config, bank)
    packet_dir = Path(review["output"])
    packet = read_json(packet_dir / "packet.json")
    document = browser_judgments(packet, accept=True)
    proposals = {row["proposal_id"]: row for row in packet["proposals"]}
    judgments = {row["proposal_id"]: row for row in document["qa"]}
    rejected = next(row for row in packet["proposals"] if row["raw"]["qa_split"] == "train")
    edited = next(row for row in packet["proposals"] if row["raw"]["source_partition"] == "dev")
    rejected_ids = {rejected["proposal_id"]}
    edited_ids = {edited["proposal_id"]}
    if user_audit:
        assert len(document["qa"]) == 50
        rejected_ids = {row["proposal_id"] for row in document["qa"][:12]}
        edited_ids = {document["qa"][12]["proposal_id"]}
    for identifier in rejected_ids:
        judgments[identifier].update(
            disposition="reject", correctness_0_2="0", notes="Unsupported assertion in the answer."
        )
    for identifier in edited_ids:
        judgments[identifier].update(
            disposition="edit", clarity_0_2="1", notes="Clarify the unstated condition."
        )
    if source_issue:
        judgments[rejected["proposal_id"]]["source_issue"] = "yes"
    if pending:
        next(row for row in document["qa"] if row["disposition"] == "accept")["disposition"] = ""
    judgments_path = tmp_path / "review-judgments.json"
    write_json(judgments_path, document)
    imported = import_browser_review(packet_dir, judgments_path, output=tmp_path / "imported")
    return SimpleNamespace(
        config=config,
        rows=rows,
        bank=bank,
        packet_dir=packet_dir,
        packet=packet,
        import_dir=Path(imported["output"]),
        imported=imported,
        document=document,
        proposals=proposals,
        rejected_ids=rejected_ids,
        edited_ids=edited_ids,
        excluded_ids=rejected_ids | edited_ids,
    )


def _revise(case, **kwargs):
    return bank_revision.revise_bank(
        case.config, case.bank, case.packet_dir, case.import_dir, **kwargs
    )


def test_revision_removes_only_reviewed_edits_and_rejections_and_preserves_parent(tmp_path):
    case = revision_case(tmp_path)
    parent_before = _snapshot(case.bank)
    imported_before = _snapshot(case.import_dir)
    result = _revise(case)
    output = Path(result["output"])
    retained = read_jsonl(output / "all.jsonl")
    expected = [row for row in case.rows if row["qa_id"] not in case.excluded_ids]
    assert retained == expected
    assert result["published"] is True and result["ready"] is True
    assert result["fresh_audit_recommended"] is True
    assert result["identity"] != case.packet["bank_identity"]
    assert result["excluded_qa_ids"] == sorted(case.excluded_ids)
    assert result["exclusions"]["reviewed"] == 2
    assert result["exclusions"]["reviewed_by_disposition"] == {"edit": 1, "reject": 1}
    assert result["exclusions"]["reviewed_by_split"] == {"train": 1, "dev": 1}
    assert result["review_counts"] == case.imported["counts"]
    assert result["retained_unreviewed_examples"] > 0
    assert _snapshot(case.bank) == parent_before
    assert _snapshot(case.import_dir) == imported_before
    assert (output / "test.jsonl").read_bytes() == (case.bank / "test.jsonl").read_bytes()
    manifest = read_json(output / "manifest.json")
    assert manifest["rows"] == len(expected)
    assert manifest["splits"] == dict(Counter(row["qa_split"] for row in expected))
    assert manifest["generation_complete"] is False
    validation = [
        row for row in expected if row["qa_split"] == "dev" and row["source_partition"] == "dev"
    ]
    assert read_jsonl(output / "validation.jsonl") == validation
    assert manifest["validation_rows"] == len(validation)
    for name in ("all", "train", "dev", "test", "validation", "rejected"):
        assert file_sha256(output / f"{name}.jsonl") == manifest["files"][name]


@pytest.mark.parametrize("backup,orphan_policy", [(True, "error"), (False, "exclude")])
def test_revised_bank_binds_and_satisfies_evaluation_contracts(tmp_path, backup, orphan_policy):
    case = revision_case(tmp_path, backup=backup)
    result = _revise(case, orphan_policy=orphan_policy)
    bank = Path(result["output"])
    template = Path(__file__).parents[2] / "configs/lecture-qa-training-v1.json"
    bound = cli.bind_data(case.config, template, bank)
    training = read_json(bound["training_config"])
    for split in ("dev", "test"):
        train_rows, evaluation_rows = evaluate._frozen_rows(bank, training, split)
        assert train_rows and evaluation_rows
        assert not case.excluded_ids & {row["qa_id"] for row in train_rows + evaluation_rows}
    review = bank_quality.build_bank_review(case.config, bank)
    assert review["bank_identity"] == result["identity"]
    assert review["counts"]["test_examples_in_packet"] == 0


def test_orphan_default_dry_run_reports_coverage_without_writing_or_exposing_test_text(tmp_path):
    case = revision_case(tmp_path, backup=False)
    before = _snapshot(tmp_path)
    result = _revise(case, dry_run=True)
    assert result["dry_run"] is True
    assert result["published"] is False and result["ready"] is False
    assert result["blockers"]
    assert result["exclusions"]["orphaned_known_source"] == {"dev": 1, "test": 1}
    assert len(result["orphaned_known_source_ids"]["dev"]) == 1
    assert len(result["orphaned_known_source_ids"]["test"]) == 1
    assert "SECRET_TEST_REFERENCE" not in json.dumps(result)
    assert _snapshot(tmp_path) == before
    assert not Path(result["output"]).exists()


def test_orphan_default_refuses_publication_without_partial_files(tmp_path):
    case = revision_case(tmp_path, backup=False)
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="known.source|orphan"):
        _revise(case, output=tmp_path / "blocked-publication")
    assert _snapshot(tmp_path) == before
    assert not (tmp_path / "blocked-publication").exists()


def test_explicit_orphan_exclusion_preserves_heldout_cohort_and_records_scope_change(tmp_path):
    case = revision_case(tmp_path, backup=False)
    before = _snapshot(case.bank)
    result = _revise(case, orphan_policy="exclude")
    after = read_jsonl(Path(result["output"]) / "all.jsonl")
    orphan_ids = set().union(*map(set, result["orphaned_known_source_ids"].values()))
    assert len(orphan_ids) == 2
    assert after == [row for row in case.rows if row["qa_id"] not in case.excluded_ids | orphan_ids]
    assert [
        row for row in after if row["eval_track"] == "heldout_article" and row["qa_split"] == "test"
    ] == [
        row
        for row in case.rows
        if row["eval_track"] == "heldout_article" and row["qa_split"] == "test"
    ]
    assert "SECRET_TEST_REFERENCE" not in json.dumps(result)
    assert result["exclusions"]["orphaned_known_source"] == {"dev": 1, "test": 1}
    assert _snapshot(case.bank) == before


def test_successful_dry_run_is_read_only_and_matches_later_revision_identity(tmp_path):
    case = revision_case(tmp_path)
    before = _snapshot(tmp_path)
    preview = _revise(case, dry_run=True)
    assert preview["ready"] is True and preview["published"] is False
    assert _snapshot(tmp_path) == before
    published = _revise(case)
    assert published["identity"] == preview["identity"]
    assert published["splits"] == preview["splits"]


def test_publication_is_idempotent_and_conflicting_output_is_preserved(tmp_path):
    case = revision_case(tmp_path)
    result = _revise(case)
    before = _snapshot(Path(result["output"]))
    assert _revise(case) == result
    assert _snapshot(Path(result["output"])) == before
    destination = tmp_path / "occupied"
    destination.mkdir()
    (destination / "manifest.json").write_text("a different artifact", encoding="utf-8")
    with pytest.raises(ValueError, match="different|conflict|exist|output"):
        _revise(case, output=destination)
    assert (destination / "manifest.json").read_text() == "a different artifact"


@pytest.mark.parametrize("name", ["judgments.json", "sources.csv", "qa.csv", "assessment.json"])
def test_import_artifact_tampering_prevents_findings_and_revision(tmp_path, name):
    case = revision_case(tmp_path)
    path = case.import_dir / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        review_findings.verify_import(case.packet_dir, case.import_dir)
    with pytest.raises(ValueError):
        _revise(case)


def test_rehashed_assessment_and_manifest_cannot_forge_review_decisions(tmp_path):
    case = revision_case(tmp_path)
    assessment_path = case.import_dir / "assessment.json"
    assessment = read_json(assessment_path)
    assessment["decisions"][0]["notes"] = "Forged after the browser export."
    write_json(assessment_path, assessment, replace=True)
    manifest = read_json(case.import_dir / "manifest.json")
    manifest["files"]["assessment.json"] = file_sha256(assessment_path)
    write_json(case.import_dir / "manifest.json", manifest, replace=True)
    with pytest.raises(ValueError, match="assessment|recomput|judgment|differ"):
        review_findings.verify_import(case.packet_dir, case.import_dir)


def test_incomplete_review_is_describable_but_cannot_revise_bank(tmp_path):
    case = revision_case(tmp_path, pending=True)
    findings = review_findings.summarize_findings(case.packet_dir, case.import_dir)
    assert findings["review_complete"] is False
    assert findings["counts"]["proposals_pending_review"] == 1
    with pytest.raises(ValueError, match="(?i)complete|pending|unfinished"):
        _revise(case)


def test_packet_is_bound_to_exact_parent_bank_and_manifest(tmp_path):
    case = revision_case(tmp_path)
    manifest = read_json(case.bank / "manifest.json")
    manifest["identity"] = "a-different-bank"
    write_json(case.bank / "manifest.json", manifest, replace=True)
    with pytest.raises(ValueError, match="bank|identity|manifest"):
        _revise(case)


@pytest.mark.parametrize("name", ["all", "train", "validation", "test", "rejected"])
def test_parent_artifact_tampering_is_rejected(tmp_path, name):
    case = revision_case(tmp_path)
    path = case.bank / f"{name}.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash|checksum|frozen|manifest|differ"):
        _revise(case)


def test_findings_keep_original_audit_denominator_and_expose_only_reviewed_content(tmp_path):
    case = revision_case(tmp_path, user_audit=True)
    packet, judgments, assessment, manifest = review_findings.verify_import(
        case.packet_dir, case.import_dir
    )
    assert packet == case.packet and judgments == case.document
    assert assessment["counts"] == manifest["counts"] == case.imported["counts"]
    before = _snapshot(tmp_path)
    result = review_findings.summarize_findings(case.packet_dir, case.import_dir)
    assert result["counts"]["proposals_total"] == 50
    assert result["counts"]["accepted"] == 37
    assert result["counts"]["edit"] == 1
    assert result["counts"]["rejected"] == 12
    assert len(result["examples_needing_attention"]) == 13
    assert sum(row["proposals_total"] for row in result["counts_by_split"].values()) == 50
    assert "SECRET_TEST_REFERENCE" not in json.dumps(result)
    assert result["training_exported"] is False
    assert _snapshot(tmp_path) == before


def test_source_issue_findings_do_not_silently_remove_unreviewed_sibling_questions(tmp_path):
    case = revision_case(tmp_path, source_issue=True)
    result = review_findings.summarize_findings(case.packet_dir, case.import_dir)
    assert result["issue_flag_yes_counts"]["source_issue"] == 1
    source_id = case.proposals[next(iter(case.rejected_ids))]["source_id"]
    assert source_id in {row["source_id"] for row in result["sources_needing_attention"]}
    revised = _revise(case)
    retained_ids = {row["qa_id"] for row in read_jsonl(Path(revised["output"]) / "train.jsonl")}
    sibling_ids = {
        row["qa_id"]
        for row in case.rows
        if row["qa_split"] == "train"
        and source_id in row["source_ids"]
        and row["qa_id"] not in case.excluded_ids
    }
    assert sibling_ids and sibling_ids <= retained_ids
    reviewed_ids = {row["proposal_id"] for row in case.packet["proposals"]}
    unreviewed_siblings = sibling_ids - reviewed_ids
    assert unreviewed_siblings and unreviewed_siblings <= set(
        revised["flagged_source_unreviewed_siblings"]
    )
    assert revised["source_filtering_applied"] is False


def test_unsupported_orphan_policy_is_rejected(tmp_path):
    case = revision_case(tmp_path)
    with pytest.raises(ValueError, match="orphan|policy"):
        _revise(case, orphan_policy="silently-relabel")


def test_findings_cli_uses_saved_import_report_without_teacher_config(
    tmp_path, monkeypatch, capsys
):
    case = revision_case(tmp_path)
    report_path = tmp_path / "import-report.json"
    write_json(report_path, case.imported)
    monkeypatch.setattr(
        cli,
        "experiment_config",
        lambda *_: pytest.fail("Read-only review findings loaded a teacher configuration"),
    )
    assert (
        cli.main(
            [
                "review-findings",
                "--packet-dir",
                str(case.packet_dir),
                "--review-import-report",
                str(report_path),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["counts"] == case.imported["counts"]
    assert len(result["examples_needing_attention"]) == 2


def test_blocked_revision_cli_returns_one_with_read_only_json_plan(tmp_path, capsys):
    case = revision_case(tmp_path, backup=False)
    config_path = tmp_path / "configuration.json"
    bank_report_path, import_report_path = (
        tmp_path / "bank-report.json",
        tmp_path / "import-report.json",
    )
    write_json(config_path, case.config)
    write_json(bank_report_path, read_json(case.bank / "manifest.json"))
    write_json(import_report_path, case.imported)
    before = _snapshot(tmp_path)
    assert (
        cli.main(
            [
                "revise-bank",
                "--config",
                str(config_path),
                "--bank-report",
                str(bank_report_path),
                "--packet-dir",
                str(case.packet_dir),
                "--review-import-report",
                str(import_report_path),
                "--dry-run",
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["ready"] is False and result["published"] is False
    assert result["exclusions"]["orphaned_known_source"] == {"dev": 1, "test": 1}
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "change", ["wrong-operation", "empty-output", "wrong-identity", "not-object"]
)
def test_import_report_resolver_rejects_malformed_or_mismatched_reports(tmp_path, change):
    case = revision_case(tmp_path)
    report = dict(case.imported)
    if change == "wrong-operation":
        report["operation"] = "freeze-qa-bank"
    elif change == "empty-output":
        report["output"] = ""
    elif change == "wrong-identity":
        report["identity"] = "wrong-import"
    else:
        report = []
    path = tmp_path / "bad-import-report.json"
    write_json(path, report)
    with pytest.raises(ValueError):
        cli.review_import_directory(None, path)


def test_data_review_cli_accepts_a_fresh_seed_without_replacing_original_packet(tmp_path, capsys):
    case = revision_case(tmp_path)
    before = _snapshot(case.packet_dir)
    config_path = tmp_path / "review-config.json"
    write_json(config_path, case.config)
    assert (
        cli.main(
            [
                "data-review",
                "--config",
                str(config_path),
                "--qa-bank",
                str(case.bank),
                "--seed",
                "second-audit-seed",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    packet = read_json(Path(result["output"]) / "packet.json")
    assert packet["sampling"]["seed"] == "second-audit-seed"
    assert packet["identity"] != case.packet["identity"]
    assert {row["proposal_id"] for row in packet["proposals"]} != {
        row["proposal_id"] for row in case.packet["proposals"]
    }
    assert packet["counts"]["test_examples_in_packet"] == 0
    assert _snapshot(case.packet_dir) == before


def _rehashed_packet_import(tmp_path, packet, document):
    """Build a self-consistent review publication to exercise bank-level cross-checks."""
    packet["identity"] = fingerprint(
        {key: value for key, value in packet.items() if key != "identity"}
    )
    packet_dir = tmp_path / "rehashed-packet"
    write_json(packet_dir / "packet.json", packet)
    write_json(packet_dir / "rubric.json", packet["rubric"])
    write_bytes(packet_dir / "index.html", generation_review._html(packet).encode())
    write_json(
        packet_dir / "manifest.json",
        {
            "identity": packet["identity"],
            "files": {
                name: file_sha256(packet_dir / name)
                for name in ("packet.json", "rubric.json", "index.html")
            },
        },
    )
    document["packet_identity"] = packet["identity"]
    judgments_path = tmp_path / "rehashed-judgments.json"
    write_json(judgments_path, document)
    imported = import_browser_review(
        packet_dir, judgments_path, output=tmp_path / "rehashed-import"
    )
    return packet_dir, Path(imported["output"])


def test_revision_refuses_custom_dispositions_in_an_otherwise_complete_review(tmp_path):
    case = revision_case(tmp_path)
    packet, document = copy.deepcopy(case.packet), copy.deepcopy(case.document)
    packet["rubric"]["dispositions"].append("hold")
    next(row for row in document["qa"] if row["disposition"] == "accept")["disposition"] = "hold"
    packet_dir, import_dir = _rehashed_packet_import(tmp_path, packet, document)
    _, _, assessment, _ = review_findings.verify_import(packet_dir, import_dir)
    assert assessment["review_complete"] is True
    assert any(row["disposition"] == "hold" for row in assessment["decisions"])
    with pytest.raises(ValueError, match="accept, edit, and reject|dispositions"):
        bank_revision.revise_bank(case.config, case.bank, packet_dir, import_dir)


def test_rehashed_review_source_must_still_match_the_prepared_grounding_corpus(tmp_path):
    case = revision_case(tmp_path)
    packet, document = copy.deepcopy(case.packet), copy.deepcopy(case.document)
    packet["sources"][0]["text"] += " This extra source claim was not in the prepared corpus."
    packet_dir, import_dir = _rehashed_packet_import(tmp_path, packet, document)
    # Packet hashes, IDs, CSVs, and the imported assessment all agree; the source
    # must nevertheless match what the teacher and original frozen bank used.
    review_findings.verify_import(packet_dir, import_dir)
    with pytest.raises(ValueError, match="source content differs|prepared corpus"):
        bank_revision.revise_bank(case.config, case.bank, packet_dir, import_dir)


def _source_review(case, tmp_path, source_id, suitability="unusable"):
    document = copy.deepcopy(case.document)
    for source in document["sources"]:
        if source["source_id"] == source_id:
            source["suitability"] = suitability
    source_qa = {
        row["proposal_id"] for row in case.packet["proposals"] if row["source_id"] == source_id
    }
    for judgment in document["qa"]:
        if judgment["proposal_id"] in source_qa:
            judgment.update(
                disposition="reject", usefulness_0_2="0", notes="Off-topic source excerpt."
            )
    packet_dir, import_dir = _rehashed_packet_import(tmp_path, copy.deepcopy(case.packet), document)
    fields = vars(case).copy()
    fields.update(
        packet_dir=packet_dir,
        import_dir=import_dir,
        document=document,
        excluded_ids={
            row["proposal_id"] for row in document["qa"] if row["disposition"] in {"edit", "reject"}
        },
    )
    return SimpleNamespace(**fields)


def _review_round(case, bank, tmp_path, selected_ids):
    report = bank_quality.build_bank_review(
        case.config, bank, output=tmp_path / "packet", selected_qa_ids=selected_ids
    )
    packet_dir = Path(report["output"])
    packet = read_json(packet_dir / "packet.json")
    document = browser_judgments(packet, accept=True)
    path = tmp_path / "judgments.json"
    write_json(path, document)
    imported = import_browser_review(packet_dir, path, output=tmp_path / "import")
    return SimpleNamespace(
        config=case.config,
        rows=read_jsonl(bank / "all.jsonl"),
        bank=bank,
        packet_dir=packet_dir,
        packet=packet,
        document=document,
        import_dir=Path(imported["output"]),
        imported=imported,
        proposals={row["proposal_id"]: row for row in packet["proposals"]},
        excluded_ids=set(),
    )


def _unusable_case(tmp_path):
    case = revision_case(tmp_path)
    source_id = case.proposals[next(iter(case.rejected_ids))]["source_id"]
    return _source_review(case, tmp_path / "unusable-review", source_id), source_id


def test_source_cleanup_removes_all_dependent_qa_preserves_heldout_test_and_records_scope(tmp_path):
    case, source_id = _unusable_case(tmp_path)
    before = _snapshot(tmp_path)
    plan = _revise(case, exclude_unusable_sources=True, dry_run=True)
    assert _snapshot(tmp_path) == before
    assert plan["ready"] is True and plan["source_review_history_verified"] is True
    result = _revise(case, exclude_unusable_sources=True)
    assert result["identity"] == plan["identity"]
    source_ids = {row["qa_id"] for row in case.rows if source_id in row["source_ids"]}
    siblings = source_ids - case.excluded_ids
    assert siblings and result["source_sibling_qa_ids"] == sorted(siblings)
    assert result["exclusions"]["source_siblings"] == len(siblings)
    assert result["exclusions"]["source_siblings_by_split"]["test"] == 1
    assert result["exclusions"]["orphaned_known_source"] == {"dev": 0, "test": 0}
    assert result["test_cohort_unchanged"] is False
    assert result["current_unusable_source_ids"] == [source_id]
    assert result["inherited_unusable_source_ids"] == []
    output = Path(result["output"])
    retained = read_jsonl(output / "all.jsonl")
    assert {row["qa_id"] for row in retained} == {
        row["qa_id"] for row in case.rows if row["qa_id"] not in case.excluded_ids | source_ids
    }
    assert [row for row in retained if row["source_partition"] == "test"] == [
        row for row in case.rows if row["source_partition"] == "test"
    ]
    assert "SECRET_TEST_REFERENCE" not in json.dumps(result)
    exclusions = read_jsonl(output / "source-exclusions.jsonl")
    assert exclusions[0]["passage_id"] == source_id
    assert exclusions[0]["excluded_qa_ids"] == sorted(source_ids)
    assert result["policy"]["source_scope"] == "exact_passage_id"


def test_source_cleanup_does_not_promote_needs_context_or_source_issue_to_exclusion(tmp_path):
    case = revision_case(tmp_path, source_issue=True)
    source_id = case.proposals[next(iter(case.rejected_ids))]["source_id"]
    case = _source_review(case, tmp_path / "needs-context", source_id, "needs_context")
    result = _revise(case, exclude_unusable_sources=True, orphan_policy="exclude")
    assert result["unusable_source_ids"] == []
    assert result["exclusions"]["source_siblings"] == 0
    assert any(
        source_id in row["source_ids"] for row in read_jsonl(Path(result["output"]) / "train.jsonl")
    )


def test_source_cleanup_keeps_a_different_passage_in_the_same_article(tmp_path):
    case = revision_case(tmp_path)
    source_id = case.proposals[next(iter(case.rejected_ids))]["source_id"]
    corpus_path = Path(case.config["output_dir"]) / "corpus/corpus.jsonl"
    passages = read_jsonl(corpus_path)
    other = copy.deepcopy(next(row for row in passages if row["passage_id"] == source_id))
    other["passage_id"] = "passage:another-excerpt-of-same-article"
    passages.append(other)
    write_bytes(corpus_path, b"".join(canonical(row) for row in passages), replace=True)
    corpus_manifest = read_json(corpus_path.parent / "manifest.json")
    corpus_manifest["corpus"].update(
        sha256=file_sha256(corpus_path), size_bytes=corpus_path.stat().st_size
    )
    write_json(corpus_path.parent / "manifest.json", corpus_manifest, replace=True)
    raw = raw_qa(other, "train", label="different-source-in-same-article")
    extra = bank_quality.apply_quality(
        raw, validate_qa(raw, other, **case.config["qa"]), bank_quality.quality_policy(case.config)
    )
    manifest = read_json(case.bank / "manifest.json")
    manifest["corpus_sha256"] = file_sha256(corpus_path)
    _publish_rows(case.bank, [*case.rows, extra], manifest)
    selected = next(
        row["qa_id"]
        for row in case.rows
        if row["qa_split"] == "train" and source_id in row["source_ids"]
    )
    current = _review_round(case, case.bank, tmp_path / "different-passage", [selected])
    current = _source_review(current, tmp_path / "different-passage-unusable", source_id)
    result = _revise(current, exclude_unusable_sources=True)
    retained = read_jsonl(Path(result["output"]) / "all.jsonl")
    assert extra in retained
    assert not any(source_id in row["source_ids"] for row in retained)


def test_source_cleanup_inherits_earlier_unusable_sources_and_publishes_portable_history(tmp_path):
    case, source_id = _unusable_case(tmp_path)
    first = _revise(case)
    first_bank = Path(first["output"])
    selected = next(
        row["qa_id"]
        for row in read_jsonl(first_bank / "train.jsonl")
        if source_id not in row["source_ids"]
    )
    second = _review_round(case, first_bank, tmp_path / "second", [selected])
    result = _revise(second, exclude_unusable_sources=True)
    assert result["inherited_unusable_source_ids"] == [source_id]
    assert result["current_unusable_source_ids"] == []
    assert result["inherited_review_count"] == 1
    assert result["exclusions"]["source_siblings_from_inherited_unusable_passages"] > 0
    bank = Path(result["output"])
    assert not any(source_id in row["source_ids"] for row in read_jsonl(bank / "all.jsonl"))
    assert case.excluded_ids <= {row["qa_id"] for row in read_jsonl(bank / "rejected.jsonl")}
    third = _review_round(second, bank, tmp_path / "third", [selected])
    portable_root = tmp_path / "copied-data"
    copied_bank = portable_root / "qa-banks" / result["identity"]
    shutil.copytree(bank, copied_bank)
    shutil.copytree(Path(case.config["output_dir"]) / "corpus", portable_root / "corpus")
    third.config = {**third.config, "output_dir": str(portable_root)}
    third.bank = copied_bank
    plan = _revise(third, exclude_unusable_sources=True, dry_run=True)
    assert plan["ready"] is True
    assert plan["inherited_review_count"] == 2
    assert plan["inherited_unusable_source_ids"] == [source_id]


def test_source_cleanup_blocks_cross_review_acceptance_conflict_without_publication(tmp_path):
    case = revision_case(tmp_path)
    first = _revise(case)
    bank = Path(first["output"])
    retained = read_jsonl(bank / "all.jsonl")
    accepted_ids = {
        row["proposal_id"] for row in case.document["qa"] if row["disposition"] == "accept"
    }
    accepted = next(
        row
        for row in retained
        if row["qa_id"] in accepted_ids
        and row["qa_split"] == "train"
        and any(
            other["source_ids"] == row["source_ids"]
            and other["qa_split"] in {"train", "dev"}
            and other["qa_id"] != row["qa_id"]
            for other in retained
        )
    )
    source_id = accepted["source_ids"][0]
    sibling = next(
        row
        for row in retained
        if row["source_ids"] == accepted["source_ids"]
        and row["qa_split"] in {"train", "dev"}
        and row["qa_id"] != accepted["qa_id"]
    )
    second = _review_round(case, bank, tmp_path / "conflicting", [sibling["qa_id"]])
    second = _source_review(second, tmp_path / "conflicting-unusable", source_id)
    before = _snapshot(tmp_path)
    plan = _revise(second, exclude_unusable_sources=True, dry_run=True)
    assert plan["ready"] is False
    assert any(row["qa_id"] == accepted["qa_id"] for row in plan["source_acceptance_conflicts"])
    with pytest.raises(ValueError, match="accepted human QA|acceptance|conflict"):
        _revise(second, exclude_unusable_sources=True)
    assert _snapshot(tmp_path) == before


def test_missing_legacy_ancestor_blocks_source_cleanup_but_keeps_default_available(tmp_path):
    case, source_id = _unusable_case(tmp_path)
    first = _revise(case)
    first_bank = Path(first["output"])
    selected = next(
        row["qa_id"]
        for row in read_jsonl(first_bank / "train.jsonl")
        if source_id not in row["source_ids"]
    )
    second = _review_round(case, first_bank, tmp_path / "legacy-second", [selected])
    second_bank = Path(_revise(second)["output"])
    third = _review_round(second, second_bank, tmp_path / "legacy-third", [selected])
    first_bank.rename(tmp_path / "unavailable-ancestor")
    before = _snapshot(tmp_path)
    plan = _revise(third, exclude_unusable_sources=True, dry_run=True)
    assert plan["ready"] is False and plan["source_review_history_verified"] is False
    assert first["identity"] in " ".join(plan["blockers"])
    assert "restore" in " ".join(plan["blockers"])
    assert _snapshot(tmp_path) == before
    assert _revise(third, dry_run=True)["ready"] is True


def test_inherited_evidence_tampering_blocks_enabled_cleanup(tmp_path):
    case, source_id = _unusable_case(tmp_path)
    bank = Path(_revise(case)["output"])
    selected = next(
        row["qa_id"]
        for row in read_jsonl(bank / "train.jsonl")
        if source_id not in row["source_ids"]
    )
    second = _review_round(case, bank, tmp_path / "tampered-second", [selected])
    path = bank / "review-assessment.json"
    path.write_bytes(path.read_bytes() + b"\n")
    plan = _revise(second, exclude_unusable_sources=True, dry_run=True)
    assert plan["ready"] is False
    assert "checksum" in " ".join(plan["blockers"])


def test_explicit_default_source_option_preserves_old_identity_and_output_bytes(tmp_path):
    case = revision_case(tmp_path)
    original = _revise(case)
    before = _snapshot(Path(original["output"]))
    assert _revise(case, exclude_unusable_sources=False) == original
    assert _snapshot(Path(original["output"])) == before
    assert "exclude_unusable_sources" not in original["policy"]
    with pytest.raises(ValueError, match="boolean"):
        _revise(case, exclude_unusable_sources="yes")


def test_inherited_needs_context_stays_visible_without_source_exclusion(tmp_path):
    case = revision_case(tmp_path)
    source_id = case.proposals[next(iter(case.rejected_ids))]["source_id"]
    case = _source_review(case, tmp_path / "context-review", source_id, "needs_context")
    first_bank = Path(_revise(case)["output"])
    selected = next(
        row["qa_id"]
        for row in read_jsonl(first_bank / "train.jsonl")
        if source_id not in row["source_ids"]
    )
    second = _review_round(case, first_bank, tmp_path / "context-second", [selected])
    result = _revise(second, exclude_unusable_sources=True)
    assert result["unusable_source_ids"] == []
    assert source_id in result["inherited_flagged_source_ids"]
    assert result["inherited_flagged_source_retained_qa_ids"]
    assert set(result["inherited_flagged_source_retained_qa_ids"]) <= set(
        result["flagged_source_unreviewed_siblings"]
    )


def _semantic_audit(case, output, *, qa_scores=None, passage_scores=None):
    from tests.unit.test_lecture_qa_semantic_selection import publish_saved_audit

    return publish_saved_audit(case, output, qa_scores=qa_scores, passage_scores=passage_scores)


def _distinct_semantic_train_rows(case, count):
    human_sources = {
        source
        for row in case.rows
        if row["qa_id"] in case.excluded_ids
        for source in row["source_ids"]
    }
    result, seen = [], set()
    for row in case.rows:
        source_id = row["source_ids"][0]
        if row["qa_split"] == "train" and source_id not in seen | human_sources:
            result.append(row)
            seen.add(source_id)
            if len(result) == count:
                return result
    raise AssertionError("Fixture has too few distinct training sources")


def test_semantic_both_is_inclusive_and_joins_each_qa_to_its_own_passage(tmp_path):
    case = revision_case(tmp_path)
    boundary, qa_low, passage_low = _distinct_semantic_train_rows(case, 3)
    audit = _semantic_audit(
        case,
        tmp_path / "saved-audit",
        qa_scores={boundary["qa_id"]: 0.76, qa_low["qa_id"]: 0.759},
        passage_scores={boundary["source_ids"][0]: 0.76, passage_low["source_ids"][0]: 0.759},
    )
    result = _revise(
        case, semantic_audit_dir=audit, semantic_threshold=0.76, orphan_policy="exclude"
    )
    retained = {row["qa_id"] for row in read_jsonl(Path(result["output"]) / "all.jsonl")}
    assert boundary["qa_id"] in retained
    assert qa_low["qa_id"] not in retained
    assert passage_low["qa_id"] not in retained
    expected = {
        row["qa_id"]
        for row in case.rows
        if row["qa_split"] in {"train", "dev"}
        and (row["qa_id"] == qa_low["qa_id"] or row["source_ids"] == passage_low["source_ids"])
    }
    assert result["semantic_excluded_qa_ids"] == sorted(expected)
    policy = result["policy"]["semantic_selection"]
    assert policy["channels"] == "both" and policy["comparison"] == ">="
    assert policy["threshold"] == 0.76
    assert result["source_filtering_applied"] is False
    assert "SECRET_TEST_REFERENCE" not in json.dumps(result)


def test_semantic_trial_reports_human_accept_below_threshold_without_relabeling_or_blocking(
    tmp_path,
):
    case = revision_case(tmp_path)
    accepted = next(row for row in case.document["qa"] if row["disposition"] == "accept")
    identifier = accepted["proposal_id"]
    audit = _semantic_audit(case, tmp_path / "accepted-audit", qa_scores={identifier: 0.75})
    result = _revise(
        case,
        semantic_audit_dir=audit,
        semantic_threshold=0.76,
        exclude_unusable_sources=True,
        orphan_policy="exclude",
    )
    assert result["ready"] is True and result["blockers"] == []
    assert result["source_acceptance_conflicts"] == []
    observation = next(
        row
        for row in result["semantic_selection"]["accepted_below_threshold_examples"]
        if row["qa_id"] == identifier
    )
    assert observation["qa_max_score"] == 0.75
    assert observation["primary_exclusion"] == "semantic_trial"
    assert observation["excluded_by_semantic_policy"] is True
    output = Path(result["output"])
    assessment = read_json(output / "review-assessment.json")
    assert (
        next(row for row in assessment["decisions"] if row["proposal_id"] == identifier)[
            "disposition"
        ]
        == "accept"
    )
    excluded = next(
        row for row in read_jsonl(output / "review-exclusions.jsonl") if row["qa_id"] == identifier
    )
    assert "disposition" not in excluded
    assert excluded["human_accepted_review_import_identities"]
    assert (output / bank_revision.SOURCE_HISTORY_FILE).is_file()


def test_semantic_exclusion_attribution_keeps_human_decisions_first_without_double_counting(
    tmp_path,
):
    case, source_id = _unusable_case(tmp_path)
    semantic_target = _distinct_semantic_train_rows(case, 1)[0]
    manual_below = next(iter(case.excluded_ids))
    audit = _semantic_audit(
        case,
        tmp_path / "manual-first-audit",
        qa_scores={semantic_target["qa_id"]: 0.75, manual_below: 0.70},
    )
    result = _revise(
        case,
        semantic_audit_dir=audit,
        semantic_threshold=0.76,
        exclude_unusable_sources=True,
        orphan_policy="exclude",
    )
    selection = result["semantic_selection"]
    train_dev = sum(row["qa_split"] in {"train", "dev"} for row in case.rows)
    assert selection["raw_parent_train_dev_examples"] == train_dev
    assert selection["raw_below_threshold_train_dev"] == 2
    assert selection["raw_eligible_train_dev"] == train_dev - 2
    assert selection["below_threshold_already_excluded_by_human"] == 1
    assert result["semantic_excluded_qa_ids"] == [semantic_target["qa_id"]]
    groups = [
        set(result["excluded_qa_ids"]),
        set(result["source_sibling_qa_ids"]),
        set(result["semantic_excluded_qa_ids"]),
        set(result["orphaned_known_source_ids"]["dev"])
        | set(result["orphaned_known_source_ids"]["test"]),
    ]
    assert (
        sum(map(len, groups)) == len(set().union(*groups)) == result["exclusions"]["total_applied"]
    )
    retained = read_jsonl(Path(result["output"]) / "all.jsonl")
    assert not any(source_id in row["source_ids"] for row in retained)
    assert not case.excluded_ids.intersection(row["qa_id"] for row in retained)


def test_semantic_train_exclusion_updates_known_source_cohort_without_scoring_heldout_test(
    tmp_path,
):
    case = revision_case(tmp_path, backup=False)
    target = _distinct_semantic_train_rows(case, 1)[0]
    audit = _semantic_audit(case, tmp_path / "orphan-audit", qa_scores={target["qa_id"]: 0.70})
    preview = _revise(case, semantic_audit_dir=audit, semantic_threshold=0.76, dry_run=True)
    assert preview["ready"] is False
    assert any("known-source" in blocker for blocker in preview["blockers"])
    result = _revise(
        case, semantic_audit_dir=audit, semantic_threshold=0.76, orphan_policy="exclude"
    )
    for split in ("dev", "test"):
        orphan = next(
            row
            for row in case.rows
            if row["qa_split"] == split and row["source_ids"] == target["source_ids"]
        )
        assert orphan["qa_id"] in result["orphaned_known_source_ids"][split]
        assert orphan["qa_id"] not in result["semantic_excluded_qa_ids"]
    retained = read_jsonl(Path(result["output"]) / "all.jsonl")
    assert [row for row in retained if row["source_partition"] == "test"] == [
        row for row in case.rows if row["source_partition"] == "test"
    ]
    assert result["test_cohort_unchanged"] is False


def test_semantic_revision_is_deterministic_portable_and_audit_bound(tmp_path):
    case = revision_case(tmp_path)
    target = _distinct_semantic_train_rows(case, 1)[0]
    audit = _semantic_audit(
        case, tmp_path / "deterministic-audit", qa_scores={target["qa_id"]: 0.75}
    )
    options = dict(
        semantic_audit_dir=audit,
        semantic_threshold=0.76,
        exclude_unusable_sources=True,
        orphan_policy="exclude",
    )
    before = _snapshot(tmp_path)
    preview = _revise(case, dry_run=True, **options)
    assert _snapshot(tmp_path) == before
    result = _revise(case, **options)
    assert result["identity"] == preview["identity"]
    output = Path(result["output"])
    published = _snapshot(output)
    assert _revise(case, **options) == result
    assert _snapshot(output) == published
    manifest = read_json(output / "manifest.json")
    assert (
        manifest["revision"]["policy"]["semantic_selection"]
        == result["policy"]["semantic_selection"]
    )
    assert manifest["provenance_files"]["semantic-selection.json"] == file_sha256(
        output / "semantic-selection.json"
    )
    assert read_json(output / "revision.json") == result
    assert (output / "semantic-audit-manifest.json").is_file()
    assert (output / "semantic-selection-scores.jsonl").is_file()
    passages = {
        row["passage_id"]: row
        for row in read_jsonl(Path(case.config["output_dir"]) / "corpus/corpus.jsonl")
    }
    history, _ = bank_revision.verified_review_history(
        output,
        (output / "manifest.json").read_bytes(),
        root=Path(case.config["output_dir"]),
        passages=passages,
        snapshot=Path.read_bytes,
    )
    assert history[0]["packet"]["identity"] == case.packet["identity"]
    other_case = revision_case(tmp_path / "other-parent")
    with pytest.raises(ValueError, match="bank|manifest|parent"):
        _revise(other_case, **options)


@pytest.mark.parametrize("policy,excluded", [("both", True), ("qa", True), ("passage", False)])
def test_semantic_channel_policy_is_explicit_in_revision_identity(tmp_path, policy, excluded):
    case = revision_case(tmp_path)
    target = _distinct_semantic_train_rows(case, 1)[0]
    audit = _semantic_audit(case, tmp_path / "channel-audit", qa_scores={target["qa_id"]: 0.75})
    result = _revise(
        case,
        semantic_audit_dir=audit,
        semantic_threshold=0.76,
        semantic_policy=policy,
        orphan_policy="exclude",
    )
    assert (target["qa_id"] in result["semantic_excluded_qa_ids"]) is excluded
    assert result["policy"]["semantic_selection"]["channels"] == policy


def test_no_semantic_arguments_preserve_previous_identity_and_require_complete_opt_in(tmp_path):
    case = revision_case(tmp_path)
    result = _revise(case)
    before = _snapshot(Path(result["output"]))
    assert (
        _revise(case, semantic_audit_dir=None, semantic_threshold=None, semantic_policy="both")
        == result
    )
    assert _snapshot(Path(result["output"])) == before
    assert "semantic_selection" not in result["policy"]
    for kwargs in (
        {"semantic_threshold": 0.76},
        {"semantic_audit_dir": tmp_path},
        {"semantic_policy": "qa"},
    ):
        with pytest.raises(ValueError, match="requires|both"):
            _revise(case, **kwargs)
