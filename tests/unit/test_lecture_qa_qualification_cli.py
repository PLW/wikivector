"""Qualification commands preserve frozen input identities across report routing."""

from __future__ import annotations

import json

from experiments.lecture_qa import __main__ as cli
from experiments.lecture_qa import bank_revision, semantic_audit
from experiments.lecture_qa.common import write_json
from tests.unit.test_lecture_qa_bank_revision import revision_case


def _reports(tmp_path, case):
    config = tmp_path / "config.json"
    bank = tmp_path / "bank-report.json"
    imported = tmp_path / "import-report.json"
    write_json(config, case.config)
    write_json(bank, {"output": str(case.bank)})
    write_json(imported, case.imported)
    return config, bank, imported


def test_source_policy_cli_preserves_blocked_dry_run_exit(tmp_path, monkeypatch, capsys):
    case = revision_case(tmp_path)
    config, bank, imported = _reports(tmp_path, case)
    captured = {}

    def blocked(config, bank, packet, imported, **settings):
        captured.update(bank=bank, packet=packet, imported=imported, **settings)
        return {"ready": False, "published": False, "blockers": ["Review conflict"]}

    monkeypatch.setattr(bank_revision, "revise_bank", blocked)
    assert (
        cli.main(
            [
                "revise-bank",
                "--config",
                str(config),
                "--bank-report",
                str(bank),
                "--packet-dir",
                str(case.packet_dir),
                "--review-import-report",
                str(imported),
                "--dry-run",
                "--exclude-unusable-sources",
                "--orphan-policy",
                "exclude",
            ]
        )
        == 1
    )
    assert captured["bank"] == case.bank.resolve()
    assert captured["imported"] == case.import_dir.resolve()
    assert captured["exclude_unusable_sources"] is True
    assert captured["orphan_policy"] == "exclude" and captured["dry_run"] is True
    assert json.loads(capsys.readouterr().out)["published"] is False


def test_semantic_cli_routes_verified_report_paths_without_loading_encoder(
    tmp_path, monkeypatch, capsys
):
    case = revision_case(tmp_path)
    config, bank, imported = _reports(tmp_path, case)
    captured = {}

    def audit(config, bank, **settings):
        captured.update(bank=bank, **settings)
        return {"operation": "audit-qa-semantic-relevance", "bank_filtering_applied": False}

    monkeypatch.setattr(semantic_audit, "audit_semantic_relevance", audit)
    assert (
        cli.main(
            [
                "semantic-audit",
                "--config",
                str(config),
                "--bank-report",
                str(bank),
                "--packet-dir",
                str(case.packet_dir),
                "--review-import-report",
                str(imported),
                "--cache-dir",
                str(tmp_path / "existing-cache"),
                "--device",
                "cpu",
                "--batch-size",
                "8",
                "--thresholds",
                "0.70",
                "0.78",
                "0.82",
            ]
        )
        == 0
    )
    assert captured["bank"] == case.bank.resolve()
    assert captured["review_packet_dir"] == case.packet_dir
    assert captured["review_import_dir"] == case.import_dir.resolve()
    assert captured["cache_dir"] == tmp_path / "existing-cache"
    assert captured["device"] == "cpu" and captured["batch_size"] == 8
    assert captured["thresholds"] == [0.70, 0.78, 0.82]
    assert json.loads(capsys.readouterr().out)["bank_filtering_applied"] is False


def test_revision_cli_routes_saved_scores_and_inclusive_trial_policy(tmp_path, monkeypatch, capsys):
    case = revision_case(tmp_path)
    config, bank, imported = _reports(tmp_path, case)
    audit_dir = tmp_path / "saved-semantic-audit"
    audit_report = tmp_path / "semantic-audit-report.json"
    write_json(audit_dir / "manifest.json", {"identity": "verified-by-revision"})
    write_json(audit_report, {"output": str(audit_dir)})
    captured = {}

    def revision(config, bank, packet, imported, **settings):
        captured.update(settings)
        return {"ready": True, "published": False, "dry_run": True}

    monkeypatch.setattr(bank_revision, "revise_bank", revision)
    assert (
        cli.main(
            [
                "revise-bank",
                "--config",
                str(config),
                "--bank-report",
                str(bank),
                "--packet-dir",
                str(case.packet_dir),
                "--review-import-report",
                str(imported),
                "--semantic-audit-report",
                str(audit_report),
                "--semantic-threshold",
                "0.76",
                "--exclude-unusable-sources",
                "--orphan-policy",
                "exclude",
                "--dry-run",
            ]
        )
        == 0
    )
    assert captured["semantic_audit_dir"] == audit_dir.resolve()
    assert captured["semantic_threshold"] == 0.76
    assert captured["semantic_policy"] == "both"
    assert captured["exclude_unusable_sources"] is True
    assert captured["orphan_policy"] == "exclude"
    assert json.loads(capsys.readouterr().out)["ready"] is True
