from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_campaign import make_campaign
from tests.unit.test_campaign_screen import artifacts, policy
from tests.unit.test_xml_reader import page
from wikivector.campaign_screen import ScreeningOptions, _screen_shard
from wikivector.campaign_screen_diagnostics import inspect_screening
from wikivector.cli import main
from wikivector.source.article_screen import ArticleQualityPolicy, ScreeningPolicy
from wikivector.storage.base import IntegrityError


def partial_screen(tmp_path):
    sample = make_campaign(
        tmp_path,
        [
            [
                page(1, title="Vector", revision_id=101, text="A vector has coordinates."),
                page(
                    2,
                    title="Vector",
                    revision_id=102,
                    text="A vector {{unknown-inline|x}} has coordinates.",
                ),
                page(
                    3,
                    title="Harbor",
                    revision_id=103,
                    text="A harbor {{IPAc-en|x}} shelters boats.",
                ),
                page(4, title="Boat", revision_id=104, text="A boat floats on water."),
                page(5, title="Talk:Boat", revision_id=105, namespace=1),
            ],
            [page(6, title="Tree", revision_id=106)],
        ],
    )
    inventory = sample.initialize()
    options = ScreeningOptions(batch_records=2, audit_sample_size=1)
    result = _screen_shard(sample.plan, inventory.shards[0], policy(), options, max_batches=2)
    return sample, inventory, options, Path(result["output"])


def test_partial_screen_diagnostic_distinguishes_matches_from_unknown_fallback(tmp_path):
    sample, _, _, root = partial_screen(tmp_path)
    assert not (root / "shards/shard01/manifest.json").exists()
    before = artifacts(sample.plan.artifact_root)
    for archive in sample.plan.source_root.glob("*.bz2"):
        archive.unlink()
    report = inspect_screening(sample.plan, root)
    assert report["checked_batches"] == 2
    assert report["covers_all_committed_batches_at_check"]
    assert not report["source_exhausted_in_inspected_prefix"]
    assert report["counts"]["pages"] == report["counts"]["eligible_records"] == 4
    assert report["regex_admitted_articles"] == 2
    assert report["unknown_only_admissions"] == 1
    assert report["admission_fraction_of_eligible"] == 3 / 4
    assert report["regex_admission_fraction_of_eligible"] == 1 / 2
    assert report["unknown_fraction_of_admissions"] == 1 / 3
    assert report["candidate_unknown_lead_reason_counts"] == {"unexpanded_template": 2}
    assert report["unknown_only_lead_reason_counts"] == {"unexpanded_template": 1}
    assert report["decision_counts"] == {"matched_rule": 2, "unknown_lead": 1, "no_match": 1}
    assert len(report["regex_admission_examples"]) == 2
    assert report["rejected_audit_sample_reason_counts"] == {"no_match": 1}
    assert report["rejected_audit_examples"]["no_match"][0]["title"] == "Boat"
    assert sample.encoder.encoded_rows == sample.factory_calls == 0
    assert artifacts(sample.plan.artifact_root) == before


def test_diagnostic_payload_bound_and_zero_examples_are_explicit(tmp_path):
    sample, _, _, root = partial_screen(tmp_path)
    report = inspect_screening(sample.plan, root, max_batches=1, examples_per_reason=0)
    assert report["checked_batches"] == 1 and report["more_committed_batches"]
    assert not report["covers_all_committed_batches_at_check"]
    assert report["counts"]["pages"] == 2
    assert report["regex_admitted_articles"] == 2
    assert not report["regex_admission_examples"]
    assert all(not values for values in report["unknown_lead_examples"].values())
    assert not report["rejected_audit_examples"]


def test_completed_screen_diagnostic_reports_exclusions_and_source_exhaustion(tmp_path):
    sample, inventory, options, root = partial_screen(tmp_path)
    _screen_shard(sample.plan, inventory.shards[0], policy(), options)
    report = inspect_screening(sample.plan, root)
    assert report["source_exhausted_in_inspected_prefix"]
    assert report["counts"]["pages"] == 5
    assert report["counts"]["eligible_records"] == 4
    assert report["admission_fraction_of_source_pages"] == 3 / 5
    assert sum(report["excluded_reasons"].values()) == 1


def test_diagnostic_checks_candidate_payload_hashes(tmp_path):
    sample, _, _, root = partial_screen(tmp_path)
    receipt = json.loads((root / "shards/shard01/receipts/000000000000.json").read_text())
    payload = root / receipt["candidates"]["path"]
    payload.chmod(0o644)
    payload.write_bytes(payload.read_bytes()[:-1])
    with pytest.raises(IntegrityError, match="mismatch"):
        inspect_screening(sample.plan, root)


def test_v2_diagnostics_separate_quality_rejections_from_regex_admissions(tmp_path):
    long_text = "A vector has coordinates.\n\n" + "coordinate " * 151 + "."
    sample = make_campaign(
        tmp_path,
        [
            [
                page(1, title="Vector", revision_id=101, text=long_text),
                page(2, title="Vector", revision_id=102, text="A vector has coordinates."),
                page(3, title="Vector", revision_id=103, text=long_text + "\n{{math-stub}}"),
                page(4, title="Harbor", revision_id=104, text="{{unknown lead|x}} Boats float."),
                page(5, title="Boat", revision_id=105, text="A boat floats on water."),
            ],
            [page(6, title="Tree", revision_id=106)],
        ],
    )
    inventory = sample.initialize()
    screening_policy = ScreeningPolicy(
        implementation="wikivector.article-screen.v2",
        rules=policy().rules,
        unknown_lead_action="reject",
        quality=ArticleQualityPolicy(min_article_words=150, unknown_quality_action="reject"),
    )
    result = _screen_shard(sample.plan, inventory.shards[0], screening_policy, ScreeningOptions())
    report = inspect_screening(sample.plan, result["output"])
    assert report["regex_admitted_articles"] == 1
    assert report["unknown_only_admissions"] == 0
    assert report["quality_checked_articles"] == 3
    assert report["decision_counts"] == {
        "matched_rule": 1,
        "short_article": 1,
        "stub_article": 1,
        "unknown_lead_rejected": 1,
        "no_match": 1,
    }
    short_example = report["rejected_audit_examples"]["short_article"][0]
    assert short_example["quality"]["article_words"] == 4
    assert short_example["matched_rule_ids"] == ["vectors"]


@pytest.mark.parametrize(
    "options",
    [
        {"max_batches": 0},
        {"max_batches": -1},
        {"examples_per_reason": -1},
        {"examples_per_reason": 101},
    ],
)
def test_diagnostic_rejects_invalid_limits_before_reading(tmp_path, options):
    sample = make_campaign(tmp_path)
    with pytest.raises(ValueError):
        inspect_screening(sample.plan, tmp_path / "absent", **options)
    assert not sample.plan.artifact_root.exists()


def test_diagnostic_cli_requires_no_disk_reserve_or_query_cache(tmp_path, monkeypatch, capsys):
    sample = make_campaign(tmp_path)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(sample.plan.model_dump_json())
    captured = {}

    def inspect(actual, corpus, **options):
        assert actual == sample.plan
        captured.update(corpus=corpus, **options)
        return {"regex_admitted_articles": 2}

    def forbidden(*args, **kwargs):
        raise AssertionError("read-only diagnostics must not lock, write or load query/model data")

    monkeypatch.setattr("wikivector.campaign_screen_diagnostics.inspect_screening", inspect)
    monkeypatch.setattr("wikivector.campaign.check_disk", forbidden)
    monkeypatch.setattr("wikivector.campaign.campaign_lock", forbidden)
    monkeypatch.setattr("wikivector.campaign_queries.load_prepared_bank", forbidden)
    assert (
        main(
            [
                "campaign",
                "screen-diagnostics",
                "--plan",
                str(plan_path),
                "--screened-corpus",
                "/data/artifacts/partial",
                "--max-batches",
                "2",
                "--examples-per-reason",
                "4",
            ]
        )
        == 0
    )
    assert captured == {
        "corpus": Path("/data/artifacts/partial"),
        "shard_id": "first",
        "max_batches": 2,
        "examples_per_reason": 4,
    }
    assert json.loads(capsys.readouterr().out)["regex_admitted_articles"] == 2


def test_runbook_diagnostic_routes_to_cpu_and_preserves_container_path():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "bash",
            "scripts/modern_ai_runbook.sh",
            "--dry-run",
            "screen-diagnostics",
            "--screened-corpus",
            "/data/artifacts/screen with spaces",
            "--max-batches",
            "2",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    command = shlex.split(result.stdout.removeprefix("$ "))
    assert "tool" in command and "gpu" not in command
    index = command.index("--screened-corpus")
    assert command[index + 1] == "/data/artifacts/screen with spaces"
    assert command[-1] == "--json"
