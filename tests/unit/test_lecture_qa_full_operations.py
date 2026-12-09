"""Measured-cost reporting and explicit recovery retain the full-build audit trail."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.lecture_qa import __main__ as cli
from experiments.lecture_qa import build, cost, generate, recovery
from experiments.lecture_qa.common import fingerprint, read_json, write_json
from tests.unit.test_lecture_qa_build import full_config, successful_http
from tests.unit.test_lecture_qa_generate import provider_response


def priced_usage():
    config = {
        "teacher": {"model": "test-teacher"},
        "pricing": {
            "currency": "USD",
            "model": "test-teacher",
            "input_per_million": 2,
            "cached_input_per_million": 0.2,
            "output_per_million": 10,
        },
    }
    statistics = {
        "fieldwise_totals": {
            "input_tokens": 100,
            "input_tokens_details.cached_tokens": 40,
            "output_tokens": 200,
            "output_tokens_details.reasoning_tokens": 180,
            "total_tokens": 300,
        },
        "usage_field_coverage": {
            "input_tokens": 1,
            "input_tokens_details.cached_tokens": 1,
            "output_tokens": 1,
        },
        "unique_attempts_with_usage": 1,
        "unique_attempts_without_usage": 0,
        "response_models": {"test-teacher-2026-01-01": 1},
        "response_service_tiers": {"default": 1},
    }
    return config, statistics


def test_measured_cost_discounts_cached_input_without_adding_reasoning_twice():
    config, statistics = priced_usage()
    result = cost.estimate_cost(config, statistics)
    assert result["accounting_complete"] is True
    # (60 * 2 + 40 * 0.2 + 200 * 10) / 1,000,000.
    assert result["estimated_cost_usd"] == pytest.approx(0.002128)
    statistics["fieldwise_totals"]["output_tokens_details.reasoning_tokens"] = 0
    assert (
        cost.estimate_cost(config, statistics)["estimated_cost_usd"] == result["estimated_cost_usd"]
    )
    statistics["fieldwise_totals"]["input_tokens_details.cached_tokens"] = 101
    with pytest.raises(ValueError, match="Cached input"):
        cost.estimate_cost(config, statistics)


@pytest.mark.parametrize("missing", ["attempt_usage", "cached_count", "input_count"])
def test_missing_usage_remains_unknown_instead_of_becoming_a_complete_zero_cost(missing):
    config, statistics = priced_usage()
    if missing == "attempt_usage":
        statistics["unique_attempts_without_usage"] = 1
    else:
        field = "input_tokens" if missing == "input_count" else "input_tokens_details.cached_tokens"
        statistics["fieldwise_totals"].pop(field)
        statistics["usage_field_coverage"][field] = 0
    result = cost.estimate_cost(config, statistics)
    assert result["available"] is True and result["accounting_complete"] is False
    assert result["estimated_cost_usd"] is None
    assert result["known_usage_estimate_usd"] > 0 and result["limitations"]


def test_partial_provider_usage_still_checkpoints_completed_build(tmp_path, monkeypatch):
    config, passages = full_config(tmp_path, count=1)
    config["pricing"] = priced_usage()[0]["pricing"]
    http = successful_http(passages, [])

    def partial_usage(*args, **kwargs):
        response = http(*args, **kwargs)
        response["usage"].pop("input_tokens")
        return response

    monkeypatch.setattr(generate, "_http_json", partial_usage)
    report = build.build_qa(config)
    assert report["complete"] and report["stop_reason"] == "completed"
    assert report["cost_estimate"]["accounting_complete"] is False
    assert report["cost_estimate"]["estimated_cost_usd"] is None
    assert read_json(Path(report["output"]) / "build-progress.json") == report


def completed_generation(tmp_path, monkeypatch, *, count=1):
    config, passages = full_config(tmp_path, count=count, batch=count)
    calls = []
    monkeypatch.setattr(generate, "_http_json", successful_http(passages, calls))
    report = generate.generate_bank(config)
    assert report["complete"] and len(calls) == count
    return config, passages, Path(report["output"])


def replace_provider(path, *, status="failed", code="credit_balance_exhausted", acknowledged=True):
    job = read_json(path)
    response = provider_response(
        [], response_id=job["response_id"] if acknowledged else None, status=status
    )
    response["error"] = {"code": code, "message": "Saved failure"}
    job.update(
        response_id=response["id"],
        status=status,
        provider_response=response,
        provider_response_sha256=fingerprint(response),
    )
    write_json(path, job, replace=True)
    return job


def test_recovery_archives_original_bytes_and_only_an_explicit_later_generate_resubmits(
    tmp_path, monkeypatch
):
    config, passages, generation = completed_generation(tmp_path, monkeypatch)
    job_path = next((generation / "jobs").glob("*.json"))
    (generation / "responses" / job_path.name).unlink()
    job = replace_provider(job_path)
    # A valid saved record may have been pretty-printed; preserve its bytes too.
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    original = job_path.read_bytes()
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Recovery made HTTP"))
    report = recovery.archive_failed_jobs(
        config, generation, error_codes=["credit_balance_exhausted"]
    )
    assert report["released_count"] == 1 and not job_path.exists()
    archive = Path(report["released_attempts"][0]["archive"])
    assert archive.read_bytes() == original
    before = generate.generation_statistics(config, generation)
    assert before["archived_attempts"] == 1 and before["source_status_counts"] == {"not_started": 1}
    calls = []
    success = successful_http(passages, calls)

    def new_attempt(*args, **kwargs):
        response = success(*args, **kwargs)
        response["id"] += "_retry"
        return response

    monkeypatch.setattr(generate, "_http_json", new_attempt)
    resumed = generate.generate_bank(config)
    assert resumed["complete"] and len(calls) == 1
    assert resumed["observed_usage"]["archived_attempts"] == 1
    assert resumed["observed_usage"]["unique_attempts_with_usage"] == 2
    assert archive.read_bytes() == original


def test_recovery_never_releases_pending_ambiguous_incomplete_successful_or_unacknowledged_jobs(
    tmp_path, monkeypatch
):
    config, _, generation = completed_generation(tmp_path, monkeypatch, count=6)
    jobs = sorted((generation / "jobs").glob("*.json"))
    for path in jobs[:-1]:
        (generation / "responses" / path.name).unlink()
    replace_provider(jobs[0], status="queued")
    replace_provider(jobs[1], status="incomplete")
    replace_provider(jobs[2], acknowledged=False)
    replace_provider(jobs[3], code="different_error")
    ambiguous = read_json(jobs[4])
    for key in ("provider_response", "provider_response_sha256", "response_id", "usage"):
        ambiguous.pop(key, None)
    ambiguous["status"] = "submission_reserved"
    write_json(jobs[4], ambiguous, replace=True)
    before = {path: path.read_bytes() for path in jobs}
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Recovery made HTTP"))
    report = recovery.archive_failed_jobs(
        config, generation, error_codes=["credit_balance_exhausted"]
    )
    assert report["released_count"] == 0 and report["retained_job_count"] == 6
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not (generation / "attempts").exists()


def test_corrupt_later_job_stops_recovery_before_any_valid_job_is_released(tmp_path, monkeypatch):
    config, _, generation = completed_generation(tmp_path, monkeypatch, count=2)
    selected = read_json(generation / "configuration.json")["selected_passage_ids"]
    jobs = [generation / "jobs" / (fingerprint(source) + ".json") for source in selected]
    for path in jobs:
        (generation / "responses" / path.name).unlink()
        replace_provider(path)
    corrupt = read_json(jobs[1])
    corrupt["provider_response_sha256"] = "0" * 64
    write_json(jobs[1], corrupt, replace=True)
    before = {path: path.read_bytes() for path in jobs}
    with pytest.raises(ValueError, match="checksum"):
        recovery.archive_failed_jobs(config, generation, error_codes=["credit_balance_exhausted"])
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not (generation / "attempts").exists()


def test_empty_cli_paths_fail_before_configuration_files_or_generation_are_accessed(monkeypatch):
    monkeypatch.setattr(cli, "experiment_config", lambda *a: pytest.fail("Read configuration"))
    for arguments in (
        ["generation-review", "--generation-dir", ""],
        ["generation-review", "--generation-report", " "],
        ["build", "--config", ""],
        ["data-review", "--qa-bank", ""],
    ):
        with pytest.raises(SystemExit) as failure:
            cli.main(arguments)
        assert failure.value.code == 2


def test_report_path_resolver_accepts_relative_output_and_checks_required_artifacts(tmp_path):
    generation = tmp_path / "generation"
    generation.mkdir()
    (generation / "configuration.json").write_text("{}")
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"output": "generation"}))
    assert cli.artifact_directory(None, report_path, kind="generation") == generation
    with pytest.raises(ValueError, match="Missing manifest.json"):
        cli.artifact_directory(None, report_path, kind="QA bank")
    for invalid in ({"output": ""}, {"output": 12}, {}):
        report_path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="no nonempty output"):
            cli.artifact_directory(None, report_path, kind="generation")
