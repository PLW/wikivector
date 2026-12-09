"""Full-bank generation stays bounded, resumable, and accountable on failures."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest

from experiments.lecture_qa import build, generate
from experiments.lecture_qa.common import fingerprint, read_json, write_json
from tests.unit.test_lecture_qa_generate import prepared, provider_response, raw_qa


def full_config(tmp_path, *, count=7, batch=2, batches=4):
    config, passages = prepared(tmp_path, count=count)
    config["generation_policy"] = {
        "single_submission_per_passage": True,
        "stop_on_error": True,
    }
    config["teacher"].update(
        examples_per_passage=3,
        max_retries=0,
        max_requests_per_run=batch,
        api_key_env=None,
    )
    config["build"] = {"batch_requests": batch, "max_batches_per_run": batches}
    return config, passages


def successful_http(passages, calls):
    by_title = {row["title"]: row for row in passages}

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        title = json.loads(body["input"][1]["content"])["title"]
        passage = by_title[title]
        calls.append(passage["passage_id"])
        response = provider_response(
            [raw_qa(passage, "train", label=passage["passage_id"])],
            response_id="resp_" + passage["passage_id"],
        )
        response["usage"].update(
            total_tokens=70,
            input_tokens_details={"cached_tokens": 2},
            output_tokens_details={"reasoning_tokens": 15},
        )
        response["service_tier"] = "default"
        return response

    return http


def test_full_build_uses_all_selected_sources_once_and_checkpoints_batches(tmp_path, monkeypatch):
    config, passages = full_config(tmp_path)
    calls = []
    monkeypatch.setattr(generate, "_http_json", successful_http(passages, calls))
    report = build.build_qa(config)
    assert report["complete"] and report["stop_reason"] == "completed"
    assert report["requested_passages"] == report["completed_passages"] == 7
    assert report["batches_this_run"] == 4
    assert [row["completed_passages"] for row in report["batches"]] == [2, 4, 6, 7]
    assert report["requests_processed_this_run"] == 7
    assert report["new_submission_reservations_this_run"] == len(set(calls)) == len(calls) == 7
    output = Path(report["output"])
    assert read_json(output / "build-progress.json") == report
    saved = read_json(output / "configuration.json")
    assert saved["generation_policy"] == config["generation_policy"]
    assert set(saved["selected_passage_ids"]) == set(calls)
    usage = report["observed_usage"]
    assert usage["fieldwise_totals"] == {
        "input_tokens": 140,
        "output_tokens": 350,
        "total_tokens": 490,
        "input_tokens_details.cached_tokens": 14,
        "output_tokens_details.reasoning_tokens": 105,
    }
    assert set(usage["usage_field_coverage"].values()) == {7}
    assert usage["unique_attempts_with_usage"] == 7
    assert usage["unique_attempts_without_usage"] == 0
    assert usage["response_models"] == {"test-teacher": 7}
    assert usage["response_service_tiers"] == {"default": 7}
    assert usage["source_status_counts"] == {"completed": 7}
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Repeated HTTP"))
    repeated = build.build_qa(config)
    assert repeated["generation_identity"] == report["generation_identity"]
    assert repeated["complete"] and repeated["requests_processed_this_run"] == 0
    assert repeated["new_submission_reservations_this_run"] == 0
    assert repeated["observed_usage"] == usage


def test_batch_cap_preserves_progress_and_resume_finishes_remaining_sources(tmp_path, monkeypatch):
    config, passages = full_config(tmp_path)
    calls = []
    monkeypatch.setattr(generate, "_http_json", successful_http(passages, calls))
    first = build.build_qa(config, max_batches=1)
    assert first["stop_reason"] == "batch_limit" and not first["complete"]
    assert first["completed_passages"] == len(calls) == 2
    assert first["errors"] == []
    second = build.build_qa(config)
    assert second["generation_identity"] == first["generation_identity"]
    assert second["complete"] and second["new_submission_reservations_this_run"] == 5
    assert second["batches_this_run"] == 3 and len(set(calls)) == len(calls) == 7


def test_invalid_pricing_is_rejected_before_any_paid_submission(tmp_path, monkeypatch):
    config, _ = full_config(tmp_path)
    config["pricing"] = {
        "currency": "USD",
        "model": config["teacher"]["model"],
        "input_per_million": -1,
        "cached_input_per_million": 1,
        "output_per_million": 50,
    }
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Unexpected HTTP"))
    with pytest.raises(ValueError, match="Invalid pricing rate"):
        build.build_qa(config)
    assert not (Path(config["output_dir"]) / "qa-generation").exists()


@pytest.mark.parametrize("failure", ["quota", "lost_acknowledgement"])
def test_first_error_stops_new_work_and_failed_resume_never_submits_more(
    tmp_path, monkeypatch, failure
):
    config, _ = full_config(tmp_path, batch=7)
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        if failure == "lost_acknowledgement":
            raise RuntimeError("Connection lost before acknowledgement")
        response = provider_response([], status="failed")
        response.update(
            usage=None,
            error={"code": "credit_balance_exhausted", "message": "No credits remaining"},
        )
        return response

    monkeypatch.setattr(generate, "_http_json", http)
    first = build.build_qa(config)
    assert calls == ["POST"]
    assert first["stop_reason"] == "generation_error" and first["errors"]
    assert first["batches_this_run"] == first["new_submission_reservations_this_run"] == 1
    assert first["requests_processed_this_run"] == 1 and not first["complete"]
    stats = first["observed_usage"]
    assert stats["unique_attempts_without_usage"] == 1
    assert stats["source_status_counts"]["not_started"] == 6
    state = "failed" if failure == "quota" else "unacknowledged"
    assert stats["source_status_counts"][state] == 1
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Unexpected HTTP"))
    resumed = build.build_qa(config)
    assert resumed["generation_identity"] == first["generation_identity"]
    assert resumed["stop_reason"] == "generation_error"
    assert resumed["new_submission_reservations_this_run"] == 0
    assert resumed["requests_processed_this_run"] == 0
    assert resumed["completed_passages"] == 0


def test_saved_background_job_resumes_by_get_after_polling_failure(tmp_path, monkeypatch):
    config, passages = full_config(tmp_path, count=3, batches=3)
    by_title = {row["title"]: row for row in passages}
    calls = []
    response_sources = {}
    polling_failures = 1

    def http(method, address, settings, body=None, **kwargs):
        nonlocal polling_failures
        calls.append(method)
        if method == "POST":
            title = json.loads(body["input"][1]["content"])["title"]
            passage = by_title[title]
            response_id = "resp_" + passage["passage_id"]
            response_sources[response_id] = passage
            return provider_response([], response_id=response_id, status="queued")
        if polling_failures:
            polling_failures -= 1
            raise RuntimeError("Temporary polling failure")
        response_id = address.rsplit("/", 1)[-1]
        passage = response_sources[response_id]
        return provider_response([raw_qa(passage, "train")], response_id=response_id)

    monkeypatch.setattr(generate, "_http_json", http)
    first = build.build_qa(config)
    assert first["stop_reason"] == "generation_error" and calls == ["POST", "GET"]
    second = build.build_qa(config)
    assert second["complete"] and not second["errors"]
    assert calls.count("POST") == 3 and calls.count("GET") == 4
    assert second["new_submission_reservations_this_run"] == 2


def test_error_stops_admission_while_other_inflight_request_finishes(tmp_path, monkeypatch):
    config, passages = full_config(tmp_path, batch=7)
    config["teacher"]["concurrency"] = 2
    barrier, failed_saved, lock = Barrier(2), Event(), Lock()
    calls = []
    by_title = {row["title"]: row for row in passages}
    original_progress = generate._progress

    def progress(event, **fields):
        if event == "response_saved" and fields.get("status") == "failed":
            failed_saved.set()
        original_progress(event, **fields)

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        with lock:
            calls.append(method)
            position = len(calls)
        assert position <= 2, "new source submitted after failure was observed"
        barrier.wait(timeout=3)
        if position == 1:
            response = provider_response([], response_id="resp_failed", status="failed")
            response["error"] = {"code": "credit_balance_exhausted"}
            return response
        assert failed_saved.wait(3)
        title = json.loads(body["input"][1]["content"])["title"]
        return provider_response([raw_qa(by_title[title], "train")], response_id="resp_completed")

    monkeypatch.setattr(generate, "_http_json", http)
    monkeypatch.setattr(generate, "_progress", progress)
    report = build.build_qa(config)
    assert calls == ["POST", "POST"]
    assert report["completed_passages"] == 1
    assert report["new_submission_reservations_this_run"] == 2
    assert report["stop_reason"] == "generation_error"
    assert report["observed_usage"]["source_status_counts"] == {
        "failed": 1,
        "completed": 1,
        "not_started": 5,
    }


def test_statistics_include_archived_failures_once_and_reject_corrupt_archives(
    tmp_path, monkeypatch
):
    config, passages = full_config(tmp_path, count=1)
    failed = provider_response([], response_id="resp_old", status="failed")
    failed["error"] = {"code": "server_error", "message": "Try again later"}
    failed["usage"] = {
        "input_tokens": 10,
        "output_tokens": 5,
        "input_tokens_details": {"cached_tokens": 2},
    }
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: failed)
    report = build.build_qa(config)
    output = Path(report["output"])
    job_path = next((output / "jobs").glob("*.json"))
    job = read_json(job_path)
    archived = output / "attempts" / job_path.stem / (fingerprint(failed) + ".json")
    write_json(archived, job)
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Stats made HTTP"))
    duplicate = generate.generation_statistics(config, output)
    assert duplicate["unique_attempts_with_usage"] == 1
    assert duplicate["fieldwise_totals"]["input_tokens"] == 10
    assert duplicate["archived_attempts"] == 1
    job_path.unlink()  # Simulate the explicit, separately validated recovery operation.
    completed = provider_response([raw_qa(passages[0], "train")], response_id="resp_new")
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: completed)
    resumed = build.build_qa(config)
    assert resumed["complete"]
    stats = generate.generation_statistics(config, output)
    assert stats["selected_passages"] == 1
    assert stats["fieldwise_totals"]["input_tokens"] == 30
    assert stats["fieldwise_totals"]["output_tokens"] == 55
    assert stats["unique_attempts_with_usage"] == 2
    assert stats["usage_field_coverage"]["input_tokens"] == 2
    assert stats["usage_field_coverage"]["input_tokens_details.cached_tokens"] == 1
    corrupt = copy.deepcopy(job)
    corrupt["provider_response"]["usage"]["input_tokens"] = 999
    write_json(archived, corrupt, replace=True)
    monkeypatch.setattr(
        generate, "_http_json", lambda *a, **kw: pytest.fail("Corrupt state made HTTP")
    )
    with pytest.raises(ValueError, match="checksum"):
        build.build_qa(config)


@pytest.mark.parametrize("policy", [None, {}, {"single_submission_per_passage": False}])
def test_full_build_requires_explicit_safe_policy_before_http(tmp_path, monkeypatch, policy):
    config, _ = full_config(tmp_path)
    if policy is None:
        del config["generation_policy"]
    else:
        config["generation_policy"] = policy
    monkeypatch.setattr(
        generate, "_http_json", lambda *a, **kw: pytest.fail("Unsafe policy made HTTP")
    )
    with pytest.raises(ValueError, match="generation_policy"):
        build.build_qa(config)


def test_build_never_loops_on_no_progress(tmp_path, monkeypatch):
    config, _ = full_config(tmp_path)
    calls = []
    output = str(tmp_path / "fake-generation")

    def stalled(config, *, max_requests):
        calls.append(max_requests)
        return {
            "identity": "frozen",
            "output": output,
            "complete": False,
            "requested_passages": 7,
            "completed_passages": 0,
            "requests_processed_this_run": 0,
            "new_submission_reservations_this_run": 0,
            "elapsed_seconds": 0,
            "observed_usage": {},
            "errors": [],
        }

    monkeypatch.setattr(build, "generate_bank", stalled)
    report = build.build_qa(config)
    assert calls == [2] and report["stop_reason"] == "no_progress"
    assert report["errors"]
