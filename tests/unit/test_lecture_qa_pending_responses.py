"""An acknowledged pending response can be deferred without concealing real errors."""

from __future__ import annotations

import json
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import build, generate
from experiments.lecture_qa.common import fingerprint, read_json, write_json
from tests.unit.test_lecture_qa_build import full_config
from tests.unit.test_lecture_qa_generate import prepared, provider_response, raw_qa
from tests.unit.test_lecture_qa_generation_smoke import smoke_config


def polling_clock(monkeypatch):
    """Expire actual polling loops deterministically, without sleeping or global time patches."""
    clock = SimpleNamespace(seconds=0.0)

    def pause(seconds, stop_event=None):
        generate._check_stop(stop_event)
        clock.seconds += seconds

    monkeypatch.setattr(
        generate, "time", SimpleNamespace(monotonic=lambda: clock.seconds, sleep=pause)
    )
    monkeypatch.setattr(generate, "_pause", pause)
    return clock


class BackgroundTeacher:
    def __init__(self, passages, pending, *, status="in_progress"):
        self.by_title = {row["title"]: row for row in passages}
        self.by_response = {"resp_" + row["passage_id"]: row for row in passages}
        self.pending = set(pending)
        self.status = status
        self.complete_pending = False
        self.calls = []

    def __call__(self, method, address, settings, body=None, **kwargs):
        if method == "POST":
            title = json.loads(body["input"][1]["content"])["title"]
            passage = self.by_title[title]
            response_id = "resp_" + passage["passage_id"]
        else:
            assert method == "GET"
            response_id = address.rsplit("/", 1)[-1]
            passage = self.by_response[response_id]
        self.calls.append((method, response_id))
        if passage["passage_id"] in self.pending and not self.complete_pending:
            response = provider_response(
                [], response_id=response_id, status="queued" if method == "POST" else self.status
            )
            response["usage"] = None
            return response
        return provider_response(
            [raw_qa(passage, "train", label=passage["passage_id"])], response_id=response_id
        )


@pytest.mark.parametrize("status", ["queued", "in_progress"])
def test_pending_source_is_deferred_once_per_build_then_resumes_by_get(
    tmp_path, monkeypatch, status
):
    config, passages = full_config(tmp_path, count=5, batch=2, batches=5)
    config["teacher"].update(max_wait_seconds=3, poll_interval_seconds=1)
    polling_clock(monkeypatch)
    first = min(passages, key=lambda row: fingerprint(row["passage_id"]))
    pending_id = first["passage_id"]
    teacher = BackgroundTeacher(passages, [pending_id], status=status)
    monkeypatch.setattr(generate, "_http_json", teacher)
    batches = []
    original_generate = build.generate_bank

    def observe_batch(*args, **kwargs):
        report = original_generate(*args, **kwargs)
        batches.append(report)
        return report

    monkeypatch.setattr(build, "generate_bank", observe_batch)
    report = build.build_qa(config)
    assert report["complete"] is False and report["stop_reason"] == "pending_responses"
    assert report["errors"] == [] and report["completed_passages"] == 4
    assert report["new_submission_reservations_this_run"] == 5
    assert report["requests_processed_this_run"] == 5 and report["batches_this_run"] == 3
    assert [row["deferred_passages_this_run"] for row in batches] == [1, 0, 0]
    assert [row["remaining_actionable_passages"] for row in batches] == [3, 1, 0]
    assert all(row["deferred_passage_ids"] == [pending_id] for row in batches)
    assert report["pending_responses"] == [
        {"passage_id": pending_id, "response_id": "resp_" + pending_id, "status": status}
    ]
    assert Counter(method for method, _ in teacher.calls) == {"POST": 5, "GET": 2}
    assert report["observed_usage"]["source_status_counts"] == {"completed": 4, status: 1}
    generation = Path(report["output"])
    name = fingerprint(pending_id) + ".json"
    saved = read_json(generation / "jobs" / name)
    assert saved["provider_response_sha256"] == fingerprint(saved["provider_response"])
    assert saved["response_id"] == "resp_" + pending_id and saved["status"] == status
    assert not (generation / "responses" / name).exists()
    assert read_json(generation / "build-progress.json") == report

    # Runtime limits and the invocation-local deferred set must not change identity.
    before = len(teacher.calls)
    teacher.complete_pending = True
    config["teacher"].update(concurrency=2, max_wait_seconds=9, progress_interval_seconds=0.02)
    resumed = build.build_qa(config)
    assert resumed["generation_identity"] == report["generation_identity"]
    assert resumed["complete"] and resumed["stop_reason"] == "completed"
    assert resumed["errors"] == [] and resumed["completed_passages"] == 5
    assert teacher.calls[before:] == [("GET", "resp_" + pending_id)]
    assert resumed["new_submission_reservations_this_run"] == 0
    assert resumed["pending_responses"] == []


@pytest.mark.parametrize(
    ("budget", "expected_pending", "reason"), [(1, 2, "batch_limit"), (5, 5, "pending_responses")]
)
def test_all_deferred_batches_advance_untouched_sources_without_no_progress_or_budget_overrun(
    tmp_path, monkeypatch, budget, expected_pending, reason
):
    config, passages = full_config(tmp_path, count=5, batch=2, batches=budget)
    config["teacher"].update(max_wait_seconds=3, poll_interval_seconds=1)
    polling_clock(monkeypatch)
    teacher = BackgroundTeacher(passages, [row["passage_id"] for row in passages])
    monkeypatch.setattr(generate, "_http_json", teacher)
    report = build.build_qa(config)
    assert report["complete"] is False and report["stop_reason"] == reason
    assert report["errors"] == [] and report["completed_passages"] == 0
    assert len(report["pending_responses"]) == expected_pending
    assert report["new_submission_reservations_this_run"] == expected_pending
    assert report["batches_this_run"] == (1 if budget == 1 else 3)
    posts = [response_id for method, response_id in teacher.calls if method == "POST"]
    assert len(posts) == len(set(posts)) == expected_pending
    assert all(row["completed_passages"] == 0 for row in report["batches"])
    assert sum(row["requests_processed"] for row in report["batches"]) == expected_pending


@pytest.mark.parametrize("failure", ["quota", "http_429", "ambiguous"])
def test_real_error_after_a_deferral_still_stops_new_submissions(tmp_path, monkeypatch, failure):
    config, passages = full_config(tmp_path, count=4, batch=4)
    config["teacher"].update(max_wait_seconds=3, poll_interval_seconds=1)
    polling_clock(monkeypatch)
    first, second, *_ = sorted(passages, key=lambda row: fingerprint(row["passage_id"]))
    teacher = BackgroundTeacher(passages, [first["passage_id"]])
    real_http = generate._http_json

    def http_429(request, **kwargs):
        raise urllib.error.HTTPError(request.full_url, 429, "Rate limited", {}, None)

    monkeypatch.setattr(generate.urllib.request, "urlopen", http_429)

    def http(method, address, settings, body=None, **kwargs):
        if method == "POST" and json.loads(body["input"][1]["content"])["title"] == second["title"]:
            teacher.calls.append((method, "resp_" + second["passage_id"]))
            if failure == "http_429":
                return real_http(method, address, settings, body, **kwargs)
            if failure == "ambiguous":
                raise RuntimeError("Connection lost before acknowledgement")
            result = provider_response([], response_id="resp_failed", status="failed")
            result["error"] = {"code": "credit_balance_exhausted", "message": "No credits"}
            return result
        return teacher(method, address, settings, body, **kwargs)

    monkeypatch.setattr(generate, "_http_json", http)
    report = build.build_qa(config)
    assert report["stop_reason"] == "generation_error" and report["errors"]
    assert report["complete"] is False and report["completed_passages"] == 0
    assert report["new_submission_reservations_this_run"] == 2
    assert len([method for method, _ in teacher.calls if method == "POST"]) == 2
    assert report["observed_usage"]["source_status_counts"]["not_started"] == 2
    expected_error = {
        "quota": "credit_balance_exhausted",
        "http_429": "Teacher HTTP error 429",
        "ambiguous": "Connection lost before acknowledgement",
    }[failure]
    assert any(expected_error in error for error in report["errors"])


@pytest.mark.parametrize("case", ["unacknowledged", "terminal", "corrupt", "plain_runtime"])
def test_only_typed_timeout_with_a_verified_acknowledged_pending_job_can_be_deferred(
    tmp_path, monkeypatch, case
):
    config, _ = full_config(tmp_path, count=3, batch=3)
    calls = []

    def invalid_pending(body, settings, *, save_response, **kwargs):
        calls.append(body)
        if case != "unacknowledged":
            result = provider_response(
                [], response_id="resp_checked", status="failed" if case == "terminal" else "queued"
            )
            save_response(result)
        if case == "corrupt":
            path = next((Path(config["output_dir"]) / "qa-generation").glob("*/jobs/*.json"))
            job = read_json(path)
            job["provider_response_sha256"] = "0" * 64
            write_json(path, job, replace=True)
        message = "Background response is still pending; resume to poll its saved ID"
        error_type = RuntimeError if case == "plain_runtime" else generate.PendingResponseTimeout
        raise error_type(message)

    monkeypatch.setattr(generate, "call_teacher", invalid_pending)
    report = build.build_qa(config)
    assert report["stop_reason"] == "generation_error" and report["errors"]
    assert len(calls) == report["new_submission_reservations_this_run"] == 1
    assert report["pending_responses"] == []
    assert report["completed_passages"] == 0 and report["complete"] is False


@pytest.mark.parametrize("mode", ["legacy", "smoke"])
def test_pending_window_expiration_remains_an_error_in_legacy_and_smoke_modes(
    tmp_path, monkeypatch, mode
):
    config, passages = smoke_config(tmp_path, count=5) if mode == "smoke" else prepared(tmp_path)
    config["teacher"].update(max_wait_seconds=3, poll_interval_seconds=1, api_key_env=None)
    polling_clock(monkeypatch)
    teacher = BackgroundTeacher(passages, [row["passage_id"] for row in passages])
    monkeypatch.setattr(generate, "_http_json", teacher)
    report = generate.generate_bank(config)
    assert report["complete"] is False and report["completed_passages"] == 0
    assert len(report["errors"]) == len(passages)
    assert all("still pending" in error for error in report["errors"])
    assert not report.get("deferred_passage_ids")


def test_waiting_heartbeats_report_actual_inflight_work_without_claiming_completion(
    tmp_path, monkeypatch
):
    config, passages = full_config(tmp_path, count=3, batch=3)
    config["teacher"].update(
        concurrency=2,
        max_wait_seconds=10,
        poll_interval_seconds=0.001,
        progress_interval_seconds=0.005,
    )
    teacher = BackgroundTeacher(passages, [row["passage_id"] for row in passages])
    release, two_polling, two_heartbeats = Event(), Event(), Event()
    lock = Lock()
    polling = 0
    heartbeats = []

    def http(method, address, settings, body=None, **kwargs):
        nonlocal polling
        if method == "GET":
            with lock:
                polling += 1
                if polling == 2:
                    two_polling.set()
            assert release.wait(3), "Test did not release the blocked provider retrievals"
            response_id = address.rsplit("/", 1)[-1]
            passage = teacher.by_response[response_id]
            return provider_response(
                [raw_qa(passage, "train", label=passage["passage_id"])], response_id=response_id
            )
        return teacher(method, address, settings, body, **kwargs)

    def progress(event, **fields):
        if event == "generation_heartbeat" and two_polling.is_set():
            heartbeats.append(fields)
            if len(heartbeats) >= 2:
                two_heartbeats.set()

    monkeypatch.setattr(generate, "_http_json", http)
    monkeypatch.setattr(generate, "_progress", progress)
    with ThreadPoolExecutor(max_workers=1) as runner:
        future = runner.submit(generate.generate_bank, config)
        try:
            assert two_polling.wait(2), "Two concurrent provider retrievals did not start"
            assert two_heartbeats.wait(2), "No periodic heartbeat while provider calls were active"
            assert not future.done()
            assert all(row["active_requests"] == 2 for row in heartbeats)
            assert all(row["concurrency"] == 2 for row in heartbeats)
            assert all(row["completed_passages"] == 0 for row in heartbeats)
            assert all(row["failed_this_run"] == 0 for row in heartbeats)
        finally:
            release.set()
        report = future.result(timeout=3)
    assert report["complete"] and not report["errors"]
    assert report["runtime_concurrency"] == 2 and report["completed_passages"] == 3
    assert report["progress_interval_seconds"] == 0.005
