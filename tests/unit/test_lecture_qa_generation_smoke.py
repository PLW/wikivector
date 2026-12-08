"""The five-source smoke remains bounded across retries and concurrent invocations."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from experiments.lecture_qa import generate
from experiments.lecture_qa.common import read_json, read_jsonl, write_jsonl
from experiments.lecture_qa.data import prepare_corpus
from tests.unit.test_lecture_qa_generate import prepared, provider_response, raw_qa

SMOKE = {
    "expected_passages": 5,
    "distinct_documents": True,
    "max_examples_per_passage": 3,
    "single_submission_per_passage": True,
}


def smoke_config(tmp_path, *, count=10):
    config, passages = prepared(tmp_path, count=count)
    config["smoke_test"] = dict(SMOKE)
    config["teacher"].update(
        max_passages=5,
        max_requests_per_run=5,
        examples_per_passage=3,
        max_retries=0,
        api_key_env=None,
    )
    return config, passages


def proposed(passage, count=3):
    return [
        raw_qa(passage, "train", label=f"{passage['passage_id']}-{index}") for index in range(count)
    ]


def test_five_selected_sources_never_advance_to_next_five_on_rerun(tmp_path, monkeypatch):
    config, passages = smoke_config(tmp_path)
    by_title = {row["title"]: row for row in passages}
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        content = json.loads(body["input"][1]["content"])
        assert content["requested_examples"] == 3
        row = by_title[content["title"]]
        calls.append(row["passage_id"])
        return provider_response(proposed(row), response_id=f"resp_{len(calls)}")

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config)
    root = Path(first["output"])
    saved = read_json(root / "configuration.json")
    assert first["complete"] and first["requested_passages"] == 5
    assert len(calls) == len(set(calls)) == 5
    assert set(calls) == set(saved["selected_passage_ids"])
    assert saved["smoke_test"] == SMOKE
    assert (
        sum(len(read_json(path)["examples"]) for path in (root / "responses").glob("*.json")) == 15
    )
    assert all(read_json(path)["submission_reserved"] for path in (root / "jobs").glob("*.json"))
    second = generate.generate_bank(config)
    assert second["identity"] == first["identity"]
    assert second["complete"] and second["requests_processed_this_run"] == 0
    assert len(calls) == 5


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("smoke_test", "expected_passages", 4),
        ("smoke_test", "distinct_documents", False),
        ("smoke_test", "single_submission_per_passage", False),
        ("smoke_test", "max_examples_per_passage", 4),
        ("teacher", "max_passages", 6),
        ("teacher", "max_requests_per_run", 6),
        ("teacher", "examples_per_passage", 4),
        ("teacher", "max_retries", 1),
    ],
)
def test_unsafe_smoke_settings_fail_before_publication_or_http(
    tmp_path, monkeypatch, section, key, value
):
    config, _ = smoke_config(tmp_path)
    config[section][key] = value
    monkeypatch.setattr(generate, "_http_json", lambda *args, **kwargs: pytest.fail("HTTP"))
    with pytest.raises(ValueError, match="[Ss]moke|smoke_test"):
        generate.generate_bank(config)
    assert not (Path(config["output_dir"]) / "qa-generation").exists()


def test_request_override_cannot_exceed_five(tmp_path, monkeypatch):
    config, _ = smoke_config(tmp_path)
    monkeypatch.setattr(generate, "_http_json", lambda *args, **kwargs: pytest.fail("HTTP"))
    with pytest.raises(ValueError, match="five requests"):
        generate.generate_bank(config, max_requests=6)
    assert not (Path(config["output_dir"]) / "qa-generation").exists()


@pytest.mark.parametrize("insufficient", ["passages", "articles"])
def test_smoke_requires_five_distinct_articles_before_paid_work(
    tmp_path, monkeypatch, insufficient
):
    config, passages = smoke_config(tmp_path, count=4 if insufficient == "passages" else 5)
    if insufficient == "articles":
        passages[-1]["document_id"] = passages[0]["document_id"]
        source = tmp_path / "duplicate-article.jsonl"
        write_jsonl(source, passages)
        output = tmp_path / "duplicate-article-experiment"
        prepare_corpus([source], output / "corpus", max_passages=5, max_per_document=5)
        config["output_dir"] = str(output)
        assert len(read_jsonl(output / "corpus/corpus.jsonl")) == 5
    monkeypatch.setattr(generate, "_http_json", lambda *args, **kwargs: pytest.fail("HTTP"))
    with pytest.raises(ValueError, match="exactly five passages from distinct articles"):
        generate.generate_bank(config)
    assert not (Path(config["output_dir"]) / "qa-generation").exists()


def test_missing_key_consumes_no_submission_reservation(tmp_path, monkeypatch):
    config, _ = smoke_config(tmp_path)
    config["teacher"]["api_key_env"] = "WV_SMOKE_TEST_MISSING_KEY"
    monkeypatch.delenv("WV_SMOKE_TEST_MISSING_KEY", raising=False)
    monkeypatch.setattr(generate, "_http_json", lambda *args, **kwargs: pytest.fail("HTTP"))
    result = generate.generate_bank(config)
    assert len(result["errors"]) == 5
    assert all("credential environment variable is unset" in error for error in result["errors"])
    assert not list((Path(result["output"]) / "jobs").glob("*.json"))


def test_ambiguous_post_is_reserved_before_http_and_never_resubmitted(tmp_path, monkeypatch):
    config, _ = smoke_config(tmp_path)
    calls = []

    def lost_acknowledgement(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        jobs = list((Path(config["output_dir"]) / "qa-generation").glob("*/jobs/*.json"))
        assert any(
            read_json(path)["request_sha256"] == generate.fingerprint(body)
            and read_json(path)["submission_reserved"]
            for path in jobs
        )
        calls.append(body)
        raise RuntimeError("ambiguous POST acknowledgement")

    monkeypatch.setattr(generate, "_http_json", lost_acknowledgement)
    first = generate.generate_bank(config)
    assert len(calls) == len(first["errors"]) == 5
    assert not first["complete"] and first["completed_passages"] == 0
    jobs = [read_json(path) for path in (Path(first["output"]) / "jobs").glob("*.json")]
    assert len(jobs) == 5 and all(job["status"] == "submission_reserved" for job in jobs)
    second = generate.generate_bank(config)
    assert len(calls) == 5
    assert len(second["errors"]) == 5
    assert all("no resubmission is permitted" in error for error in second["errors"])


def test_concurrent_smoke_invocations_can_reserve_a_passage_only_once(tmp_path, monkeypatch):
    config, passages = smoke_config(tmp_path)
    config["teacher"]["concurrency"] = 1
    by_title = {row["title"]: row for row in passages}
    barrier = Barrier(2)
    original = generate._reserve_smoke_submission
    calls = []

    def simultaneous_reservation(*args, **kwargs):
        barrier.wait(timeout=5)
        return original(*args, **kwargs)

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        calls.append(body)
        content = json.loads(body["input"][1]["content"])
        return provider_response(proposed(by_title[content["title"]]))

    monkeypatch.setattr(generate, "_reserve_smoke_submission", simultaneous_reservation)
    monkeypatch.setattr(generate, "_http_json", http)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(generate.generate_bank, copy.deepcopy(config), max_requests=1)
            for _ in range(2)
        ]
        reports = [future.result(timeout=10) for future in futures]
    assert len(calls) == 1
    assert sorted(len(report["errors"]) for report in reports) == [0, 1]
    assert "already reserved" in next(report["errors"][0] for report in reports if report["errors"])


def test_smoke_resumes_saved_background_ids_without_any_second_post(tmp_path, monkeypatch):
    config, passages = smoke_config(tmp_path)
    by_title = {row["title"]: row for row in passages}
    saved = {}
    calls = []
    resume = False

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        if method == "POST":
            content = json.loads(body["input"][1]["content"])
            response_id = f"resp_{len(saved)}"
            saved[response_id] = by_title[content["title"]]
            return provider_response([], response_id=response_id, status="queued")
        if not resume:
            raise RuntimeError("temporary poll failure")
        response_id = address.rsplit("/", 1)[-1]
        return provider_response(proposed(saved[response_id]), response_id=response_id)

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config)
    assert len(first["errors"]) == 5 and calls.count("POST") == 5
    resume = True
    second = generate.generate_bank(config)
    assert second["complete"] and not second["errors"]
    assert calls.count("POST") == 5 and calls.count("GET") == 10
    before = len(calls)
    assert generate.generate_bank(config)["complete"]
    assert len(calls) == before


def test_terminal_invalid_and_zero_output_slots_do_not_trigger_replacement_requests(
    tmp_path, monkeypatch
):
    config, passages = smoke_config(tmp_path)
    by_title = {row["title"]: row for row in passages}
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        calls.append(body)
        content = json.loads(body["input"][1]["content"])
        row = by_title[content["title"]]
        if len(calls) == 1:
            return provider_response(proposed(row))
        if len(calls) == 2:
            return provider_response([])
        if len(calls) == 3:
            return provider_response([], status="failed")
        if len(calls) == 4:
            response = provider_response([])
            response["output"][0]["content"][0]["text"] = "not JSON"
            return response
        return provider_response(proposed(row, count=4))

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config)
    assert first["completed_passages"] == 2 and len(first["errors"]) == 3
    root = Path(first["output"])
    cached = [read_json(path) for path in (root / "responses").glob("*.json")]
    assert sorted(len(row["examples"]) for row in cached) == [0, 3]
    assert len(list((root / "jobs").glob("*.json"))) == 5
    second = generate.generate_bank(config)
    assert second["completed_passages"] == 2 and len(second["errors"]) == 3
    assert len(calls) == 5


@pytest.mark.parametrize(
    "first_outcome", ["ambiguous", "failed", "malformed", "missing_id", "corrupt_job"]
)
def test_single_request_reruns_progress_without_reposting_unusable_first_source(
    tmp_path, monkeypatch, first_outcome
):
    config, passages = smoke_config(tmp_path)
    by_title = {row["title"]: row for row in passages}
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        content = json.loads(body["input"][1]["content"])
        row = by_title[content["title"]]
        calls.append(row["passage_id"])
        if len(calls) == 1:
            if first_outcome in {"ambiguous", "corrupt_job"}:
                raise RuntimeError("simulated lost POST acknowledgement")
            if first_outcome == "failed":
                return provider_response([], status="failed")
            if first_outcome == "missing_id":
                return provider_response([], response_id=None, status="queued")
            response = provider_response([])
            response["output"][0]["content"][0]["text"] = "not JSON"
            return response
        return provider_response(proposed(row), response_id=f"resp_{len(calls)}")

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config, max_requests=1)
    assert len(first["errors"]) == len(calls) == 1
    blocked_source = calls[0]
    if first_outcome == "corrupt_job":
        job_path = next((Path(first["output"]) / "jobs").glob("*.json"))
        job_path.write_text("{", encoding="utf-8")
    for expected_completed in range(1, 5):
        resumed = generate.generate_bank(config, max_requests=1)
        assert resumed["completed_passages"] == expected_completed
        assert resumed["requests_processed_this_run"] == 1
        assert len(resumed["errors"]) == 1
        assert resumed["errors"][0].startswith(blocked_source + ":")
        assert len(calls) == expected_completed + 1
        assert len(calls) == len(set(calls))
    final = generate.generate_bank(config, max_requests=1)
    assert final["requests_processed_this_run"] == 0
    assert final["completed_passages"] == 4 and not final["complete"]
    assert len(final["errors"]) == 1 and len(calls) == 5
    if first_outcome in {"ambiguous", "missing_id"}:
        assert "no resubmission" in final["errors"][0]
