from __future__ import annotations

import copy
import json
import urllib.error
from pathlib import Path
from threading import Event

import pytest

from experiments.lecture_qa import generate
from experiments.lecture_qa.__main__ import bind_data
from experiments.lecture_qa.bm25 import BM25Index, build_index
from experiments.lecture_qa.common import (
    fingerprint,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from experiments.lecture_qa.data import DEFAULT_SYSTEM_PROMPT, prepare_corpus, validate_qa

QUOTE = "Neural networks transform inputs through learned weights."


def prepared(tmp_path, *, count=1, fractions=(1.0, 0.0, 0.0)):
    root = tmp_path / "experiment"
    source = tmp_path / "selected.jsonl"
    write_jsonl(
        source,
        [
            {
                "passage_id": f"passage-{number}",
                "document_id": f"document-{number}",
                "revision_id": f"revision-{number}",
                "title": f"Neural network {number}",
                "text": f"{QUOTE} This is source example {number}.",
                "source_url": f"https://en.wikipedia.org/wiki/Neural_network_{number}",
            }
            for number in range(count)
        ],
    )
    prepare_corpus(
        [source],
        root / "corpus",
        seed="test",
        partition_fractions=fractions,
        max_passages=100,
        max_per_document=1,
    )
    config = {
        "schema_version": 1,
        "output_dir": str(root),
        "teacher": {
            "model": "test-teacher",
            "concurrency": 1,
            "max_passages": count,
            "examples_per_passage": 10,
            "max_requests_per_run": 100,
            "poll_interval_seconds": 0.001,
        },
        "qa": {
            "seed": "test",
            "known_source_holdout_fraction": 0.2,
            "known_source_dev_fraction": 0.1,
            "system_prompt": DEFAULT_SYSTEM_PROMPT,
        },
        "bm25": {"corpus_scope": "training_qa_sources", "partitions": ["train"]},
        "evaluation": {"arms": ["base", "bm25", "qlora"]},
    }
    return config, read_jsonl(root / "corpus/corpus.jsonl")


def raw_qa(passage, split, *, label="question"):
    for number in range(1000):
        raw = {
            "question": f"How do neural weights transform inputs for {label} example {number}?",
            "answer": "Neural networks transform their inputs through learned weights.",
            "evidence_quotes": [QUOTE],
            "category": "explanation",
        }
        if validate_qa(raw, passage, seed="test")["qa_split"] == split:
            return raw
    raise AssertionError("could not find deterministic QA split")


def provider_response(examples, *, response_id="resp_saved", status="completed"):
    return {
        "id": response_id,
        "model": "test-teacher",
        "status": status,
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps({"examples": examples})}],
            }
        ]
        if status == "completed"
        else [],
        "usage": {"input_tokens": 20, "output_tokens": 50},
    }


def test_background_resume_polls_saved_id_without_another_paid_post(tmp_path, monkeypatch):
    config, passages = prepared(tmp_path)
    raw = raw_qa(passages[0], "train")
    calls = []
    responses = iter(
        [
            provider_response([], status="queued"),
            RuntimeError("temporary polling failure"),
            provider_response([raw]),
        ]
    )

    def http(method, address, settings, body=None, **kwargs):
        calls.append((method, address))
        result = next(responses)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config)
    assert first["errors"] and not first["complete"]
    job = next((Path(first["output"]) / "jobs").glob("*.json"))
    assert read_json(job)["response_id"] == "resp_saved"
    second = generate.generate_bank(config)
    assert second["complete"] and not second["errors"]
    assert [method for method, _ in calls] == ["POST", "GET", "GET"]
    assert calls[-1][1].endswith("/responses/resp_saved")
    assert second["completed_response_usage"] == {"input_tokens": 20, "output_tokens": 50}
    assert read_json(job)["provider_response"]["status"] == "completed"
    third = generate.generate_bank(config)
    assert third["requests_processed_this_run"] == 0
    assert len(calls) == 3


def test_completed_response_survives_interrupt_before_cache_even_without_provider_storage(
    tmp_path, monkeypatch
):
    config, passages = prepared(tmp_path)
    config["teacher"]["background"] = False
    raw = raw_qa(passages[0], "train")
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        assert method == "POST" and body["store"] is False
        return provider_response([raw])

    original_write = generate.write_json

    def interrupted_write(path, value, **kwargs):
        if Path(path).parent.name == "responses":
            raise OSError("simulated interruption after provider completion")
        original_write(path, value, **kwargs)

    monkeypatch.setattr(generate, "_http_json", http)
    monkeypatch.setattr(generate, "write_json", interrupted_write)
    first = generate.generate_bank(config)
    assert first["errors"]
    job = read_json(next((Path(first["output"]) / "jobs").glob("*.json")))
    assert job["provider_response_sha256"] == fingerprint(job["provider_response"])
    monkeypatch.setattr(generate, "write_json", original_write)
    second = generate.generate_bank(config)
    assert second["complete"] and not second["errors"]
    assert calls == ["POST"]


def test_saved_provider_payload_corruption_is_rejected_without_new_request(tmp_path, monkeypatch):
    config, _ = prepared(tmp_path)
    calls = []

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        if method == "GET":
            raise RuntimeError("pending job interruption")
        return provider_response([], status="queued")

    monkeypatch.setattr(generate, "_http_json", http)
    report = generate.generate_bank(config)
    path = next((Path(report["output"]) / "jobs").glob("*.json"))
    job = read_json(path)
    job["provider_response"]["id"] = "resp_changed"
    write_json(path, job, replace=True)
    resumed = generate.generate_bank(config)
    assert "checksum or identity differs" in resumed["errors"][0]
    assert calls == ["POST", "GET"]


def test_prepared_corpus_mutation_fails_before_paid_request(tmp_path, monkeypatch):
    config, _ = prepared(tmp_path)
    corpus = Path(config["output_dir"]) / "corpus/corpus.jsonl"
    corpus.write_bytes(corpus.read_bytes() + b" ")
    monkeypatch.setattr(
        generate, "_http_json", lambda *args, **kwargs: pytest.fail("HTTP requested")
    )
    with pytest.raises(ValueError, match="Prepared corpus differs"):
        generate.generate_bank(config)
    with pytest.raises(ValueError, match="Prepared corpus differs"):
        generate.freeze_qa(config, tmp_path / "absent")


def test_cached_response_is_tied_to_the_exact_request(tmp_path, monkeypatch):
    config, passages = prepared(tmp_path)
    monkeypatch.setattr(
        generate,
        "_http_json",
        lambda *args, **kwargs: provider_response([raw_qa(passages[0], "train")]),
    )
    generated = generate.generate_bank(config)
    cached = next((Path(generated["output"]) / "responses").glob("*.json"))
    response = read_json(cached)
    response["request_sha256"] = "0" * 64
    write_json(cached, response, replace=True)
    monkeypatch.setattr(
        generate, "_http_json", lambda *args, **kwargs: pytest.fail("HTTP requested")
    )
    with pytest.raises(ValueError, match="Cached request identity mismatch"):
        generate.generate_bank(config)


def test_default_http_error_does_not_repeat_an_ambiguous_paid_post(monkeypatch):
    settings = generate.teacher_settings({"teacher": {"model": "test-teacher"}})
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-secret-must-not-appear")
    calls = []

    def fail(request, **kwargs):
        calls.append(request)
        raise urllib.error.URLError("ambiguous connection failure")

    monkeypatch.setattr(generate.urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match="connection failed") as caught:
        generate._http_json("POST", "https://api.openai.com/v1/responses", settings, {})
    assert len(calls) == 1 and "dummy-secret" not in str(caught.value)


def frozen_bank(tmp_path, monkeypatch):
    config, passages = prepared(tmp_path, count=50, fractions=(0.8, 0.1, 0.1))
    train = sorted(
        (row for row in passages if row["source_partition"] == "train"),
        key=lambda row: fingerprint(row["passage_id"]),
    )
    a, orphan, duplicate = train[:3]
    dev = next(row for row in passages if row["source_partition"] == "dev")
    test = next(row for row in passages if row["source_partition"] == "test")
    train_qa = raw_qa(a, "train", label="trained")
    bad_quote = {
        **raw_qa(a, "train", label="unsupported"),
        "evidence_quotes": ["This fabricated quote is absent."],
    }
    payloads = {
        a["title"]: [
            train_qa,
            raw_qa(a, "dev", label="known development"),
            raw_qa(a, "test", label="known test"),
            bad_quote,
        ],
        orphan["title"]: [raw_qa(orphan, "test", label="untrained source")],
        duplicate["title"]: [copy.deepcopy(train_qa)],
        dev["title"]: [raw_qa(dev, "dev", label="heldout development")],
        test["title"]: [raw_qa(test, "test", label="heldout test")],
    }

    def http(method, address, settings, body=None, **kwargs):
        assert method == "POST"
        source = json.loads(body["input"][1]["content"])
        return provider_response(payloads.get(source["title"], []))

    monkeypatch.setattr(generate, "_http_json", http)
    generated = generate.generate_bank(config)
    assert generated["complete"] and not generated["errors"]
    bank = generate.freeze_qa(config, generated["output"])
    return config, passages, generated, bank, a


def test_freeze_enforces_quotes_global_question_dedup_and_actual_training_exposure(
    tmp_path, monkeypatch
):
    config, _, generated, bank, trained = frozen_bank(tmp_path, monkeypatch)
    output = Path(bank["output"])
    assert bank["splits"] == {"train": 1, "dev": 2, "test": 2}
    assert bank["validation_rows"] == 1
    assert bank["eval_tracks_by_split"] == {
        "dev": {"known_source": 1, "heldout_article": 1},
        "test": {"known_source": 1, "heldout_article": 1},
    }
    rows = read_jsonl(output / "all.jsonl")
    assert len({row["question_sha256"] for row in rows}) == len(rows)
    for row in rows:
        assert row["messages"][1] == {"role": "user", "content": row["question"]}
        assert QUOTE not in row["messages"][1]["content"]
        if row["eval_track"] == "known_source":
            assert row["source_ids"] == [trained["passage_id"]]
    rejected = read_jsonl(output / "rejected.jsonl")
    assert len(rejected) == 3
    assert any("duplicate normalized question" in row["reason"] for row in rejected)
    assert any("source passage used by a training QA" in row["reason"] for row in rejected)
    validation = read_jsonl(output / "validation.jsonl")
    assert len(validation) == 1 and validation[0]["source_partition"] == "dev"
    assert validation[0]["document_id"] != trained["document_id"]
    assert generate.freeze_qa(config, generated["output"]) == bank
    changed = copy.deepcopy(config)
    changed["qa"]["known_source_dev_fraction"] = 0.15
    with pytest.raises(ValueError, match="QA policy differs"):
        generate.freeze_qa(changed, generated["output"])


def test_bind_and_index_use_exact_training_qa_sources_with_article_disjoint_validation(
    tmp_path, monkeypatch
):
    config, passages, _, bank, trained = frozen_bank(tmp_path, monkeypatch)
    template = Path(__file__).parents[2] / "configs/lecture-qa-training-v1.json"
    binding = bind_data(config, template, bank["output"])
    retrieval = read_jsonl(binding["retrieval_corpus"])
    assert [row["passage_id"] for row in retrieval] == [trained["passage_id"]]
    bound_training = read_json(binding["training_config"])
    training_rows = read_jsonl(bound_training["data"]["train_jsonl"])
    validation = read_jsonl(bound_training["data"]["validation_jsonl"])
    assert not {row["document_id"] for row in training_rows} & {
        row["document_id"] for row in validation
    }
    assert bound_training["data"]["validation_jsonl"].endswith("/validation.jsonl")
    metadata = build_index(binding["retrieval_corpus"], binding["index_path"])
    assert metadata["document_count"] == 1
    with BM25Index(binding["index_path"]) as index:
        available = index.available_sources([row["passage_id"] for row in passages])
        assert available == {trained["passage_id"]}
    assert bind_data(config, template, bank["output"]) == binding


def test_partial_generation_requires_explicit_freeze_and_resumes_to_a_new_bank(
    tmp_path, monkeypatch
):
    config, passages = prepared(tmp_path, count=2)
    by_title = {row["title"]: row for row in passages}

    def http(method, address, settings, body=None, **kwargs):
        source = json.loads(body["input"][1]["content"])
        row = by_title[source["title"]]
        return provider_response([raw_qa(row, "train", label=row["passage_id"])])

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config, max_requests=1)
    with pytest.raises(ValueError, match="Generation is partial"):
        generate.freeze_qa(config, first["output"])
    partial = generate.freeze_qa(config, first["output"], allow_partial=True)
    assert partial["rows"] == 1 and not partial["generation_complete"]
    second = generate.generate_bank(config, max_requests=1)
    assert second["complete"]
    complete = generate.freeze_qa(config, second["output"])
    assert complete["rows"] == 2 and complete["generation_complete"]
    assert complete["identity"] != partial["identity"]


def test_teacher_cannot_override_source_or_controlled_request_fields(tmp_path):
    config, passages = prepared(tmp_path)
    settings = generate.teacher_settings(config)
    body = generate.request_payload(passages[0], settings)
    user = json.loads(body["input"][1]["content"])
    assert user["source_passage"] == passages[0]["text"]
    assert body["text"]["format"]["strict"] is True
    settings["request_extra"] = {"input": "different source"}
    with pytest.raises(ValueError, match="controlled request fields"):
        generate.request_payload(passages[0], settings)


def test_progress_uses_stderr_and_reports_only_status_transitions(tmp_path, monkeypatch, capsys):
    config, passages = prepared(tmp_path)
    raw = raw_qa(passages[0], "train", label="never print this question")
    responses = iter(
        [
            provider_response([], status="queued"),
            provider_response([], status="queued"),
            provider_response([], status="in_progress"),
            provider_response([], status="in_progress"),
            provider_response([raw]),
        ]
    )
    monkeypatch.setattr(generate, "_http_json", lambda *args, **kwargs: next(responses))
    report = generate.generate_bank(config)
    captured = capsys.readouterr()
    assert report["complete"] and captured.out == ""
    records = [json.loads(line.removeprefix("[lecture-qa] ")) for line in captured.err.splitlines()]
    assert records[0]["event"] == "generation_started"
    assert records[0]["model"] == "test-teacher" and records[0]["requests"] == 1
    assert records[0]["output"] == report["output"]
    assert [row["status"] for row in records if row["event"] == "response_saved"] == [
        "queued",
        "in_progress",
        "completed",
    ]
    assert records[-1]["completed_this_run"] == 1 and records[-1]["failed_this_run"] == 0
    assert raw["question"] not in captured.err and raw["answer"] not in captured.err


def test_progress_error_counts_do_not_print_exception_payloads(tmp_path, monkeypatch, capsys):
    config, _ = prepared(tmp_path)

    def fail(*args, **kwargs):
        raise ValueError("private question and credential detail")

    monkeypatch.setattr(generate, "_http_json", fail)
    report = generate.generate_bank(config)
    captured = capsys.readouterr()
    assert report["errors"] and captured.out == ""
    assert "private question" not in captured.err
    records = [json.loads(line.removeprefix("[lecture-qa] ")) for line in captured.err.splitlines()]
    assert records[-1]["event"] == "passage_failed"
    assert records[-1]["failed_this_run"] == 1 and records[-1]["error_type"] == "ValueError"


def test_max_wait_stops_before_another_poll_and_preserves_response_id(monkeypatch):
    settings = generate.teacher_settings(
        {"teacher": {"model": "test-teacher", "max_wait_seconds": 1, "poll_interval_seconds": 5}}
    )
    clock = [100.0]
    saved, calls = [], []

    def pause(seconds, stop_event):
        clock[0] += seconds

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        return provider_response([], status="queued")

    monkeypatch.setattr(generate.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(generate, "_pause", pause)
    monkeypatch.setattr(generate, "_http_json", http)
    with pytest.raises(RuntimeError, match="still pending"):
        generate.call_teacher({}, settings, save_response=saved.append)
    assert calls == ["POST"] and saved[0]["id"] == "resp_saved"
    assert clock[0] == 101.0


def test_interrupt_cancels_queue_and_preserves_inflight_response_for_get_resume(
    tmp_path, monkeypatch, capsys
):
    config, passages = prepared(tmp_path, count=2)
    config["teacher"]["poll_interval_seconds"] = 60
    posted = Event()
    calls = []
    original_as_completed = generate.as_completed

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        if method == "POST":
            posted.set()
            return provider_response([], status="queued")
        return provider_response([raw_qa(passages[0], "train")])

    def interrupt(futures):
        assert posted.wait(2), "worker never submitted its first request"
        raise KeyboardInterrupt

    monkeypatch.setattr(generate, "_http_json", http)
    monkeypatch.setattr(generate, "as_completed", interrupt)
    with pytest.raises(KeyboardInterrupt):
        generate.generate_bank(config)
    assert calls == ["POST"]
    jobs = list((Path(config["output_dir"]) / "qa-generation").glob("*/jobs/*.json"))
    assert len(jobs) == 1 and read_json(jobs[0])["response_id"] == "resp_saved"
    assert '"event": "interrupted"' in capsys.readouterr().err
    monkeypatch.setattr(generate, "as_completed", original_as_completed)
    resumed = generate.generate_bank(config, max_requests=1)
    assert not resumed["errors"] and resumed["completed_passages"] == 1
    assert calls == ["POST", "GET"]


def test_interrupt_prevents_configured_post_retry(monkeypatch):
    settings = generate.teacher_settings(
        {"teacher": {"model": "test-teacher", "api_key_env": None, "max_retries": 2}}
    )
    stopped = Event()
    calls = []

    def fail(request, **kwargs):
        calls.append(request)
        stopped.set()
        raise urllib.error.URLError("temporary failure after interruption")

    monkeypatch.setattr(generate.urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        generate._http_json(
            "POST", "https://api.openai.com/v1/responses", settings, {}, stop_event=stopped
        )
    assert len(calls) == 1
