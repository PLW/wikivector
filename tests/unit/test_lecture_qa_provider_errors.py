"""Provider failures remain diagnosable without resubmitting paid requests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from experiments.lecture_qa import generate, generation_review
from experiments.lecture_qa.common import fingerprint, read_json
from tests.unit.test_lecture_qa_generate import prepared, provider_response
from tests.unit.test_lecture_qa_generation_smoke import smoke_config

QUOTA_ERROR = {
    "code": "credit_balance_exhausted",
    "message": "You have no credits remaining. Add credits to continue using the API at "
    "https://platform.openai.com/settings/organization/billing/.",
    "param": None,
    "type": "insufficient_quota",
}


def test_queued_quota_failures_explain_the_cause_and_replay_without_http(
    tmp_path, monkeypatch, capsys
):
    config, _ = smoke_config(tmp_path, count=5)
    calls = []
    failed = {}

    def http(method, address, settings, body=None, **kwargs):
        calls.append(method)
        if method == "POST":
            response = provider_response([], response_id=f"resp_{len(calls)}", status="queued")
            failed[response["id"]] = {
                **response,
                "status": "failed",
                "error": copy.deepcopy(QUOTA_ERROR),
                "incomplete_details": None,
                "output": None,
            }
            return response
        return failed[address.rsplit("/", 1)[-1]]

    monkeypatch.setattr(generate, "_http_json", http)
    first = generate.generate_bank(config)
    assert calls.count("POST") == calls.count("GET") == 5
    assert first["completed_passages"] == 0 and len(first["errors"]) == 5
    assert all("credit_balance_exhausted" in error for error in first["errors"])
    assert all("insufficient_quota" in error for error in first["errors"])
    events = [
        json.loads(line.removeprefix("[lecture-qa] "))
        for line in capsys.readouterr().err.splitlines()
    ]
    failures = [event for event in events if event.get("status") == "failed"]
    assert len(failures) == 5
    assert all(
        event["provider_diagnostic"]["error"]["code"] == "credit_balance_exhausted"
        for event in failures
    )
    root = Path(first["output"])
    original_jobs = {path: path.read_bytes() for path in (root / "jobs").glob("*.json")}
    for path in original_jobs:
        job = read_json(path)
        assert job["provider_response"]["error"] == QUOTA_ERROR
        assert job["provider_response_sha256"] == fingerprint(job["provider_response"])
    configuration = (root / "configuration.json").read_bytes()
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Repeated HTTP"))
    second = generate.generate_bank(config)
    assert second["identity"] == first["identity"]
    assert second["requests_processed_this_run"] == 0
    assert second["errors"] == first["errors"]
    assert "not automatically resubmitted" in second["note"]
    assert "can still duplicate" not in second["note"]
    assert (root / "configuration.json").read_bytes() == configuration
    assert all(path.read_bytes() == content for path, content in original_jobs.items())


def test_incomplete_response_reports_its_reason():
    response = {
        "status": "incomplete",
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": None,
    }
    with pytest.raises(ValueError, match="incomplete_reason.*max_output_tokens"):
        generate._response_text(response, "responses")


@pytest.mark.parametrize(
    "value",
    [None, "unexpected", [], 17, {"code": {}, "type": [], "message": None, "reason": False}],
)
def test_malformed_optional_diagnostics_do_not_hide_the_failed_status(value):
    response = {"status": "failed", "error": value, "incomplete_details": value}
    assert generate.provider_diagnostic(response) == {}
    with pytest.raises(ValueError, match="Teacher response was not completed: failed$"):
        generate._response_text(response, "responses")


def test_diagnostics_allowlist_redact_before_truncation_and_bound_each_field(monkeypatch):
    key = "custom-credential-without-an-sk-prefix-123456789"
    monkeypatch.setenv("WV_TEST_TEACHER_KEY", key)
    response = {
        "error": {
            "code": "quota_error",
            "type": "limit",
            "param": "p" * 110 + key,
            "message": f"{key} sk-proj-recognizablecredential123 Bearer opaque.token " + "x" * 2000,
            "private_metadata": "must not be copied",
        },
        "incomplete_details": {"reason": "r" * 200, "private_metadata": "also omit"},
    }
    diagnostic = generate.provider_diagnostic(response, {"api_key_env": "WV_TEST_TEACHER_KEY"})
    encoded = json.dumps(diagnostic)
    assert key not in encoded and "custom-credential" not in encoded
    assert "recognizablecredential" not in encoded and "opaque.token" not in encoded
    assert "private_metadata" not in encoded
    assert diagnostic["error"]["param"] == "p" * 110 + "[REDACTED]"
    assert len(diagnostic["error"]["message"]) == 512
    assert len(diagnostic["incomplete_reason"]) == 128
    assert diagnostic["error"]["message"].endswith("...")


@pytest.mark.parametrize("output", [None, [{"type": "message", "content": None}]])
def test_offline_review_displays_sanitized_failed_diagnostic_with_null_output(
    tmp_path, monkeypatch, output
):
    config, _ = prepared(tmp_path)
    key = "nonstandard-test-credential-to-redact"
    monkeypatch.setenv("WV_TEST_TEACHER_KEY", key)
    config["teacher"]["api_key_env"] = "WV_TEST_TEACHER_KEY"
    response = provider_response([], status="failed")
    response.update(
        output=output,
        error={**QUOTA_ERROR, "message": f"{key} <script>unsafe()</script> credits exhausted"},
        incomplete_details=None,
    )
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: response)
    report = generate.generate_bank(config)
    assert "can still duplicate" in report["note"]
    assert key not in json.dumps(report)
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Review made HTTP"))
    result = generation_review.build_review(config, Path(report["output"]))
    packet = read_json(Path(result["output"]) / "packet.json")
    assert packet["sources"][0]["status"] == "error"
    assert packet["sources"][0]["proposal_count"] is None
    assert (
        packet["sources"][0]["provider_diagnostic"]["error"]["code"] == "credit_balance_exhausted"
    )
    assert packet["proposals"] == []
    assert key not in json.dumps(packet)
    page = Path(result["index"]).read_text()
    assert "credit_balance_exhausted" in page
    assert "&lt;script&gt;" in page and "<script>unsafe()" not in page
    assert key not in page
