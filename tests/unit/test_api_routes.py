"""HTTP presentation tests use in-process ASGI and a controlled application."""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass, field
from threading import Event, get_ident

import pytest
from fastapi.testclient import TestClient
from pytest_socket import SocketBlockedError

from tests.fakes import FakeEncoder
from wikivector.api.app import create_app
from wikivector.api.records import ExportDownload, SearchRequest, SelectionCreateRequest
from wikivector.catalog.errors import (
    CatalogConflict,
    CatalogNotFound,
    CatalogUnavailable,
    SchemaMismatch,
)
from wikivector.contracts import QueryPhrase, QuerySpec

JOB = "selection-job:v1:" + "1" * 64
RELEASE = "catalog-release:v1:" + "2" * 64
PASSAGE = "passage:v1:" + "3" * 64
DOCUMENT = "document:v1:" + "4" * 64


@dataclass
class Application:
    ready: bool = False
    started: int = 0
    closed: int = 0
    calls: list = field(default_factory=list)
    failure: Exception | None = None

    def startup(self):
        self.started += 1

    def close(self):
        self.closed += 1

    def readiness(self):
        return {"ready": self.ready, "reason": "active" if self.ready else "no active release"}

    def record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs, get_ident()))
        if self.failure is not None:
            raise self.failure
        return {"operation": name, "job_id": JOB, "release_id": RELEASE}

    def search(self, request):
        self.record("search", request)
        return {
            "mode": "bounded_ann",
            "candidate_limit_per_phrase": request.candidate_limit_per_phrase,
            "result_limit": request.result_limit,
            "members": [],
        }

    def submit_selection(self, request):
        return self.record("submit", request)

    def selection_status(self, job_id):
        return self.record("status", job_id)

    def selection_results(self, job_id, *, cursor, limit):
        return self.record("results", job_id, cursor=cursor, limit=limit)

    def selection_export(self, job_id, *, format, part):
        self.record("export", job_id, format=format, part=part)
        if part is None:
            return {"parts": [{"part": 0}], "format": format}
        if format == "jsonl":
            return ExportDownload(
                b'{"passage_id":"saved"}\n', "application/x-ndjson", "part-0.jsonl"
            )
        return ExportDownload(b"PAR1controlled", "application/vnd.apache.parquet", "part-0.parquet")

    def cancel_selection(self, job_id):
        return self.record("cancel", job_id)

    def resume_selection(self, job_id):
        return self.record("resume", job_id)

    def passage(self, passage_id, *, release_id):
        return self.record("passage", passage_id, release_id=release_id)

    def document(self, document_id, *, release_id):
        return self.record("document", document_id, release_id=release_id)

    def release(self, release_id):
        return self.record("release", release_id)


def query():
    return QuerySpec(
        query_id="http-test",
        embedding=FakeEncoder().specification,
        phrases=(QueryPhrase(phrase_id="a", text="alpha", threshold=0.8),),
    )


@pytest.fixture
def context():
    application = Application()
    with TestClient(create_app(application)) as client:
        yield application, client
    assert application.started == application.closed == 1


def test_offline_tcp_socket_prohibition_is_preserved(pytestconfig):
    if pytestconfig.getoption("--disable-socket"):
        with pytest.raises(SocketBlockedError):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_liveness_is_independent_and_readiness_tracks_activation(context):
    application, client = context
    assert client.get("/health/live").json()["alive"] is True
    assert client.get("/health/ready").status_code == 503
    assert not application.calls
    application.ready = True
    assert client.get("/health/ready").status_code == 200


def test_search_strict_json_accepts_tuple_fields_and_declares_limits(context):
    application, client = context
    request = SearchRequest(query=query(), candidate_limit_per_phrase=7, result_limit=3)
    result = client.post("/v1/search", json=request.model_dump(mode="json"))
    assert result.status_code == 200, result.text
    assert result.json() == {
        "mode": "bounded_ann",
        "candidate_limit_per_phrase": 7,
        "result_limit": 3,
        "members": [],
    }
    call = application.calls[-1]
    assert isinstance(call[1][0], SearchRequest)
    assert call[1][0] == request
    assert call[3] != get_ident()


def test_omitted_and_null_release_delegate_to_server_default(context):
    application, client = context
    payload = SearchRequest(query=query()).model_dump(mode="json")
    assert payload["release"] is None
    for explicit_null in (False, True):
        body = dict(payload)
        if not explicit_null:
            del body["release"]
        response = client.post("/v1/search", json=body)
        assert response.status_code == 200, response.text
        assert application.calls[-1][1][0].release is None
    selection = SelectionCreateRequest(query=query(), idempotency_key="uses-server-label")
    assert selection.release is None
    response = client.post("/v1/selections", json=selection.model_dump(mode="json"))
    assert response.status_code == 202
    assert application.calls[-1][1][0].release is None
    payload["release"] = {}
    assert client.post("/v1/search", json=payload).status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("candidate_limit_per_phrase", 0),
        ("candidate_limit_per_phrase", 1001),
        ("candidate_limit_per_phrase", True),
        ("result_limit", "3"),
        ("result_limit", 1001),
        ("hnsw_ef", 15),
        ("namespace", "prod"),
    ],
)
def test_invalid_search_limits_and_namespace_are_rejected(context, field, value):
    application, client = context
    payload = SearchRequest(query=query()).model_dump(mode="json")
    payload[field] = value
    result = client.post("/v1/search", json=payload)
    assert result.status_code == 422
    assert not application.calls


@pytest.mark.parametrize(
    "mutation", ["duplicate", "missing_threshold", "nan", "unsupported_filter", "empty"]
)
def test_query_contract_validation_happens_before_application(context, mutation):
    application, client = context
    payload = SearchRequest(query=query()).model_dump(mode="json")
    phrase = payload["query"]["phrases"][0]
    if mutation == "duplicate":
        payload["query"]["phrases"].append(phrase)
    elif mutation == "missing_threshold":
        phrase["threshold"] = None
    elif mutation == "nan":
        phrase["threshold"] = float("nan")
    elif mutation == "unsupported_filter":
        payload["query"]["filters"] = {"all": [{"op": "eq", "field": "unknown", "value": "x"}]}
    else:
        payload["query"]["phrases"] = []
    result = client.post(
        "/v1/search", content=json.dumps(payload), headers={"Content-Type": "application/json"}
    )
    assert result.status_code == 422
    assert not application.calls


def test_selection_submission_status_results_cancel_resume_are_thin(context):
    application, client = context
    request = SelectionCreateRequest(query=query(), idempotency_key="request-1")
    response = client.post("/v1/selections", json=request.model_dump(mode="json"))
    assert response.status_code == 202
    assert application.calls[-1][1] == (request,)
    assert client.get(f"/v1/selections/{JOB}").status_code == 200
    assert (
        client.get(
            f"/v1/selections/{JOB}/results", params={"cursor": "bound-cursor", "limit": 7}
        ).status_code
        == 200
    )
    assert application.calls[-1][2] == {"cursor": "bound-cursor", "limit": 7}
    assert client.post(f"/v1/selections/{JOB}/cancel").status_code == 200
    assert client.post(f"/v1/selections/{JOB}/resume").status_code == 200
    assert [item[0] for item in application.calls] == [
        "submit",
        "status",
        "results",
        "cancel",
        "resume",
    ]


@pytest.mark.parametrize("format,magic", [("jsonl", b'{"passage_id"'), ("parquet", b"PAR1")])
def test_export_returns_manifest_or_committed_part_bytes(context, format, magic):
    application, client = context
    listing = client.get(f"/v1/selections/{JOB}/export", params={"format": format})
    assert listing.status_code == 200 and listing.json()["parts"] == [{"part": 0}]
    part = client.get(f"/v1/selections/{JOB}/export", params={"format": format, "part": 0})
    assert part.status_code == 200 and part.content.startswith(magic)
    assert part.headers["content-disposition"] == f'attachment; filename="part-0.{format}"'
    assert application.calls[-1][2] == {"format": format, "part": 0}


def test_lookup_routes_preserve_explicit_release(context):
    application, client = context
    assert client.get(f"/v1/passages/{PASSAGE}", params={"release_id": RELEASE}).status_code == 200
    assert application.calls[-1][2] == {"release_id": RELEASE}
    assert (
        client.get(f"/v1/documents/{DOCUMENT}", params={"release_id": RELEASE}).status_code == 200
    )
    assert client.get(f"/v1/releases/{RELEASE}").status_code == 200
    canonical = "canonical-" + DOCUMENT
    assert (
        client.get(f"/v1/documents/{canonical}", params={"release_id": RELEASE}).status_code == 200
    )
    assert [item[0] for item in application.calls] == ["passage", "document", "release", "document"]


@pytest.mark.parametrize(
    "path",
    [
        "/v1/selections/bad",
        f"/v1/selections/{JOB}/results?limit=0",
        f"/v1/selections/{JOB}/results?limit=1001",
        f"/v1/selections/{JOB}/export?format=csv",
        f"/v1/selections/{JOB}/export?part=-1",
        f"/v1/passages/{PASSAGE}?release_id=bad",
    ],
)
def test_path_and_pagination_validation(context, path):
    application, client = context
    assert client.get(path).status_code == 422
    assert not application.calls


@pytest.mark.parametrize(
    "error,status,code",
    [
        (CatalogNotFound("missing"), 404, "not_found"),
        (CatalogConflict("different payload"), 409, "conflict"),
        (ValueError("invalid embedding"), 422, "invalid_request"),
        (CatalogUnavailable("private DSN"), 503, "unavailable"),
        (SchemaMismatch("upgrade"), 503, "unavailable"),
    ],
)
def test_domain_failures_map_to_status_without_credentials(context, error, status, code):
    application, client = context
    application.failure = error
    result = client.get(f"/v1/selections/{JOB}")
    assert result.status_code == status
    assert result.json()["error"]["code"] == code
    assert "private DSN" not in result.text


def test_non_json_and_malformed_json_are_rejected(context):
    application, client = context
    assert client.post("/v1/search", content="not-json").status_code == 415
    assert (
        client.post(
            "/v1/search", content="{", headers={"Content-Type": "application/json"}
        ).status_code
        == 422
    )
    assert not application.calls


def test_duplicate_json_keys_are_rejected_before_submission(context):
    application, client = context
    raw = SearchRequest(query=query()).model_dump_json()
    raw = '{"result_limit":1,' + raw[1:]
    result = client.post("/v1/search", content=raw, headers={"Content-Type": "application/json"})
    assert result.status_code == 422 and "duplicate" in result.text
    assert not application.calls


def test_request_body_limits_check_declared_and_streamed_bytes():
    application = Application()
    with TestClient(create_app(application, maximum_request_bytes=1024)) as client:
        direct = client.post(f"/v1/selections/{JOB}/cancel", content=b"x" * 1025)
        assert direct.status_code == 413
        chunked = client.post(
            f"/v1/selections/{JOB}/cancel", content=iter([b"x" * 700, b"y" * 700])
        )
        assert chunked.status_code == 413
    assert not application.calls


def test_liveness_survives_saturated_application_executor():
    application = Application()
    started = Event()
    finish = Event()
    original = application.selection_status

    def blocking(job_id):
        started.set()
        assert finish.wait(5)
        return original(job_id)

    application.selection_status = blocking
    from concurrent.futures import ThreadPoolExecutor

    with TestClient(create_app(application, workers=1, pending_requests=0)) as client:
        with ThreadPoolExecutor(max_workers=1) as calls:
            future = calls.submit(client.get, f"/v1/selections/{JOB}")
            try:
                assert started.wait(5)
                assert client.get("/health/live").status_code == 200
                rejected = client.get(f"/v1/selections/{JOB}")
                assert rejected.status_code == 503
                assert rejected.headers["retry-after"] == "1"
            finally:
                finish.set()
            assert future.result(5).status_code == 200


def test_openapi_resolves_strict_input_schemas(context):
    application, client = context
    schema = client.get("/openapi.json").json()
    reference = schema["paths"]["/v1/search"]["post"]["requestBody"]["content"]["application/json"][
        "schema"
    ]["$ref"]
    assert reference == "#/components/schemas/SearchRequest"
    assert "QuerySpec" in schema["components"]["schemas"]
    assert schema["components"]["schemas"]["SearchRequest"]["additionalProperties"] is False
    assert {"type": "null"} in schema["components"]["schemas"]["SearchRequest"]["properties"][
        "release"
    ]["anyOf"]
    assert not application.calls


def test_startup_schema_mismatch_is_not_silently_migrated():
    application = Application()

    def mismatch():
        raise SchemaMismatch("run explicit migration")

    application.startup = mismatch
    with (
        pytest.raises(SchemaMismatch, match="explicit migration"),
        TestClient(create_app(application)),
    ):
        pytest.fail("an incompatible schema must prevent application startup")
    assert application.closed == 1


@pytest.mark.parametrize("filename", ["../secret", ".hidden", 'a".jsonl', "x\nheader", "a/b"])
def test_export_filename_cannot_inject_path_or_response_headers(filename):
    with pytest.raises(ValueError, match="filename"):
        ExportDownload(b"", "application/x-ndjson", filename)
