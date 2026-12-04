"""API scoring and saved-query retry regressions, without a model or services."""

from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

from tests.fakes import SavedQueryEncoder
from tests.job_fixtures import job_artifacts
from tests.service_fixtures import build_binding
from wikivector.api.app import create_app
from wikivector.api.encoding import controlled_query_profile
from wikivector.api.records import SearchRequest, SelectionCreateRequest
from wikivector.catalog.repository import Catalog
from wikivector.catalog.serving import SubmissionIntent
from wikivector.contracts import QueryPhrase, QuerySpec
from wikivector.embedding.input import InputPolicy
from wikivector.index.corpus import CommittedCorpus
from wikivector.index.records import AnnHit
from wikivector.jobs.records import JobSnapshot, ReleaseSelector
from wikivector.service.application import ServiceApplication


def test_http_best_match_is_strongest_qualifying_phrase_even_if_other_phrase_found_candidate(
    tmp_path, monkeypatch
):
    artifacts = job_artifacts(tmp_path)
    registered = build_binding(artifacts)
    corpus = CommittedCorpus.load(artifacts.source_store, artifacts.release)
    point = next(point for point in corpus.points if np.array_equal(point.vector, [1.0, 0.0, 0.0]))

    class CandidateIndex:
        """A supplies the candidate; B's ANN call misses it in this controlled case."""

        calls = 0

        def ready(self, corpus, *, spec):
            return True

        def query(self, corpus, vector, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return (AnnHit(passage_id=point.passage.passage_id, score=0.92),)
            return ()

    index = CandidateIndex()
    query = QuerySpec(
        query_id="best-qualifying-phrase-http-regression",
        embedding=artifacts.release.embedding,
        phrases=(
            QueryPhrase(phrase_id="A", text="Closer but below its threshold", threshold=0.95),
            QueryPhrase(phrase_id="B", text="Qualifies with its own threshold", threshold=0.85),
        ),
    )
    encoder = SavedQueryEncoder(
        registered.binding.query_profile,
        {
            query.phrases[0].text: (0.92, math.sqrt(1.0 - 0.92**2), 0.0),
            query.phrases[1].text: (0.87, 0.0, math.sqrt(1.0 - 0.87**2)),
        },
    )
    catalog = Catalog("postgresql://unused.invalid/wikivector")
    application = ServiceApplication(
        catalog, artifacts.source_store, artifacts.result_store, index, encoder
    )
    monkeypatch.setattr(catalog, "check_schema", lambda: None)
    monkeypatch.setattr(application.serving, "get", lambda identity: registered)
    request = SearchRequest(
        query=query,
        release=ReleaseSelector(release_id=artifacts.release.release_id),
        candidate_limit_per_phrase=1,
        result_limit=1,
    )

    with TestClient(create_app(application)) as client:
        response = client.post("/v1/search", json=request.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        result = response.json()

    assert result["candidate_counts"] == {"A": 1, "B": 0}
    assert result["unique_candidates"] == 1
    assert len(result["members"]) == 1
    member = result["members"][0]
    assert member["passage"]["passage_id"] == point.passage.passage_id
    # These are the exact persisted float32 coordinates promoted to the
    # authoritative float64 accumulation rule, not a permissive score epsilon.
    assert float(np.float32(0.92)) < 0.95
    expected_score = float(np.float32(0.87))
    assert member["matches"] == [
        {"schema_version": 1, "phrase_id": "B", "score": expected_score, "threshold": 0.85}
    ]
    assert member["best_phrase_id"] == "B"
    assert member["best_score"] == expected_score
    assert encoder.calls == 1 and index.calls == 2


def test_http_retry_with_saved_query_does_not_require_current_encoder_profile(
    tmp_path, monkeypatch
):
    artifacts = job_artifacts(tmp_path)
    registered = build_binding(artifacts)
    request = SelectionCreateRequest(
        query=artifacts.prepared.query,
        idempotency_key=artifacts.request.idempotency_key,
        release=ReleaseSelector(release_id=artifacts.release.release_id),
    )
    intent = SubmissionIntent(
        request=request,
        binding=registered.binding,
        prepared=artifacts.prepared,
        artifact=artifacts.prepared_ref,
    )
    # Simulate restarting with a different CPU configuration and an unavailable
    # model. The accepted query artifact, not that current encoder, owns retry.
    changed_profile = controlled_query_profile(
        artifacts.release.embedding, InputPolicy(), cpu_threads=2
    )
    assert changed_profile != registered.binding.query_profile
    encoder = SavedQueryEncoder(changed_profile, {}, closed=True)
    catalog = Catalog("postgresql://unused.invalid/wikivector")
    application = ServiceApplication(
        catalog, artifacts.source_store, artifacts.result_store, None, encoder
    )
    monkeypatch.setattr(catalog, "check_schema", lambda: None)
    monkeypatch.setattr(application.serving, "reserve", lambda *args, **kwargs: intent)
    queued = []

    class Queue:
        def __init__(self, supplied_catalog):
            assert supplied_catalog is catalog

        def enqueue(self, submitted):
            queued.append(submitted)
            assert submitted.prepared_query == artifacts.prepared
            assert submitted.release.release_id == artifacts.release.release_id
            return JobSnapshot.model_validate(
                {
                    **artifacts.job.model_dump(),
                    "request": submitted,
                    "request_sha256": submitted.request_sha256,
                }
            )

    monkeypatch.setattr("wikivector.service.application.JobQueue", Queue)
    with TestClient(create_app(application)) as client:
        response = client.post("/v1/selections", json=request.model_dump(mode="json"))
        assert response.status_code == 202, response.text
        assert response.json()["prepared_query_id"] == artifacts.prepared.prepared_query_id
        assert response.json()["release_id"] == artifacts.release.release_id
    assert len(queued) == 1
    assert encoder.calls == 0
