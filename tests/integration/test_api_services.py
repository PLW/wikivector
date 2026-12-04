"""HTTP correctness against actual PostgreSQL and Qdrant, using controlled vectors.

The six-row collection verifies contracts and source hydration. It deliberately
does not establish ANN approximation quality; that uses the separate benchmark.
No model or tokenizer is downloaded by this suite.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from tests.fakes import FakeEncoder, SavedQueryEncoder
from tests.job_fixtures import EXAMPLES, JobArtifacts, job_artifacts
from wikivector.api.app import create_app
from wikivector.api.encoding import controlled_query_profile
from wikivector.api.records import SearchRequest, SelectionCreateRequest
from wikivector.catalog.repository import Catalog
from wikivector.cli import main
from wikivector.contracts import QueryPhrase, QuerySpec
from wikivector.embedding.input import InputPolicy
from wikivector.filters import EqFilter, FilterSpec, matches_filter
from wikivector.index.corpus import CommittedCorpus
from wikivector.index.qdrant import QdrantIndex
from wikivector.index.records import IndexSpecification
from wikivector.jobs.artifacts import load_job_input, publish_catalog_release
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobOptions, ReleaseSelector
from wikivector.jobs.worker import SelectionWorker
from wikivector.selection.export import SelectionExportReader
from wikivector.selection.reference import reference_select
from wikivector.service.application import ServiceApplication, publish_serving_release
from wikivector.storage.demo import prepare_oracle_inputs
from wikivector.storage.importer import publish_passage_run

pytestmark = pytest.mark.integration


@dataclass
class Environment:
    catalog: Catalog
    index: QdrantIndex
    spec: IndexSpecification
    artifacts: JobArtifacts
    corpus: CommittedCorpus
    encoder: SavedQueryEncoder
    application: ServiceApplication
    client: TestClient
    collections: list[str] = field(default_factory=list)

    def activate(self):
        binding = publish_serving_release(
            self.catalog,
            self.artifacts.source_store,
            self.index,
            self.artifacts.release.release_id,
            self.encoder.profile,
            index_spec=self.spec,
        )
        self.collections.append(binding.binding.validation.collection_name)
        self.catalog.activate("dev", "default", self.artifacts.release.release_id)
        return binding

    def submit(self, *, key="http-job", query=None, release=None):
        request = SelectionCreateRequest(
            query=query or self.artifacts.prepared.query,
            idempotency_key=key,
            release=release or ReleaseSelector(active_label="default"),
            options=JobOptions(passage_block_size=2, phrase_batch_size=1, part_rows=2),
        )
        response = self.client.post("/v1/selections", json=request.model_dump(mode="json"))
        assert response.status_code == 202, response.text
        return response.json(), request

    def finish(self, job_id):
        outcome = SelectionWorker(
            JobQueue(self.catalog), self.artifacts.source_store, self.artifacts.result_store
        ).run_once("http-integration-worker", job_id=job_id)
        assert outcome.accepted, outcome
        return outcome.job


@pytest.fixture
def environment(tmp_path: Path):
    dsn = os.environ.get("WV_CATALOG_TEST_DSN") or os.environ.get("WV_TEST_POSTGRES_DSN")
    url = os.environ.get("WV_TEST_QDRANT_URL")
    if not dsn or not url:
        pytest.skip("live HTTP tests require explicit PostgreSQL and Qdrant endpoints")
    catalog = Catalog(dsn, schema="test_http_" + uuid.uuid4().hex)
    index = QdrantIndex(url)
    spec = IndexSpecification(collection_prefix="test_http_" + uuid.uuid4().hex[:16])
    catalog.migrate()
    artifacts = job_artifacts(tmp_path / "artifacts")
    catalog.register_release(artifacts.release, artifacts.release_ref)
    corpus = CommittedCorpus.load(artifacts.source_store, artifacts.release)
    profile = controlled_query_profile(artifacts.release.embedding, InputPolicy())
    vectors = np.load(EXAMPLES / "phase4/storage-query-vectors.npy", allow_pickle=False)
    encoder = SavedQueryEncoder(
        profile,
        {
            phrase.text: tuple(float(value) for value in vector)
            for phrase, vector in zip(artifacts.prepared.query.phrases, vectors, strict=True)
        },
    )
    application = ServiceApplication(
        catalog, artifacts.source_store, artifacts.result_store, index, encoder
    )
    state = None
    try:
        with TestClient(create_app(application)) as client:
            state = Environment(
                catalog, index, spec, artifacts, corpus, encoder, application, client
            )
            yield state
    finally:
        if state is not None:
            for collection in set(state.collections):
                index.transport.request("DELETE", f"/collections/{collection}")
        with catalog.connection(check=False) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(catalog.schema))
            )


@pytest.fixture
def active(environment):
    environment.activate()
    return environment


def test_readiness_before_import_activation_and_after_service_loss(environment):
    state = environment
    assert state.client.get("/health/live").status_code == 200
    assert state.client.get("/health/ready").status_code == 503
    binding = publish_serving_release(
        state.catalog,
        state.artifacts.source_store,
        state.index,
        state.artifacts.release.release_id,
        state.encoder.profile,
        index_spec=state.spec,
    )
    state.collections.append(binding.binding.validation.collection_name)
    assert state.client.get("/health/ready").status_code == 503
    state.catalog.activate("dev", "default", state.artifacts.release.release_id)
    ready = state.client.get("/health/ready")
    assert ready.status_code == 200, ready.text
    assert ready.json()["query_profile_id"] == state.encoder.profile.profile_id
    assert state.encoder.calls == 0
    name = binding.binding.validation.collection_name
    state.index.transport.request("DELETE", f"/collections/{name}")
    state.collections.remove(name)
    assert state.client.get("/health/ready").status_code == 503
    assert state.client.get("/health/live").status_code == 200


def test_omitted_release_uses_configured_nondefault_active_label(environment):
    state = environment
    state.application.label = "stable"
    binding = publish_serving_release(
        state.catalog,
        state.artifacts.source_store,
        state.index,
        state.artifacts.release.release_id,
        state.encoder.profile,
        index_spec=state.spec,
    )
    state.collections.append(binding.binding.validation.collection_name)
    state.catalog.activate("dev", "stable", state.artifacts.release.release_id)
    assert state.client.get("/health/ready").status_code == 200
    query = state.artifacts.prepared.query
    search = SearchRequest(query=query)
    payload = search.model_dump(mode="json", exclude={"release"})
    response = state.client.post("/v1/search", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["release_id"] == state.artifacts.release.release_id
    submission = SelectionCreateRequest(query=query, idempotency_key="nondefault-label")
    response = state.client.post("/v1/selections", json=submission.model_dump(mode="json"))
    assert response.status_code == 202, response.text
    assert response.json()["release_id"] == state.artifacts.release.release_id


def test_search_bounds_unique_phrase_hits_and_complete_source_hydration(active):
    state = active
    first = state.artifacts.prepared.query.phrases[0]
    query = QuerySpec(
        query_id="duplicate-phrase-vectors",
        embedding=state.artifacts.release.embedding,
        phrases=(
            first,
            QueryPhrase(phrase_id="also-x", text=first.text, threshold=first.threshold),
        ),
    )
    request = SearchRequest(query=query, candidate_limit_per_phrase=6, result_limit=100)
    response = state.client.post("/v1/search", json=request.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "bounded_ann" and result["exhaustive"] is False
    assert result["candidate_limit_per_phrase"] == 6 and result["result_limit"] == 100
    assert result["unique_candidates"] <= 6
    assert result["members"]
    identities = [item["passage"]["passage_id"] for item in result["members"]]
    assert len(identities) == len(set(identities))
    for member in result["members"]:
        passage = member["passage"]
        expected = state.corpus.by_passage_id[passage["passage_id"]]
        assert passage == expected.passage.model_dump(mode="json")
        assert member["occurrences"] == [
            item.model_dump(mode="json") for item in expected.occurrences
        ]
        assert {item["phrase_id"] for item in member["matches"]} == {first.phrase_id, "also-x"}
        assert member["best_phrase_id"] == min(first.phrase_id, "also-x")
        lookup = state.client.get(
            f"/v1/passages/{passage['passage_id']}", params={"release_id": result["release_id"]}
        )
        assert lookup.json()["passage"] == passage
        document = state.client.get(
            f"/v1/documents/{passage['document_id']}", params={"release_id": result["release_id"]}
        )
        assert document.status_code == 200
        revisions = [item["document"]["source"] for item in document.json()["documents"]]
        assert member["occurrences"][0]["revision"] in revisions
        canonical = state.client.get(
            f"/v1/documents/{passage['canonical_document_id']}",
            params={"release_id": result["release_id"]},
        )
        assert canonical.status_code == 200, canonical.text
        documents = canonical.json()["documents"]
        assert len(documents) == 1
        text = documents[0]["document"]["document"]["text"]
        assert text[passage["char_start"] : passage["char_end"]] == passage["text"]
    limited = SearchRequest(query=query, candidate_limit_per_phrase=1, result_limit=1)
    result = state.client.post("/v1/search", json=limited.model_dump(mode="json")).json()
    assert len(result["members"]) <= 1
    assert all(value <= 1 for value in result["candidate_counts"].values())


def test_supported_filters_and_absent_metadata_match_cpu_truth(active):
    state = active
    title = state.corpus.points[0].passage.title
    original = state.artifacts.prepared.query
    for filters in (
        FilterSpec(all=(EqFilter(op="eq", field="title", value=title),)),
        FilterSpec(all=(EqFilter(op="eq", field="categories", value="absent-category"),)),
    ):
        query = QuerySpec(
            query_id="filter",
            embedding=original.embedding,
            filters=filters,
            phrases=tuple(
                QueryPhrase(phrase_id=item.phrase_id, text=item.text, threshold=-1.0)
                for item in original.phrases
            ),
        )
        request = SearchRequest(query=query, candidate_limit_per_phrase=100, result_limit=100)
        response = state.client.post("/v1/search", json=request.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        actual = {item["passage"]["passage_id"] for item in response.json()["members"]}
        expected = {
            point.passage.passage_id
            for point in state.corpus.points
            if matches_filter(filters, point.passage.filter_metadata())
        }
        assert actual == expected


def test_incompatible_embedding_and_query_profile_fail_before_search(active):
    state = active
    query = QuerySpec(
        query_id="wrong-space",
        embedding=FakeEncoder().specification,
        phrases=state.artifacts.prepared.query.phrases,
    )
    response = state.client.post(
        "/v1/search", json=SearchRequest(query=query).model_dump(mode="json")
    )
    assert response.status_code == 422
    assert state.encoder.calls == 0
    state.encoder.profile = controlled_query_profile(
        state.artifacts.release.embedding, InputPolicy(), cpu_threads=2
    )
    assert state.client.get("/health/ready").status_code == 503
    response = state.client.post(
        "/v1/search",
        json=SearchRequest(query=state.artifacts.prepared.query).model_dump(mode="json"),
    )
    assert response.status_code == 422
    assert state.encoder.calls == 0


def test_concurrent_idempotent_submission_saves_one_query_and_conflicts_changed_payload(active):
    state = active
    request = SelectionCreateRequest(
        query=state.artifacts.prepared.query, idempotency_key="same-key"
    )
    payload = request.model_dump(mode="json")
    with ThreadPoolExecutor(max_workers=2) as calls:
        responses = list(
            calls.map(lambda _: state.client.post("/v1/selections", json=payload), range(2))
        )
    assert all(response.status_code == 202 for response in responses), [
        item.text for item in responses
    ]
    assert responses[0].json()["job_id"] == responses[1].json()["job_id"]
    assert state.encoder.calls == 1
    job = JobQueue(state.catalog).get(responses[0].json()["job_id"])
    assert job.request.prepared_query.vectors == state.artifacts.prepared.vectors
    payload["query"]["phrases"][0]["threshold"] = 0.5
    conflict = state.client.post("/v1/selections", json=payload)
    assert conflict.status_code == 409
    assert state.encoder.calls == 1


def test_cancel_resume_incomplete_gate_and_file_pagination_cli_agreement(active, capsys):
    state = active
    submitted, _ = state.submit()
    job_id = submitted["job_id"]
    for suffix in ("results", "export"):
        assert state.client.get(f"/v1/selections/{job_id}/{suffix}").status_code == 409
    assert state.client.post(f"/v1/selections/{job_id}/cancel").json()["state"] == "cancelled"
    assert state.client.post(f"/v1/selections/{job_id}/resume").json()["state"] == "queued"
    job = state.finish(job_id)
    assert job.output is not None
    reference = reference_select(
        load_job_input(state.artifacts.source_store, state.artifacts.result_store, job)
    )
    assert state.client.get(f"/v1/selections/{job_id}").json()["state"] == "completed"
    members = []
    cursor = None
    while True:
        parameters = {"limit": 1}
        if cursor is not None:
            parameters["cursor"] = cursor
        response = state.client.get(f"/v1/selections/{job_id}/results", params=parameters)
        assert response.status_code == 200, response.text
        page = response.json()
        assert page["mode"] == "exhaustive" and page["completion"] == "complete"
        members.extend(page["members"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert members == [item.model_dump(mode="json") for item in reference.members]
    assert len({item["passage"]["passage_id"] for item in members}) == len(members)
    for format in ("jsonl", "parquet"):
        listing = state.client.get(
            f"/v1/selections/{job_id}/export", params={"format": format}
        ).json()
        decoded = []
        for part in listing["parts"]:
            response = state.client.get(part["url"])
            assert response.status_code == 200
            assert hashlib.sha256(response.content).hexdigest() == part["artifact"]["sha256"]
            if format == "jsonl":
                decoded.extend(json.loads(line) for line in response.content.splitlines())
            else:
                table = pq.read_table(io.BytesIO(response.content))
                decoded.extend(json.loads(row) for row in table.column("record_json").to_pylist())
        assert decoded == members
        assert listing["manifest"]["members_sha256"] == reference.members_sha256
    capsys.readouterr()
    code = main(
        [
            "jobs",
            "verify",
            "--schema",
            state.catalog.schema,
            "--source-store",
            str(state.artifacts.source_store.root),
            "--result-store",
            str(state.artifacts.result_store.root),
            "--job-id",
            job_id,
            "--json",
        ]
    )
    assert code == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["verification"]["members_sha256"] == reference.members_sha256
    assert verified["verification"]["selection_id"] == reference.selection_id
    assert state.encoder.calls == 1


def test_cursors_bind_job_even_when_saved_query_and_release_match(active):
    state = active
    first, _ = state.submit(key="first-job")
    second, _ = state.submit(key="second-job")
    state.finish(first["job_id"])
    state.finish(second["job_id"])
    page = state.client.get(f"/v1/selections/{first['job_id']}/results", params={"limit": 1}).json()
    cursor = page["next_cursor"]
    assert cursor is not None
    rejected = state.client.get(
        f"/v1/selections/{second['job_id']}/results", params={"cursor": cursor}
    )
    assert rejected.status_code == 422 and "another job" in rejected.text
    assert (
        state.client.get(
            f"/v1/selections/{first['job_id']}/results", params={"cursor": "not-a-cursor"}
        ).status_code
        == 422
    )


def test_active_release_changes_preserve_saved_job_and_previous_collection(active, tmp_path):
    state = active
    first, request = state.submit(key="pinned-job")
    run, vectors, ids, embedding = prepare_oracle_inputs(EXAMPLES, tmp_path / "replacement")
    published = publish_passage_run(
        state.artifacts.source_store,
        run_root=run,
        vectors_path=vectors,
        vector_ids_path=ids,
        embedding=embedding,
        partition_rows=3,
    )
    release, artifact = publish_catalog_release(state.artifacts.source_store, [published.release])
    assert release.release_id != state.artifacts.release.release_id
    state.catalog.register_release(release, artifact)
    binding = publish_serving_release(
        state.catalog,
        state.artifacts.source_store,
        state.index,
        release.release_id,
        state.encoder.profile,
        index_spec=state.spec,
    )
    state.collections.append(binding.binding.validation.collection_name)
    state.catalog.activate("dev", "default", release.release_id)
    assert state.client.get("/health/ready").json()["release_id"] == release.release_id
    retry = state.client.post("/v1/selections", json=request.model_dump(mode="json"))
    assert retry.status_code == 202
    assert retry.json()["release_id"] == first["release_id"]
    assert state.encoder.calls == 1
    next_job, _ = state.submit(key="new-release-job")
    assert next_job["release_id"] == release.release_id
    assert next_job["release_id"] != first["release_id"]
    state.finish(first["job_id"])
    results = state.client.get(f"/v1/selections/{first['job_id']}/results").json()
    assert results["release_id"] == first["release_id"]
    for identity in (first["release_id"], release.release_id):
        assert state.client.get(f"/v1/releases/{identity}").status_code == 200
    state.catalog.activate("dev", "default", first["release_id"])
    assert state.client.get("/health/ready").json()["release_id"] == first["release_id"]


def test_results_are_committed_files_and_do_not_depend_on_ann_or_encoder(active):
    state = active
    submitted, _ = state.submit()
    job = state.finish(submitted["job_id"])
    assert job.output is not None
    reference = job.output.completion.export.artifact
    expected = tuple(SelectionExportReader(state.artifacts.result_store).iter_rows(reference))
    for collection in state.collections:
        state.index.transport.request("DELETE", f"/collections/{collection}")
    state.collections.clear()
    state.encoder.closed = True
    assert state.client.get("/health/ready").status_code == 503
    response = state.client.get(f"/v1/selections/{job.job_id}/results")
    assert response.status_code == 200, response.text
    assert response.json()["members"] == [item.model_dump(mode="json") for item in expected]
    assert (
        state.client.get(f"/v1/selections/{job.job_id}/export?format=jsonl&part=0").status_code
        == 200
    )


@pytest.mark.fault
def test_corrupt_committed_export_fails_closed(active):
    state = active
    submitted, _ = state.submit()
    job = state.finish(submitted["job_id"])
    assert job.output is not None
    part = job.output.completion.export.manifest.parts[0].artifact
    path = state.artifacts.result_store.root / part.path
    # Deliberately damage this test-owned immutable file, outside store APIs.
    path.chmod(0o600)
    path.write_bytes(b"truncated")
    response = state.client.get(f"/v1/selections/{job.job_id}/results")
    assert response.status_code == 503
    assert state.client.get(f"/v1/selections/{job.job_id}/export?part=0").status_code == 503
