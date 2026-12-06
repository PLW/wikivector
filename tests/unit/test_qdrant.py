"""Offline index contract tests; real Qdrant behavior has separate integration cases."""

from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.job_fixtures import job_artifacts
from wikivector.catalog.records import CatalogRelease
from wikivector.contracts import EmbeddingSpec
from wikivector.filters import EqFilter, FilterSpec
from wikivector.index.corpus import CommittedCorpus
from wikivector.index.qdrant import (
    PAYLOAD_INDEXES,
    QdrantError,
    QdrantHTTPError,
    QdrantIndex,
    QdrantREST,
)
from wikivector.index.records import IndexSpecification, QdrantValidation, collection_name
from wikivector.jobs.artifacts import publish_catalog_release
from wikivector.storage.base import publish_bytes
from wikivector.storage.importer import publish_passage_run
from wikivector.storage.manifests import StorageRelease, record_bytes


class MemoryTransport:
    """A request/response double, not an alternative Qdrant implementation."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.info: dict[str, Any] | None = None
        self.points: dict[str, Any] = {}
        self.query_results: list[Any] | None = None

    def request(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        self.calls.append((method, path, copy.deepcopy(body)))
        if path == "/":
            return {"version": "1.17.0"}
        if path.endswith("/points/count"):
            return {"status": "ok", "result": {"count": len(self.points)}}
        if path.endswith("/points/scroll"):
            points = sorted(self.points.values(), key=lambda value: value["id"])
            start = next(
                (i for i, value in enumerate(points) if value["id"] == body.get("offset")), 0
            )
            selected = points[start : start + body["limit"]]
            stop = start + len(selected)
            return {
                "status": "ok",
                "result": {
                    "points": copy.deepcopy(selected),
                    "next_page_offset": points[stop]["id"] if stop < len(points) else None,
                },
            }
        if path.endswith("/points/query"):
            return {"status": "ok", "result": {"points": copy.deepcopy(self.query_results or [])}}
        if path.endswith("/index?wait=true"):
            assert self.info is not None
            self.info["payload_schema"][body["field_name"]] = {"data_type": body["field_schema"]}
            return {"status": "ok", "result": {"status": "completed"}}
        if path.endswith("/points?wait=true"):
            assert self.info is not None
            for value in body["points"]:
                vector = np.asarray(value["vector"], dtype=np.float64)
                self.points[value["id"]] = {
                    **copy.deepcopy(value),
                    "vector": (vector / np.linalg.norm(vector)).tolist(),
                }
            self.info["indexed_vectors_count"] = len(self.points)
            return {"status": "ok", "result": {"status": "completed"}}
        if method == "PUT":
            self.info = {
                "status": "green",
                "optimizer_status": "ok",
                "indexed_vectors_count": 0,
                "payload_schema": {},
                "config": {
                    "params": {
                        key: copy.deepcopy(value)
                        for key, value in body.items()
                        if key not in {"hnsw_config", "optimizers_config"}
                    },
                    "hnsw_config": copy.deepcopy(body["hnsw_config"]),
                    "optimizer_config": copy.deepcopy(body["optimizers_config"]),
                    "quantization_config": None,
                },
            }
            return {"status": "ok", "result": True}
        if self.info is None:
            raise QdrantHTTPError(404)
        return {"status": "ok", "result": copy.deepcopy(self.info)}


@pytest.fixture
def corpus(tmp_path: Path) -> CommittedCorpus:
    artifacts = job_artifacts(tmp_path)
    return CommittedCorpus.load(artifacts.source_store, artifacts.release)


@pytest.fixture
def indexed(corpus: CommittedCorpus):
    transport = MemoryTransport()
    index = QdrantIndex("http://example.invalid", transport=transport)
    receipt = index.import_release(corpus, IndexSpecification(import_batch_rows=2))
    return index, transport, receipt


def test_committed_corpus_hydrates_text_and_all_source_links(corpus: CommittedCorpus) -> None:
    assert len(corpus.points) == corpus.source_rows == 6
    assert len(corpus.documents) == 2
    for point in corpus.points:
        passage = point.passage
        document = corpus.documents[passage.canonical_document_id].document
        assert document is not None
        assert document.text[passage.char_start : passage.char_end] == passage.text
        assert point.occurrences[0].revision.source_url.endswith(("oldid=10", "oldid=20"))
        assert "text" not in point.payload(corpus.release)
        assert not point.vector.flags.writeable
        with pytest.raises(ValueError):
            point.vector.flags.writeable = True


def test_corpus_hydration_uses_the_same_budget_as_release_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = job_artifacts(tmp_path)
    store = artifacts.source_store
    storage = StorageRelease.model_validate_json(store.read_bytes(artifacts.release.sources[0]))
    limit = max(storage.documents.size_bytes, storage.traceable_passages.size_bytes)
    original_read = store.read_bytes
    document_budgets: list[int] = []

    def tracked_read(reference, *, max_bytes=16 * 1024**2):
        if reference == storage.documents:
            document_budgets.append(max_bytes)
        return original_read(reference, max_bytes=max_bytes)

    monkeypatch.setattr(store, "read_bytes", tracked_read)
    monkeypatch.setenv("WV_MAX_CANONICAL_JSONL_BYTES", "1")
    with pytest.raises(ValueError, match="canonical JSONL read limit"):
        CommittedCorpus.load(store, artifacts.release)
    explicit = CommittedCorpus.load(store, artifacts.release, max_jsonl_bytes=limit)
    # verify, iter_rows, and direct hydration must all use the selected budget.
    assert len(document_budgets) >= 3
    assert set(document_budgets) == {limit}
    monkeypatch.setenv("WV_MAX_CANONICAL_JSONL_BYTES", str(limit))
    configured = CommittedCorpus.load(store, artifacts.release)
    assert configured.inventory_sha256 == explicit.inventory_sha256
    assert configured.documents == explicit.documents
    assert set(document_budgets) == {limit}


def test_duplicate_passages_collapse_but_occurrences_remain(tmp_path: Path) -> None:
    artifacts = job_artifacts(tmp_path)
    second = publish_passage_run(
        artifacts.source_store,
        run_root=tmp_path / "oracle/passage-run",
        vectors_path=tmp_path / "oracle/vectors.npy",
        vector_ids_path=tmp_path / "oracle/vector-ids.json",
        embedding=artifacts.release.embedding,
        namespace="prod",
        partition_rows=2,
    )
    release, _ = publish_catalog_release(
        artifacts.source_store, (*artifacts.release.sources, second.release)
    )
    corpus = CommittedCorpus.load(artifacts.source_store, release)
    assert corpus.source_rows == 12 and len(corpus.points) == 6
    for point in corpus.points:
        assert len(point.occurrences) == 2
        assert len({item.source_id for item in point.occurrences}) == 2
        assert len(point.payload(release)["occurrences"]) == 2


def test_corpus_underreported_rows_and_incompatible_space_fail(tmp_path: Path) -> None:
    artifacts = job_artifacts(tmp_path)
    wrong_count = CatalogRelease.create(
        **{**artifacts.release.model_dump(exclude={"release_id"}), "vector_rows": 0}
    )
    publish_bytes(artifacts.source_store, record_bytes(wrong_count), media_type="application/json")
    with pytest.raises(ValueError, match="row count"):
        CommittedCorpus.load(artifacts.source_store, wrong_count)
    changed = EmbeddingSpec.model_validate(
        {**artifacts.release.embedding.model_dump(), "dimension": 7}
    )
    wrong_space = CatalogRelease.create(
        **{**artifacts.release.model_dump(exclude={"release_id"}), "embedding": changed}
    )
    publish_bytes(artifacts.source_store, record_bytes(wrong_space), media_type="application/json")
    with pytest.raises(ValueError, match="embedding space"):
        CommittedCorpus.load(artifacts.source_store, wrong_space)
    with pytest.raises(ValueError, match="row limit"):
        CommittedCorpus.load(artifacts.source_store, artifacts.release, maximum_rows=5)


@pytest.mark.fault
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_corpus_requires_the_catalog_descriptor_used_by_selection_workers(
    tmp_path: Path, damage: str
) -> None:
    artifacts = job_artifacts(tmp_path)
    path = artifacts.source_store.root / artifacts.release_ref.path
    if damage == "missing":
        path.unlink()
        expected = FileNotFoundError
    else:
        original = path.read_bytes()
        path.chmod(0o644)  # Deliberately inject corruption into the test-only immutable store.
        path.write_bytes(b"x" + original[1:])
        expected = ValueError
    # All downstream passage/vector artifacts remain intact. Their presence
    # cannot compensate for a missing or corrupt committed corpus descriptor.
    with pytest.raises(expected):
        CommittedCorpus.load(artifacts.source_store, artifacts.release)


def test_uuid_collision_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts = job_artifacts(tmp_path)
    monkeypatch.setattr("wikivector.index.corpus.point_id", lambda _: "one-colliding-id")
    with pytest.raises(ValueError, match="collision"):
        CommittedCorpus.load(artifacts.source_store, artifacts.release)


def test_import_idempotency_and_validation_round_trip(corpus: CommittedCorpus, indexed) -> None:
    index, transport, receipt = indexed
    assert receipt.point_count == receipt.source_rows == 6
    assert receipt.payload_fields == tuple(sorted(PAYLOAD_INDEXES))
    assert QdrantValidation.model_validate_json(receipt.model_dump_json()) == receipt
    assert len(transport.points) == 6
    transport.calls.clear()
    assert index.import_release(corpus, receipt.index_spec) == receipt
    assert not any(method == "PUT" for method, _, _ in transport.calls)
    assert index.ready(corpus, receipt.index_spec)


@pytest.mark.parametrize(
    "damage", ["payload", "payload_type", "vector", "dimension", "missing", "extra", "wrong_id"]
)
def test_full_validation_detects_alignment_and_inventory_damage(corpus, indexed, damage) -> None:
    index, transport, receipt = indexed
    key = next(iter(transport.points))
    point = transport.points[key]
    if damage == "payload":
        point["payload"]["title"] = "wrong title"
    elif damage == "payload_type":
        # Dict equality alone mistakes False for 0. Typed filter payloads must not.
        point["payload"]["namespace"] = False
    elif damage == "vector":
        point["vector"][0] += 0.01
    elif damage == "dimension":
        point["vector"].append(0.0)
    elif damage == "missing":
        del transport.points[key]
    elif damage == "extra":
        transport.points["another"] = copy.deepcopy(point)
    else:
        point["id"] = "incorrect"
    with pytest.raises(QdrantError):
        index.validate(corpus, receipt.index_spec)
    if damage not in {"missing"}:
        transport.calls.clear()
        with pytest.raises(QdrantError):
            index.import_release(corpus, receipt.index_spec)
        assert not any(method == "PUT" for method, _, _ in transport.calls)


@pytest.mark.parametrize(
    "damage",
    ["space", "quantization", "vector_hnsw", "hnsw", "optimizer", "payload_index", "yellow"],
)
def test_readiness_requires_declared_space_and_finished_indexes(corpus, indexed, damage) -> None:
    index, transport, receipt = indexed
    assert transport.info is not None
    if damage == "space":
        transport.info["config"]["params"]["vectors"]["size"] = 999
    elif damage == "quantization":
        transport.info["config"]["quantization_config"] = {"scalar": {"type": "int8"}}
    elif damage == "vector_hnsw":
        transport.info["config"]["params"]["vectors"]["hnsw_config"] = {"m": 4}
    elif damage == "hnsw":
        transport.info["config"]["hnsw_config"]["m"] = 4
    elif damage == "optimizer":
        transport.info["config"]["optimizer_config"]["indexing_threshold"] = 999
    elif damage == "payload_index":
        del transport.info["payload_schema"]["title"]
    else:
        transport.info["status"] = "yellow"
    assert not index.ready(corpus, receipt.index_spec)
    with pytest.raises(QdrantError):
        index.validate(corpus, receipt.index_spec)


def test_query_binds_payload_vector_filter_and_candidate_bound(corpus, indexed) -> None:
    index, transport, receipt = indexed
    point = corpus.points[0]
    transport.query_results = [{**transport.points[point.point_id], "score": 1.0000001}]
    filters = FilterSpec(all=(EqFilter(op="eq", field="title", value=point.passage.title),))
    hits = index.query(corpus, point.vector, filters, 1, spec=receipt.index_spec)
    assert (
        len(hits) == 1 and hits[0].passage_id == point.passage.passage_id and hits[0].score == 1.0
    )
    request = transport.calls[-1][2]
    assert request["params"] == {"exact": False, "hnsw_ef": 128}
    assert request["limit"] == 1
    assert request["filter"] == {
        "must": [{"key": "title", "match": {"value": point.passage.title}}]
    }
    with pytest.raises(QdrantError, match="filter"):
        index.query(
            corpus,
            point.vector,
            FilterSpec(all=(EqFilter(op="eq", field="title", value="absent"),)),
            1,
            spec=receipt.index_spec,
        )
    transport.query_results *= 2
    with pytest.raises(QdrantError, match="candidate limit"):
        index.query(corpus, point.vector, FilterSpec(), 1, spec=receipt.index_spec)
    with pytest.raises(QdrantError, match="repeated"):
        index.query(corpus, point.vector, FilterSpec(), 2, spec=receipt.index_spec)


@pytest.mark.parametrize("limit", [0, -1, 1001, True, 1.0])
def test_invalid_candidate_limits_rejected_before_service(corpus, indexed, limit) -> None:
    index, transport, _ = indexed
    transport.calls.clear()
    with pytest.raises(ValueError, match="candidate limit"):
        index.query(corpus, corpus.points[0].vector, FilterSpec(), limit)
    assert not transport.calls


@pytest.mark.parametrize(
    "vector",
    [
        np.ones(4, dtype=np.float32),
        np.full(3, np.nan, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.ones(3, dtype=np.float64),
    ],
)
def test_invalid_vectors_rejected_before_service(corpus, indexed, vector) -> None:
    index, transport, _ = indexed
    transport.calls.clear()
    with pytest.raises(ValueError):
        index.query(corpus, vector, FilterSpec(), 1)
    assert not transport.calls


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/qdrant",
        "http://user:secret@host",
        "https://host/?key=secret",
        "https://host/#fragment",
    ],
)
def test_service_url_never_carries_credentials_or_non_http_protocol(url: str) -> None:
    with pytest.raises(ValueError):
        QdrantREST(url)


def test_transport_response_cap_uses_runtime_policy(tmp_path: Path, monkeypatch) -> None:
    transport = QdrantREST("http://qdrant.invalid")
    payload = b'{"status":"ok","result":{}}'
    requests = []

    class Opener:
        def open(self, request, *, timeout):
            requests.append((request.full_url, timeout))
            return io.BytesIO(payload)

    monkeypatch.setattr(transport, "_opener", Opener())
    policy = tmp_path / "resource-limits.yaml"
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    policy.write_text(f"http_response_bytes: {len(payload) - 1}\n", encoding="utf-8")
    with pytest.raises(QdrantError, match="byte limit"):
        transport.request("GET", "/readyz")
    policy.write_text(f"http_response_bytes: {len(payload)}\n", encoding="utf-8")
    assert transport.request("GET", "/readyz") == {"status": "ok", "result": {}}
    assert len(requests) == 2


def test_collection_name_uses_full_release_digest(corpus: CommittedCorpus) -> None:
    assert (
        collection_name(corpus.release.release_id)
        == "wv_" + corpus.release.release_id.rsplit(":", 1)[1]
    )
    assert collection_name(
        corpus.release.release_id, IndexSpecification(collection_prefix="dev")
    ) != collection_name(corpus.release.release_id)
    with pytest.raises(ValueError):
        collection_name("catalog-release:v1:../bad")
