"""Live pinned Qdrant REST tests. Tiny collections establish correctness, not ANN recall."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from tests.job_fixtures import job_artifacts
from wikivector.filters import EqFilter, FilterSpec, InFilter, matches_filter
from wikivector.index.corpus import CommittedCorpus
from wikivector.index.qdrant import QdrantError, QdrantIndex
from wikivector.index.records import IndexSpecification, collection_name
from wikivector.jobs.artifacts import publish_catalog_release
from wikivector.storage.importer import publish_passage_run

pytestmark = pytest.mark.integration


@pytest.fixture
def live(tmp_path: Path):
    url = os.environ.get("WV_TEST_QDRANT_URL")
    if not url:
        pytest.skip("explicit live Qdrant integration requires WV_TEST_QDRANT_URL")
    artifacts = job_artifacts(tmp_path)
    corpus = CommittedCorpus.load(artifacts.source_store, artifacts.release)
    index = QdrantIndex(url)
    policy = IndexSpecification(
        collection_prefix="test_" + uuid.uuid4().hex[:16], import_batch_rows=2
    )
    try:
        yield index, corpus, policy, artifacts
    finally:
        try:
            index.transport.request(
                "DELETE", "/collections/" + collection_name(corpus.release.release_id, policy)
            )
        except QdrantError:
            pass


def test_live_import_upsert_counts_and_source_reconstruction(live) -> None:
    index, corpus, policy, _ = live
    assert not index.ready(corpus, policy)
    receipt = index.import_release(corpus, policy)
    assert index.ready(corpus, policy)
    assert receipt.server_version == "1.17.0"
    assert receipt.point_count == receipt.source_rows == 6
    assert index.count(receipt.collection_name) == 6
    assert index.import_release(corpus, policy) == receipt
    assert index.validate(corpus, policy) == receipt
    for point in corpus.points:
        hits = index.query(corpus, point.vector, FilterSpec(), 6, spec=policy)
        assert len(hits) == 6
        assert point.passage.passage_id in {hit.passage_id for hit in hits}
        document = corpus.documents[point.passage.canonical_document_id].document
        assert document is not None
        assert (
            document.text[point.passage.char_start : point.passage.char_end] == point.passage.text
        )
        assert all(item.revision.source_url for item in point.occurrences)


def test_live_filter_translation_matches_cpu_truth_table(live) -> None:
    index, corpus, policy, _ = live
    index.import_release(corpus, policy)
    first = corpus.points[0].passage
    conditions = [
        (),
        (EqFilter(op="eq", field="title", value=first.title),),
        (EqFilter(op="eq", field="namespace", value=0),),
        (EqFilter(op="eq", field="is_redirect", value=False),),
        (EqFilter(op="eq", field="is_redirect", value=True),),
        (EqFilter(op="eq", field="title", value="not present"),),
        (EqFilter(op="eq", field="categories", value="not present"),),
        (EqFilter(op="eq", field="section_path", value="not present"),),
        (InFilter(op="in", field="passage_id", values=(first.passage_id,)),),
        (
            InFilter(op="in", field="language", values=("en", "de")),
            EqFilter(op="eq", field="document_id", value=first.document_id),
        ),
    ]
    for clauses in conditions:
        filters = FilterSpec(all=clauses)
        expected = {
            point.passage.passage_id
            for point in corpus.points
            if matches_filter(filters, point.passage.filter_metadata())
        }
        hits = index.query(corpus, corpus.points[0].vector, filters, 100, spec=policy)
        assert {hit.passage_id for hit in hits} == expected


def test_live_duplicate_occurrences_have_one_point_each(live, tmp_path: Path) -> None:
    index, corpus, policy, artifacts = live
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
    duplicate = CommittedCorpus.load(artifacts.source_store, release)
    name = collection_name(release.release_id, policy)
    try:
        receipt = index.import_release(duplicate, policy)
        assert receipt.source_rows == 12 and receipt.point_count == 6
        assert index.count(name) == 6
        assert all(len(point.occurrences) == 2 for point in duplicate.points)
        index.import_release(corpus, policy)
        assert index.ready(duplicate, policy) and index.ready(corpus, policy)
        assert name != collection_name(corpus.release.release_id, policy)
    finally:
        index.transport.request("DELETE", "/collections/" + name)


@pytest.mark.parametrize("damage", ["payload", "vector", "missing", "extra"])
def test_live_full_inventory_detects_damage(live, damage: str) -> None:
    index, corpus, policy, _ = live
    receipt = index.import_release(corpus, policy)
    point = corpus.points[0]
    name = receipt.collection_name
    if damage == "missing":
        index.transport.request(
            "POST", f"/collections/{name}/points/delete?wait=true", {"points": [point.point_id]}
        )
    else:
        payload = point.payload(corpus.release)
        vector = point.vector.tolist()
        identifier = point.point_id
        if damage == "payload":
            payload["revision_id"] = "wrong revision"
        elif damage == "vector":
            vector = vector[1:] + vector[:1]
        else:
            identifier = str(uuid.uuid4())
        index.transport.request(
            "PUT",
            f"/collections/{name}/points?wait=true",
            {"points": [{"id": identifier, "payload": payload, "vector": vector}]},
        )
    with pytest.raises(QdrantError):
        index.validate(corpus, policy)


def test_live_invalid_existing_embedding_space_is_rejected(live) -> None:
    index, corpus, policy, _ = live
    name = collection_name(corpus.release.release_id, policy)
    index.transport.request(
        "PUT", f"/collections/{name}", {"vectors": {"size": 99, "distance": "Cosine"}}
    )
    with pytest.raises(QdrantError, match="configuration"):
        index.import_release(corpus, policy)


@pytest.mark.fault
def test_live_interrupted_import_resumes_without_duplicate_points(live) -> None:
    index, corpus, policy, _ = live
    transport = index.transport

    class Interrupt:
        writes = 0

        def request(self, method, path, body=None):
            if path.endswith("/points?wait=true"):
                self.writes += 1
                if self.writes == 2:
                    raise OSError("controlled interruption after first durable batch")
            return transport.request(method, path, body)

    broken = QdrantIndex("http://unused", transport=Interrupt())
    with pytest.raises(OSError, match="controlled interruption"):
        broken.import_release(corpus, policy)
    name = collection_name(corpus.release.release_id, policy)
    assert index.count(name) == 2
    receipt = index.import_release(corpus, policy)
    assert receipt.point_count == index.count(name) == 6
    assert index.import_release(corpus, policy) == receipt
