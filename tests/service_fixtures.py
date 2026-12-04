"""Offline metadata for repository logic; live index tests validate Qdrant itself."""

from __future__ import annotations

from tests.job_fixtures import JobArtifacts
from wikivector.api.encoding import controlled_query_profile
from wikivector.embedding.input import InputPolicy
from wikivector.index.corpus import CommittedCorpus
from wikivector.index.qdrant import PAYLOAD_INDEXES
from wikivector.index.records import IndexSpecification, QdrantValidation, collection_name
from wikivector.service.records import RegisteredServingRelease, ServingRelease
from wikivector.storage.base import publish_bytes
from wikivector.storage.manifests import record_bytes


def build_binding(artifacts: JobArtifacts, *, prefix: str = "test") -> RegisteredServingRelease:
    corpus = CommittedCorpus.load(artifacts.source_store, artifacts.release)
    spec = IndexSpecification(collection_prefix=prefix)
    validation = QdrantValidation.create(
        release_id=artifacts.release.release_id,
        embedding_space_id=artifacts.release.embedding.embedding_space_id,
        collection_name=collection_name(artifacts.release.release_id, spec),
        index_spec=spec,
        dimension=artifacts.release.embedding.dimension,
        source_rows=corpus.source_rows,
        point_count=len(corpus.points),
        inventory_sha256=corpus.inventory_sha256,
        server_version="test-controlled-no-live-validation",
        payload_fields=tuple(sorted(PAYLOAD_INDEXES)),
    )
    reference = publish_bytes(
        artifacts.source_store, record_bytes(validation), media_type="application/json"
    )
    binding = ServingRelease.create(
        release=artifacts.release,
        query_profile=controlled_query_profile(artifacts.release.embedding, InputPolicy()),
        validation=validation,
        validation_artifact=reference,
    )
    artifact = publish_bytes(
        artifacts.source_store, record_bytes(binding), media_type="application/json"
    )
    return RegisteredServingRelease(binding=binding, artifact=artifact)
