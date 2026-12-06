"""Shared operations for bounded search and durable exhaustive selections.

HTTP routes do not implement scoring, queue state transitions or artifact
publication. Candidate retrieval is approximate; scores/evidence for those
candidates use the established CPU rule over canonical saved float32 vectors.
"""

from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from threading import RLock
from typing import Any, Literal

import numpy as np

from wikivector.api.encoding import QueryEncoder, QueryExecutionProfile
from wikivector.api.records import ExportDownload, SearchRequest, SelectionCreateRequest
from wikivector.catalog.errors import CatalogNotFound
from wikivector.catalog.records import CatalogNamespace
from wikivector.catalog.repository import Catalog
from wikivector.catalog.serving import ServingCatalog
from wikivector.config import require_embedding_compatibility, resolve_query
from wikivector.contracts import ArtifactRef, NonBlank, QuerySpec, Record, ResolvedQuery
from wikivector.filters import matches_filter
from wikivector.index.corpus import CommittedCorpus
from wikivector.index.qdrant import QdrantIndex
from wikivector.index.records import IndexSpecification
from wikivector.jobs.artifacts import (
    publish_prepared_query,
    read_prepared_query,
    require_separate_stores,
)
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobSnapshot, ReleaseSelector, SelectionJobRequest
from wikivector.resources import positive_byte_limit, runtime_limits
from wikivector.selection.export import SelectionCursor, SelectionExportReader
from wikivector.selection.numerics import score_matrix
from wikivector.selection.records import NUMERICAL_POLICY, QualifyingMatch, SelectedPassage
from wikivector.service.errors import SelectionIncomplete, ServiceNotReady
from wikivector.service.records import RegisteredServingRelease, ServingRelease
from wikivector.storage.base import IntegrityError, publish_bytes
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import record_bytes


class HttpCursor(Record):
    """Portable position bound to one job, release and immutable export manifest."""

    record_type: Literal["http_selection_cursor"] = "http_selection_cursor"
    job_id: NonBlank
    release_id: NonBlank
    manifest_sha256: NonBlank
    position: SelectionCursor

    def encode(self) -> str:
        return base64.urlsafe_b64encode(record_bytes(self)).decode("ascii").rstrip("=")

    @classmethod
    def decode(cls, value: str) -> HttpCursor:
        if not isinstance(value, str) or not 1 <= len(value) <= 4096:
            raise ValueError("invalid selection cursor")
        try:
            raw = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
            cursor = cls.model_validate_json(raw)
        except (ValueError, binascii.Error) as error:
            raise ValueError("invalid selection cursor") from error
        if cursor.encode() != value:
            raise ValueError("selection cursor is not canonically encoded")
        return cursor


def publish_serving_release(
    catalog: Catalog,
    source_store: FilesystemArtifactStore,
    index: QdrantIndex,
    release_id: str,
    profile: QueryExecutionProfile,
    *,
    index_spec: IndexSpecification | None = None,
    maximum_rows: int | None = None,
) -> RegisteredServingRelease:
    """Import and independently validate before publishing a durable binding."""
    registered = catalog.get_release(release_id)
    require_embedding_compatibility(
        registered.release.embedding, profile.embedding, label="index import/query profile"
    )
    serving = ServingCatalog(catalog)
    try:
        existing = serving.get(release_id)
    except CatalogNotFound:
        existing = None
    if existing is not None and (
        existing.binding.query_profile != profile
        or (index_spec is not None and existing.binding.validation.index_spec != index_spec)
    ):
        raise ValueError("release already has a different immutable query/index profile")
    corpus = CommittedCorpus.load(source_store, registered.release, maximum_rows=maximum_rows)
    specification = index_spec or (
        existing.binding.validation.index_spec if existing else IndexSpecification()
    )
    validation = index.import_release(corpus, spec=specification)
    reference = publish_bytes(source_store, record_bytes(validation), media_type="application/json")
    binding = ServingRelease.create(
        release=registered.release,
        query_profile=profile,
        validation=validation,
        validation_artifact=reference,
    )
    artifact = publish_bytes(source_store, record_bytes(binding), media_type="application/json")
    return serving.register(binding, artifact)


class ServiceApplication:
    def __init__(
        self,
        catalog: Catalog,
        source_store: FilesystemArtifactStore,
        result_store: FilesystemArtifactStore,
        index: QdrantIndex,
        encoder: QueryEncoder,
        *,
        namespace: CatalogNamespace = "dev",
        label: str = "default",
        maximum_rows: int | None = None,
        maximum_export_bytes: int | None = None,
        maximum_part_bytes: int | None = None,
    ) -> None:
        limits = runtime_limits()
        maximum_rows = limits.reader_rows if maximum_rows is None else maximum_rows
        maximum_export_bytes = (
            limits.selection_result_bytes if maximum_export_bytes is None else maximum_export_bytes
        )
        maximum_part_bytes = (
            limits.selection_part_bytes if maximum_part_bytes is None else maximum_part_bytes
        )
        if namespace not in ("dev", "prod"):
            raise ValueError("service namespace must be dev or prod")
        if type(maximum_rows) is not int or not 1 <= maximum_rows <= limits.reader_rows:
            raise ValueError("service corpus limit exceeds configured reader_rows")
        positive_byte_limit(maximum_export_bytes, label="maximum_export_bytes")
        positive_byte_limit(maximum_part_bytes, label="maximum_part_bytes")
        require_separate_stores(source_store, result_store)
        self.catalog = catalog
        self.serving = ServingCatalog(catalog)
        self.source_store = source_store
        self.result_store = result_store
        self.index = index
        self.encoder = encoder
        self.namespace = namespace
        self.label = label
        self.maximum_rows = maximum_rows
        self.maximum_export_bytes = maximum_export_bytes
        self.maximum_part_bytes = maximum_part_bytes
        self._corpora: OrderedDict[str, CommittedCorpus] = OrderedDict()
        self._corpus_lock = RLock()
        # The deployment deliberately has one API process. Database reservation
        # and first-writer-wins pins also protect a retry across a process crash.
        self._submission_lock = RLock()

    def startup(self) -> None:
        self.catalog.check_schema()

    def close(self) -> None:
        self.encoder.close()

    def _binding(self, release_id: str | None = None) -> ServingRelease:
        identity = release_id or self.catalog.get_active(self.namespace, self.label).release_id
        registered = self.serving.get(identity)
        if self.source_store.read_bytes(registered.artifact) != record_bytes(registered.binding):
            raise IntegrityError("serving binding differs from its immutable artifact")
        binding = registered.binding
        if self.source_store.read_bytes(binding.validation_artifact) != record_bytes(
            binding.validation
        ):
            raise IntegrityError("index validation differs from its immutable artifact")
        return binding

    def _resolve(self, selector: ReleaseSelector | None) -> ServingRelease:
        release_id = selector.release_id if selector is not None else None
        if release_id is None:
            release_id = self.catalog.get_active(
                self.namespace,
                (selector.active_label or self.label) if selector is not None else self.label,
            ).release_id
        return self._binding(release_id)

    def _corpus(self, binding: ServingRelease) -> CommittedCorpus:
        identity = binding.release.release_id
        with self._corpus_lock:
            corpus = self._corpora.get(identity)
            if corpus is None:
                corpus = CommittedCorpus.load(
                    self.source_store, binding.release, maximum_rows=self.maximum_rows
                )
                if corpus.inventory_sha256 != binding.validation.inventory_sha256:
                    raise IntegrityError("corpus inventory differs from validated serving release")
                self._corpora[identity] = corpus
                while len(self._corpora) > 2:
                    self._corpora.popitem(last=False)
            self._corpora.move_to_end(identity)
            return corpus

    def readiness(self) -> dict[str, Any]:
        try:
            self.catalog.check_schema()
            binding = self._binding()
            corpus = self._corpus(binding)
            profile = self.encoder.check(binding.query_profile)
            if not self.index.ready(corpus, spec=binding.validation.index_spec):
                raise ServiceNotReady("Qdrant collection is not ready")
            return {
                "ready": True,
                "release_id": binding.release.release_id,
                "serving_release_id": binding.serving_release_id,
                "collection": binding.validation.collection_name,
                "query_profile_id": binding.query_profile.profile_id,
                "query_executor": profile,
            }
        except (ValueError, OSError) as error:
            # Only stable error classes cross the diagnostic boundary. URLs,
            # DSNs, model paths and connection credentials are not reflected.
            return {"ready": False, "reason": type(error).__name__}

    def _query(self, query: QuerySpec, binding: ServingRelease) -> ResolvedQuery:
        policies = tuple(
            self.catalog.get_policy(policy_id, version)
            for policy_id, version in sorted(
                {
                    (phrase.policy.policy_id, phrase.policy.version)
                    for phrase in query.phrases
                    if phrase.policy is not None
                }
            )
        )
        return resolve_query(
            query,
            corpus_embedding=binding.release.embedding,
            encoder_embedding=binding.query_profile.embedding,
            policies=policies,
        )

    def search(self, request: SearchRequest) -> dict[str, Any]:
        request = SearchRequest.model_validate(request)
        if len(request.query.phrases) * request.candidate_limit_per_phrase > 10_000:
            raise ValueError(
                "interactive search permits at most 10000 requested candidates; split the query"
            )
        binding = self._resolve(request.release)
        resolved = self._query(request.query, binding)
        corpus = self._corpus(binding)
        if not self.index.ready(corpus, spec=binding.validation.index_spec):
            raise ServiceNotReady("validated Qdrant collection is unavailable")
        vectors = self.encoder.encode(
            [phrase.text for phrase in request.query.phrases],
            expected_profile=binding.query_profile,
        )
        candidates: set[str] = set()
        counts: dict[str, int] = {}
        for phrase, vector in zip(request.query.phrases, vectors, strict=True):
            hits = self.index.query(
                corpus,
                vector,
                filters=request.query.filters,
                limit=request.candidate_limit_per_phrase,
                hnsw_ef=request.hnsw_ef,
                spec=binding.validation.index_spec,
            )
            counts[phrase.phrase_id] = len(hits)
            candidates.update(hit.passage_id for hit in hits)
        points = tuple(corpus.by_passage_id[identity] for identity in sorted(candidates))
        members: list[SelectedPassage] = []
        if points:
            scores = score_matrix(np.stack([point.vector for point in points]), vectors)
            for index, point in enumerate(points):
                if not matches_filter(request.query.filters, point.passage.filter_metadata()):
                    raise IntegrityError("Qdrant candidate violates the shared metadata filter")
                matches = tuple(
                    sorted(
                        (
                            QualifyingMatch(
                                phrase_id=threshold.phrase_id,
                                score=float(scores[index, column]),
                                threshold=threshold.threshold,
                            )
                            for column, threshold in enumerate(resolved.resolved_thresholds)
                            if scores[index, column] >= threshold.threshold
                        ),
                        key=lambda item: item.phrase_id,
                    )
                )
                if matches:
                    best = min(matches, key=lambda item: (-item.score, item.phrase_id))
                    members.append(
                        SelectedPassage(
                            passage=point.passage,
                            occurrences=point.occurrences,
                            matches=matches,
                            best_phrase_id=best.phrase_id,
                            best_score=best.score,
                        )
                    )
        members.sort(key=lambda item: (-item.best_score, item.passage_id))
        return {
            "mode": "bounded_ann",
            "exhaustive": False,
            "release_id": binding.release.release_id,
            "serving_release_id": binding.serving_release_id,
            "query_profile_id": binding.query_profile.profile_id,
            "collection": binding.validation.collection_name,
            "candidate_limit_per_phrase": request.candidate_limit_per_phrase,
            "result_limit": request.result_limit,
            "hnsw_ef": request.hnsw_ef,
            "candidate_counts": counts,
            "unique_candidates": len(candidates),
            "qualifying_candidates": len(members),
            "score_policy": NUMERICAL_POLICY,
            "members": [item.model_dump(mode="json") for item in members[: request.result_limit]],
        }

    def submit_selection(self, request: SelectionCreateRequest) -> dict[str, Any]:
        request = SelectionCreateRequest.model_validate(request)
        with self._submission_lock:
            intent = self.serving.reserve(self.namespace, request, default_label=self.label)
            # Resolve policies and validate the release/profile before any work.
            self._query(request.query, intent.binding)
            if intent.prepared is None:
                # Refuse a misrouted or corrupt source mount before encoding and
                # queuing new work. Saved-query retries remain model-independent.
                if self._binding(intent.binding.release.release_id) != intent.binding:
                    raise IntegrityError("reserved release differs from its serving artifact")
                self._corpus(intent.binding)
                vectors = self.encoder.encode(
                    [phrase.text for phrase in request.query.phrases],
                    expected_profile=intent.binding.query_profile,
                )
                prepared, artifact = publish_prepared_query(
                    self.result_store,
                    request.query,
                    [phrase.phrase_id for phrase in request.query.phrases],
                    vectors,
                )
                intent = self.serving.save_prepared(
                    self.namespace, request.idempotency_key, prepared, artifact
                )
            assert intent.prepared is not None and intent.artifact is not None
            if self.result_store.read_bytes(intent.artifact) != record_bytes(intent.prepared):
                raise IntegrityError("HTTP prepared query differs from its immutable artifact")
            read_prepared_query(self.result_store, intent.prepared)
            job = JobQueue(self.catalog).enqueue(
                SelectionJobRequest(
                    namespace=self.namespace,
                    idempotency_key=request.idempotency_key,
                    release=ReleaseSelector(release_id=intent.binding.release.release_id),
                    prepared_query=intent.prepared,
                    options=request.options,
                )
            )
            return self._job_response(job)

    def _job(self, job_id: str) -> JobSnapshot:
        job = JobQueue(self.catalog).get(job_id)
        if job.request.namespace != self.namespace:
            raise CatalogNotFound("selection does not exist in this namespace")
        return job

    @staticmethod
    def _job_response(job: JobSnapshot) -> dict[str, Any]:
        return {
            "job_id": job.job_id,
            "state": job.state,
            "mode": "exhaustive",
            "release_id": job.release.release_id,
            "prepared_query_id": job.request.prepared_query.prepared_query_id,
            "job": job.model_dump(mode="json"),
        }

    def selection_status(self, job_id: str) -> dict[str, Any]:
        return self._job_response(self._job(job_id))

    def _completed(self, job_id: str) -> tuple[JobSnapshot, ArtifactRef, SelectionExportReader]:
        job = self._job(job_id)
        if job.state != "completed" or job.output is None:
            raise SelectionIncomplete("selection has no accepted complete output")
        completion = job.output.completion
        if self.result_store.read_bytes(job.output.artifact) != record_bytes(completion):
            raise IntegrityError("accepted completion differs from its immutable artifact")
        reader = SelectionExportReader(
            self.result_store,
            max_rows=self.maximum_rows,
            max_result_bytes=self.maximum_export_bytes,
            max_part_bytes=self.maximum_part_bytes,
        )
        return job, completion.export.artifact, reader

    def selection_results(
        self, job_id: str, *, cursor: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("results page limit must be between 1 and 1000")
        job, reference, reader = self._completed(job_id)
        position = None
        if cursor is not None:
            bound = HttpCursor.decode(cursor)
            if (bound.job_id, bound.release_id, bound.manifest_sha256) != (
                job_id,
                job.release.release_id,
                reference.sha256,
            ):
                raise ValueError("cursor belongs to another job, release or export manifest")
            position = bound.position
        page = reader.read_page(reference, cursor=position, limit=limit)
        following = None
        if page.next_cursor is not None:
            following = HttpCursor(
                job_id=job_id,
                release_id=job.release.release_id,
                manifest_sha256=reference.sha256,
                position=page.next_cursor,
            ).encode()
        return {
            "job_id": job_id,
            "release_id": job.release.release_id,
            "mode": "exhaustive",
            "completion": "complete",
            "manifest": reference.model_dump(mode="json"),
            "selection_id": page.selection_id,
            "members": [item.model_dump(mode="json") for item in page.members],
            "next_cursor": following,
        }

    def selection_export(
        self,
        job_id: str,
        *,
        format: Literal["jsonl", "parquet"] = "jsonl",
        part: int | None = None,
    ) -> ExportDownload | dict[str, Any]:
        if format not in ("jsonl", "parquet"):
            raise ValueError("export format must be jsonl or parquet")
        job, reference, reader = self._completed(job_id)
        reader.verify(reference)
        assert job.output is not None
        manifest = job.output.completion.export.manifest
        parts = tuple(item for item in manifest.parts if item.format == format)
        if part is None:
            return {
                "job_id": job_id,
                "release_id": job.release.release_id,
                "mode": "exhaustive",
                "manifest": manifest.model_dump(mode="json"),
                "artifact": reference.model_dump(mode="json"),
                "format": format,
                "parts": [
                    {
                        "part": number,
                        "artifact": item.artifact.model_dump(mode="json"),
                        "url": f"/v1/selections/{job_id}/export?format={format}&part={number}",
                    }
                    for number, item in enumerate(parts)
                ],
            }
        if type(part) is not int or not 0 <= part < len(parts):
            raise ValueError("export part is outside the committed manifest")
        selected = parts[part]
        return ExportDownload(
            data=self.result_store.read_bytes(selected.artifact, max_bytes=self.maximum_part_bytes),
            media_type="application/x-ndjson"
            if format == "jsonl"
            else "application/vnd.apache.parquet",
            filename=f"selection-{job_id.rsplit(':', 1)[1]}-part-{part:05d}.{format}",
        )

    def cancel_selection(self, job_id: str) -> dict[str, Any]:
        self._job(job_id)
        return self._job_response(JobQueue(self.catalog).cancel(job_id))

    def resume_selection(self, job_id: str) -> dict[str, Any]:
        self._job(job_id)
        return self._job_response(JobQueue(self.catalog).resume(job_id))

    def passage(self, passage_id: str, release_id: str | None = None) -> dict[str, Any]:
        binding = self._binding(release_id)
        corpus = self._corpus(binding)
        point = corpus.by_passage_id.get(passage_id)
        if point is None:
            raise CatalogNotFound("passage is absent from the requested release")
        return {
            "release_id": binding.release.release_id,
            "passage": point.passage.model_dump(mode="json"),
            "occurrences": [item.model_dump(mode="json") for item in point.occurrences],
        }

    def document(self, document_id: str, release_id: str | None = None) -> dict[str, Any]:
        binding = self._binding(release_id)
        corpus = self._corpus(binding)
        documents = tuple(
            (identity, document)
            for identity, document in sorted(corpus.documents.items())
            if identity == document_id or document.source.document_id == document_id
        )
        if not documents:
            raise CatalogNotFound("document is absent from the requested release")
        return {
            "release_id": binding.release.release_id,
            "documents": [
                {"canonical_document_id": identity, "document": document.model_dump(mode="json")}
                for identity, document in documents
            ],
        }

    def release(self, release_id: str) -> dict[str, Any]:
        return self._binding(release_id).model_dump(mode="json")
