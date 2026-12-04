"""Immutable index bindings and durable HTTP submission intents.

Only metadata transactions run here. Loading the corpus, calling Qdrant, and
encoding query text take place outside these transactions.
"""

from __future__ import annotations

from dataclasses import dataclass

from psycopg import sql
from psycopg.types.json import Jsonb

from wikivector.api.records import SelectionCreateRequest
from wikivector.catalog.errors import CatalogConflict, CatalogNotFound
from wikivector.catalog.records import CatalogNamespace, validate_record_reference
from wikivector.catalog.repository import Catalog, CatalogConnection, advisory_key, decode_record
from wikivector.config import require_embedding_compatibility
from wikivector.contracts import ArtifactRef
from wikivector.identity import config_hash
from wikivector.jobs.records import PreparedJobQuery
from wikivector.service.records import RegisteredServingRelease, ServingRelease


@dataclass(frozen=True)
class SubmissionIntent:
    request: SelectionCreateRequest
    binding: ServingRelease
    prepared: PreparedJobQuery | None
    artifact: ArtifactRef | None


class ServingCatalog:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def _get(self, connection: CatalogConnection, release_id: str) -> RegisteredServingRelease:
        row = connection.execute(
            sql.SQL("SELECT record, artifact FROM {} WHERE release_id = %s").format(
                self.catalog.table("serving_releases")
            ),
            (release_id,),
        ).fetchone()
        if row is None:
            raise CatalogNotFound(
                "release has no validated serving binding; import the index first"
            )
        return RegisteredServingRelease(
            binding=decode_record(row["record"], ServingRelease),
            artifact=decode_record(row["artifact"], ArtifactRef),
        )

    def get(self, release_id: str) -> RegisteredServingRelease:
        with self.catalog.connection() as connection:
            return self._get(connection, release_id)

    def register(self, binding: ServingRelease, artifact: ArtifactRef) -> RegisteredServingRelease:
        registered = RegisteredServingRelease(binding=binding, artifact=artifact)
        with self.catalog.connection() as connection, connection.transaction():
            release = self.catalog._get_release(connection, binding.release.release_id)
            if release.release != binding.release:
                raise CatalogConflict("serving binding differs from registered corpus release")
            for reference in (artifact, binding.validation_artifact):
                self.catalog._register_artifact(connection, "source", reference)
            connection.execute(
                sql.SQL(
                    "INSERT INTO {} (release_id, serving_release_id, record, artifact) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT (release_id) DO NOTHING"
                ).format(self.catalog.table("serving_releases")),
                (
                    binding.release.release_id,
                    binding.serving_release_id,
                    Jsonb(binding.model_dump(mode="json")),
                    Jsonb(artifact.model_dump(mode="json")),
                ),
            )
            previous = self._get(connection, binding.release.release_id)
            if previous != registered:
                raise CatalogConflict("release already has a different immutable serving binding")
            return previous

    def _intent(
        self, connection: CatalogConnection, namespace: CatalogNamespace, key: str
    ) -> SubmissionIntent:
        row = connection.execute(
            sql.SQL("SELECT * FROM {} WHERE namespace = %s AND idempotency_key = %s").format(
                self.catalog.table("http_submissions")
            ),
            (namespace, key),
        ).fetchone()
        if row is None:
            raise CatalogNotFound("HTTP submission intent does not exist")
        return SubmissionIntent(
            request=decode_record(row["request"], SelectionCreateRequest),
            binding=self._get(connection, row["release_id"]).binding,
            prepared=decode_record(row["prepared_query"], PreparedJobQuery)
            if row["prepared_query"] is not None
            else None,
            artifact=decode_record(row["prepared_artifact"], ArtifactRef)
            if row["prepared_artifact"] is not None
            else None,
        )

    def reserve(
        self,
        namespace: CatalogNamespace,
        request: SelectionCreateRequest,
        *,
        default_label: str = "default",
    ) -> SubmissionIntent:
        request = SelectionCreateRequest.model_validate(request)
        digest = config_hash(request.model_dump(mode="json"))
        with self.catalog.connection() as connection, connection.transaction():
            connection.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (
                    advisory_key(
                        f"wikivector-http:{self.catalog.schema}:{namespace}:{request.idempotency_key}"
                    ),
                ),
            )
            previous = connection.execute(
                sql.SQL(
                    "SELECT request_sha256 FROM {} WHERE namespace = %s AND idempotency_key = %s"
                ).format(self.catalog.table("http_submissions")),
                (namespace, request.idempotency_key),
            ).fetchone()
            if previous is not None:
                if previous["request_sha256"] != digest:
                    raise CatalogConflict(
                        "idempotency key was already used for a different HTTP request"
                    )
                return self._intent(connection, namespace, request.idempotency_key)
            release_id = request.release.release_id if request.release is not None else None
            if release_id is None:
                row = connection.execute(
                    sql.SQL("SELECT release_id FROM {} WHERE namespace = %s AND label = %s").format(
                        self.catalog.table("active_releases")
                    ),
                    (
                        namespace,
                        request.release.active_label
                        if request.release is not None
                        else default_label,
                    ),
                ).fetchone()
                if row is None:
                    raise CatalogNotFound("active release label does not exist")
                release_id = row["release_id"]
            binding = self._get(connection, release_id).binding
            require_embedding_compatibility(
                request.query.embedding, binding.release.embedding, label="HTTP request/release"
            )
            connection.execute(
                sql.SQL(
                    "INSERT INTO {} (namespace, idempotency_key, request_sha256, request, release_id) "
                    "VALUES (%s, %s, %s, %s, %s)"
                ).format(self.catalog.table("http_submissions")),
                (
                    namespace,
                    request.idempotency_key,
                    digest,
                    Jsonb(request.model_dump(mode="json")),
                    release_id,
                ),
            )
            return SubmissionIntent(request=request, binding=binding, prepared=None, artifact=None)

    def save_prepared(
        self,
        namespace: CatalogNamespace,
        key: str,
        prepared: PreparedJobQuery,
        artifact: ArtifactRef,
    ) -> SubmissionIntent:
        validate_record_reference(prepared, artifact)
        with self.catalog.connection() as connection, connection.transaction():
            row = connection.execute(
                sql.SQL(
                    "SELECT * FROM {} WHERE namespace = %s AND idempotency_key = %s FOR UPDATE"
                ).format(self.catalog.table("http_submissions")),
                (namespace, key),
            ).fetchone()
            if row is None:
                raise CatalogNotFound("HTTP submission intent does not exist")
            intent = self._intent(connection, namespace, key)
            if intent.request.query != prepared.query:
                raise CatalogConflict("prepared query differs from the reserved HTTP request")
            if intent.prepared is None:
                for reference in (prepared.vectors, artifact):
                    self.catalog._register_artifact(connection, "result", reference)
                connection.execute(
                    sql.SQL(
                        "UPDATE {} SET prepared_query = %s, prepared_artifact = %s "
                        "WHERE namespace = %s AND idempotency_key = %s"
                    ).format(self.catalog.table("http_submissions")),
                    (
                        Jsonb(prepared.model_dump(mode="json")),
                        Jsonb(artifact.model_dump(mode="json")),
                        namespace,
                        key,
                    ),
                )
            # A concurrent submission can finish encoding first. The first durable
            # coordinates win; every submitter enqueues that same pinned artifact.
            return self._intent(connection, namespace, key)
