"""Explicit migrations and short PostgreSQL transactions for catalog metadata.

Each operation owns a connection, permitting independent heartbeat/worker
threads without sharing an open transaction. No artifact I/O occurs here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from typing import Any, Literal

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from wikivector.catalog.errors import (
    CatalogConflict,
    CatalogNotFound,
    CatalogUnavailable,
    SchemaMismatch,
)
from wikivector.catalog.records import (
    ActiveRelease,
    CatalogLabel,
    CatalogMigration,
    CatalogNamespace,
    CatalogRelease,
    CatalogSchemaStatusV2,
    RegisteredRelease,
)
from wikivector.contracts import ArtifactRef, Record, ThresholdPolicy

SCHEMA_VERSION = 2
_MIGRATIONS = ("0001_catalog.sql", "0002_serving.sql")
_SCHEMA_NAME = re.compile(r"[a-z][a-z0-9_]{0,62}\Z")
type CatalogConnection = psycopg.Connection[dict[str, Any]]
type ArtifactStoreKind = Literal["source", "result"]


def migration_sql(version: int = 1) -> str:
    if type(version) is not int or not 1 <= version <= SCHEMA_VERSION:
        raise ValueError("unknown catalog migration version")
    return (
        files("wikivector.catalog")
        .joinpath("migrations/" + _MIGRATIONS[version - 1])
        .read_text("utf-8")
    )


def migration_checksum(version: int = 1) -> str:
    return hashlib.sha256(migration_sql(version).encode("utf-8")).hexdigest()


def _validate_migration_prefix(rows: list[dict[str, Any]]) -> None:
    if len(rows) > SCHEMA_VERSION or [row["version"] for row in rows] != list(
        range(1, len(rows) + 1)
    ):
        raise SchemaMismatch("catalog schema version is incompatible with this application")
    for row in rows:
        if row["checksum"] != migration_checksum(row["version"]):
            raise SchemaMismatch("catalog migration checksum differs from this application")


def advisory_key(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big") >> 1


def decode_record[T: Record](value: Any, schema: type[T]) -> T:
    return schema.model_validate_json(json.dumps(value, allow_nan=False))


class Catalog:
    """Construction is inert; migrations happen only through ``migrate``.

    Public repository operations check compatibility before use. API/worker
    startup should call ``check_schema`` explicitly for an early diagnostic.
    ``dsn`` is intentionally absent from representations and diagnostics.
    """

    def __init__(self, dsn: str, *, schema: str = "wikivector") -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("PostgreSQL DSN is required")
        if not isinstance(schema, str) or _SCHEMA_NAME.fullmatch(schema) is None:
            raise ValueError("catalog schema must be a lowercase SQL identifier, at most 63 chars")
        self._dsn = dsn
        self.schema = schema

    def table(self, name: str) -> sql.Identifier:
        return sql.Identifier(self.schema, name)

    @contextmanager
    def connection(self, *, check: bool = True) -> Iterator[CatalogConnection]:
        try:
            with psycopg.connect(
                self._dsn, autocommit=True, connect_timeout=10, row_factory=dict_row
            ) as connection:
                connection.execute("SET lock_timeout = '10s'")
                connection.execute("SET statement_timeout = '60s'")
                connection.execute("SET idle_in_transaction_session_timeout = '30s'")
                connection.execute("SET default_transaction_isolation = 'read committed'")
                if check:
                    self._check_schema(connection)
                yield connection
        except psycopg.Error as error:
            raise CatalogUnavailable(
                f"PostgreSQL operation failed ({type(error).__name__}); DSN omitted"
            ) from None

    def _check_schema(self, connection: CatalogConnection) -> CatalogSchemaStatusV2:
        if connection.info.server_version < 160000:
            raise SchemaMismatch("catalog requires PostgreSQL 16 or newer")
        try:
            rows = connection.execute(
                sql.SQL("SELECT version, checksum FROM {} ORDER BY version").format(
                    self.table("schema_migrations")
                )
            ).fetchall()
        except (psycopg.errors.UndefinedTable, psycopg.errors.InvalidSchemaName):
            raise SchemaMismatch(
                "catalog schema is absent; run 'wikivector catalog migrate' explicitly"
            ) from None
        _validate_migration_prefix(rows)
        if len(rows) != SCHEMA_VERSION:
            raise SchemaMismatch("catalog schema version is incompatible with this application")
        return CatalogSchemaStatusV2(
            migrations=tuple(
                CatalogMigration(version=row["version"], sha256=row["checksum"]) for row in rows
            ),
            server_version=connection.info.server_version,
            schema_name=self.schema,
        )

    def check_schema(self) -> CatalogSchemaStatusV2:
        with self.connection(check=False) as connection:
            return self._check_schema(connection)

    def migrate(self) -> CatalogSchemaStatusV2:
        with self.connection(check=False) as connection, connection.transaction():
            connection.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (advisory_key("wikivector-catalog-migration:" + self.schema),),
            )
            connection.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema))
            )
            connection.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {} (version integer PRIMARY KEY, "
                    "checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT clock_timestamp())"
                ).format(self.table("schema_migrations"))
            )
            rows = connection.execute(
                sql.SQL("SELECT version, checksum FROM {} ORDER BY version").format(
                    self.table("schema_migrations")
                )
            ).fetchall()
            _validate_migration_prefix(rows)
            for version in range(len(rows) + 1, SCHEMA_VERSION + 1):
                connection.execute(
                    sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(
                        sql.Identifier(self.schema)
                    )
                )
                connection.execute(migration_sql(version), prepare=False)
                connection.execute(
                    sql.SQL("INSERT INTO {} (version, checksum) VALUES (%s, %s)").format(
                        self.table("schema_migrations")
                    ),
                    (version, migration_checksum(version)),
                )
            return self._check_schema(connection)

    def _register_artifact(
        self, connection: CatalogConnection, kind: ArtifactStoreKind, artifact: ArtifactRef
    ) -> None:
        if kind not in ("source", "result"):
            raise ValueError("unsupported artifact store kind")
        artifact = ArtifactRef.model_validate(artifact)
        connection.execute(
            sql.SQL(
                "INSERT INTO {} (store_kind, path, record) VALUES (%s, %s, %s) "
                "ON CONFLICT (store_kind, path) DO NOTHING"
            ).format(self.table("artifact_references")),
            (kind, artifact.path, Jsonb(artifact.model_dump(mode="json"))),
        )
        row = connection.execute(
            sql.SQL("SELECT record FROM {} WHERE store_kind = %s AND path = %s").format(
                self.table("artifact_references")
            ),
            (kind, artifact.path),
        ).fetchone()
        assert row is not None
        if decode_record(row["record"], ArtifactRef) != artifact:
            raise CatalogConflict("artifact key already identifies a different reference")

    def register_release(self, record: CatalogRelease, artifact: ArtifactRef) -> RegisteredRelease:
        registered = RegisteredRelease(release=record, artifact=artifact)
        with self.connection() as connection, connection.transaction():
            self._register_artifact(connection, "source", artifact)
            for reference in sorted(record.sources, key=lambda item: item.path):
                self._register_artifact(connection, "source", reference)
            connection.execute(
                sql.SQL(
                    "INSERT INTO {} (release_id, record, artifact) VALUES (%s, %s, %s) "
                    "ON CONFLICT (release_id) DO NOTHING"
                ).format(self.table("releases")),
                (
                    record.release_id,
                    Jsonb(record.model_dump(mode="json")),
                    Jsonb(artifact.model_dump(mode="json")),
                ),
            )
            previous = self._get_release(connection, record.release_id)
            if previous != registered:
                raise CatalogConflict("release ID already identifies different immutable content")
            return previous

    def _get_release(self, connection: CatalogConnection, release_id: str) -> RegisteredRelease:
        row = connection.execute(
            sql.SQL("SELECT record, artifact FROM {} WHERE release_id = %s").format(
                self.table("releases")
            ),
            (release_id,),
        ).fetchone()
        if row is None:
            raise CatalogNotFound("catalog release does not exist")
        return RegisteredRelease(
            release=decode_record(row["record"], CatalogRelease),
            artifact=decode_record(row["artifact"], ArtifactRef),
        )

    def get_release(self, release_id: str) -> RegisteredRelease:
        with self.connection() as connection:
            return self._get_release(connection, release_id)

    def activate(
        self,
        namespace: CatalogNamespace,
        label: str,
        release_id: str,
        *,
        expected_generation: int | None = None,
    ) -> ActiveRelease:
        from pydantic import TypeAdapter

        if namespace not in ("dev", "prod"):
            raise ValueError("catalog namespace must be dev or prod")
        TypeAdapter(CatalogLabel).validate_python(label, strict=True)
        if expected_generation is not None and (
            type(expected_generation) is not int or expected_generation < 0
        ):
            raise ValueError("expected generation must be a nonnegative integer")
        with self.connection() as connection, connection.transaction():
            connection.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (advisory_key(f"wikivector-active:{self.schema}:{namespace}:{label}"),),
            )
            self._get_release(connection, release_id)
            row = connection.execute(
                sql.SQL("SELECT * FROM {} WHERE namespace = %s AND label = %s FOR UPDATE").format(
                    self.table("active_releases")
                ),
                (namespace, label),
            ).fetchone()
            current = row["generation"] if row is not None else 0
            if expected_generation is not None and expected_generation != current:
                raise CatalogConflict("active release generation changed")
            if row is None:
                row = connection.execute(
                    sql.SQL(
                        "INSERT INTO {} (namespace, label, release_id, generation) VALUES (%s, %s, %s, 1) RETURNING *"
                    ).format(self.table("active_releases")),
                    (namespace, label, release_id),
                ).fetchone()
            elif row["release_id"] != release_id:
                row = connection.execute(
                    sql.SQL(
                        "UPDATE {} SET release_id = %s, generation = generation + 1, updated_at = clock_timestamp() WHERE namespace = %s AND label = %s RETURNING *"
                    ).format(self.table("active_releases")),
                    (release_id, namespace, label),
                ).fetchone()
            assert row is not None
            return ActiveRelease.model_validate(row)

    def get_active(self, namespace: CatalogNamespace, label: str) -> ActiveRelease:
        with self.connection() as connection:
            row = connection.execute(
                sql.SQL("SELECT * FROM {} WHERE namespace = %s AND label = %s").format(
                    self.table("active_releases")
                ),
                (namespace, label),
            ).fetchone()
            if row is None:
                raise CatalogNotFound("active release label does not exist")
            return ActiveRelease.model_validate(row)

    def register_policy(self, policy: ThresholdPolicy) -> ThresholdPolicy:
        policy = ThresholdPolicy.model_validate(policy)
        with self.connection() as connection, connection.transaction():
            connection.execute(
                sql.SQL(
                    "INSERT INTO {} (policy_id, version, record) VALUES (%s, %s, %s) ON CONFLICT (policy_id, version) DO NOTHING"
                ).format(self.table("policies")),
                (policy.policy_id, policy.version, Jsonb(policy.model_dump(mode="json"))),
            )
            previous = self._get_policy(connection, policy.policy_id, policy.version)
            if previous != policy:
                raise CatalogConflict(
                    "policy ID/version already identifies different immutable content"
                )
            return previous

    def _get_policy(
        self, connection: CatalogConnection, policy_id: str, version: int
    ) -> ThresholdPolicy:
        row = connection.execute(
            sql.SQL("SELECT record FROM {} WHERE policy_id = %s AND version = %s").format(
                self.table("policies")
            ),
            (policy_id, version),
        ).fetchone()
        if row is None:
            raise CatalogNotFound("versioned threshold policy does not exist")
        return decode_record(row["record"], ThresholdPolicy)

    def get_policy(self, policy_id: str, version: int) -> ThresholdPolicy:
        with self.connection() as connection:
            return self._get_policy(connection, policy_id, version)
