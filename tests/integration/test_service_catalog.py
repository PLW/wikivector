"""Phase 7→8 migration and HTTP intent pinning against real PostgreSQL."""

from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from tests.job_fixtures import job_artifacts
from tests.service_fixtures import build_binding
from wikivector.api.records import SelectionCreateRequest
from wikivector.catalog.errors import CatalogConflict, CatalogUnavailable, SchemaMismatch
from wikivector.catalog.repository import Catalog, migration_checksum, migration_sql
from wikivector.catalog.serving import ServingCatalog
from wikivector.jobs.records import ReleaseSelector
from wikivector.service.records import ServingRelease

pytestmark = pytest.mark.integration


@pytest.fixture
def catalog():
    dsn = os.environ.get("WV_CATALOG_TEST_DSN") or os.environ.get("WV_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("explicit PostgreSQL integration requires WV_CATALOG_TEST_DSN")
    catalog = Catalog(dsn, schema="test_http_catalog_" + uuid.uuid4().hex)
    try:
        yield catalog
    finally:
        with catalog.connection(check=False) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(catalog.schema))
            )


def test_explicit_upgrade_preserves_phase7_release_and_active_pointer(
    catalog: Catalog, tmp_path: Path
):
    artifacts = job_artifacts(tmp_path)
    with catalog.connection(check=False) as connection, connection.transaction():
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(catalog.schema)))
        connection.execute(
            sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(
                sql.Identifier(catalog.schema)
            )
        )
        connection.execute(
            "CREATE TABLE schema_migrations (version integer PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT clock_timestamp())"
        )
        connection.execute(migration_sql(1), prepare=False)
        connection.execute(
            "INSERT INTO schema_migrations(version, checksum) VALUES(1, %s)",
            (migration_checksum(1),),
        )
        connection.execute(
            "INSERT INTO releases(release_id, record, artifact) VALUES(%s, %s, %s)",
            (
                artifacts.release.release_id,
                Jsonb(artifacts.release.model_dump(mode="json")),
                Jsonb(artifacts.release_ref.model_dump(mode="json")),
            ),
        )
        connection.execute(
            "INSERT INTO active_releases(namespace,label,release_id,generation) VALUES('dev','default',%s,4)",
            (artifacts.release.release_id,),
        )
    with pytest.raises(SchemaMismatch, match="version"):
        catalog.check_schema()
    status = catalog.migrate()
    assert [item.version for item in status.migrations] == [1, 2]
    assert catalog.get_release(artifacts.release.release_id).release == artifacts.release
    assert catalog.get_active("dev", "default").generation == 4
    assert catalog.migrate() == status


def setup_binding(catalog: Catalog, tmp_path: Path):
    catalog.migrate()
    artifacts = job_artifacts(tmp_path)
    catalog.register_release(artifacts.release, artifacts.release_ref)
    registered = build_binding(artifacts)
    serving = ServingCatalog(catalog)
    serving.register(registered.binding, registered.artifact)
    catalog.activate("dev", "default", artifacts.release.release_id)
    return artifacts, serving, registered


def test_serving_registration_is_immutable_and_idempotent(catalog: Catalog, tmp_path: Path):
    artifacts, serving, registered = setup_binding(catalog, tmp_path)
    assert serving.register(registered.binding, registered.artifact) == registered
    changed = build_binding(artifacts, prefix="different")
    with pytest.raises(CatalogConflict, match="different immutable"):
        serving.register(changed.binding, changed.artifact)
    with pytest.raises(CatalogUnavailable):
        with catalog.connection() as connection:
            connection.execute(sql.SQL("DELETE FROM {}").format(catalog.table("serving_releases")))
    assert (
        ServingRelease.model_validate_json(registered.binding.model_dump_json())
        == registered.binding
    )


def test_concurrent_intent_and_saved_query_pin_once(catalog: Catalog, tmp_path: Path):
    artifacts, serving, registered = setup_binding(catalog, tmp_path)
    request = SelectionCreateRequest(query=artifacts.prepared.query, idempotency_key="once")
    with ThreadPoolExecutor(max_workers=2) as executor:
        intents = list(executor.map(lambda _: serving.reserve("dev", request), range(2)))
    assert intents[0] == intents[1]
    with ThreadPoolExecutor(max_workers=2) as executor:
        saved = list(
            executor.map(
                lambda _: serving.save_prepared(
                    "dev", "once", artifacts.prepared, artifacts.prepared_ref
                ),
                range(2),
            )
        )
    assert saved[0] == saved[1]
    assert saved[0].prepared == artifacts.prepared
    assert saved[0].binding == registered.binding
    with pytest.raises(CatalogUnavailable):
        with catalog.connection() as connection:
            connection.execute(
                sql.SQL("UPDATE {} SET prepared_query = NULL, prepared_artifact = NULL").format(
                    catalog.table("http_submissions")
                )
            )
    changed = SelectionCreateRequest(
        query=request.query,
        idempotency_key="once",
        release=ReleaseSelector(release_id=artifacts.release.release_id),
    )
    with pytest.raises(CatalogConflict, match="different HTTP"):
        serving.reserve("dev", changed)


def test_intent_retries_after_alias_removed_without_re_resolving(catalog: Catalog, tmp_path: Path):
    artifacts, serving, _ = setup_binding(catalog, tmp_path)
    request = SelectionCreateRequest(query=artifacts.prepared.query, idempotency_key="pinned")
    first = serving.reserve("dev", request)
    with catalog.connection() as connection:
        connection.execute(
            sql.SQL("DELETE FROM {} WHERE namespace='dev' AND label='default'").format(
                catalog.table("active_releases")
            )
        )
    assert serving.reserve("dev", request) == first
