from __future__ import annotations

import base64
from pathlib import Path

import pytest

from tests.job_fixtures import job_artifacts
from tests.service_fixtures import build_binding
from wikivector.api.encoding import QueryExecutionProfile
from wikivector.catalog.repository import SCHEMA_VERSION, migration_checksum, migration_sql
from wikivector.selection.export import SelectionCursor
from wikivector.service.application import HttpCursor
from wikivector.service.records import ServingRelease


def test_serving_binding_preserves_old_release_and_round_trips(tmp_path: Path):
    artifacts = job_artifacts(tmp_path)
    registered = build_binding(artifacts)
    binding = registered.binding
    assert ServingRelease.model_validate_json(binding.model_dump_json()) == binding
    assert binding.release == artifacts.release
    assert binding.validation.point_count == artifacts.release.vector_rows == 6
    assert binding.query_profile.device == "cpu"
    fields = binding.model_dump(exclude={"serving_release_id"})
    changed_profile = QueryExecutionProfile.create(
        **{
            **binding.query_profile.model_dump(exclude={"profile_id"}),
            "cpu_threads": 2,
        }
    )
    changed = ServingRelease.create(**{**fields, "query_profile": changed_profile})
    assert changed.serving_release_id != binding.serving_release_id
    assert changed.release.release_id == binding.release.release_id


def test_wrong_index_release_and_reference_are_rejected(tmp_path: Path):
    binding = build_binding(job_artifacts(tmp_path)).binding
    fields = binding.model_dump(exclude={"serving_release_id"})
    with pytest.raises(ValueError, match="reference"):
        ServingRelease.create(**{**fields, "validation_artifact": binding.release.sources[0]})
    validation = type(binding.validation).create(
        **{
            **binding.validation.model_dump(exclude={"validation_id"}),
            "source_rows": 7,
        }
    )
    with pytest.raises(ValueError, match="corpus release"):
        ServingRelease.create(**{**fields, "validation": validation})


def test_catalog_migration_one_bytes_remain_frozen():
    assert SCHEMA_VERSION == 2
    assert (
        migration_checksum() == "47d6baba1c16a283c47443aa8ddf8975ceacfba3e3dbfe33a898655c48535d33"
    )
    assert "CREATE TABLE serving_releases" in migration_sql(2)
    for version in (0, 3, True):
        with pytest.raises(ValueError, match="unknown"):
            migration_sql(version)


def test_portable_cursor_has_exact_job_release_and_manifest_binding():
    cursor = HttpCursor(
        job_id="selection-job:v1:" + "1" * 64,
        release_id="catalog-release:v1:" + "2" * 64,
        manifest_sha256="3" * 64,
        position=SelectionCursor(
            selection_id="selection-result:v1:" + "4" * 64,
            after_passage_id="passage:v1:" + "5" * 64,
            after_index=12,
        ),
    )
    assert HttpCursor.decode(cursor.encode()) == cursor
    for bad in (
        "",
        "??",
        "x" * 4097,
        cursor.encode() + "=",
        base64.urlsafe_b64encode(b"{}").decode(),
    ):
        with pytest.raises(ValueError, match="cursor"):
            HttpCursor.decode(bad)
