"""SIGKILL actual worker processes; PostgreSQL remains live and durable."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from psycopg import sql

from tests.unit.test_workflow import source as workflow_fixture
from wikivector.catalog.repository import Catalog
from wikivector.jobs.qualification import BOUNDARIES, JobRecoveryReport, qualify_jobs_recovery

pytestmark = [pytest.mark.integration, pytest.mark.fault]


def test_saved_fixture_survives_real_worker_kills_at_all_publication_boundaries(
    tmp_path: Path,
) -> None:
    dsn = os.environ.get("WV_CATALOG_TEST_DSN") or os.environ.get("WV_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("explicit live PostgreSQL test DSN is required")
    catalog = Catalog(dsn, schema="wv_recovery_" + uuid.uuid4().hex)
    # Test fixture migration is explicit. Neither worker nor qualification
    # startup applies DDL or silently substitutes an embedded database.
    catalog.migrate()
    try:
        fixture = workflow_fixture.__wrapped__(tmp_path)
        workflow = fixture.run(tmp_path / "workflow")
        report = qualify_jobs_recovery(
            dsn=dsn,
            schema=catalog.schema,
            workflow_root=workflow.root,
            source_store=tmp_path / "catalog-sources",
            result_store=tmp_path / "job-results",
            run_name="process-kills",
            require_real_encoder=False,
        )
        assert report.status == "pass" and report.accepted_completions == 5
        assert report.encoder_calls_during_worker_recovery == 0
        assert not report.workload.real_encoder
        assert tuple(case.boundary for case in report.cases) == BOUNDARIES
        assert all(
            case.child_returncode == -9 and case.accepted_completions == 1 for case in report.cases
        )
        assert all(
            case.members_sha256 == workflow.manifest.replay.members_sha256 for case in report.cases
        )
        assert [case.candidate_bytes_reused for case in report.cases] == [False, True, True]
        assert report.capacity.state_when_exhausted == "paused"
        assert (
            report.capacity.accepted_when_exhausted == 0
            and report.capacity.accepted_after_resume == 1
        )
        assert JobRecoveryReport.model_validate_json(report.model_dump_json()) == report
    finally:
        with catalog.connection(check=False) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(catalog.schema))
            )
