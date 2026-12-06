"""Operational service admission uses the same policy as offline readers."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from wikivector.api.encoding import QueryEncoder
from wikivector.catalog.repository import Catalog
from wikivector.cli import main
from wikivector.index.qdrant import QdrantIndex
from wikivector.service.application import ServiceApplication
from wikivector.storage.fs import FilesystemArtifactStore

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("explicit", [False, True])
def test_index_cli_resolves_row_policy_before_connection(tmp_path, monkeypatch, capsys, explicit):
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text("reader_rows: 450000\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    captured = []

    def inspect(arguments):
        captured.append(arguments.maximum_rows)
        raise ValueError("controlled stop before database access")

    monkeypatch.setattr("wikivector.jobs.cli.catalog_from_arguments", inspect)
    arguments = [
        "index",
        "validate",
        "--config",
        str(ROOT / "configs/a10.yaml"),
        "--source-store",
        str(tmp_path / "sources"),
        "--result-store",
        str(tmp_path / "results"),
        "--release-id",
        "catalog-release:v1:" + "1" * 64,
    ]
    if explicit:
        arguments.extend(["--maximum-rows", "100000"])
    assert main(arguments) == 2
    assert captured == [100000 if explicit else 450000]
    assert "controlled stop before database access" in capsys.readouterr().err


def test_service_result_and_part_budgets_are_separate(tmp_path, monkeypatch):
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(
        "reader_rows: 450000\nselection_result_bytes: 1073741824\nselection_part_bytes: 67108864\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    source = FilesystemArtifactStore(tmp_path / "sources")
    results = FilesystemArtifactStore(tmp_path / "results")
    catalog = Catalog("postgresql://unused.invalid/wikivector")
    index = QdrantIndex("http://unused.invalid")
    encoder = Mock(spec=QueryEncoder)
    application = ServiceApplication(catalog, source, results, index, encoder)
    assert application.maximum_rows == 450000
    assert application.maximum_export_bytes == 1073741824
    assert application.maximum_part_bytes == 67108864
    overridden = ServiceApplication(
        catalog,
        source,
        results,
        index,
        encoder,
        maximum_rows=200000,
        maximum_export_bytes=536870912,
    )
    assert overridden.maximum_rows == 200000
    assert overridden.maximum_export_bytes == 536870912
    assert overridden.maximum_part_bytes == 67108864
