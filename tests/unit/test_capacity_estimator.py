"""Capacity projections must not masquerade as integrity checks or RAM estimates."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.unit.test_pipeline import builder, source_record
from wikivector.pipeline import build_passages
from wikivector.resources import ResourceLimits
from wikivector.source.fixtures import write_jsonl_snapshot
from wikivector.storage.importer import VectorRowIds
from wikivector.storage.manifests import record_bytes

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def estimator():
    specification = importlib.util.spec_from_file_location(
        "capacity_estimator_unit", ROOT / "scripts/estimate_capacity.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


@pytest.fixture
def passage_run(tmp_path: Path) -> Path:
    source = tmp_path / "input" / "source.jsonl"
    snapshot = write_jsonl_snapshot(
        source,
        [source_record("A vector has coordinates."), source_record("A harbor shelters ships.", 2)],
        wiki="fixturewiki",
        name="capacity fixture",
    )
    output = tmp_path / "passages"
    build_passages(source_root=source.parent, snapshot=snapshot, builder=builder(), output=output)
    return output


def test_observed_sizes_project_independent_document_and_passage_totals(estimator):
    sample = estimator.SampleSizes(
        documents=1500,
        passages=28679,
        raw_source_bytes=1_500_000,  # Deliberately synthetic; operator did not supply this size.
        document_jsonl_bytes=295_022_391,
        passage_jsonl_bytes=429_519_237,
    )
    limits = ResourceLimits(artifact_json_bytes=128 * 1024**2, canonical_jsonl_bytes=512 * 1024**2)
    projected = estimator.project(
        sample, estimator.Scenario(20_000, 400_000), dimension=768, limits=limits
    )
    assert projected["estimated_bytes"] == {
        "raw_source_jsonl": 20_000_000,
        "documents_jsonl": 3_933_631_880,
        "traceable_passages_jsonl": 5_990_714_279,
        "float32_vector_payload": 1_228_800_000,
        "vector_row_ids_json": 31_200_068,
    }
    assert projected["accounted_representations_bytes"] == 11_204_346_227
    checks = {item["item"]: item for item in projected["monolithic_limit_checks"]}
    assert checks["passage-vector-ids.json"]["within_limit"]
    assert not checks["documents.jsonl"]["within_limit"]
    assert not checks["passages.jsonl"]["within_limit"]
    assert not checks["source revisions"]["within_limit"]
    assert not projected["known_monolithic_bounds_fit"]


@pytest.mark.parametrize("count", [1, 2, 28_679])
def test_mapping_estimate_matches_actual_v1_canonical_bytes(estimator, count):
    ids = VectorRowIds(passage_ids=tuple(f"passage:v1:{index:064x}" for index in range(count)))
    assert estimator.vector_mapping_bytes(count) == len(record_bytes(ids)) == 78 * count + 68


def test_budget_boundary_is_inclusive_and_vector_payload_scales_by_dimension(estimator):
    sample = estimator.SampleSizes(1, 1, 1, 1, 1)
    limit = estimator.vector_mapping_bytes(400_000)
    adequate = ResourceLimits(artifact_json_bytes=limit)
    smaller = ResourceLimits(artifact_json_bytes=limit - 1)
    scenario = estimator.Scenario(1, 400_000)
    first = estimator.project(sample, scenario, dimension=768, limits=adequate)
    second = estimator.project(sample, scenario, dimension=1024, limits=smaller)
    first_mapping = next(
        item
        for item in first["monolithic_limit_checks"]
        if item["item"] == "passage-vector-ids.json"
    )
    second_mapping = next(
        item
        for item in second["monolithic_limit_checks"]
        if item["item"] == "passage-vector-ids.json"
    )
    assert first_mapping["within_limit"] and not second_mapping["within_limit"]
    assert first["estimated_bytes"]["float32_vector_payload"] == 1_228_800_000
    assert second["estimated_bytes"]["float32_vector_payload"] == 1_638_400_000


def test_estimator_reads_receipt_and_sizes_without_loading_or_hashing_large_artifacts(
    estimator, passage_run: Path, monkeypatch
):
    original_open = Path.open

    def restricted_open(path, *args, **kwargs):
        if path.suffix == ".jsonl":
            raise AssertionError("capacity estimates must not open large JSONL artifacts")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", restricted_open)
    report = estimator.estimate_capacity(
        passage_run / "run.json",
        (estimator.Scenario(10_000, 200_000),),
        limits=ResourceLimits(),
    )
    assert report["current_run"]["documents"] == report["current_run"]["passages"] == 2
    assert report["checksums_verified"] is False
    assert report["source_and_passage_records_loaded"] is False
    assert report["encoder_executed"] is False
    assert any("RAM" in item for item in report["not_estimated"])


def test_size_mismatch_is_detected_but_same_size_corruption_is_not_claimed_verified(
    estimator, passage_run: Path
):
    path = passage_run / "documents.jsonl"
    original = path.read_bytes()
    path.write_bytes(b"x" * len(original))
    report = estimator.estimate_capacity(
        passage_run / "run.json", (estimator.Scenario(2, 2),), limits=ResourceLimits()
    )
    assert report["checksums_verified"] is False
    path.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="size differs"):
        estimator.estimate_capacity(
            passage_run / "run.json", (estimator.Scenario(2, 2),), limits=ResourceLimits()
        )


def test_missing_and_escaping_artifacts_fail(estimator, passage_run: Path, tmp_path: Path):
    path = passage_run / "passages.jsonl"
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        estimator.inspect_receipt(passage_run / "run.json", limits=ResourceLimits())
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(original)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        estimator.inspect_receipt(passage_run / "run.json", limits=ResourceLimits())


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_scenario_sizes_and_dimensions_fail(estimator, value):
    with pytest.raises(ValueError):
        estimator.Scenario(value, 2)
    with pytest.raises(ValueError):
        estimator.Scenario(2, value)
    with pytest.raises(ValueError):
        estimator.vector_mapping_bytes(value)
    with pytest.raises(ValueError):
        estimator.project(
            estimator.SampleSizes(1, 1, 1, 1, 1),
            estimator.Scenario(2, 2),
            dimension=value,
            limits=ResourceLimits(),
        )


def test_cli_json_defaults_and_custom_scenario(estimator, passage_run: Path, capsys):
    assert estimator.main(["--passage-run", str(passage_run), "--check-current", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [(item["documents"], item["passages"]) for item in report["projections"]] == [
        (10_000, 200_000),
        (20_000, 400_000),
    ]
    assert (
        estimator.main(
            [
                "--receipt",
                str(passage_run / "run.json"),
                "--scenario",
                "20:400",
                "--dimension",
                "1024",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "20 documents / 400 passages" in output
    assert "checksums not verified" in output
    assert estimator.main(["--passage-run", str(passage_run), "--dimension", "0"]) == 2
    assert "positive integer" in capsys.readouterr().err


def test_cli_current_gate_is_separate_from_future_projection_warnings(
    estimator, passage_run: Path, capsys, monkeypatch
):
    from wikivector import resources

    monkeypatch.setattr(resources, "runtime_limits", lambda: ResourceLimits(reader_rows=1))
    assert estimator.main(["--passage-run", str(passage_run), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["current_run"]["known_monolithic_bounds_fit"]
    assert estimator.main(["--passage-run", str(passage_run), "--check-current", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["checksums_verified"] is False


@pytest.mark.parametrize("scenario", ["20000", "0:400000", "1:-1", "1.5:2", "１:2"])
def test_cli_rejects_malformed_scenario(estimator, passage_run: Path, scenario):
    with pytest.raises(SystemExit) as error:
        estimator.main(["--passage-run", str(passage_run), "--scenario", scenario])
    assert error.value.code == 2
