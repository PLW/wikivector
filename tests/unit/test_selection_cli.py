"""Public selection CLI on explicit local inputs, with no models or services."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.selection_fixtures import make_input
from tests.unit.test_selection_source import as_dataset
from wikivector.cli import main
from wikivector.contracts import QueryPhrase, QuerySpec, ThresholdPolicy
from wikivector.selection import export
from wikivector.selection.source import QueryVectorIds
from wikivector.storage.demo import prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import publish_passage_run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def dataset_path(tmp_path: Path) -> Path:
    data = make_input([[1, 0], [0, 1], [-1, 0]], [[1, 0], [0, 1]], [0.0, 0.0], repeated=True)
    path = tmp_path / "input.json"
    path.write_text(as_dataset(data).model_dump_json(indent=2), encoding="utf-8")
    return path


def _run_args(dataset: Path, output: Path, *extra: str) -> list[str]:
    return ["selection", "run", "--input", str(dataset), "--output", str(output), *extra]


def _run(
    dataset: Path, output: Path, capsys: pytest.CaptureFixture[str], *extra: str
) -> dict[str, Any]:
    assert main(_run_args(dataset, output, "--json", *extra)) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    return json.loads(captured.out)


@pytest.mark.parametrize("engine", ["reference", "blocked"])
def test_run_verify_and_cursor_pages_round_trip(
    tmp_path: Path, dataset_path: Path, capsys: pytest.CaptureFixture[str], engine: str
) -> None:
    output, report = tmp_path / "selection", tmp_path / "reports/run.json"
    published = _run(
        dataset_path,
        output,
        capsys,
        "--engine",
        engine,
        "--passage-block-size",
        "1",
        "--phrase-batch-size",
        "1",
        "--part-rows",
        "1",
        "--report",
        str(report),
    )
    assert json.loads(report.read_text()) == published
    assert published["output"] == str(output)
    assert published["total_rows"] == published["eligible_rows"] == 6
    assert published["selected_passages"] == 3
    assert published["source_occurrences"] == 6
    assert published["compared_pairs"] == 12
    assert published["numerical_policy"] == "f32-dot-f64-ordered-clamp-gte-v1"
    manifest_key = published["publication"]["artifact"]["path"]
    assert (output / manifest_key).is_file()
    common = ["--output", str(output), "--manifest-key", manifest_key, "--json"]
    assert main(["selection", "verify", *common]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["member_count"] == 3
    assert verified["occurrence_count"] == 6
    assert verified["jsonl_parts"] == verified["parquet_parts"] == 3
    assert verified["selection_id"] == published["selection_id"]
    assert main(["selection", "page", *common, "--limit", "2", "--format", "parquet"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert len(first["members"]) == 2
    cursor = tmp_path / "cursor.json"
    cursor.write_text(json.dumps(first["next_cursor"]), encoding="utf-8")
    assert main(["selection", "page", *common, "--cursor", str(cursor), "--limit", "2"]) == 0
    last = json.loads(capsys.readouterr().out)
    assert len(last["members"]) == 1
    assert last["next_cursor"] is None
    members = first["members"] + last["members"]
    ids = [item["passage"]["passage_id"] for item in members]
    assert ids == sorted(set(ids))
    assert all(len(item["occurrences"]) == 2 for item in members)
    assert all(
        occurrence["revision"]["source_url"]
        for member in members
        for occurrence in member["occurrences"]
    )


def test_run_human_report_shows_absolute_output(
    tmp_path: Path,
    dataset_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(_run_args(dataset_path, Path("selection"))) == 0
    rendered = capsys.readouterr().out
    assert "Selection run: PASS" in rendered
    assert str(tmp_path / "selection") in rendered
    assert '"selected_passages": 3' in rendered


@pytest.mark.parametrize("blocks,batches,parts", [(1, 1, 1), (2, 3, 2), (64, 64, 1000)])
def test_demo_matches_reviewed_oracle_at_multiple_batch_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], blocks: int, batches: int, parts: int
) -> None:
    output = tmp_path / "oracle"
    assert (
        main(
            [
                "selection",
                "demo",
                "--oracle",
                str(ROOT / "examples/phase4/oracle.json"),
                "--output",
                str(output),
                "--passage-block-size",
                str(blocks),
                "--phrase-batch-size",
                str(batches),
                "--part-rows",
                str(parts),
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["demo"]["passed"] is True
    counts = {case["name"]: case["selected_passages"] for case in report["demo"]["cases"]}
    assert counts == {
        "inclusive_union": 4,
        "different_thresholds": 3,
        "empty_result": 0,
        "all_match": 6,
        "zero_boundary": 5,
        "negative_direction": 1,
        "best_qualifying_regression": 1,
    }
    for case in report["demo"]["cases"]:
        assert (output / case["name"] / case["manifest"]["path"]).is_file()


@pytest.fixture
def release_arguments(tmp_path: Path) -> list[str]:
    run, vectors, vector_ids, embedding = prepare_oracle_inputs(
        ROOT / "examples", tmp_path / "source-inputs"
    )
    source = FilesystemArtifactStore(tmp_path / "source-store")
    first = publish_passage_run(
        source,
        run_root=run,
        vectors_path=vectors,
        vector_ids_path=vector_ids,
        embedding=embedding,
        partition_rows=2,
    )
    second = publish_passage_run(
        source,
        run_root=run,
        vectors_path=vectors,
        vector_ids_path=vector_ids,
        embedding=embedding,
        partition_rows=3,
        namespace="prod",
    )
    policy = ThresholdPolicy(
        policy_id="axis", version=1, embedding_space_id=embedding.embedding_space_id, threshold=0.5
    )
    query = QuerySpec(
        query_id="source-release-cli",
        embedding=embedding,
        phrases=(
            QueryPhrase(phrase_id="x", text="x axis", policy=policy.ref),
            QueryPhrase(phrase_id="y", text="y axis", threshold=0.5),
        ),
    )
    ids = QueryVectorIds(embedding=embedding, phrase_ids=("x", "y"))
    files = [("query.json", query), ("query-ids.json", ids), ("policy.json", policy)]
    for filename, record in files:
        (tmp_path / filename).write_text(record.model_dump_json(indent=2), encoding="utf-8")
    np.save(
        tmp_path / "queries.npy",
        np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
        allow_pickle=False,
    )
    return [
        "selection",
        "release",
        "--store-root",
        str(source.root),
        "--release-key",
        first.release.path,
        "--release-key",
        second.release.path,
        "--query",
        str(tmp_path / "query.json"),
        "--query-vectors",
        str(tmp_path / "queries.npy"),
        "--query-vector-ids",
        str(tmp_path / "query-ids.json"),
        "--threshold-policy",
        str(tmp_path / "policy.json"),
    ]


def test_release_cli_resolves_policy_and_keeps_all_source_occurrences(
    release_arguments: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "selection"
    assert main([*release_arguments, "--output", str(output), "--part-rows", "1", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["selected_passages"] == 2
    assert report["source_occurrences"] == 4
    assert report["total_rows"] == 12
    key = report["publication"]["artifact"]["path"]
    assert (
        main(["selection", "page", "--output", str(output), "--manifest-key", key, "--json"]) == 0
    )
    members = json.loads(capsys.readouterr().out)["members"]
    assert all(len(item["occurrences"]) == 2 for item in members)
    assert all(item["best_score"] == 1.0 for item in members)
    assert all(
        occurrence["source_id"].startswith("storage-release:v1:")
        for item in members
        for occurrence in item["occurrences"]
    )


@pytest.mark.parametrize("relation", ["same", "child", "parent"])
def test_source_and_output_store_overlap_is_rejected(
    release_arguments: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str], relation: str
) -> None:
    source = Path(release_arguments[release_arguments.index("--store-root") + 1])
    output = {"same": source, "child": source / "selection", "parent": tmp_path}[relation]
    assert main([*release_arguments, "--output", str(output), "--json"]) == 2
    assert "must not overlap" in capsys.readouterr().err
    assert not (output / "manifests").exists()


@pytest.mark.parametrize("failure", ["missing-policy", "vector-space", "phrase-order", "row-limit"])
def test_release_validation_failure_never_creates_an_output_manifest(
    release_arguments: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: str
) -> None:
    arguments = list(release_arguments)
    if failure == "missing-policy":
        index = arguments.index("--threshold-policy")
        del arguments[index : index + 2]
    elif failure in {"vector-space", "phrase-order"}:
        path = tmp_path / "query-ids.json"
        value = json.loads(path.read_text())
        if failure == "vector-space":
            value["embedding"]["implementation_version"] = "incompatible"
        else:
            value["phrase_ids"].reverse()
        path.write_text(json.dumps(value), encoding="utf-8")
    else:
        arguments.extend(["--max-rows", "1"])
    output = tmp_path / "selection"
    assert main([*arguments, "--output", str(output), "--json"]) == 2
    assert "failed" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "name", ["--passage-block-size", "--phrase-batch-size", "--part-rows", "--max-rows"]
)
@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_positive_options_fail_before_publication(
    dataset_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, value: str
) -> None:
    output = tmp_path / "selection"
    assert main(_run_args(dataset_path, output, name, value, "--engine", "reference")) == 2
    assert "positive integer" in capsys.readouterr().err
    assert not output.exists()


def test_report_cannot_enter_store_or_overwrite_input(
    dataset_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = dataset_path.read_bytes()
    output = tmp_path / "selection"
    for report in (output / "report.json", dataset_path):
        assert main(_run_args(dataset_path, output, "--report", str(report))) == 2
        assert "report" in capsys.readouterr().err.lower()
        assert not output.exists()
        assert dataset_path.read_bytes() == original


@pytest.mark.parametrize("operation", ["verify", "page"])
def test_missing_read_only_store_is_not_created(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], operation: str
) -> None:
    output = tmp_path / "missing"
    assert (
        main(
            [
                "selection",
                operation,
                "--output",
                str(output),
                "--manifest-key",
                "manifests/" + "a" * 64 + ".json",
            ]
        )
        == 2
    )
    assert "does not exist" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("key", ["../escape.json", "objects/a.json", "manifests/not-a-hash.json"])
def test_invalid_manifest_key_is_rejected(
    tmp_path: Path, dataset_path: Path, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    output = tmp_path / "selection"
    _run(dataset_path, output, capsys)
    assert main(["selection", "verify", "--output", str(output), "--manifest-key", key]) == 2
    assert "failed" in capsys.readouterr().err


def test_corrupt_export_cannot_be_paged_or_verified(
    dataset_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "selection"
    report = _run(dataset_path, output, capsys)
    publication = report["publication"]
    damaged = output / publication["manifest"]["parts"][-1]["artifact"]["path"]
    damaged.chmod(0o644)
    damaged.write_bytes(b"truncated")
    for operation in ("verify", "page"):
        assert (
            main(
                [
                    "selection",
                    operation,
                    "--output",
                    str(output),
                    "--manifest-key",
                    publication["artifact"]["path"],
                    "--json",
                ]
            )
            == 2
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "failed" in captured.err


@pytest.mark.fault
def test_output_failure_leaves_no_completion_manifest(
    dataset_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: object, **kwargs: object) -> None:
        raise OSError("simulated output write failure")

    monkeypatch.setattr(export, "_write_parquet", interrupted)
    output = tmp_path / "selection"
    assert main(_run_args(dataset_path, output, "--json")) == 2
    assert "output write failure" in capsys.readouterr().err
    assert not (output / "manifests").exists()


def test_selection_help_lists_all_actions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["selection", "--help"])
    assert stopped.value.code == 0
    output = capsys.readouterr().out
    assert "{run,demo,release,verify,page}" in output
