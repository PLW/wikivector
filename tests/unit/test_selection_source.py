"""Precomputed inputs retain Phase 3 provenance and reject incomplete boundaries."""

from __future__ import annotations

import io
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.selection_fixtures import make_input
from wikivector.config import resolve_query
from wikivector.contracts import EmbeddingSpec, QueryPhrase, QuerySpec, ResolvedQuery
from wikivector.selection import source
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.reference import reference_select
from wikivector.selection.source import (
    QueryVectorIds,
    SelectionDataset,
    SerializedSelectionRow,
    from_storage_releases,
    load_dataset,
    load_query_vectors,
)
from wikivector.source.chunk import TraceablePassage
from wikivector.storage.demo import StorageOracle, prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import PublicationResult, publish_passage_run
from wikivector.storage.manifests import StorageRelease
from wikivector.storage.shards import ShardDescriptor

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def as_dataset(data: SelectionInput) -> SelectionDataset:
    return SelectionDataset(
        purpose="synthetic arithmetic oracle; no semantic retrieval claim",
        embedding=data.embedding,
        bindings=data.bindings,
        rows=tuple(
            SerializedSelectionRow(
                passage=row.passage,
                occurrence=row.occurrence,
                vector=tuple(float(value) for value in row.vector),
            )
            for row in data.rows
        ),
        query=data.query,
        phrase_ids=data.phrase_ids,
        phrase_vectors=tuple(tuple(float(value) for value in row) for row in data.phrase_vectors),
    )


@pytest.fixture
def dataset() -> SelectionDataset:
    return as_dataset(make_input([[1, 0], [0, 1]], [[1, 0], [0, 1]], [0.5, 0.5]))


@dataclass(frozen=True)
class Published:
    run: Path
    vectors: Path
    ids: Path
    embedding: EmbeddingSpec
    store: FilesystemArtifactStore
    publication: PublicationResult

    def another_release(self, **overrides: Any) -> PublicationResult:
        return publish_passage_run(
            self.store,
            **{
                "run_root": self.run,
                "vectors_path": self.vectors,
                "vector_ids_path": self.ids,
                "embedding": self.embedding,
                "partition_rows": 2,
                **overrides,
            },
        )


@pytest.fixture
def published(tmp_path: Path) -> Published:
    run, vectors, ids, embedding = prepare_oracle_inputs(EXAMPLES, tmp_path / "oracle")
    store = FilesystemArtifactStore(tmp_path / "durable")
    publication = publish_passage_run(
        store,
        run_root=run,
        vectors_path=vectors,
        vector_ids_path=ids,
        embedding=embedding,
        partition_rows=2,
    )
    return Published(run, vectors, ids, embedding, store, publication)


def basis_query(embedding: EmbeddingSpec, threshold: float = 0.5) -> ResolvedQuery:
    query = QuerySpec(
        query_id="phase3-basis-oracle",
        embedding=embedding,
        phrases=(
            QueryPhrase(phrase_id="x", text="Handwritten x axis", threshold=threshold),
            QueryPhrase(phrase_id="y", text="Handwritten y axis", threshold=threshold),
        ),
    )
    return resolve_query(query, corpus_embedding=embedding, encoder_embedding=embedding)


def selection_from_published(published: Published, **overrides: Any) -> SelectionInput:
    return from_storage_releases(
        published.store,
        **{
            "releases": (published.publication.release,),
            "query": basis_query(published.embedding),
            "phrase_ids": ("x", "y"),
            "phrase_vectors": np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            **overrides,
        },
    )


def test_phase3_release_selects_handwritten_basis_members_and_preserves_provenance(
    published: Published,
) -> None:
    data = selection_from_published(published)
    selected = reference_select(data)
    oracle = StorageOracle.model_validate_json(
        (EXAMPLES / "phase3/storage_oracle.json").read_bytes()
    )
    assert {member.passage_id for member in selected.members} == {
        oracle.rows[0].passage_id,
        oracle.rows[1].passage_id,
    }
    by_id = {member.passage_id: member for member in selected.members}
    assert by_id[oracle.rows[0].passage_id].best_phrase_id == "x"
    assert by_id[oracle.rows[1].passage_id].best_phrase_id == "y"
    assert all(member.best_score == 1.0 for member in selected.members)
    assert selected.coverage.total_rows == selected.coverage.eligible_rows == 6
    assert selected.coverage.compared_pairs == 12
    assert [row.occurrence.row_index for row in data.rows] == list(range(6))
    release = StorageRelease.model_validate_json(
        published.store.read_bytes(published.publication.release)
    )
    binding = data.bindings[0]
    assert binding.source_id == release.release_id
    assert binding.snapshot_id == release.sources[0].snapshot.snapshot_id
    assert binding.release == published.publication.release
    assert binding.documents == release.documents
    assert binding.traceable_passages == release.traceable_passages
    assert binding.row_count == 6
    assert binding.kind == "storage-release"
    declared = tuple(
        TraceablePassage.model_validate_json(line)
        for line in (published.run / "passages.jsonl").read_text().splitlines()
    )
    for actual, expected, vector_row in zip(data.rows, declared, oracle.rows, strict=True):
        assert actual.passage == expected.passage
        assert actual.occurrence.revision.source_url == expected.source_url
        assert actual.occurrence.revision.revision_id == expected.passage.revision_id
        assert actual.occurrence.revision.document_id == expected.passage.document_id
        assert tuple(float(value) for value in actual.vector) == vector_row.vector
        assert not actual.vector.flags.writeable


def test_all_match_release_selection_preserves_both_original_source_urls(
    published: Published,
) -> None:
    data = selection_from_published(
        published, query=basis_query(published.embedding, threshold=-1.0)
    )
    selected = reference_select(data)
    assert len(selected.members) == 6
    assert {
        occurrence.revision.source_url
        for member in selected.members
        for occurrence in member.occurrences
    } == {
        "https://example.invalid/wiki/attention?oldid=10",
        "https://example.invalid/wiki/harbor?oldid=20",
    }
    assert {
        occurrence.revision.source_revision_id
        for member in selected.members
        for occurrence in member.occurrences
    } == {10, 20}


def test_multiple_verified_releases_merge_members_but_retain_release_occurrences(
    published: Published,
) -> None:
    second = published.another_release(namespace="prod")
    data = selection_from_published(
        published, releases=(published.publication.release, second.release)
    )
    selected = reference_select(data)
    assert len(data.bindings) == 2
    assert len(data.rows) == 12
    assert len(selected.members) == 2
    assert all(len(member.occurrences) == 2 for member in selected.members)
    assert len({binding.source_id for binding in data.bindings}) == 2
    assert len({binding.snapshot_id for binding in data.bindings}) == 1
    for member in selected.members:
        assert len({item.revision.revision_id for item in member.occurrences}) == 1
        assert len({item.source_id for item in member.occurrences}) == 2


def test_missing_and_duplicate_release_lists_fail(published: Published) -> None:
    with pytest.raises(ValueError, match="at least one source release"):
        selection_from_published(published, releases=())
    with pytest.raises(ValueError, match="duplicate source release"):
        selection_from_published(
            published, releases=(published.publication.release, published.publication.release)
        )


def test_combined_release_count_cannot_escape_declared_limit(published: Published) -> None:
    second = published.another_release(namespace="prod")
    with pytest.raises(ValueError, match="combined releases exceed"):
        selection_from_published(
            published,
            releases=(published.publication.release, second.release),
            max_rows=11,
        )
    assert len(selection_from_published(published, max_rows=6).rows) == 6
    with pytest.raises(ValueError):
        selection_from_published(published, max_rows=5)


@pytest.mark.parametrize("limit", [0, -1, True, 6.0, "6"])
def test_release_input_limits_are_positive_strict_integers(
    published: Published, limit: object
) -> None:
    with pytest.raises(ValueError, match="max_rows must be a positive integer"):
        selection_from_published(published, max_rows=limit)


def test_release_and_query_embedding_space_must_match(published: Published) -> None:
    altered = EmbeddingSpec.model_validate(
        {**published.embedding.model_dump(), "model_revision": "0" * 40}
    )
    with pytest.raises(ValueError, match="Incompatible.*embedding space"):
        selection_from_published(published, query=basis_query(altered))


def test_release_adapter_rejects_phrase_vector_order_mismatch(published: Published) -> None:
    with pytest.raises(ValueError, match="query vector IDs"):
        selection_from_published(published, phrase_ids=("y", "x"))


@pytest.mark.fault
def test_corrupt_late_vector_partition_prevents_any_selection_input(published: Published) -> None:
    release = StorageRelease.model_validate_json(
        published.store.read_bytes(published.publication.release)
    )
    descriptors = [
        ShardDescriptor.model_validate_json(published.store.read_bytes(reference))
        for reference in release.shards
    ]
    last = [descriptor for descriptor in descriptors if descriptor.manifest.kind == "embeddings"][
        -1
    ]
    path = published.store.root / last.manifest.artifact.path
    path.chmod(0o600)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        selection_from_published(published)


def write_query_inputs(tmp_path: Path) -> tuple[Path, Path, ResolvedQuery]:
    data = make_input([[1, 0, 0]], [[1, 0, 0], [0, 1, 0]], [0.5, 0.5])
    path = tmp_path / "queries.npy"
    with path.open("wb") as handle:
        np.lib.format.write_array(handle, data.phrase_vectors, version=(1, 0), allow_pickle=False)
    ids_path = tmp_path / "query-ids.json"
    ids_path.write_text(
        QueryVectorIds(embedding=data.embedding, phrase_ids=data.phrase_ids).model_dump_json(),
        encoding="utf-8",
    )
    return path, ids_path, data.query


def test_explicit_query_npy_and_phrase_sidecar_round_trip(tmp_path: Path) -> None:
    path, ids_path, query = write_query_inputs(tmp_path)
    ids, vectors = load_query_vectors(path, ids_path, query)
    assert ids == ("q0", "q1")
    assert vectors.dtype == np.float32
    assert vectors.tolist() == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert not vectors.flags.writeable


def test_query_npy_and_ids_use_artifact_budgets_independent_of_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, ids_path, query = write_query_inputs(tmp_path)
    policy = tmp_path / "resource-limits.yaml"
    # These are generated artifacts, so a tiny user-configuration limit must
    # not constrain either the saved coordinate array or its sidecar.
    exact = (
        f"configuration_json_bytes: 1\nartifact_json_bytes: {ids_path.stat().st_size}\n"
        f"query_vectors_bytes: {path.stat().st_size}\n"
    )
    policy.write_text(exact, encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    assert load_query_vectors(path, ids_path, query)[0] == ("q0", "q1")
    policy.write_text(f"query_vectors_bytes: {path.stat().st_size - 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="query_vectors_bytes"):
        load_query_vectors(path, ids_path, query)


@pytest.mark.parametrize("case", ["reordered", "duplicate", "omitted", "unknown", "embedding"])
def test_query_vector_sidecar_rejects_identity_mismatches(tmp_path: Path, case: str) -> None:
    path, ids_path, query = write_query_inputs(tmp_path)
    payload = json.loads(ids_path.read_text())
    if case == "reordered":
        payload["phrase_ids"].reverse()
    elif case == "duplicate":
        payload["phrase_ids"][1] = payload["phrase_ids"][0]
    elif case == "omitted":
        payload["phrase_ids"].pop()
    elif case == "unknown":
        payload["phrase_ids"][0] = "unknown"
    else:
        payload["embedding"]["implementation_version"] = "other-encoder"
    ids_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_query_vectors(path, ids_path, query)


@pytest.mark.parametrize(
    "case",
    [
        "truncated",
        "trailing",
        "magic",
        "float64",
        "float16",
        "fortran",
        "wrong-shape",
        "zero",
        "nan",
        "inf",
    ],
)
def test_malformed_or_invalid_query_npy_fails_before_scoring(tmp_path: Path, case: str) -> None:
    path, ids_path, query = write_query_inputs(tmp_path)
    if case == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    elif case == "trailing":
        path.write_bytes(path.read_bytes() + b"\x00")
    elif case == "magic":
        path.write_bytes(b"not a numpy file")
    else:
        values = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        if case == "float64":
            values = values.astype(np.float64)
        elif case == "float16":
            values = values.astype(np.float16)
        elif case == "fortran":
            values = np.asfortranarray(values)
        elif case == "wrong-shape":
            values = np.array([[1, 0], [0, 1]], dtype=np.float32)
        elif case == "zero":
            values[0] = 0
        elif case == "nan":
            values[0, 0] = np.nan
        else:
            values[0, 0] = np.inf
        with path.open("wb") as handle:
            np.lib.format.write_array(handle, values, version=(1, 0), allow_pickle=False)
    with pytest.raises(ValueError):
        load_query_vectors(path, ids_path, query)


def test_synthetic_dataset_json_round_trip_and_preparation(
    tmp_path: Path, dataset: SelectionDataset
) -> None:
    path = tmp_path / "selection.json"
    path.write_text(dataset.model_dump_json(), encoding="utf-8")
    accepted = load_dataset(path)
    original = dataset.prepare()
    assert accepted.input_sha256 == original.input_sha256
    assert reference_select(accepted) == reference_select(original)
    assert not accepted.phrase_vectors.flags.writeable
    assert SelectionDataset.model_validate_json(dataset.model_dump_json()) == dataset


@pytest.mark.parametrize("limit", [0, -1, True, 2.0, "2"])
def test_synthetic_dataset_row_limit_is_strict(dataset: SelectionDataset, limit: object) -> None:
    with pytest.raises(ValueError, match="max_rows must be a positive integer"):
        dataset.prepare(max_rows=limit)


def test_synthetic_dataset_limit_counts_every_occurrence(dataset: SelectionDataset) -> None:
    assert len(dataset.prepare(max_rows=2).rows) == 2
    with pytest.raises(ValueError, match="input row limit"):
        dataset.prepare(max_rows=1)


def test_dataset_requires_synthetic_embedding_and_bindings(dataset: SelectionDataset) -> None:
    payload = dataset.model_dump()
    payload["embedding"]["encoder_kind"] = "huggingface"
    payload["embedding"]["pooling"] = "mean"
    with pytest.raises(ValueError, match="declared test space"):
        SelectionDataset.model_validate(payload)
    payload = dataset.model_dump()
    payload["purpose"] = "semantic retrieval benchmark"
    with pytest.raises(ValueError):
        SelectionDataset.model_validate(payload)


def test_real_release_binding_cannot_be_relabelled_as_synthetic(published: Published) -> None:
    data = selection_from_published(published)
    with pytest.raises(ValueError, match="synthetic bindings"):
        as_dataset(data)


@pytest.mark.parametrize(
    "case",
    ["unknown-field", "coercion", "bool-coordinate", "phrase-order", "missing-row", "overflow"],
)
def test_invalid_synthetic_dataset_is_rejected(
    tmp_path: Path, dataset: SelectionDataset, case: str
) -> None:
    payload = dataset.model_dump(mode="json")
    if case == "unknown-field":
        payload["top_k"] = 1
    elif case == "coercion":
        payload["rows"][0]["vector"][0] = "1.0"
    elif case == "bool-coordinate":
        payload["rows"][0]["vector"][0] = True
    elif case == "phrase-order":
        payload["phrase_ids"].reverse()
    elif case == "missing-row":
        payload["rows"].pop()
    else:
        payload["rows"][0]["vector"][0] = 1e100
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, FloatingPointError)):
        load_dataset(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nonstandard_nonfinite_json_constants_are_rejected(
    tmp_path: Path, dataset: SelectionDataset, token: str
) -> None:
    raw = dataset.model_dump_json().replace('"vector":[1.0,0.0]', f'"vector":[{token},0.0]', 1)
    assert token in raw
    path = tmp_path / "nonfinite.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(path)


@pytest.mark.parametrize("nested", [False, True])
def test_duplicate_json_keys_are_rejected_at_any_level(
    tmp_path: Path, dataset: SelectionDataset, nested: bool
) -> None:
    raw = dataset.model_dump_json()
    if nested:
        raw = raw.replace('"phrase_id":"q0"', '"phrase_id":"q0","phrase_id":"q0"', 1)
    else:
        raw = '{"schema_version":1,' + raw[1:]
    path = tmp_path / "duplicate.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        load_dataset(path)


def test_input_json_byte_limit_has_an_exact_boundary(
    tmp_path: Path, dataset: SelectionDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = dataset.model_dump_json().encode("utf-8")
    path = tmp_path / "selection.json"
    path.write_bytes(raw)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"selection_input_json_bytes: {len(raw)}\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    assert load_dataset(path).input_sha256 == dataset.prepare().input_sha256
    policy.write_text(f"selection_input_json_bytes: {len(raw) - 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="byte limit"):
        load_dataset(path)


def test_dataset_parses_the_same_single_bounded_handle(
    dataset: SelectionDataset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = dataset.model_dump_json().encode("utf-8")
    reads: list[int] = []
    opened: list[Path] = []

    class RecordedStream(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            reads.append(size)
            return super().read(size)

    @contextmanager
    def single_handle(path: Path):
        opened.append(path)
        with RecordedStream(raw) as handle:
            yield handle

    monkeypatch.setattr(source, "open_regular", single_handle)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"selection_input_json_bytes: {len(raw)}\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    path = Path("/this/path/intentionally/does/not/exist/selection.json")
    accepted = load_dataset(path)
    assert accepted.input_sha256 == dataset.prepare().input_sha256
    assert opened == [path]
    assert reads == [len(raw) + 1]


@pytest.mark.parametrize("raw", [b"{", b"\xff", b"[]", b"null"])
def test_malformed_dataset_json_rejected(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "invalid.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_dataset(path)


def test_dataset_reader_rejects_symlinks_and_directories(
    tmp_path: Path, dataset: SelectionDataset
) -> None:
    original = tmp_path / "original.json"
    original.write_text(dataset.model_dump_json(), encoding="utf-8")
    linked = tmp_path / "linked.json"
    linked.symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        load_dataset(linked)
    with pytest.raises(ValueError, match="regular file"):
        load_dataset(tmp_path)
