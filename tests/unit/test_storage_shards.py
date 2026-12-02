"""Physical formats and row-alignment oracles without an encoder or service."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wikivector.contracts import (
    ArtifactRef,
    CanonicalDocument,
    EmbeddingSpec,
    Passage,
    ShardManifest,
)
from wikivector.identity import (
    canonical_document_id,
    document_id,
    passage_id,
    revision_id,
    sha256_text,
    stable_id,
)
from wikivector.storage.shards import (
    PreparedShard,
    ShardDescriptor,
    document_schema,
    mapping_schema,
    passage_schema,
    prepare_shards,
    read_document_shard,
    read_embedding_shard,
    read_mapping,
    read_passage_shard,
    read_vector_payload,
    validate_prepared_shard,
    write_document_shard,
    write_embedding_shard,
    write_passage_shard,
)

CONFIG = "c" * 64
TEXTS = ("Vectors have coordinates.", "Ships use harbors.", "A transformer learns attention.")


@pytest.fixture
def document() -> CanonicalDocument:
    text = "\n\n".join(TEXTS)
    doc = document_id("fixturewiki", 42)
    rev = revision_id(doc, 17, sha256_text(text))
    parser = stable_id("parser-spec", {"fixture": 1})
    return CanonicalDocument(
        canonical_document_id=canonical_document_id(rev, parser),
        document_id=doc,
        revision_id=rev,
        parser_spec_id=parser,
        text=text,
        text_sha256=sha256_text(text),
        title="Coordinates, boats, and attention — α",
        language="en",
        namespace=0,
        categories=("Machine learning", "Harbors"),
    )


@pytest.fixture
def passages(document: CanonicalDocument) -> tuple[Passage, ...]:
    chunking = stable_id("chunking-spec", {"fixture": 1})
    result = []
    for ordinal, text in enumerate(TEXTS):
        start = document.text.index(text)
        digest = sha256_text(text)
        result.append(
            Passage(
                passage_id=passage_id(
                    document.canonical_document_id,
                    chunking,
                    ordinal,
                    start,
                    start + len(text),
                    digest,
                ),
                canonical_document_id=document.canonical_document_id,
                document_id=document.document_id,
                revision_id=document.revision_id,
                chunking_spec_id=chunking,
                ordinal=ordinal,
                char_start=start,
                char_end=start + len(text),
                text=text,
                text_sha256=digest,
                title=document.title,
                language=document.language,
                namespace=0,
                section_path=("Examples",),
                categories=document.categories,
            )
        )
    return tuple(result)


@pytest.fixture
def specification() -> EmbeddingSpec:
    return EmbeddingSpec(
        model_repository="fixture/manual-vectors",
        model_revision="1" * 40,
        tokenizer_repository="fixture/manual-vectors",
        tokenizer_revision="1" * 40,
        encoder_kind="test-fake",
        pooling="none",
        dimension=3,
    )


@pytest.fixture
def vectors() -> np.ndarray[Any, np.dtype[np.float32]]:
    # A hand-constructed identity matrix: this verifies storage alignment only.
    return np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)


def test_parquet_preserves_full_typed_passage_and_document_records(
    tmp_path: Path, passages: tuple[Passage, ...], document: CanonicalDocument
) -> None:
    prepared = write_passage_shard(passages, tmp_path / "passages", configuration_sha256=CONFIG)
    path, ref = prepared.files[0]
    assert read_passage_shard(path, expected_count=3, artifact=ref) == passages
    assert pq.read_schema(path).equals(passage_schema(), check_metadata=True)
    table = pq.read_table(path)
    assert table.column("passage_id").to_pylist() == [item.passage_id for item in passages]
    assert table.column("text").to_pylist() == list(TEXTS)
    assert table.column("row_index").to_pylist() == [0, 1, 2]
    assert table.column("global_row_index").to_pylist() == [0, 1, 2]
    assert table.column("categories").to_pylist()[0] == ["Machine learning", "Harbors"]
    assert pa.types.is_list(table.schema.field("section_path").type)
    assert len(path.read_bytes()) == ref.size_bytes
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref.sha256
    assert ref.path == f"objects/sha256/{ref.sha256[:2]}/{ref.sha256}"
    assert prepared.descriptor.manifest.kind == "passages"
    assert prepared.descriptor.configuration_sha256 == CONFIG
    validate_prepared_shard(prepared)

    docs = write_document_shard([document], tmp_path / "documents", configuration_sha256=CONFIG)
    assert pq.read_schema(docs.files[0][0]).equals(document_schema(), check_metadata=True)
    assert read_document_shard(docs.files[0][0], artifact=docs.files[0][1]) == (document,)
    validate_prepared_shard(docs)


def test_npy_header_manifest_and_mapping_have_independent_row_oracle(
    tmp_path: Path, passages: tuple[Passage, ...], vectors: Any, specification: EmbeddingSpec
) -> None:
    prepared = write_embedding_shard(
        passages, vectors, specification, tmp_path, configuration_sha256=CONFIG, row_start=20
    )
    (npy, vector_ref), (mapping, mapping_ref) = prepared.files
    assert npy.read_bytes()[:8] == b"\x93NUMPY\x01\x00"
    assert b"'descr': '<f4'" in npy.read_bytes()[:128]
    assert b"'fortran_order': False" in npy.read_bytes()[:128]
    loaded = read_embedding_shard(
        npy, specification=specification, expected_rows=3, artifact=vector_ref
    )
    np.testing.assert_array_equal(loaded, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert loaded.dtype.str == "<f4"
    assert loaded.flags.c_contiguous
    assert not loaded.flags.writeable
    rows = read_mapping(mapping, expected_count=3, row_start=20, artifact=mapping_ref)
    assert [row.row_index for row in rows] == [0, 1, 2]
    assert [row.global_row_index for row in rows] == [20, 21, 22]
    assert [row.passage_id for row in rows] == [item.passage_id for item in passages]
    for index, row in enumerate(rows):
        assert row.document_id == passages[index].document_id
        assert row.revision_id == passages[index].revision_id
        assert row.canonical_document_id == passages[index].canonical_document_id
        assert row.text_sha256 == passages[index].text_sha256
    descriptor = prepared.descriptor
    assert descriptor.byte_order == "little"
    assert descriptor.memory_order == "C"
    assert descriptor.mapping_schema_version == 1
    assert descriptor.manifest.passage_ids == mapping_ref
    assert descriptor.manifest.artifact == vector_ref
    assert descriptor.manifest.dimension == 3
    assert descriptor.manifest.row_count == 3
    assert descriptor.manifest.embedding_space_id == specification.embedding_space_id
    assert ShardDescriptor.model_validate_json(descriptor.model_dump_json()) == descriptor
    # Frozen Phase 1 logical manifest remains independently readable.
    assert (
        ShardManifest.model_validate_json(descriptor.manifest.model_dump_json())
        == descriptor.manifest
    )
    validate_prepared_shard(prepared)


def test_partitioning_preserves_order_even_for_reordered_input(
    tmp_path: Path, passages: tuple[Passage, ...], vectors: Any, specification: EmbeddingSpec
) -> None:
    order = (2, 0, 1)
    expected = tuple(passages[index] for index in order)
    values = vectors[list(order)]
    prepared = prepare_shards(
        expected, values, specification, tmp_path, partition_rows=2, configuration_sha256=CONFIG
    )
    assert len(prepared) == 4
    assert [item.descriptor.row_start for item in prepared] == [0, 0, 2, 2]
    assert [item.descriptor.manifest.row_count for item in prepared] == [2, 2, 1, 1]
    recovered_passages = []
    recovered_vectors = []
    recovered_ids = []
    for item in prepared:
        descriptor = item.descriptor
        if descriptor.manifest.kind == "passages":
            recovered_passages.extend(
                read_passage_shard(item.files[0][0], row_start=descriptor.row_start)
            )
        else:
            recovered_vectors.extend(
                read_embedding_shard(
                    item.files[0][0],
                    specification=specification,
                    expected_rows=descriptor.manifest.row_count,
                )
            )
            recovered_ids.extend(
                row.passage_id
                for row in read_mapping(item.files[1][0], row_start=descriptor.row_start)
            )
    assert tuple(recovered_passages) == expected
    assert recovered_ids == [passage.passage_id for passage in expected]
    np.testing.assert_array_equal(recovered_vectors, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize("kind", ["passages", "embeddings", "partitions"])
def test_duplicate_ids_fail_before_any_partition_is_written(
    tmp_path: Path,
    passages: tuple[Passage, ...],
    vectors: Any,
    specification: EmbeddingSpec,
    kind: str,
) -> None:
    duplicates = (passages[0], passages[1], passages[0])
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="duplicate"):
        if kind == "passages":
            write_passage_shard(duplicates, output, configuration_sha256=CONFIG)
        elif kind == "embeddings":
            write_embedding_shard(
                duplicates, vectors, specification, output, configuration_sha256=CONFIG
            )
        else:
            prepare_shards(
                duplicates,
                vectors,
                specification,
                output,
                partition_rows=1,
                configuration_sha256=CONFIG,
            )
    assert not output.exists()


def test_duplicate_documents_are_rejected(tmp_path: Path, document: CanonicalDocument) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        write_document_shard([document, document], tmp_path / "none", configuration_sha256=CONFIG)


@pytest.mark.parametrize(
    "case",
    [
        "rows",
        "dimension",
        "flat",
        "nan",
        "inf",
        "zero",
        "norm",
        "float16",
        "float64",
        "int",
        "object",
    ],
)
def test_invalid_vector_payloads_fail_before_writing(
    tmp_path: Path,
    passages: tuple[Passage, ...],
    vectors: Any,
    specification: EmbeddingSpec,
    case: str,
) -> None:
    bad = vectors.copy()
    if case == "rows":
        bad = bad[:2]
    elif case == "dimension":
        bad = bad[:, :2]
    elif case == "flat":
        bad = bad.ravel()
    elif case in {"nan", "inf", "zero", "norm"}:
        bad[1] = {"nan": float("nan"), "inf": float("inf"), "zero": 0.0, "norm": 2.0}[case]
    else:
        bad = bad.astype(
            {"float16": np.float16, "float64": np.float64, "int": np.int32, "object": object}[case]
        )
    with pytest.raises(ValueError):
        write_embedding_shard(
            passages, bad, specification, tmp_path / "none", configuration_sha256=CONFIG
        )
    assert not (tmp_path / "none").exists()


def test_lossless_byte_order_and_memory_layout_conversion_is_explicit(
    tmp_path: Path, passages: tuple[Passage, ...], vectors: Any, specification: EmbeddingSpec
) -> None:
    big_fortran = np.asfortranarray(vectors.astype(">f4"))
    prepared = write_embedding_shard(
        passages, big_fortran, specification, tmp_path, configuration_sha256=CONFIG
    )
    assert big_fortran.dtype.str == ">f4"
    result = read_vector_payload(prepared.files[0][0], dimension=3, expected_rows=3)
    assert result.dtype.str == "<f4"
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, vectors)


def test_float16_space_is_rejected_even_when_array_is_float32(
    tmp_path: Path, passages: tuple[Passage, ...], vectors: Any, specification: EmbeddingSpec
) -> None:
    bad_spec = EmbeddingSpec.model_validate(
        {**specification.model_dump(), "vector_dtype": "float16"}
    )
    with pytest.raises(ValueError, match="float32"):
        write_embedding_shard(
            passages, vectors, bad_spec, tmp_path / "none", configuration_sha256=CONFIG
        )


@pytest.mark.parametrize("case", ["empty", "config", "row-bool", "row-negative", "row-overflow"])
def test_invalid_shard_parameters_fail_before_writing(
    tmp_path: Path, passages: tuple[Passage, ...], case: str
) -> None:
    rows = () if case == "empty" else passages
    config = "not-a-hash" if case == "config" else CONFIG
    start = {"row-bool": True, "row-negative": -1, "row-overflow": 2**63 - 1}.get(case, 0)
    with pytest.raises(ValueError):
        write_passage_shard(rows, tmp_path / "none", row_start=start, configuration_sha256=config)
    assert not (tmp_path / "none").exists()


@pytest.mark.parametrize("kind", ["parquet", "npy", "mapping"])
def test_truncated_files_and_wrong_checksums_fail(
    tmp_path: Path,
    passages: tuple[Passage, ...],
    vectors: Any,
    specification: EmbeddingSpec,
    kind: str,
) -> None:
    if kind == "parquet":
        prepared = write_passage_shard(passages, tmp_path, configuration_sha256=CONFIG)
        path, ref = prepared.files[0]
    else:
        prepared = write_embedding_shard(
            passages, vectors, specification, tmp_path, configuration_sha256=CONFIG
        )
        path, ref = prepared.files[0 if kind == "npy" else 1]
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError):
        validate_prepared_shard(prepared)
    with pytest.raises(ValueError):
        if kind == "npy":
            read_embedding_shard(path, specification=specification, expected_rows=3)
        elif kind == "parquet":
            read_passage_shard(path)
        else:
            read_mapping(path)
    assert ref.size_bytes > path.stat().st_size


def test_byte_corruption_is_detected_even_when_vector_remains_finite(
    tmp_path: Path, passages: tuple[Passage, ...], vectors: Any, specification: EmbeddingSpec
) -> None:
    prepared = write_embedding_shard(
        passages, vectors, specification, tmp_path, configuration_sha256=CONFIG
    )
    path, ref = prepared.files[0]
    data = bytearray(path.read_bytes())
    data[-12] = 1  # zero -> tiny finite number, still within normalization tolerance
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256"):
        read_embedding_shard(path, specification=specification, expected_rows=3, artifact=ref)


@pytest.mark.parametrize(
    "case",
    [
        "trailing",
        "big-endian",
        "fortran",
        "object",
        "npy2",
        "shape",
        "norm",
        "zero",
        "nan",
        "float64",
    ],
)
def test_independent_reader_rejects_wrong_npy_physical_representation(
    tmp_path: Path, vectors: Any, specification: EmbeddingSpec, case: str
) -> None:
    values = vectors.copy()
    if case == "big-endian":
        values = values.astype(">f4")
    elif case == "fortran":
        values = np.asfortranarray(values)
    elif case == "object":
        values = values.astype(object)
    elif case == "float64":
        values = values.astype(np.float64)
    elif case == "shape":
        values = values[:2]
    elif case in {"norm", "zero", "nan"}:
        values[1] = {"norm": 2, "zero": 0, "nan": float("nan")}[case]
    path = tmp_path / "bad.npy"
    with path.open("wb") as output:
        np.lib.format.write_array(output, values, version=(2, 0) if case == "npy2" else (1, 0))
    if case == "trailing":
        with path.open("ab") as output:
            output.write(b"uncommitted-junk")
    with pytest.raises(ValueError):
        read_embedding_shard(path, specification=specification, expected_rows=3)


@pytest.mark.parametrize("case", ["reordered", "duplicate", "global-index", "count", "schema"])
def test_mapping_reader_rejects_misaligned_or_invalid_rows(
    tmp_path: Path,
    passages: tuple[Passage, ...],
    vectors: Any,
    specification: EmbeddingSpec,
    case: str,
) -> None:
    prepared = write_embedding_shard(
        passages, vectors, specification, tmp_path, configuration_sha256=CONFIG
    )
    path = prepared.files[1][0]
    rows = pq.read_table(path).to_pylist()
    schema = mapping_schema()
    if case == "reordered":
        rows.reverse()
    elif case == "duplicate":
        rows[1]["passage_id"] = rows[0]["passage_id"]
    elif case == "global-index":
        rows[1]["global_row_index"] = 5
    elif case == "schema":
        schema = schema.with_metadata({b"wikivector.record_schema": b"row-mapping.v99"})
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, version="2.6")
    with pytest.raises(ValueError):
        read_mapping(path, expected_count=4 if case == "count" else 3)


@pytest.mark.parametrize("case", ["identity", "order", "schema", "nullable", "row-count"])
def test_passage_reader_validates_ids_schema_and_positions(
    tmp_path: Path, passages: tuple[Passage, ...], case: str
) -> None:
    prepared = write_passage_shard(passages, tmp_path, configuration_sha256=CONFIG)
    path = prepared.files[0][0]
    rows = pq.read_table(path).to_pylist()
    schema = passage_schema()
    if case == "identity":
        rows[0]["text_sha256"] = "0" * 64
    elif case == "order":
        rows.reverse()
    elif case == "schema":
        schema = schema.append(pa.field("surprise", pa.string()))
    elif case == "nullable":
        schema = schema.set(0, pa.field("row_index", pa.int64(), nullable=True))
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, version="2.6")
    with pytest.raises(ValueError):
        read_passage_shard(path, expected_count=2 if case == "row-count" else 3)


def test_existing_scratch_output_is_never_overwritten(
    tmp_path: Path, passages: tuple[Passage, ...]
) -> None:
    prepared = write_passage_shard(passages, tmp_path, configuration_sha256=CONFIG)
    original = prepared.files[0][0].read_bytes()
    with pytest.raises(FileExistsError):
        write_passage_shard(passages, tmp_path, configuration_sha256=CONFIG)
    assert prepared.files[0][0].read_bytes() == original


@pytest.mark.parametrize(
    "change",
    [
        "configuration_sha256",
        "row_start",
        "byte_order",
        "memory_order",
        "mapping_format",
        "mapping_schema_version",
    ],
)
def test_descriptor_identity_and_physical_policy_are_strict(
    tmp_path: Path,
    passages: tuple[Passage, ...],
    vectors: Any,
    specification: EmbeddingSpec,
    change: str,
) -> None:
    prepared = write_embedding_shard(
        passages, vectors, specification, tmp_path, configuration_sha256=CONFIG
    )
    descriptor = prepared.descriptor.model_dump(mode="json")
    descriptor[change] = {
        "configuration_sha256": "a" * 64,
        "row_start": 2,
        "byte_order": None,
        "memory_order": None,
        "mapping_format": None,
        "mapping_schema_version": True,
    }[change]
    with pytest.raises(ValueError):
        ShardDescriptor.model_validate_json(json.dumps(descriptor))


def test_prepared_shard_cannot_substitute_or_omit_artifacts(
    tmp_path: Path, passages: tuple[Passage, ...], vectors: Any, specification: EmbeddingSpec
) -> None:
    prepared = write_embedding_shard(
        passages, vectors, specification, tmp_path, configuration_sha256=CONFIG
    )
    with pytest.raises(ValueError, match="exact descriptor"):
        validate_prepared_shard(PreparedShard(prepared.descriptor, prepared.files[:1]))
    path, ref = prepared.files[0]
    wrong = ArtifactRef.model_validate({**ref.model_dump(), "size_bytes": 1})
    substituted = PreparedShard(prepared.descriptor, ((path, wrong), prepared.files[1]))
    with pytest.raises(ValueError, match="differs"):
        validate_prepared_shard(substituted)
