"""Typed Parquet records and strictly aligned, portable float32 NPY shards.

These functions prepare files on a scratch filesystem. They do not commit a
stage or publish a release. The filesystem backend subsequently copies every
file to a target-side temporary file before its immutable publication boundary.

The additive ``ShardDescriptor`` binds physical storage choices to the frozen
Phase 1 ``ShardManifest``; the Phase 1 record and its identity are unchanged.
"""

from __future__ import annotations

import ast
import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, StringConstraints, TypeAdapter, field_validator, model_validator

from wikivector.contracts import (
    ArtifactRef,
    CanonicalDocument,
    CanonicalDocumentId,
    ContentRecord,
    DocumentId,
    EmbeddingSpec,
    Passage,
    PassageId,
    Record,
    RevisionId,
    Sha256,
    ShardManifest,
)

PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"
NPY_MEDIA_TYPE = "application/x-npy"
_INT64_MAX = 2**63 - 1
_NORM_TOLERANCE = 1e-5
_TILE_ROWS = 16_384
_SHA256_ADAPTER = TypeAdapter(Sha256)


class ShardDescriptor(ContentRecord):
    """Immutable physical layout and configuration for one logical shard."""

    record_type: Literal["storage_shard"] = "storage_shard"
    descriptor_id: Annotated[str, StringConstraints(pattern=r"^storage-shard:v1:[0-9a-f]{64}$")]
    manifest: ShardManifest
    configuration_sha256: Sha256
    row_start: int = Field(default=0, ge=0, le=_INT64_MAX)
    storage_format: Literal["parquet", "npy"]
    format_version: Literal["2.6", "1.0"]
    byte_order: Literal["little"] | None = None
    memory_order: Literal["C"] | None = None
    mapping_format: Literal["parquet"] | None = None
    mapping_schema_version: Literal[1] | None = None
    _id_field = "descriptor_id"
    _id_kind = "storage-shard"

    @field_validator("mapping_schema_version", mode="before")
    @classmethod
    def exact_mapping_version(cls, value: object) -> object:
        if value is not None and (type(value) is not int or value != 1):
            raise ValueError("mapping_schema_version must be integer 1 or null")
        return value

    @model_validator(mode="after")
    def physical_layout(self) -> Self:
        if self.row_start + self.manifest.row_count > _INT64_MAX:
            raise ValueError("global row range exceeds signed int64")
        if self.manifest.kind == "embeddings":
            if (
                self.storage_format != "npy"
                or self.format_version != "1.0"
                or self.byte_order != "little"
                or self.memory_order != "C"
                or self.mapping_format != "parquet"
                or self.mapping_schema_version != 1
                or type(self.mapping_schema_version) is not int
                or self.manifest.vector_dtype != "float32"
                or self.manifest.artifact.media_type != NPY_MEDIA_TYPE
                or self.manifest.passage_ids is None
                or self.manifest.passage_ids.media_type != PARQUET_MEDIA_TYPE
            ):
                raise ValueError(
                    "embedding layout requires C-order little-endian float32 NPY 1.0 and Parquet mapping v1"
                )
        elif (
            self.storage_format != "parquet"
            or self.format_version != "2.6"
            or self.byte_order is not None
            or self.memory_order is not None
            or self.mapping_format is not None
            or self.mapping_schema_version is not None
            or self.manifest.artifact.media_type != PARQUET_MEDIA_TYPE
        ):
            raise ValueError("canonical record layout requires Parquet 2.6 without vector metadata")
        return self


class RowMapping(Record):
    """One vector row's local/global positions and exact passage provenance."""

    row_index: int = Field(ge=0, le=_INT64_MAX)
    global_row_index: int = Field(ge=0, le=_INT64_MAX)
    passage_id: PassageId
    document_id: DocumentId
    revision_id: RevisionId
    canonical_document_id: CanonicalDocumentId
    text_sha256: Sha256


@dataclass(frozen=True)
class PreparedShard:
    """Scratch files and their future immutable artifact references."""

    descriptor: ShardDescriptor
    files: tuple[tuple[Path, ArtifactRef], ...]


def _field(name: str, dtype: Any) -> Any:
    return pa.field(name, dtype, nullable=False)


def _schema(kind: str, fields: list[Any]) -> Any:
    return pa.schema(
        fields,
        metadata={b"wikivector.record_schema": f"{kind}.v1".encode("ascii")},
    )


def passage_schema() -> Any:
    """The exact serialized passage schema, including explicit row positions."""
    scalar_fields = [
        ("row_index", pa.int64()),
        ("global_row_index", pa.int64()),
        ("schema_version", pa.int64()),
        ("record_type", pa.string()),
        ("passage_id", pa.string()),
        ("canonical_document_id", pa.string()),
        ("document_id", pa.string()),
        ("revision_id", pa.string()),
        ("chunking_spec_id", pa.string()),
        ("ordinal", pa.int64()),
        ("char_start", pa.int64()),
        ("char_end", pa.int64()),
        ("text", pa.string()),
        ("text_sha256", pa.string()),
        ("title", pa.string()),
        ("language", pa.string()),
        ("namespace", pa.int64()),
        ("is_redirect", pa.bool_()),
        ("section_path", pa.list_(_field("element", pa.string()))),
        ("categories", pa.list_(_field("element", pa.string()))),
    ]
    return _schema("passages", [_field(name, dtype) for name, dtype in scalar_fields])


def document_schema() -> Any:
    fields = [
        ("row_index", pa.int64()),
        ("global_row_index", pa.int64()),
        ("schema_version", pa.int64()),
        ("record_type", pa.string()),
        ("canonical_document_id", pa.string()),
        ("document_id", pa.string()),
        ("revision_id", pa.string()),
        ("parser_spec_id", pa.string()),
        ("text", pa.string()),
        ("text_sha256", pa.string()),
        ("title", pa.string()),
        ("language", pa.string()),
        ("namespace", pa.int64()),
        ("is_redirect", pa.bool_()),
        ("categories", pa.list_(_field("element", pa.string()))),
    ]
    return _schema("documents", [_field(name, dtype) for name, dtype in fields])


def mapping_schema() -> Any:
    fields = [
        ("schema_version", pa.int64()),
        ("row_index", pa.int64()),
        ("global_row_index", pa.int64()),
        ("passage_id", pa.string()),
        ("document_id", pa.string()),
        ("revision_id", pa.string()),
        ("canonical_document_id", pa.string()),
        ("text_sha256", pa.string()),
    ]
    return _schema("row-mapping", [_field(name, dtype) for name, dtype in fields])


def _configuration(configuration_sha256: str, row_start: int, count: int) -> None:
    _SHA256_ADAPTER.validate_python(configuration_sha256, strict=True)
    if type(row_start) is not int or row_start < 0 or row_start + count > _INT64_MAX:
        raise ValueError("row_start and row range must fit nonnegative signed int64")
    if count == 0:
        raise ValueError("an immutable shard must contain at least one row")


def _validate_records[RecordT: Record](
    records: Sequence[RecordT], record_type: type[RecordT], id_field: str
) -> tuple[RecordT, ...]:
    validated = tuple(record_type.model_validate(record) for record in records)
    ids = [getattr(record, id_field) for record in validated]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate {id_field} in shard input")
    return validated


def _write_parquet(path: Path, records: list[dict[str, Any]], schema: Any) -> None:
    table = pa.Table.from_pylist(records, schema=schema)
    with path.open("xb") as output:
        pq.write_table(
            table,
            output,
            version="2.6",
            compression="zstd",
            use_dictionary=False,
            write_statistics=True,
            write_page_checksum=True,
            row_group_size=16_384,
            use_compliant_nested_type=True,
        )


def _file_ref(path: Path, media_type: str) -> ArtifactRef:
    # Keep preparation independent of the filesystem backend and its I/O policy.
    from wikivector.storage.base import content_key, sha256_file

    sha, count = sha256_file(path)
    return ArtifactRef(path=content_key(sha), sha256=sha, size_bytes=count, media_type=media_type)


def _check_ref(path: Path, artifact: ArtifactRef | None) -> None:
    if artifact is None:
        return
    actual = _file_ref(path, artifact.media_type)
    if actual.size_bytes != artifact.size_bytes or actual.sha256 != artifact.sha256:
        raise ValueError("shard size or SHA-256 does not match its artifact reference")


def _read_parquet(
    path: Path, schema: Any, expected_count: int | None, artifact: ArtifactRef | None
) -> list[dict[str, Any]]:
    _check_ref(path, artifact)
    if expected_count is not None and (type(expected_count) is not int or expected_count < 1):
        raise ValueError("expected_count must be a positive integer")
    # ParquetFile avoids filesystem dataset discovery and accidental partition
    # column inference from directory names. Arrow extensions are disabled.
    try:
        reader = pq.ParquetFile(
            path,
            page_checksum_verification=True,
            arrow_extensions_enabled=False,
            thrift_string_size_limit=16 * 1024 * 1024,
            thrift_container_size_limit=1_000_000,
        )
        if not reader.schema_arrow.equals(schema, check_metadata=True):
            raise ValueError("Parquet schema does not match the declared WikiVector schema")
        if reader.metadata.format_version != "2.6":
            raise ValueError("Parquet physical format version must be 2.6")
        count = reader.metadata.num_rows
        if count < 1 or (expected_count is not None and count != expected_count):
            raise ValueError("Parquet row count does not match the expected nonempty shard")
        table = reader.read(use_threads=False)
        if table.num_rows != count or any(column.null_count for column in table.columns):
            raise ValueError("Parquet rows contain missing values or an inconsistent count")
        return cast(list[dict[str, Any]], table.to_pylist())
    except (pa.ArrowException, OSError) as error:
        raise ValueError(f"Cannot read valid Parquet shard: {type(error).__name__}") from error


def _read_records[RecordT: Record](
    path: Path,
    schema: Any,
    model: type[RecordT],
    id_field: str,
    expected_count: int | None,
    row_start: int,
    artifact: ArtifactRef | None,
) -> tuple[RecordT, ...]:
    if type(row_start) is not int or not 0 <= row_start <= _INT64_MAX:
        raise ValueError("row_start must be a nonnegative signed int64")
    rows = _read_parquet(path, schema, expected_count, artifact)
    records = []
    for index, row in enumerate(rows):
        if row.pop("row_index") != index or row.pop("global_row_index") != row_start + index:
            raise ValueError("Parquet row positions do not match their physical order")
        # JSON mode preserves strict scalar validation while accepting arrays for
        # the immutable tuple fields of the frozen records.
        records.append(model.model_validate_json(json.dumps(row, ensure_ascii=False)))
    return _validate_records(records, model, id_field)


def read_passage_shard(
    path: Path,
    *,
    expected_count: int | None = None,
    row_start: int = 0,
    artifact: ArtifactRef | None = None,
) -> tuple[Passage, ...]:
    return _read_records(
        path, passage_schema(), Passage, "passage_id", expected_count, row_start, artifact
    )


def read_document_shard(
    path: Path,
    *,
    expected_count: int | None = None,
    row_start: int = 0,
    artifact: ArtifactRef | None = None,
) -> tuple[CanonicalDocument, ...]:
    return _read_records(
        path,
        document_schema(),
        CanonicalDocument,
        "canonical_document_id",
        expected_count,
        row_start,
        artifact,
    )


def read_mapping(
    path: Path,
    *,
    expected_count: int | None = None,
    row_start: int = 0,
    artifact: ArtifactRef | None = None,
) -> tuple[RowMapping, ...]:
    if type(row_start) is not int or not 0 <= row_start <= _INT64_MAX:
        raise ValueError("row_start must be a nonnegative signed int64")
    rows = _read_parquet(path, mapping_schema(), expected_count, artifact)
    result = tuple(RowMapping.model_validate(row) for row in rows)
    for index, row in enumerate(result):
        if row.row_index != index or row.global_row_index != row_start + index:
            raise ValueError("mapping row positions do not match their physical order")
    if len({row.passage_id for row in result}) != len(result):
        raise ValueError("duplicate passage_id in row mapping")
    return result


def _record_rows(records: Sequence[Record], row_start: int) -> list[dict[str, Any]]:
    return [
        {
            "row_index": index,
            "global_row_index": row_start + index,
            **record.model_dump(mode="json"),
        }
        for index, record in enumerate(records)
    ]


def _canonical_shard(
    records: Sequence[Record],
    directory: Path,
    kind: Literal["passages", "documents"],
    schema: Any,
    configuration_sha256: str,
    row_start: int,
) -> PreparedShard:
    _configuration(configuration_sha256, row_start, len(records))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{kind}.parquet"
    _write_parquet(path, _record_rows(records, row_start), schema)
    reference = _file_ref(path, PARQUET_MEDIA_TYPE)
    manifest = ShardManifest.create(kind=kind, artifact=reference, row_count=len(records))
    descriptor = ShardDescriptor.create(
        manifest=manifest,
        configuration_sha256=configuration_sha256,
        row_start=row_start,
        storage_format="parquet",
        format_version="2.6",
    )
    if kind == "passages":
        read_passage_shard(
            path, expected_count=len(records), row_start=row_start, artifact=reference
        )
    else:
        read_document_shard(
            path, expected_count=len(records), row_start=row_start, artifact=reference
        )
    return PreparedShard(descriptor=descriptor, files=((path, reference),))


def write_passage_shard(
    passages: Sequence[Passage],
    directory: Path,
    *,
    row_start: int = 0,
    configuration_sha256: str,
) -> PreparedShard:
    validated = _validate_records(passages, Passage, "passage_id")
    return _canonical_shard(
        validated, directory, "passages", passage_schema(), configuration_sha256, row_start
    )


def write_document_shard(
    documents: Sequence[CanonicalDocument],
    directory: Path,
    *,
    row_start: int = 0,
    configuration_sha256: str,
) -> PreparedShard:
    validated = _validate_records(documents, CanonicalDocument, "canonical_document_id")
    return _canonical_shard(
        validated, directory, "documents", document_schema(), configuration_sha256, row_start
    )


def validate_vectors(
    vectors: object, *, specification: EmbeddingSpec, expected_rows: int
) -> npt.NDArray[np.float32]:
    """Validate without casting, normalizing, or silently repairing embeddings.

    A float32 big-endian input is accepted; writing it performs only a lossless
    byte-order conversion. Float16/float64 storage requires a new explicit policy.
    """
    specification = EmbeddingSpec.model_validate(specification)
    if specification.vector_dtype != "float32":
        raise ValueError(
            "Phase 3 NPY storage requires an embedding specification with float32 vectors"
        )
    return _validate_vector_values(
        vectors, dimension=specification.dimension, expected_rows=expected_rows
    )


def _validate_vector_values(
    vectors: object, *, dimension: int, expected_rows: int
) -> npt.NDArray[np.float32]:
    if type(expected_rows) is not int or expected_rows < 1:
        raise ValueError("expected_rows must be positive for a stored shard")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if not isinstance(vectors, np.ndarray):
        raise ValueError("vectors must be a NumPy array")
    if vectors.shape != (expected_rows, dimension):
        raise ValueError("vector shape does not match row count and embedding dimension")
    if vectors.dtype.kind != "f" or vectors.dtype.itemsize != 4:
        raise ValueError("stored vectors must be float32; implicit numeric casts are prohibited")
    for start in range(0, expected_rows, _TILE_ROWS):
        tile = vectors[start : start + _TILE_ROWS]
        if not np.isfinite(tile).all():
            raise ValueError("vectors must contain only finite values")
        norms = np.linalg.norm(tile.astype(np.float64), axis=1)
        if not np.all(np.abs(norms - 1.0) <= _NORM_TOLERANCE):
            raise ValueError("vectors must be nonzero and L2-normalized within 1e-5")
    return cast(npt.NDArray[np.float32], vectors)


def _npy_header(path: Path, expected_rows: int, dimension: int) -> None:
    with path.open("rb") as source:
        prefix = source.read(10)
        if len(prefix) != 10 or prefix[:8] != b"\x93NUMPY\x01\x00":
            raise ValueError("vector file must be NPY format 1.0")
        size = struct.unpack("<H", prefix[8:10])[0]
        if size > 4096 or size < 1:
            raise ValueError("NPY header exceeds the supported scalar-matrix header limit")
        header_bytes = source.read(size)
        if len(header_bytes) != size or not header_bytes.endswith(b"\n"):
            raise ValueError("truncated NPY header")
        try:
            header = ast.literal_eval(header_bytes.decode("ascii"))
        except (ValueError, SyntaxError, UnicodeError, RecursionError) as error:
            raise ValueError("invalid NPY header") from error
        if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
            raise ValueError("invalid NPY header fields")
        if header["descr"] != "<f4" or header["fortran_order"] is not False:
            raise ValueError("NPY storage must declare little-endian float32 in C order")
        shape = header["shape"]
        if (
            type(shape) is not tuple
            or len(shape) != 2
            or any(type(value) is not int for value in shape)
            or shape != (expected_rows, dimension)
        ):
            raise ValueError("NPY shape does not match declared rows and dimension")
        expected_bytes = 10 + size + expected_rows * dimension * 4
        if path.stat().st_size != expected_bytes:
            raise ValueError("NPY byte length is truncated or contains trailing data")


def read_embedding_shard(
    path: Path,
    *,
    specification: EmbeddingSpec,
    expected_rows: int,
    artifact: ArtifactRef | None = None,
) -> npt.NDArray[np.float32]:
    """Return a read-only memory map after shape, full-byte and value checks."""
    specification = EmbeddingSpec.model_validate(specification)
    if specification.vector_dtype != "float32":
        raise ValueError("Phase 3 NPY storage requires float32 vectors")
    return read_vector_payload(
        path, dimension=specification.dimension, expected_rows=expected_rows, artifact=artifact
    )


def read_vector_payload(
    path: Path,
    *,
    dimension: int,
    expected_rows: int,
    artifact: ArtifactRef | None = None,
) -> npt.NDArray[np.float32]:
    """Verify the physical float32 payload without inventing an encoder spec."""
    if type(expected_rows) is not int or expected_rows < 1:
        raise ValueError("expected_rows must be a positive integer")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    _check_ref(path, artifact)
    _npy_header(path, expected_rows, dimension)
    vectors = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=4096)
    return _validate_vector_values(vectors, dimension=dimension, expected_rows=expected_rows)


def validate_prepared_shard(prepared: PreparedShard) -> None:
    """Revalidate the entire prepared boundary before immutable publication."""
    descriptor = ShardDescriptor.model_validate(prepared.descriptor)
    manifest = descriptor.manifest
    expected: tuple[ArtifactRef, ...] = (manifest.artifact,)
    if manifest.passage_ids is not None:
        expected += (manifest.passage_ids,)
    supplied = {reference.path: (path, reference) for path, reference in prepared.files}
    if len(supplied) != len(prepared.files) or set(supplied) != {ref.path for ref in expected}:
        raise ValueError("prepared shard files do not match the exact descriptor artifact set")
    for reference in expected:
        if supplied[reference.path][1] != reference:
            raise ValueError("prepared shard artifact reference differs from descriptor")
    artifact_path = supplied[manifest.artifact.path][0]
    if manifest.kind == "passages":
        read_passage_shard(
            artifact_path,
            expected_count=manifest.row_count,
            row_start=descriptor.row_start,
            artifact=manifest.artifact,
        )
    elif manifest.kind == "documents":
        read_document_shard(
            artifact_path,
            expected_count=manifest.row_count,
            row_start=descriptor.row_start,
            artifact=manifest.artifact,
        )
    else:
        if manifest.dimension is None or manifest.passage_ids is None:
            raise ValueError("embedding descriptor is missing dimension or mapping")
        read_vector_payload(
            artifact_path,
            dimension=manifest.dimension,
            expected_rows=manifest.row_count,
            artifact=manifest.artifact,
        )
        read_mapping(
            supplied[manifest.passage_ids.path][0],
            expected_count=manifest.row_count,
            row_start=descriptor.row_start,
            artifact=manifest.passage_ids,
        )


def _mapping_rows(passages: Sequence[Passage], row_start: int) -> tuple[RowMapping, ...]:
    return tuple(
        RowMapping(
            row_index=index,
            global_row_index=row_start + index,
            passage_id=passage.passage_id,
            document_id=passage.document_id,
            revision_id=passage.revision_id,
            canonical_document_id=passage.canonical_document_id,
            text_sha256=passage.text_sha256,
        )
        for index, passage in enumerate(passages)
    )


def write_embedding_shard(
    passages: Sequence[Passage],
    vectors: npt.NDArray[np.float32],
    specification: EmbeddingSpec,
    directory: Path,
    *,
    row_start: int = 0,
    configuration_sha256: str,
) -> PreparedShard:
    validated = _validate_records(passages, Passage, "passage_id")
    _configuration(configuration_sha256, row_start, len(validated))
    validate_vectors(vectors, specification=specification, expected_rows=len(validated))
    directory.mkdir(parents=True, exist_ok=True)
    vector_path, mapping_path = directory / "vectors.npy", directory / "mapping.parquet"
    with vector_path.open("xb") as output:
        np.lib.format.write_array(
            output, np.ascontiguousarray(vectors, dtype="<f4"), version=(1, 0), allow_pickle=False
        )
    mappings = _mapping_rows(validated, row_start)
    _write_parquet(
        mapping_path, [row.model_dump(mode="json") for row in mappings], mapping_schema()
    )
    vector_ref = _file_ref(vector_path, NPY_MEDIA_TYPE)
    mapping_ref = _file_ref(mapping_path, PARQUET_MEDIA_TYPE)
    read_embedding_shard(
        vector_path, specification=specification, expected_rows=len(validated), artifact=vector_ref
    )
    if (
        read_mapping(
            mapping_path, expected_count=len(validated), row_start=row_start, artifact=mapping_ref
        )
        != mappings
    ):
        raise ValueError("round-trip row mapping differs from source passage order")
    manifest = ShardManifest.create(
        kind="embeddings",
        artifact=vector_ref,
        row_count=len(validated),
        embedding_space_id=specification.embedding_space_id,
        dimension=specification.dimension,
        vector_dtype="float32",
        passage_ids=mapping_ref,
    )
    descriptor = ShardDescriptor.create(
        manifest=manifest,
        configuration_sha256=configuration_sha256,
        row_start=row_start,
        storage_format="npy",
        format_version="1.0",
        byte_order="little",
        memory_order="C",
        mapping_format="parquet",
        mapping_schema_version=1,
    )
    return PreparedShard(
        descriptor=descriptor,
        files=((vector_path, vector_ref), (mapping_path, mapping_ref)),
    )


def prepare_shards(
    passages: Sequence[Passage],
    vectors: npt.NDArray[np.float32],
    specification: EmbeddingSpec,
    directory: Path,
    *,
    partition_rows: int,
    configuration_sha256: str,
) -> tuple[PreparedShard, ...]:
    """Prepare passage/vector pairs with one stable global row sequence.

    All IDs, vector values and total counts are validated before the first
    partition is written, so a duplicate spanning two partitions cannot escape.
    This convenience operation expects a bounded input batch; streaming workers
    can use the individual writers with externally reconciled global row ranges.
    """
    validated = _validate_records(passages, Passage, "passage_id")
    _configuration(configuration_sha256, 0, len(validated))
    if type(partition_rows) is not int or partition_rows < 1:
        raise ValueError("partition_rows must be a positive integer")
    validate_vectors(vectors, specification=specification, expected_rows=len(validated))
    prepared = []
    for ordinal, start in enumerate(range(0, len(validated), partition_rows)):
        stop = min(start + partition_rows, len(validated))
        part = directory / f"part-{ordinal:06d}"
        prepared.append(
            write_passage_shard(
                validated[start:stop],
                part / "passages",
                row_start=start,
                configuration_sha256=configuration_sha256,
            )
        )
        prepared.append(
            write_embedding_shard(
                validated[start:stop],
                vectors[start:stop],
                specification,
                part / "embeddings",
                row_start=start,
                configuration_sha256=configuration_sha256,
            )
        )
    return tuple(prepared)
