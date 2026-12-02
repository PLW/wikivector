"""A small storage oracle made from reviewed passages and handwritten vectors.

This is explicitly a storage/identity demonstration, not an encoder. It reuses
the committed Phase 2 tokenizer audit without loading a tokenizer or weights.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from wikivector import __version__
from wikivector.config import load_record
from wikivector.contracts import EmbeddingSpec, PassageId, Record, SourceSnapshot
from wikivector.pipeline import AuditCount, PassageBuildReceipt
from wikivector.source.chunk import ChunkedDocument
from wikivector.storage.base import ref_for_file
from wikivector.storage.importer import VectorRowIds


class OracleVector(Record):
    passage_id: PassageId
    vector: tuple[float, float, float]


class StorageOracle(Record):
    record_type: Literal["storage_oracle"] = "storage_oracle"
    purpose: Literal["storage alignment only; no semantic retrieval claim"]
    embedding: EmbeddingSpec
    rows: tuple[OracleVector, ...] = Field(min_length=1)


def prepare_oracle_inputs(
    examples_root: Path, directory: Path, *, receipt_package_version: str | None = None
) -> tuple[Path, Path, Path, EmbeddingSpec]:
    """Materialize the reviewed six-row oracle as a complete Phase 2 run.

    The historical golden-example gate pins its original receipt version.
    Normal demo/publication calls record the current installed package version.
    """
    oracle = load_record(examples_root / "phase3" / "storage_oracle.json", StorageOracle)
    if oracle.embedding.encoder_kind != "test-fake" or oracle.embedding.dimension != 3:
        raise ValueError("storage oracle must use its declared three-dimensional test space")
    phase2 = examples_root / "phase2"
    chunks = tuple(
        load_record(phase2 / f"{name}.chunked.json", ChunkedDocument)
        for name in ("attention", "harbor")
    )
    passages = tuple(row for chunk in chunks for row in chunk.passages)
    if tuple(row.passage_id for row in oracle.rows) != tuple(
        item.passage.passage_id for item in passages
    ):
        raise ValueError("handwritten oracle vector IDs do not match the reviewed passage order")
    snapshot = load_record(phase2 / "source_snapshot.json", SourceSnapshot)
    directory.mkdir(parents=True, exist_ok=False)
    run = directory / "passage-run"
    (run / "source").mkdir(parents=True)
    (run / "source" / snapshot.dump.path).write_bytes((phase2 / snapshot.dump.path).read_bytes())
    (run / "source-snapshot.json").write_text(
        snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (run / "documents.jsonl").write_text(
        "".join(chunk.parsed_document.model_dump_json() + "\n" for chunk in chunks),
        encoding="utf-8",
    )
    (run / "passages.jsonl").write_text(
        "".join(row.model_dump_json() + "\n" for row in passages), encoding="utf-8"
    )
    artifacts = tuple(
        ref_for_file(run / name, name, media)
        for name, media in (
            ("source/" + snapshot.dump.path, "application/x-ndjson"),
            ("source-snapshot.json", "application/json"),
            ("documents.jsonl", "application/x-ndjson"),
            ("passages.jsonl", "application/x-ndjson"),
        )
    )
    flags: Counter[str] = Counter()
    for chunk in chunks:
        flags.update(flag.code for flag in chunk.parsed_document.quality_flags)
        for row in chunk.passages:
            flags.update(row.quality_flags)
    blocks = tuple(block for chunk in chunks for block in chunk.parsed_document.blocks)
    first = chunks[0]
    receipt = PassageBuildReceipt(
        package_version=__version__ if receipt_package_version is None else receipt_package_version,
        source_snapshot=snapshot,
        parser_spec=first.parsed_document.parser_spec,
        input_policy=first.input_policy,
        chunking_policy=first.chunking_policy,
        chunking_spec=first.chunking_spec,
        tokenizer_spec=first.tokenizer_spec,
        documents=len(chunks),
        empty_documents=sum(chunk.parsed_document.document is None for chunk in chunks),
        passages=len(passages),
        eligible_blocks=sum(block.eligible for block in blocks),
        covered_blocks=len(
            {fragment.block_id for row in passages for fragment in row.block_fragments}
        ),
        excluded_blocks=sum(not block.eligible for block in blocks),
        raw_exclusions=sum(len(chunk.parsed_document.exclusions) for chunk in chunks),
        maximum_input_tokens=max(row.embedding_input.token_count for row in passages),
        quality_flags=tuple(AuditCount(code=k, count=v) for k, v in sorted(flags.items())),
        artifacts=artifacts,
    )
    (run / "run.json").write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    vectors_path = directory / "vectors.npy"
    with vectors_path.open("xb") as handle:
        np.lib.format.write_array(
            handle,
            np.asarray([row.vector for row in oracle.rows], dtype="<f4"),
            version=(1, 0),
            allow_pickle=False,
        )
    ids_path = directory / "vector-ids.json"
    ids_path.write_text(
        VectorRowIds(passage_ids=tuple(row.passage_id for row in oracle.rows)).model_dump_json(
            indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return run, vectors_path, ids_path, oracle.embedding
