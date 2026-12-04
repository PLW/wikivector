"""Small, explicit Phase 2 passage build with durable provenance artifacts.

The original bounded JSONL build is preserved. Phase 6 XML ingestion is exposed
through lazy entry points from wikivector.dump_pipeline below.
A successful run publishes run.json last; it names and hashes every data file.
No encoder, vector database, model download, or GPU is involved.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, model_validator

from wikivector import __version__
from wikivector.contracts import (
    ArtifactRef,
    ChunkingSpec,
    NonBlank,
    ParserSpec,
    Record,
    SourceSnapshot,
)
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.embedding.tokenization import TokenizerSpec
from wikivector.source.chunk import (
    ChunkingPolicy,
    chunk_document,
    declared_chunking_spec,
    effective_chunking_spec,
)
from wikivector.source.fixtures import JsonlSource
from wikivector.source.parse import default_parser_spec, parse_source

if TYPE_CHECKING:
    from wikivector.dump_pipeline import (
        iter_dump_outcomes as iter_dump_outcomes,
    )
    from wikivector.dump_pipeline import (
        iter_dump_receipts as iter_dump_receipts,
    )
    from wikivector.dump_pipeline import (
        iter_dump_releases as iter_dump_releases,
    )
    from wikivector.dump_pipeline import (
        run_dump_pipeline as run_dump_pipeline,
    )
    from wikivector.dump_pipeline import (
        verify_dump_run as verify_dump_run,
    )


class AuditCount(Record):
    code: NonBlank
    count: int = Field(gt=0)


class PassageBuildReceipt(Record):
    record_type: Literal["passage_build_receipt"] = "passage_build_receipt"
    package_version: NonBlank
    source_snapshot: SourceSnapshot
    parser_spec: ParserSpec
    input_policy: InputPolicy
    chunking_policy: ChunkingPolicy
    chunking_spec: ChunkingSpec
    tokenizer_spec: TokenizerSpec
    documents: int = Field(ge=0)
    empty_documents: int = Field(ge=0)
    passages: int = Field(ge=0)
    eligible_blocks: int = Field(ge=0)
    covered_blocks: int = Field(ge=0)
    excluded_blocks: int = Field(ge=0)
    raw_exclusions: int = Field(ge=0)
    maximum_input_tokens: int = Field(ge=0)
    quality_flags: tuple[AuditCount, ...]
    artifacts: tuple[ArtifactRef, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def check_totals(self) -> Self:
        if self.empty_documents > self.documents:
            raise ValueError("empty document count exceeds document count")
        if self.covered_blocks != self.eligible_blocks:
            raise ValueError("all eligible blocks must be covered")
        if self.maximum_input_tokens > min(
            self.input_policy.max_tokens, self.tokenizer_spec.model_max_length
        ):
            raise ValueError("build contains an overlong input")
        if len({item.path for item in self.artifacts}) != len(self.artifacts):
            raise ValueError("duplicate artifact paths in receipt")
        if self.chunking_spec != declared_chunking_spec(
            self.chunking_policy, self.input_policy, self.tokenizer_spec
        ):
            raise ValueError(
                "receipt chunking specification is not bound to its policies/tokenizer"
            )
        if len({flag.code for flag in self.quality_flags}) != len(self.quality_flags):
            raise ValueError("duplicate quality flag codes in receipt")
        if (self.passages == 0) != (self.maximum_input_tokens == 0):
            raise ValueError("nonempty passage builds need positive maximum input tokens")
        if (self.passages == 0) != (self.eligible_blocks == 0):
            raise ValueError("eligible blocks and passages must both be empty or both nonempty")
        source = self.source_snapshot.dump
        if source.media_type != "application/x-ndjson":
            raise ValueError("receipt source must be a JSONL snapshot")
        artifacts = {item.path: item for item in self.artifacts}
        expected_types = {
            "source/" + source.path: "application/x-ndjson",
            "source-snapshot.json": "application/json",
            "documents.jsonl": "application/x-ndjson",
            "passages.jsonl": "application/x-ndjson",
        }
        if set(artifacts) != set(expected_types) or any(
            artifacts[path].media_type != media_type for path, media_type in expected_types.items()
        ):
            raise ValueError(
                "receipt must name exactly its source, snapshot, documents and passages"
            )
        source_artifact = artifacts["source/" + source.path]
        if (source_artifact.sha256, source_artifact.size_bytes) != (
            source.sha256,
            source.size_bytes,
        ):
            raise ValueError("receipt source artifact differs from its snapshot")
        snapshot_bytes = (self.source_snapshot.model_dump_json(indent=2) + "\n").encode("utf-8")
        snapshot_artifact = artifacts["source-snapshot.json"]
        if (snapshot_artifact.sha256, snapshot_artifact.size_bytes) != (
            hashlib.sha256(snapshot_bytes).hexdigest(),
            len(snapshot_bytes),
        ):
            raise ValueError("receipt snapshot artifact differs from its source snapshot record")
        for filename, count in (
            ("documents.jsonl", self.documents),
            ("passages.jsonl", self.passages),
        ):
            if (artifacts[filename].size_bytes == 0) != (count == 0):
                raise ValueError("artifact empty/nonempty state differs from receipt counts")
        return self


def _artifact(path: Path, root: Path, media_type: str) -> ArtifactRef:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return ArtifactRef(
        path=path.relative_to(root).as_posix(),
        sha256=digest.hexdigest(),
        size_bytes=size,
        media_type=media_type,
    )


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_tree(root: Path) -> None:
    for directory, _, filenames in os.walk(root, topdown=False):
        for filename in filenames:
            with (Path(directory) / filename).open("rb") as stream:
                os.fsync(stream.fileno())
        _sync_directory(Path(directory))


def build_passages(
    *,
    source_root: str | Path,
    snapshot: SourceSnapshot,
    builder: EmbeddingInputBuilder,
    output: str | Path,
    chunking_policy: ChunkingPolicy | None = None,
    parser_spec: ParserSpec | None = None,
) -> PassageBuildReceipt:
    """Validate and build a new run directory; never reuse an existing output.

    All parsing and validation happens in a private temporary directory. The final
    directory is created exclusively only after the build succeeds; run.json is
    published last as the completion receipt. Consumers must require that receipt.
    """
    destination = Path(output)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"output already exists; choose a new run directory: {destination}")
    root = Path(source_root).resolve()
    source_path = (root / snapshot.dump.path).resolve()
    if not source_path.is_relative_to(root):
        raise ValueError("source snapshot path resolves outside source root")
    # The adapter verifies the bounded artifact and all rows before yielding.
    records = tuple(JsonlSource(root).iter_records(snapshot))
    policy = chunking_policy if chunking_policy is not None else ChunkingPolicy()
    parser = parser_spec if parser_spec is not None else default_parser_spec()
    effective = effective_chunking_spec(builder, policy)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".wikivector-build-", dir=destination.parent) as work:
        stage = Path(work)
        source_copy = stage / "source" / snapshot.dump.path
        source_copy.parent.mkdir(parents=True)
        shutil.copyfile(source_path, source_copy)
        copied = _artifact(source_copy, stage, snapshot.dump.media_type)
        if (copied.sha256, copied.size_bytes) != (snapshot.dump.sha256, snapshot.dump.size_bytes):
            raise ValueError("source artifact changed during the build")
        snapshot_path = stage / "source-snapshot.json"
        snapshot_path.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
        documents_path = stage / "documents.jsonl"
        passages_path = stage / "passages.jsonl"
        document_count = empty_count = passage_count = eligible = covered = excluded = 0
        raw_exclusions = maximum_tokens = 0
        flags: Counter[str] = Counter()
        with (
            documents_path.open("w", encoding="utf-8", newline="\n") as documents,
            passages_path.open("w", encoding="utf-8", newline="\n") as passages,
        ):
            for record in records:
                parsed = parse_source(record.to_source_item(), parser)
                chunked = chunk_document(parsed, builder, policy)
                document_count += 1
                empty_count += int(parsed.document is None)
                eligible += sum(block.eligible for block in parsed.blocks)
                excluded += sum(not block.eligible for block in parsed.blocks)
                raw_exclusions += len(parsed.exclusions)
                flags.update(flag.code for flag in parsed.quality_flags)
                covered += len(
                    {
                        fragment.block_id
                        for item in chunked.passages
                        for fragment in item.block_fragments
                    }
                )
                documents.write(parsed.model_dump_json() + "\n")
                for item in chunked.passages:
                    passage_count += 1
                    maximum_tokens = max(maximum_tokens, item.embedding_input.token_count)
                    flags.update(item.quality_flags)
                    passages.write(item.model_dump_json() + "\n")
        artifacts = (
            copied,
            _artifact(snapshot_path, stage, "application/json"),
            _artifact(documents_path, stage, "application/x-ndjson"),
            _artifact(passages_path, stage, "application/x-ndjson"),
        )
        receipt = PassageBuildReceipt(
            package_version=__version__,
            source_snapshot=snapshot,
            parser_spec=parser,
            input_policy=builder.policy,
            chunking_policy=policy,
            chunking_spec=effective,
            tokenizer_spec=builder.tokenizer_spec,
            documents=document_count,
            empty_documents=empty_count,
            passages=passage_count,
            eligible_blocks=eligible,
            covered_blocks=covered,
            excluded_blocks=excluded,
            raw_exclusions=raw_exclusions,
            maximum_input_tokens=maximum_tokens,
            quality_flags=tuple(
                AuditCount(code=code, count=count) for code, count in sorted(flags.items())
            ),
            artifacts=artifacts,
        )
        (stage / "run.json").write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
        _sync_tree(stage)
        destination.mkdir()  # Exclusive: no overwrite even if another process won the race.
        try:
            # Publish the completion receipt last. An interrupted copy has no
            # run.json and cannot be mistaken for a completed passage build.
            for artifact_path in stage.iterdir():
                if artifact_path.name != "run.json":
                    shutil.move(str(artifact_path), str(destination / artifact_path.name))
            _sync_directory(destination)
            _sync_directory(destination.parent)
            shutil.move(str(stage / "run.json"), str(destination / "run.json"))
            _sync_directory(destination)
        except BaseException:
            shutil.rmtree(destination)
            raise
    return receipt


# Importing storage.importer depends on PassageBuildReceipt above. Resolve the
# Phase 6 application entry points lazily so the original bounded Phase 2 API
# remains available without introducing pipeline -> importer -> pipeline cycles.
def __getattr__(name: str) -> object:
    if name in {
        "run_dump_pipeline",
        "verify_dump_run",
        "iter_dump_receipts",
        "iter_dump_releases",
        "iter_dump_outcomes",
    }:
        from wikivector import dump_pipeline

        return getattr(dump_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
