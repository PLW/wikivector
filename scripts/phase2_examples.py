#!/usr/bin/env python3
"""Verify reviewed Phase 2 examples offline; regenerate only with --write.

The two original synthetic wikitext files and reviewed_expectations.json are
hand-authored review inputs. --write never changes them. It regenerates derived
records and JSON schemas using an explicitly cached pinned E5 tokenizer. Default
verification reparses source and checks provenance, coverage, policies, schema
parity and recorded counts without loading any tokenizer or encoder model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from wikivector import contracts as c
from wikivector.config import load_record
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, RenderedInput
from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION, TokenizerSpec
from wikivector.identity import document_id, revision_id, sha256_text
from wikivector.pipeline import AuditCount, PassageBuildReceipt
from wikivector.source.chunk import (
    BlockFragment,
    ChunkedDocument,
    ChunkingPolicy,
    TraceablePassage,
    chunk_document,
    effective_chunking_spec,
    validate_chunked_document,
)
from wikivector.source.fixtures import (
    JsonlSource,
    JsonlSourceRecord,
    SourceAttribution,
    snapshot_for_jsonl,
)
from wikivector.source.parse import default_parser_spec, parse_source
from wikivector.source.records import (
    BlockKind,
    CanonicalBlock,
    CanonicalSpan,
    Exclusion,
    ParsedDocument,
    QualityFlag,
    Section,
    SourceSpan,
    validate_traceability,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = ("attention", "harbor")


class ReviewedPassage(c.Record):
    text: c.NonBlank
    metadata: str
    section_path: tuple[c.NonBlank, ...]
    canonical_start: int = Field(ge=0)
    canonical_end: int = Field(gt=0)
    content_tokens: int = Field(gt=0)
    metadata_tokens: int = Field(ge=0)
    special_tokens: int = Field(ge=0)
    full_input_tokens: int = Field(gt=0)


class ReviewedCase(c.Record):
    name: Literal["attention", "harbor"]
    title: c.NonBlank
    source_url: c.NonBlank
    canonical_text: c.NonBlank
    block_kinds: tuple[BlockKind, ...]
    section_paths: tuple[tuple[c.NonBlank, ...], ...]
    passages: tuple[ReviewedPassage, ...] = Field(min_length=1)
    reviewed_raw_spans: tuple[SourceSpan, ...] = Field(min_length=1)
    quality_flag_codes: tuple[c.NonBlank, ...]


class ReviewedExpectations(c.Record):
    record_type: Literal["phase2_reviewed_expectations"] = "phase2_reviewed_expectations"
    note: c.NonBlank
    cases: tuple[ReviewedCase, ...]
    query_text: c.NonBlank
    query_rendered_text: c.NonBlank
    query_input_ids: tuple[int, ...]
    query_content_tokens: int = Field(gt=0)
    query_special_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def exact_cases(self) -> Self:
        if tuple(item.name for item in self.cases) != CASES:
            raise ValueError("review must contain attention and harbor in the declared order")
        return self


class ExampleArtifact(c.ArtifactRef):
    encoding: Literal["json", "jsonl", "wikitext"]
    model_type: c.NonBlank | None


class ExampleSchema(c.ArtifactRef):
    model_type: c.NonBlank


class ExampleCatalog(c.Record):
    record_type: Literal["phase2_example_catalog"] = "phase2_example_catalog"
    tokenizer: TokenizerSpec
    artifacts: tuple[ExampleArtifact, ...]
    schemas: tuple[ExampleSchema, ...]

    @model_validator(mode="after")
    def unique_paths(self) -> Self:
        for entries in (self.artifacts, self.schemas):
            if len({item.path for item in entries}) != len(entries):
                raise ValueError("catalog artifact/schema paths must be unique")
        return self


MODELS: dict[str, type[c.Record]] = {
    model.__name__: model
    for model in (
        c.SourceRevision,
        c.SourceSnapshot,
        c.ParserSpec,
        c.ChunkingSpec,
        c.EmbeddingInputSpec,
        InputPolicy,
        TokenizerSpec,
        RenderedInput,
        SourceAttribution,
        JsonlSourceRecord,
        SourceSpan,
        CanonicalSpan,
        QualityFlag,
        Exclusion,
        Section,
        CanonicalBlock,
        ParsedDocument,
        ChunkingPolicy,
        BlockFragment,
        TraceablePassage,
        ChunkedDocument,
        ReviewedPassage,
        ReviewedCase,
        ReviewedExpectations,
        ExampleArtifact,
        ExampleSchema,
        ExampleCatalog,
        AuditCount,
        PassageBuildReceipt,
    )
}

EXPECTED_ARTIFACTS: dict[str, tuple[str, str | None]] = {
    "attention.wiki": ("wikitext", None),
    "harbor.wiki": ("wikitext", None),
    "reviewed_expectations.json": ("json", "ReviewedExpectations"),
    "source.jsonl": ("jsonl", "JsonlSourceRecord"),
    "source_snapshot.json": ("json", "SourceSnapshot"),
    "parser_spec.json": ("json", "ParserSpec"),
    "input_policy.json": ("json", "InputPolicy"),
    "embedding_input_spec.json": ("json", "EmbeddingInputSpec"),
    "tokenizer_spec.json": ("json", "TokenizerSpec"),
    "chunking_policy.json": ("json", "ChunkingPolicy"),
    "chunking_spec.json": ("json", "ChunkingSpec"),
    "query_input.json": ("json", "RenderedInput"),
    **{
        f"{name}.{suffix}.json": ("json", model)
        for name in CASES
        for suffix, model in (
            ("source_revision", "SourceRevision"),
            ("parsed", "ParsedDocument"),
            ("chunked", "ChunkedDocument"),
        )
    },
}


def _fixture_records(example: Path) -> tuple[JsonlSourceRecord, ...]:
    rows = []
    for page, name in enumerate(CASES, start=1):
        text = (example / f"{name}.wiki").read_bytes().decode("utf-8")
        document = document_id("fixturewiki", page)
        digest = sha256_text(text)
        revision = c.SourceRevision(
            document_id=document,
            revision_id=revision_id(document, page * 10, digest),
            wiki="fixturewiki",
            page_id=page,
            source_revision_id=page * 10,
            content_sha256=digest,
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source_url=f"https://example.invalid/wiki/{name}?oldid={page * 10}",
            title=name.capitalize() + " fixture",
            language="en",
            namespace=0,
        )
        rows.append(
            JsonlSourceRecord(
                revision=revision,
                text=text,
                attribution=SourceAttribution(
                    attribution="Original synthetic WikiVector test fixture; not a Wikipedia article.",
                    license="MIT",
                    license_url="https://opensource.org/license/mit",
                ),
            )
        )
    return tuple(rows)


def _write_record(path: Path, record: c.Record) -> None:
    path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _file_info(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {"path": path.name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_examples(root: Path, cache_dir: Path) -> None:
    # Local loading is explicit; neither this branch nor default checking has a
    # download path. The exact tokenizer files must already have a valid receipt.
    from wikivector.embedding.tokenization import PinnedTokenizer

    builder = EmbeddingInputBuilder(PinnedTokenizer.from_cache(cache_dir))
    example = root / "examples" / "phase2"
    schemas = root / "schemas" / "phase2" / "v1"
    reviewed = load_record(example / "reviewed_expectations.json", ReviewedExpectations)
    rows = _fixture_records(example)
    schemas.mkdir(parents=True, exist_ok=True)
    (example / "source.jsonl").write_text(
        "".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8"
    )
    snapshot = snapshot_for_jsonl(
        example / "source.jsonl", wiki="fixturewiki", name="phase2-reviewed-synthetic-v1"
    )
    parser = default_parser_spec()
    chunking = ChunkingPolicy()
    records: dict[str, c.Record] = {
        "source_snapshot.json": snapshot,
        "parser_spec.json": parser,
        "input_policy.json": builder.policy,
        "embedding_input_spec.json": builder.specification,
        "tokenizer_spec.json": builder.tokenizer_spec,
        "chunking_policy.json": chunking,
        "chunking_spec.json": effective_chunking_spec(builder, chunking),
        "query_input.json": builder.render_query(reviewed.query_text),
    }
    for name, row in zip(CASES, rows, strict=True):
        parsed = parse_source(row.to_source_item(), parser)
        records[f"{name}.source_revision.json"] = row.revision
        records[f"{name}.parsed.json"] = parsed
        records[f"{name}.chunked.json"] = chunk_document(parsed, builder, chunking)
    for name, record in records.items():
        _write_record(example / name, record)
    for name, model in MODELS.items():
        (schemas / f"{name}.schema.json").write_text(
            json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    catalog = ExampleCatalog(
        tokenizer=builder.tokenizer_spec,
        artifacts=tuple(
            ExampleArtifact(
                **_file_info(example / name),
                encoding=encoding,
                model_type=model,
                media_type={
                    "json": "application/json",
                    "jsonl": "application/x-ndjson",
                    "wikitext": "text/x-wiki",
                }[encoding],
            )
            for name, (encoding, model) in sorted(EXPECTED_ARTIFACTS.items())
        ),
        schemas=tuple(
            ExampleSchema(
                **_file_info(schemas / f"{name}.schema.json"),
                media_type="application/schema+json",
                model_type=name,
            )
            for name in sorted(MODELS)
        ),
    )
    _write_record(example / "catalog.json", catalog)


def _verified_path(root: Path, artifact: c.ArtifactRef) -> Path:
    path = (root / artifact.path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"catalog path escapes its declared root: {artifact.path}")
    data = path.read_bytes()
    if len(data) != artifact.size_bytes or hashlib.sha256(data).hexdigest() != artifact.sha256:
        raise ValueError(f"artifact size or checksum mismatch: {artifact.path}")
    return path


def _json_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key in schema: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError(f"nonfinite JSON value in schema: {value}")


def _record[T: c.Record](records: dict[str, c.Record], path: str, model: type[T]) -> T:
    record = records[path]
    if not isinstance(record, model):
        raise ValueError(f"catalog model type mismatch for {path}")
    return record


def _check_reviewed_case(
    case: ReviewedCase, parsed: ParsedDocument, chunked: ChunkedDocument
) -> None:
    if (
        parsed.document is None
        or parsed.document.title != case.title
        or parsed.document.text != case.canonical_text
        or parsed.source.source_url != case.source_url
        or tuple(block.kind for block in parsed.blocks) != case.block_kinds
        or tuple(section.path for section in parsed.sections) != case.section_paths
        or tuple(flag.code for flag in parsed.quality_flags) != case.quality_flag_codes
    ):
        raise ValueError(f"reviewed text/structure/source expectations changed: {case.name}")
    raw_spans = {
        (span.start, span.end, span.text) for block in parsed.blocks for span in block.source_spans
    }
    for span in case.reviewed_raw_spans:
        if (span.start, span.end, span.text) not in raw_spans:
            raise ValueError(f"reviewed raw source span changed: {case.name}")
    if len(case.passages) != len(chunked.passages):
        raise ValueError(f"reviewed passage count changed: {case.name}")
    for expected, traced in zip(case.passages, chunked.passages, strict=True):
        passage, rendered = traced.passage, traced.embedding_input
        actual = ReviewedPassage(
            text=passage.text,
            metadata=rendered.metadata,
            section_path=passage.section_path,
            canonical_start=passage.char_start,
            canonical_end=passage.char_end,
            content_tokens=rendered.content_tokens,
            metadata_tokens=rendered.metadata_tokens,
            special_tokens=rendered.special_tokens,
            full_input_tokens=rendered.token_count,
        )
        if (
            actual != expected
            or traced.source_url != case.source_url
            or rendered.metadata_truncated
        ):
            raise ValueError(f"reviewed passage span/text/token counts changed: {case.name}")


def check_examples(
    root: Path, *, builder: EmbeddingInputBuilder | None = None
) -> dict[str, object]:
    example = root / "examples" / "phase2"
    schemas = root / "schemas" / "phase2" / "v1"
    catalog = load_record(example / "catalog.json", ExampleCatalog)
    if ExampleCatalog.model_validate_json(catalog.model_dump_json()) != catalog:
        raise ValueError("catalog JSON round-trip changed its records")
    actual_catalog = {item.path: (item.encoding, item.model_type) for item in catalog.artifacts}
    if actual_catalog != EXPECTED_ARTIFACTS:
        raise ValueError("catalog artifact/model set differs from the Phase 2 examples")
    expected_schemas = {f"{name}.schema.json": name for name in MODELS}
    if {item.path: item.model_type for item in catalog.schemas} != expected_schemas:
        raise ValueError("catalog schema/model set differs from the Phase 2 schemas")
    records = {}
    for entry in catalog.artifacts:
        path = _verified_path(example, entry)
        if entry.encoding == "json":
            assert entry.model_type is not None
            model = MODELS[entry.model_type]
            record = load_record(path, model)
            if model.model_validate_json(record.model_dump_json()) != record:
                raise ValueError(f"JSON round-trip changed {entry.path}")
            records[entry.path] = record
    for entry in catalog.schemas:
        path = _verified_path(schemas, entry)
        schema = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_json_object,
            parse_constant=_nonfinite,
        )
        if schema != MODELS[entry.model_type].model_json_schema():
            raise ValueError(f"JSON schema differs from the implementation: {entry.path}")

    snapshot = _record(records, "source_snapshot.json", c.SourceSnapshot)
    rows = tuple(JsonlSource(example).iter_records(snapshot))
    if rows != _fixture_records(example):
        raise ValueError("source JSONL differs from the fixed synthetic source revisions")
    for row in rows:
        if JsonlSourceRecord.model_validate_json(row.model_dump_json()) != row:
            raise ValueError("source JSONL round-trip changed a revision")
    parser = _record(records, "parser_spec.json", c.ParserSpec)
    input_policy = _record(records, "input_policy.json", InputPolicy)
    tokenizer = _record(records, "tokenizer_spec.json", TokenizerSpec)
    chunking = _record(records, "chunking_policy.json", ChunkingPolicy)
    chunking_spec = _record(records, "chunking_spec.json", c.ChunkingSpec)
    if (
        parser != default_parser_spec()
        or input_policy != InputPolicy()
        or chunking != ChunkingPolicy()
    ):
        raise ValueError("reviewed default parser/input/chunking policies changed")
    if (
        _record(records, "embedding_input_spec.json", c.EmbeddingInputSpec)
        != input_policy.specification
    ):
        raise ValueError("effective embedding input specification is not bound to the input policy")
    expected_tokenizer = TokenizerSpec(
        repository=E5_REPOSITORY, revision=E5_REVISION, model_max_length=512
    )
    if tokenizer != expected_tokenizer or catalog.tokenizer != tokenizer:
        raise ValueError(
            "examples must use the pinned E5 tokenizer and its actual 512-token capacity"
        )
    if builder is not None and (
        builder.policy != input_policy or builder.tokenizer_spec != tokenizer
    ):
        raise ValueError("integration builder differs from the reviewed policy/tokenizer")
    reviewed = _record(records, "reviewed_expectations.json", ReviewedExpectations)
    count = covered = 0
    for name, row, case in zip(CASES, rows, reviewed.cases, strict=True):
        if _record(records, f"{name}.source_revision.json", c.SourceRevision) != row.revision:
            raise ValueError("source revision example differs from its snapshot row")
        parsed = _record(records, f"{name}.parsed.json", ParsedDocument)
        chunked = _record(records, f"{name}.chunked.json", ChunkedDocument)
        if parse_source(row.to_source_item(), parser) != parsed:
            raise ValueError(f"reparsed source differs from its reviewed record: {name}")
        validate_traceability(parsed)
        if (
            chunked.parsed_document != parsed
            or chunked.input_policy != input_policy
            or chunked.tokenizer_spec != tokenizer
            or chunked.chunking_policy != chunking
            or chunked.chunking_spec != chunking_spec
        ):
            raise ValueError(f"chunked example has incompatible source/policy bindings: {name}")
        validate_chunked_document(chunked, builder)
        _check_reviewed_case(case, parsed, chunked)
        if builder is not None and chunk_document(parsed, builder, chunking) != chunked:
            raise ValueError(f"actual tokenizer rechunking differs from reviewed records: {name}")
        count += len(chunked.passages)
        covered += len(chunked.covered_block_ids)
    query = _record(records, "query_input.json", RenderedInput)
    if (
        query.role != "query"
        or query.content != reviewed.query_text
        or query.text != reviewed.query_rendered_text
        or query.text != input_policy.query_prefix + query.content
        or query.input_ids != reviewed.query_input_ids
        or query.content_tokens != reviewed.query_content_tokens
        or query.special_tokens != reviewed.query_special_tokens
        or query.metadata_tokens != 0
        or query.metadata_truncated
        or query.input_spec_id != input_policy.specification.input_spec_id
        or query.policy_id != input_policy.policy_id
        or query.tokenizer_spec != tokenizer
    ):
        raise ValueError("reviewed query rendering or policy binding changed")
    if builder is not None:
        builder.validate_prepared(query)
    return {
        "status": "pass",
        "documents": len(rows),
        "passages": count,
        "covered_blocks": covered,
        "json_records": len(records) + len(rows) + 1,
        "verified_artifacts": len(catalog.artifacts),
        "schemas": len(catalog.schemas),
        "actual_tokenizer_checked": builder is not None,
        "downloads_attempted": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--write", action="store_true", help="Explicitly regenerate derived records/schemas"
    )
    parser.add_argument(
        "--cache-dir", type=Path, help="Pinned local tokenizer cache; used only by --write"
    )
    arguments = parser.parse_args(argv)
    try:
        if arguments.write:
            cache = arguments.cache_dir or os.environ.get("WV_TOKENIZER_CACHE")
            if cache is None:
                raise ValueError(
                    "--write requires --cache-dir or WV_TOKENIZER_CACHE; fetch tokenizer first"
                )
            write_examples(arguments.root, Path(cache))
        print(json.dumps(check_examples(arguments.root), sort_keys=True))
        return 0
    except (ValueError, OSError) as error:
        print(f"Phase 2 example gate failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
