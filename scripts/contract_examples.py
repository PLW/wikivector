#!/usr/bin/env python3
"""Reviewable synthetic Phase 1 examples: verify by default, regenerate explicitly.

No Wikipedia, model or service downloads occur. --write uses the deterministic
test encoder solely to illustrate plumbing; its vectors have no semantic claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from wikivector import contracts as c
from wikivector.config import load_record, resolve_query
from wikivector.filters import FilterSpec, InFilter, matches_filter, to_qdrant_filter
from wikivector.identity import (
    canonical_document_id,
    config_hash,
    document_id,
    passage_id,
    revision_id,
    sha256_text,
)
from wikivector.protocols import SourceItem, validate_encoder_output

ROOT = Path(__file__).resolve().parents[1]
MODELS: dict[str, type[c.Record]] = {
    model.__name__: model
    for model in (
        c.ArtifactRef,
        c.SourceSnapshot,
        c.SourceRevision,
        c.SnapshotMembership,
        c.ParserSpec,
        c.ChunkingSpec,
        c.EmbeddingInputSpec,
        c.EmbeddingSpec,
        c.CanonicalDocument,
        c.Passage,
        c.ShardManifest,
        c.ShardReference,
        c.ThresholdPolicyRef,
        c.ThresholdPolicy,
        c.QueryPhrase,
        c.QuerySpec,
        c.ResolvedThreshold,
        c.ResolvedQuery,
        c.StageReceipt,
        c.Release,
        c.SelectionManifest,
    )
}


def write_examples(root: Path) -> None:
    # Test helpers are intentionally outside the production package.
    sys.path.insert(0, str(ROOT))
    from tests.fakes import FakeEncoder

    example = root / "examples" / "phase1"
    schemas = root / "schemas" / "v1"
    (example / "payloads").mkdir(parents=True, exist_ok=True)
    schemas.mkdir(parents=True, exist_ok=True)
    catalog: dict[str, str] = {}

    def record(name: str, value: c.Record) -> c.ArtifactRef:
        (example / name).write_text(value.model_dump_json(indent=2) + "\n", encoding="utf-8")
        catalog[name] = type(value).__name__
        return artifact(name, "application/json")

    def artifact(name: str, media_type: str = "application/octet-stream") -> c.ArtifactRef:
        raw = (example / name).read_bytes()
        return c.ArtifactRef(
            path=name,
            sha256=hashlib.sha256(raw).hexdigest(),
            size_bytes=len(raw),
            media_type=media_type,
        )

    parser = c.ParserSpec(
        implementation="fixture-identity", text_normalization="verbatim", strip_templates=False
    )
    chunker = c.ChunkingSpec(target_size=1200, overlap=0)
    encoder = FakeEncoder()
    sources: list[c.SourceRevision] = []
    documents: list[c.CanonicalDocument] = []
    passages: list[c.Passage] = []
    texts = (
        (
            "Attention fixture",
            "Attention computes weighted sums of value vectors.",
            ("Machine learning",),
        ),
        ("Harbor fixture", "A harbor shelters boats from rough water.", ("Geography",)),
    )
    for index, (title, text, categories) in enumerate(texts, 1):
        doc_id = document_id("fixturewiki", index)
        rev_id = revision_id(doc_id, index * 10, sha256_text(text))
        source = c.SourceRevision(
            document_id=doc_id,
            revision_id=rev_id,
            wiki="fixturewiki",
            page_id=index,
            source_revision_id=index * 10,
            content_sha256=sha256_text(text),
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source_url=f"https://example.invalid/wiki/{index}?oldid={index * 10}",
            title=title,
            language="en",
            namespace=0,
        )
        canonical_id = canonical_document_id(rev_id, parser.parser_spec_id)
        document = c.CanonicalDocument(
            canonical_document_id=canonical_id,
            document_id=doc_id,
            revision_id=rev_id,
            parser_spec_id=parser.parser_spec_id,
            text=text,
            text_sha256=sha256_text(text),
            title=title,
            language="en",
            namespace=0,
            categories=categories,
        )
        passage = c.Passage(
            passage_id=passage_id(
                canonical_id, chunker.chunking_spec_id, 0, 0, len(text), sha256_text(text)
            ),
            canonical_document_id=canonical_id,
            document_id=doc_id,
            revision_id=rev_id,
            chunking_spec_id=chunker.chunking_spec_id,
            ordinal=0,
            char_start=0,
            char_end=len(text),
            text=text,
            text_sha256=sha256_text(text),
            title=title,
            language="en",
            namespace=0,
            section_path=("Lead",),
            categories=categories,
        )
        sources.append(source)
        documents.append(document)
        passages.append(passage)

    for name, rows in (("sources", sources), ("documents", documents), ("passages", passages)):
        (example / f"payloads/{name}.jsonl").write_text(
            "".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8"
        )
    # This is an explicitly hand-authored fixture source, not a real Wikipedia XML dump.
    snapshot = c.SourceSnapshot.create(
        wiki="fixturewiki",
        name="fixture-snapshot-a",
        dump=artifact("payloads/sources.jsonl", "application/x-ndjson"),
    )
    second_snapshot = c.SourceSnapshot.create(
        wiki="fixturewiki", name="fixture-snapshot-b", dump=snapshot.dump
    )
    vectors = encoder.encode_passages([item.text for item in passages])
    np.save(example / "payloads/vectors.npy", vectors, allow_pickle=False)
    (example / "payloads/passage_ids.txt").write_text(
        "".join(item.passage_id + "\n" for item in passages), encoding="utf-8"
    )
    document_shard = c.ShardManifest.create(
        kind="documents",
        row_count=2,
        artifact=artifact("payloads/documents.jsonl", "application/x-ndjson"),
    )
    passage_shard = c.ShardManifest.create(
        kind="passages",
        row_count=2,
        artifact=artifact("payloads/passages.jsonl", "application/x-ndjson"),
    )
    embedding_shard = c.ShardManifest.create(
        kind="embeddings",
        row_count=2,
        artifact=artifact("payloads/vectors.npy", "application/x-npy"),
        embedding_space_id=encoder.specification.embedding_space_id,
        dimension=encoder.dimension,
        vector_dtype="float32",
        passage_ids=artifact("payloads/passage_ids.txt", "text/plain"),
    )

    def shard_reference(name: str, shard: c.ShardManifest) -> c.ShardReference:
        ref = record(name, shard)
        return c.ShardReference(**ref.model_dump(), shard_id=shard.shard_id)

    doc_ref = shard_reference("document_shard.json", document_shard)
    passage_ref = shard_reference("passage_shard.json", passage_shard)
    vector_ref = shard_reference("embedding_shard.json", embedding_shard)
    receipt = c.StageReceipt.create(
        stage="embed",
        implementation="deterministic-fixture-generator",
        implementation_version="1",
        configuration_sha256=config_hash(encoder.specification.model_dump(mode="json")),
        inputs=(passage_shard.artifact,),
        outputs=(embedding_shard.artifact, embedding_shard.passage_ids),
    )
    release = c.Release.create(
        snapshot_ids=(snapshot.snapshot_id,),
        embedding=encoder.specification,
        canonical_shards=(doc_ref, passage_ref),
        embedding_shards=(vector_ref,),
        stage_receipt_ids=(receipt.receipt_id,),
    )
    policy = c.ThresholdPolicy(
        policy_id="fixture-only",
        version=1,
        embedding_space_id=encoder.specification.embedding_space_id,
        threshold=0.1,
    )
    query = c.QuerySpec(
        query_id="illustrative-ai-query",
        embedding=encoder.specification,
        phrases=(
            c.QueryPhrase(phrase_id="attention", text="attention mechanisms", threshold=0.0),
            c.QueryPhrase(
                phrase_id="language-models", text="large language models", policy=policy.ref
            ),
        ),
        filters=FilterSpec(all=(InFilter(op="in", field="language", values=("en",)),)),
    )
    resolved = resolve_query(
        query,
        corpus_embedding=release.embedding,
        encoder_embedding=encoder.specification,
        policies=(policy,),
    )
    # A two-row fixture calculation, not the future selection engine or a quality benchmark.
    query_vectors = encoder.encode_queries([phrase.text for phrase in query.phrases])
    scores = vectors @ query_vectors.T
    selected = [
        item.passage_id
        for index, item in enumerate(passages)
        if matches_filter(query.filters, item.filter_metadata())
        and any(
            float(scores[index, number]) >= threshold.threshold
            for number, threshold in enumerate(resolved.resolved_thresholds)
        )
    ]
    (example / "payloads/selected_ids.txt").write_text(
        "".join(item + "\n" for item in selected), encoding="utf-8"
    )
    selection = c.SelectionManifest.create(
        release_id=release.release_id,
        query_spec_id=query.query_spec_id,
        resolved_query_id=resolved.resolved_query_id,
        embedding_space_id=release.embedding_space_id,
        resolved_thresholds=resolved.resolved_thresholds,
        selection_mode="exact",
        completeness="exhaustive-for-release",
        total_passages=2,
        scanned_passages=2,
        selected_passages=len(selected),
        outputs=(artifact("payloads/selected_ids.txt", "text/plain"),),
    )
    examples = {
        "source_snapshot.json": snapshot,
        "second_source_snapshot.json": second_snapshot,
        "source_revision.json": sources[0],
        "canonical_document.json": documents[0],
        "passage.json": passages[0],
        "snapshot_membership.json": c.SnapshotMembership(
            snapshot_id=snapshot.snapshot_id,
            document_id=sources[0].document_id,
            revision_id=sources[0].revision_id,
        ),
        "second_snapshot_membership.json": c.SnapshotMembership(
            snapshot_id=second_snapshot.snapshot_id,
            document_id=sources[0].document_id,
            revision_id=sources[0].revision_id,
        ),
        "parser_spec.json": parser,
        "chunking_spec.json": chunker,
        "embedding_input_spec.json": encoder.specification.input,
        "embedding_spec.json": encoder.specification,
        "artifact_ref.json": embedding_shard.artifact,
        "shard_reference.json": vector_ref,
        "threshold_policy_ref.json": policy.ref,
        "threshold_policy.json": policy,
        "query_phrase.json": query.phrases[0],
        "query_spec.json": query,
        "resolved_threshold.json": resolved.resolved_thresholds[0],
        "resolved_query.json": resolved,
        "stage_receipt.json": receipt,
        "release.json": release,
        "selection_manifest.json": selection,
    }
    for name, value in examples.items():
        record(name, value)
    (example / "catalog.json").write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n")
    for name, model in MODELS.items():
        (schemas / f"{name}.schema.json").write_text(
            json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        )


def check_examples(root: Path) -> dict[str, object]:
    example = root / "examples" / "phase1"
    catalog = json.loads((example / "catalog.json").read_text())
    records: dict[str, c.Record] = {}
    checked_artifacts: set[str] = set()

    def verify(value: object) -> None:
        if isinstance(value, c.ArtifactRef):
            raw = (example / value.path).read_bytes()
            if len(raw) != value.size_bytes or hashlib.sha256(raw).hexdigest() != value.sha256:
                raise ValueError(f"artifact size or checksum mismatch: {value.path}")
            checked_artifacts.add(value.path)
        if isinstance(value, c.Record):
            for name in type(value).model_fields:
                verify(getattr(value, name))
        elif isinstance(value, tuple):
            for item in value:
                verify(item)

    for name, model_name in catalog.items():
        model = MODELS[model_name]
        value = load_record(example / name, model)
        if model.model_validate_json(value.model_dump_json()) != value:
            raise ValueError(f"JSON round-trip changed {name}")
        verify(value)
        records[name] = value
    for name, model in MODELS.items():
        stored = json.loads((root / "schemas" / "v1" / f"{name}.schema.json").read_text())
        if stored != model.model_json_schema():
            raise ValueError(f"schema changed without reviewing the frozen JSON schema: {name}")
    source = load_record(example / "source_revision.json", c.SourceRevision)
    document = load_record(example / "canonical_document.json", c.CanonicalDocument)
    passage = load_record(example / "passage.json", c.Passage)
    c.validate_document_source(document, source)
    c.validate_passage_document(passage, document)
    SourceItem(revision=source, text=document.text)
    release = load_record(example / "release.json", c.Release)
    canonical = tuple(
        load_record(example / ref.path, c.ShardManifest) for ref in release.canonical_shards
    )
    embeddings = tuple(
        load_record(example / ref.path, c.ShardManifest) for ref in release.embedding_shards
    )
    c.validate_release_shards(release, canonical, embeddings)
    source_rows = [
        c.SourceRevision.model_validate_json(line)
        for line in (example / "payloads/sources.jsonl").read_text().splitlines()
    ]
    document_rows = [
        c.CanonicalDocument.model_validate_json(line)
        for line in (example / "payloads/documents.jsonl").read_text().splitlines()
    ]
    passage_rows = [
        c.Passage.model_validate_json(line)
        for line in (example / "payloads/passages.jsonl").read_text().splitlines()
    ]
    sources_by_id = {item.revision_id: item for item in source_rows}
    documents_by_id = {item.canonical_document_id: item for item in document_rows}
    for item in document_rows:
        c.validate_document_source(item, sources_by_id[item.revision_id])
        SourceItem(revision=sources_by_id[item.revision_id], text=item.text)
    for item in passage_rows:
        c.validate_passage_document(item, documents_by_id[item.canonical_document_id])
    if len(document_rows) != canonical[0].row_count or len(passage_rows) != canonical[1].row_count:
        raise ValueError("fixture shard row counts differ from their manifests")
    row_ids = (example / "payloads/passage_ids.txt").read_text().splitlines()
    if row_ids != [item.passage_id for item in passage_rows] or len(row_ids) != len(set(row_ids)):
        raise ValueError(
            "fixture vector row IDs differ from the ordered unique passage occurrences"
        )
    receipt = load_record(example / "stage_receipt.json", c.StageReceipt)
    if release.stage_receipt_ids != (receipt.receipt_id,):
        raise ValueError("fixture stage receipt does not match release")
    query = load_record(example / "query_spec.json", c.QuerySpec)
    policy = load_record(example / "threshold_policy.json", c.ThresholdPolicy)
    encoder = load_record(example / "embedding_spec.json", c.EmbeddingSpec)
    resolved = resolve_query(
        query, corpus_embedding=release.embedding, encoder_embedding=encoder, policies=(policy,)
    )
    if resolved != load_record(example / "resolved_query.json", c.ResolvedQuery):
        raise ValueError("persisted resolution differs from query/policy resolution")
    selection = load_record(example / "selection_manifest.json", c.SelectionManifest)
    c.validate_selection_context(selection, release, resolved)
    selected_ids = (example / "payloads/selected_ids.txt").read_text().splitlines()
    if len(selected_ids) != selection.selected_passages or not set(selected_ids).issubset(row_ids):
        raise ValueError("fixture selection output does not match its declared membership/count")
    eligible = sum(matches_filter(query.filters, item.filter_metadata()) for item in passage_rows)
    if selection.total_passages != eligible:
        raise ValueError("fixture selection eligible count does not match the shared filter")
    vector_shard = embeddings[0]
    validate_encoder_output(
        np.load(example / vector_shard.artifact.path, allow_pickle=False),
        specification=encoder,
        expected_rows=vector_shard.row_count,
    )
    memberships = [
        load_record(example / name, c.SnapshotMembership)
        for name in ("snapshot_membership.json", "second_snapshot_membership.json")
    ]
    if memberships[0].snapshot_id == memberships[1].snapshot_id or not all(
        item.revision_id == source.revision_id and item.document_id == source.document_id
        for item in memberships
    ):
        raise ValueError("snapshot membership fixture does not preserve revision identity")
    snapshots = [
        load_record(example / name, c.SourceSnapshot)
        for name in ("source_snapshot.json", "second_source_snapshot.json")
    ]
    if release.snapshot_ids != (snapshots[0].snapshot_id,) or any(
        member.snapshot_id != snapshot.snapshot_id
        for member, snapshot in zip(memberships, snapshots, strict=True)
    ):
        raise ValueError("fixture release/membership snapshot references differ")
    if to_qdrant_filter(query.filters) != {"must": [{"key": "language", "match": {"any": ["en"]}}]}:
        raise ValueError("reviewed filter translation changed")
    return {
        "status": "pass",
        "records": len(records),
        "schemas": len(MODELS),
        "verified_artifacts": len(checked_artifacts),
        "embedding_kind": encoder.encoder_kind,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Explicitly regenerate examples and schemas for review"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.write:
        write_examples(args.root)
    print(json.dumps(check_examples(args.root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
