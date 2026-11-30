from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from wikivector import identity
from wikivector.contracts import (
    ArtifactRef,
    CanonicalDocument,
    ChunkingSpec,
    EmbeddingInputSpec,
    EmbeddingSpec,
    ParserSpec,
    Passage,
    QueryPhrase,
    QuerySpec,
    Release,
    ResolvedQuery,
    ResolvedThreshold,
    SelectionManifest,
    ShardManifest,
    ShardReference,
    SnapshotMembership,
    SourceRevision,
    SourceSnapshot,
    StageReceipt,
    ThresholdPolicy,
    ThresholdPolicyRef,
    validate_document_source,
    validate_passage_document,
    validate_release_shards,
    validate_selection_context,
)


def embedding_spec(**changes: object) -> EmbeddingSpec:
    values = {
        "model_repository": "intfloat/e5-base-v2",
        "model_revision": "a" * 40,
        "tokenizer_repository": "intfloat/e5-base-v2",
        "tokenizer_revision": "b" * 40,
        "dimension": 768,
        "pooling": "mean",
    }
    return EmbeddingSpec.model_validate({**values, **changes})


def artifact(path: str = "passages/00000.jsonl", content: str = "data") -> ArtifactRef:
    return ArtifactRef(
        path=path,
        sha256=identity.sha256_text(content),
        size_bytes=len(content.encode("utf-8")),
        media_type="application/jsonl",
    )


def shard_reference(shard: ShardManifest, path: str) -> ShardReference:
    serialized = shard.model_dump_json(indent=2)
    return ShardReference(
        path=path,
        sha256=identity.sha256_text(serialized),
        size_bytes=len(serialized.encode()),
        shard_id=shard.shard_id,
    )


def source_revision(title: str = "Transformer", page_id: int = 123) -> SourceRevision:
    doc_id = identity.document_id("enwiki", page_id)
    content_hash = identity.sha256_text("raw wikitext")
    return SourceRevision(
        document_id=doc_id,
        revision_id=identity.revision_id(doc_id, 456, content_hash),
        wiki="enwiki",
        page_id=page_id,
        source_revision_id=456,
        content_sha256=content_hash,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        source_url="https://en.wikipedia.org/w/index.php?oldid=456",
        title=title,
        language="en",
        namespace=0,
    )


def document() -> CanonicalDocument:
    source = source_revision()
    parser = ParserSpec()
    text = "α transformer uses attention. A harbor is unrelated."
    return CanonicalDocument(
        canonical_document_id=identity.canonical_document_id(
            source.revision_id, parser.parser_spec_id
        ),
        document_id=source.document_id,
        revision_id=source.revision_id,
        parser_spec_id=parser.parser_spec_id,
        text=text,
        text_sha256=identity.sha256_text(text),
        title=source.title,
        language="en",
        namespace=0,
        categories=("Machine learning",),
    )


def passage() -> Passage:
    canonical = document()
    chunker = ChunkingSpec()
    text = canonical.text[:29]
    text_hash = identity.sha256_text(text)
    return Passage(
        passage_id=identity.passage_id(
            canonical.canonical_document_id,
            chunker.chunking_spec_id,
            0,
            0,
            len(text),
            text_hash,
        ),
        canonical_document_id=canonical.canonical_document_id,
        document_id=canonical.document_id,
        revision_id=canonical.revision_id,
        chunking_spec_id=chunker.chunking_spec_id,
        ordinal=0,
        char_start=0,
        char_end=len(text),
        text=text,
        text_sha256=text_hash,
        title=canonical.title,
        language="en",
        namespace=0,
        categories=canonical.categories,
        section_path=("Architecture",),
    )


def query() -> QuerySpec:
    return QuerySpec(
        query_id="generative-ai",
        embedding=embedding_spec(),
        phrases=(QueryPhrase(phrase_id="attention", text="attention", threshold=0.7),),
    )


def resolved_query() -> ResolvedQuery:
    return ResolvedQuery(
        query=query(),
        resolved_thresholds=(ResolvedThreshold(phrase_id="attention", threshold=0.7),),
    )


def release() -> Release:
    snapshot = SourceSnapshot.create(
        wiki="enwiki", name="2026-01-01", dump=artifact("source/wiki.xml")
    )
    receipt = StageReceipt.create(
        stage="embed",
        implementation="wikivector",
        implementation_version="1",
        configuration_sha256=identity.config_hash(embedding_spec().model_dump(mode="json")),
        inputs=(artifact(),),
        outputs=(artifact("embeddings/00000.npy"),),
    )
    passages = ShardManifest.create(kind="passages", artifact=artifact(), row_count=10)
    vectors = ShardManifest.create(
        kind="embeddings",
        artifact=artifact("embeddings/00000.npy"),
        row_count=10,
        embedding_space_id=embedding_spec().embedding_space_id,
        dimension=embedding_spec().dimension,
        vector_dtype=embedding_spec().vector_dtype,
        passage_ids=artifact("embeddings/00000.ids.jsonl"),
    )
    return Release.create(
        snapshot_ids=(snapshot.snapshot_id,),
        embedding=embedding_spec(),
        canonical_shards=(shard_reference(passages, "manifests/passages.json"),),
        embedding_shards=(shard_reference(vectors, "manifests/embeddings.json"),),
        stage_receipt_ids=(receipt.receipt_id,),
    )


def selection(**changes: object) -> SelectionManifest:
    resolved = resolved_query()
    values = {
        "release_id": release().release_id,
        "query_spec_id": resolved.query.query_spec_id,
        "resolved_query_id": resolved.resolved_query_id,
        "embedding_space_id": resolved.query.embedding_space_id,
        "resolved_thresholds": resolved.resolved_thresholds,
        "selection_mode": "exact",
        "completeness": "exhaustive-for-release",
        "total_passages": 100,
        "scanned_passages": 100,
        "selected_passages": 17,
        "outputs": (artifact("selections/00000.jsonl"),),
    }
    return SelectionManifest.create(**{**values, **changes})


def test_all_records_round_trip_without_computed_identity_fields() -> None:
    source = source_revision()
    snapshot = SourceSnapshot.create(
        wiki="enwiki", name="2026-01-01", dump=artifact("source/wiki.xml")
    )
    records = (
        artifact(),
        source,
        snapshot,
        SnapshotMembership(
            snapshot_id=snapshot.snapshot_id,
            document_id=source.document_id,
            revision_id=source.revision_id,
        ),
        ParserSpec(),
        ChunkingSpec(),
        EmbeddingInputSpec(),
        embedding_spec(),
        document(),
        passage(),
        query(),
        resolved_query(),
        release(),
        selection(),
        ThresholdPolicy(
            policy_id="broad",
            version=1,
            embedding_space_id=query().embedding_space_id,
            threshold=0.6,
        ),
        ShardManifest.create(kind="passages", artifact=artifact(), row_count=10),
    )
    for record in records:
        assert type(record).model_validate_json(record.model_dump_json()) == record
    assert "embedding_space_id" not in embedding_spec().model_dump()


def test_snapshot_membership_does_not_change_revision_or_passage_identity() -> None:
    one = SourceSnapshot.create(wiki="enwiki", name="jan", dump=artifact("jan.xml"))
    two = SourceSnapshot.create(wiki="enwiki", name="feb", dump=artifact("feb.xml"))
    original = source_revision()
    members = [
        SnapshotMembership(
            snapshot_id=s.snapshot_id,
            document_id=original.document_id,
            revision_id=original.revision_id,
        )
        for s in (one, two)
    ]
    assert members[0].snapshot_id != members[1].snapshot_id
    assert members[0].revision_id == members[1].revision_id == passage().revision_id
    assert "snapshot_id" not in passage().model_dump()


def test_titles_are_not_document_identity_but_page_ids_are() -> None:
    assert source_revision().document_id == source_revision(title="Renamed article").document_id
    assert source_revision().document_id != source_revision(page_id=124).document_id


def test_nested_records_are_immutable() -> None:
    current = query()
    with pytest.raises(ValidationError, match="frozen"):
        current.embedding.input.max_tokens = 42  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        current.phrases = ()  # type: ignore[misc]
    assert isinstance(current.phrases, tuple)
    assert isinstance(passage().categories, tuple)


@pytest.mark.parametrize("bad", [True, "1", 2, 1.0])
def test_schema_version_is_exact_integer_one(bad: object) -> None:
    with pytest.raises(ValidationError):
        ParserSpec.model_validate({"schema_version": bad})


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), -float("inf"), -1.01, 1.01, True, "0.7"]
)
def test_invalid_cosine_thresholds_fail(bad: object) -> None:
    with pytest.raises(ValidationError):
        QueryPhrase.model_validate({"phrase_id": "a", "text": "attention", "threshold": bad})


@pytest.mark.parametrize("score", [-1, -0.0, 0, 0.6, 1])
def test_cosine_boundary_thresholds_are_valid(score: float) -> None:
    phrase = QueryPhrase(phrase_id="a", text="attention", threshold=score)
    assert phrase.threshold == score


def test_phrase_requires_threshold_xor_policy() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        QueryPhrase(phrase_id="a", text="attention")
    with pytest.raises(ValidationError, match="exactly one"):
        QueryPhrase(
            phrase_id="a",
            text="attention",
            threshold=0.5,
            policy=ThresholdPolicyRef(policy_id="broad", version=1),
        )
    QueryPhrase(
        phrase_id="a", text="attention", policy=ThresholdPolicyRef(policy_id="broad", version=1)
    )


def test_query_requires_nonempty_unique_phrase_ids() -> None:
    with pytest.raises(ValidationError):
        QuerySpec(query_id="empty", embedding=embedding_spec(), phrases=())
    with pytest.raises(ValidationError, match="unique"):
        QuerySpec(
            query_id="duplicate",
            embedding=embedding_spec(),
            phrases=(
                QueryPhrase(phrase_id="a", text="attention", threshold=0.5),
                QueryPhrase(phrase_id="a", text="transformer", threshold=0.7),
            ),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"model_revision": "main"},
        {"tokenizer_revision": "latest"},
        {"model_repository": "../unsafe"},
        {"dimension": "768"},
        {"normalize": 1},
        {"normalize": False},
        {"metric": "dot"},
        {"cosine_min": 0.0},
        {"cosine_max": True},
        {"pooling": "none"},
        {"encoder_kind": "test-fake"},
        {"unexpected": True},
    ],
)
def test_invalid_embedding_specifications_fail(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        embedding_spec(**changes)


def test_same_dimension_does_not_imply_compatible_embedding_spaces() -> None:
    baseline = embedding_spec()
    changes = (
        {"model_revision": "c" * 40},
        {"tokenizer_revision": "d" * 40},
        {"pooling": "cls"},
        {"implementation_version": "wikivector.encoder.v2"},
        {"input": EmbeddingInputSpec(include_title=True)},
        {"compute_dtype": "bfloat16"},
    )
    for change in changes:
        changed = embedding_spec(**change)
        assert changed.dimension == baseline.dimension
        assert changed.embedding_space_id != baseline.embedding_space_id


@pytest.mark.parametrize(
    "values",
    [
        {"overlap": 1200},
        {"unit": "tokens"},
        {"unit": "tokens", "tokenizer_repository": "intfloat/e5-base-v2"},
        {"tokenizer_repository": "intfloat/e5-base-v2", "tokenizer_revision": "a" * 40},
    ],
)
def test_ambiguous_chunking_specifications_fail(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChunkingSpec.model_validate(values)


def test_derived_record_id_and_content_hash_are_verified() -> None:
    for record, field in (
        (source_revision(), "revision_id"),
        (document(), "canonical_document_id"),
        (passage(), "passage_id"),
        (release(), "release_id"),
    ):
        payload = record.model_dump()
        payload[field] = payload[field][:-1] + ("0" if payload[field][-1] != "0" else "1")
        with pytest.raises(ValidationError, match="match"):
            type(record).model_validate(payload)
    for record in (document(), passage()):
        with pytest.raises(ValidationError, match="text_sha256"):
            type(record).model_validate({**record.model_dump(), "text_sha256": "f" * 64})


def test_passage_offsets_are_codepoints_and_validate_against_document() -> None:
    current = passage()
    validate_document_source(document(), source_revision())
    validate_passage_document(current, document())
    assert len(current.text.encode("utf-8")) > current.char_end
    with pytest.raises(ValidationError, match="codepoints"):
        Passage.model_validate({**current.model_dump(), "char_end": len(current.text.encode())})
    wrong_document = document().model_copy(
        update={"document_id": identity.document_id("enwiki", 9)}
    )
    with pytest.raises(ValueError, match="document_id"):
        validate_passage_document(current, wrong_document)


@pytest.mark.parametrize(
    "path", ["/absolute", "../up", "a/../b", "s3://bucket/key", "a//b", "a\\b", "a\x00b"]
)
def test_artifact_paths_cannot_escape_release(path: str) -> None:
    with pytest.raises(ValidationError):
        artifact(path)


def test_embedding_shards_require_alignment_and_space_metadata() -> None:
    with pytest.raises(ValidationError, match="require"):
        ShardManifest.create(kind="embeddings", artifact=artifact("vectors.npy"), row_count=3)
    shard = ShardManifest.create(
        kind="embeddings",
        artifact=artifact("vectors.npy"),
        row_count=3,
        embedding_space_id=embedding_spec().embedding_space_id,
        dimension=768,
        vector_dtype="float32",
        passage_ids=artifact("rows.jsonl"),
    )
    assert ShardManifest.model_validate_json(shard.model_dump_json()) == shard
    with pytest.raises(ValidationError, match="non-embedding"):
        ShardManifest.create(kind="passages", artifact=artifact(), row_count=1, dimension=768)


def test_resolved_query_preserves_order_thresholds_and_policy_references() -> None:
    current = resolved_query()
    for wrong in (
        ResolvedThreshold(phrase_id="wrong", threshold=0.7),
        ResolvedThreshold(phrase_id="attention", threshold=0.6),
        ResolvedThreshold(
            phrase_id="attention",
            threshold=0.7,
            policy=ThresholdPolicyRef(policy_id="unexpected", version=1),
        ),
    ):
        with pytest.raises(ValidationError):
            ResolvedQuery(query=current.query, resolved_thresholds=(wrong,))


def test_release_identity_changes_with_artifact_content() -> None:
    original = release()
    changed_shard = ShardManifest.create(
        kind="passages", artifact=artifact(content="different bytes"), row_count=10
    )
    changed = Release.create(
        **{
            **original.model_dump(exclude={"release_id"}),
            "canonical_shards": (shard_reference(changed_shard, "manifests/passages.json"),),
        }
    )
    assert original.release_id != changed.release_id
    assert "created_at" not in original.model_dump()
    assert "archive_uri" not in original.model_dump()


@pytest.mark.parametrize(
    "changes",
    [
        {"selection_mode": "ann"},
        {"completeness": "candidate-only"},
        {"scanned_passages": 99},
        {"selected_passages": 101},
        {"total_passages": -1},
    ],
)
def test_selection_cannot_overstate_coverage(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        selection(**changes)


def test_selection_context_and_ann_candidate_scope() -> None:
    validate_selection_context(selection(), release(), resolved_query())
    candidate = selection(selection_mode="ann", completeness="candidate-only", scanned_passages=30)
    validate_selection_context(candidate, release(), resolved_query())
    mismatched = selection(embedding_space_id=embedding_spec(pooling="cls").embedding_space_id)
    with pytest.raises(ValueError, match="embedding spaces"):
        validate_selection_context(mismatched, release(), resolved_query())


def test_empty_or_unknown_text_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        QueryPhrase(phrase_id=" ", text="attention", threshold=0.5)
    with pytest.raises(ValidationError):
        QueryPhrase(phrase_id="a", text="\ud800", threshold=0.5)
    with pytest.raises(ValidationError, match="Extra inputs"):
        QuerySpec.model_validate({**query().model_dump(), "top_k": 10})


def test_release_shards_validate_space_dimensions_kinds_and_row_counts() -> None:
    current = release()
    passages = ShardManifest.create(kind="passages", artifact=artifact(), row_count=10)
    vectors = ShardManifest.create(
        kind="embeddings",
        artifact=artifact("embeddings/00000.npy"),
        row_count=10,
        embedding_space_id=current.embedding_space_id,
        dimension=current.embedding.dimension,
        vector_dtype=current.embedding.vector_dtype,
        passage_ids=artifact("embeddings/00000.ids.jsonl"),
    )

    def referencing(canonical: ShardManifest, embedded: ShardManifest) -> Release:
        return Release.create(
            **{
                **current.model_dump(exclude={"release_id"}),
                "canonical_shards": (shard_reference(canonical, "manifests/passages.json"),),
                "embedding_shards": (shard_reference(embedded, "manifests/embeddings.json"),),
            }
        )

    validate_release_shards(current, (passages,), (vectors,))
    with pytest.raises(ValueError, match="count"):
        validate_release_shards(current, (), (vectors,))
    with pytest.raises(ValueError, match="unique"):
        validate_release_shards(current, (passages,), (passages,))
    documents_only = ShardManifest.create(kind="documents", artifact=artifact(), row_count=1)
    with pytest.raises(ValueError, match="at least one passage"):
        validate_release_shards(referencing(documents_only, vectors), (documents_only,), (vectors,))
    for changes in (
        {"embedding_space_id": embedding_spec(pooling="cls").embedding_space_id},
        {"dimension": 1024},
        {"vector_dtype": "float16"},
    ):
        incompatible = ShardManifest.create(
            **{**vectors.model_dump(exclude={"shard_id"}), **changes}
        )
        with pytest.raises(ValueError, match="differs from release"):
            validate_release_shards(
                referencing(passages, incompatible), (passages,), (incompatible,)
            )
    missing_row = ShardManifest.create(
        **{**vectors.model_dump(exclude={"shard_id"}), "row_count": 9}
    )
    with pytest.raises(ValueError, match="row count"):
        validate_release_shards(referencing(passages, missing_row), (passages,), (missing_row,))

    changed_mapping = ShardManifest.create(
        **{
            **vectors.model_dump(exclude={"shard_id"}),
            "passage_ids": artifact("embeddings/00000.ids.jsonl", content="different row order"),
        }
    )
    assert changed_mapping.artifact == vectors.artifact
    assert changed_mapping.shard_id != vectors.shard_id
    with pytest.raises(ValueError, match="ordered release references"):
        validate_release_shards(current, (passages,), (changed_mapping,))
    assert referencing(passages, changed_mapping).release_id != current.release_id


def test_model_instances_are_revalidated_at_record_boundaries() -> None:
    invalid = embedding_spec().model_copy(update={"dimension": "768"})
    with pytest.raises(ValidationError):
        QuerySpec(query_id="bad", embedding=invalid, phrases=query().phrases)
    invalid_phrase = query().phrases[0].model_copy(update={"threshold": float("nan")})
    with pytest.raises(ValidationError):
        QuerySpec(query_id="bad", embedding=embedding_spec(), phrases=(invalid_phrase,))
