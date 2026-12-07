"""Query-bound streaming extraction that publishes only selected passage vectors.

Every candidate still undergoes the normal parse/chunk/encode path. Exact cosine
selection runs before durable publication; rejected text and vectors are not
archived. Outcome accounting and immutable receipts retain resumable source
cursors. This deliberately has different retention semantics from dump releases.
"""

from __future__ import annotations

import importlib.metadata
import json
import sqlite3
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field

from wikivector import __version__
from wikivector.campaign import (
    CampaignPlan,
    CampaignShard,
    check_disk,
    choose_shards,
    load_inventory,
    progress,
    query_directory,
    save_json,
    save_record,
    shard_prefix,
    shard_store,
    validate_selection_query,
)
from wikivector.campaign_prefix import _batches, _Snapshot, _snapshot
from wikivector.campaign_queries import PreparedQueryBank
from wikivector.config import resolve_query
from wikivector.contracts import ArtifactRef, CosineScore, QuerySpec, Record, Sha256, SourceRevision
from wikivector.dump_pipeline import (
    DumpEncoder,
    _delta,
    _ledger,
    _lines,
    _optional,
    _Page,
    _preparation_pool,
    _prepared_pages,
    _read,
    _remember,
    _sum_counts,
    _Timing,
)
from wikivector.embedding.input import EmbeddingInputBuilder
from wikivector.filters import matches_filter
from wikivector.identity import canonical_document_id, config_hash, stable_id
from wikivector.parallel import resolve_cpu_workers, resolve_prefetch
from wikivector.pipeline_records import (
    DumpCheckpoint,
    DumpCounts,
    DumpCursor,
    DumpOutcome,
    DumpPipelineConfiguration,
)
from wikivector.protocols import validate_encoder_output
from wikivector.selection.numerics import score_matrix
from wikivector.source.chunk import TraceablePassage, declared_chunking_spec
from wikivector.source.inventory import DumpInventory
from wikivector.source.xml_reader import SourceXmlRef, XmlSource
from wikivector.storage.base import ArtifactConflictError, IntegrityError, publish_file
from wikivector.storage.fs import FilesystemArtifactStore


class StreamConfiguration(Record):
    implementation: Literal[
        "wikivector.selected-stream.v1", "wikivector.screened-selected-stream.v1"
    ] = "wikivector.selected-stream.v1"
    plan_sha256: Sha256
    prepared_id: str
    query_spec_id: str
    pipeline: DumpPipelineConfiguration
    base_configuration: ArtifactRef | None = None
    base_checkpoint: ArtifactRef | None = None
    base_counts: DumpCounts = DumpCounts()
    base_cursor: DumpCursor = DumpCursor()
    screened_corpus: str | None = None
    screened_manifest: ArtifactRef | None = None
    screened_candidates: int | None = Field(default=None, ge=0)
    screened_counts: dict[str, Any] = Field(default_factory=dict)
    screened_source_complete: bool | None = None

    @property
    def configuration_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class StreamSelectedPassage(Record):
    vector_row: int = Field(ge=0)
    traceable_passage: TraceablePassage
    source_revision: SourceRevision
    source_xml: SourceXmlRef
    scores: tuple[CosineScore, ...] = Field(min_length=1)
    matching_phrase_ids: tuple[str, ...] = Field(min_length=1)


class StreamBatchReceipt(Record):
    configuration_sha256: Sha256
    sequence: int = Field(ge=0)
    previous_receipt: ArtifactRef | None
    before: DumpCursor
    after: DumpCursor
    file_done: Literal["complete", "incomplete"] | None
    counts: DumpCounts
    candidate_passages: int = Field(ge=0)
    selected_passages: int = Field(ge=0)
    rejected_passages: int = Field(ge=0)
    outcomes: ArtifactRef
    selected_rows: ArtifactRef
    selected_vectors: ArtifactRef


class StreamCheckpoint(Record):
    configuration_sha256: Sha256
    sequence: int = Field(ge=0)
    receipt: ArtifactRef
    cursor: DumpCursor
    counts: DumpCounts
    selected_passages: int = Field(ge=0)


@dataclass
class _State:
    cursor: DumpCursor
    counts: DumpCounts = field(default_factory=DumpCounts)
    batches: int = 0
    last: ArtifactRef | None = None
    selected: int = 0
    failures: Counter[str] = field(default_factory=Counter)
    last_source_ordinal: int = 0


def stream_directory(
    plan: CampaignPlan,
    prepared: PreparedQueryBank,
    query: QuerySpec,
    *,
    after_committed: bool,
    screened_corpus: Path | None = None,
) -> Path:
    return (
        plan.artifact_root
        / "selected-streams"
        / config_hash(
            {
                "implementation": "wikivector.selected-stream.v1",
                "plan_sha256": plan.plan_sha256,
                "prepared_id": prepared.prepared_id,
                "query": query.model_dump(mode="json"),
                "after_committed": after_committed,
                "screened_corpus": str(screened_corpus.resolve()) if screened_corpus else None,
            }
        )
    )


def _configuration(
    plan: CampaignPlan,
    shard: CampaignShard,
    prepared: PreparedQueryBank,
    query: QuerySpec,
    store: FilesystemArtifactStore,
    *,
    after_committed: bool,
    screened_corpus: Path | None,
) -> StreamConfiguration:
    inventory = DumpInventory.model_validate_json(
        FilesystemArtifactStore(plan.artifact_root).read_bytes(shard.inventory)
    )
    pipeline = DumpPipelineConfiguration(
        package_version=__version__,
        run_name=shard.run_name,
        inventory=inventory,
        read_policy=plan.read_policy,
        parser_spec=plan.parser_spec,
        input_policy=prepared.input_policy,
        tokenizer_spec=prepared.tokenizer_spec,
        chunking_policy=plan.chunking_policy,
        embedding=prepared.embedding,
        options=plan.pipeline_options,
        pyarrow_version=importlib.metadata.version("pyarrow"),
        numpy_version=np.__version__,
    )
    existing = _optional(store, "configuration.json", StreamConfiguration)
    screened_ref: ArtifactRef | None = None
    screened_candidates: int | None = None
    screened_counts: dict[str, Any] = {}
    screened_complete: bool | None = None
    if screened_corpus is not None:
        from wikivector.campaign_screen import get_screened_shard

        screened_ref, screened = get_screened_shard(screened_corpus, shard.shard_id)
        if (
            screened.source_inventory != inventory
            or screened.plan_sha256 != plan.plan_sha256
            or screened.shard_id != shard.shard_id
            or not screened.source_exhausted
            or len(inventory.files) != 1
        ):
            raise IntegrityError(
                "screened shard must be a finished prepass of the pinned source inventory"
            )
        screened_candidates = screened.candidate_count
        screened_counts = screened.counts.model_dump(mode="json")
        screened_complete = screened.source_complete
    base: _Snapshot | None = None
    archive_configuration = (
        shard_store(plan, shard).root / shard_prefix(plan, shard) / "configuration.json"
    )
    if existing is None and screened_corpus is None and archive_configuration.exists():
        if not after_committed:
            raise ValueError(
                "shard already has archive work; use after-committed or select-committed"
            )
        base = _snapshot(plan, shard.shard_id)
        if base.configuration.embedding != prepared.embedding:
            raise IntegrityError("archive base embedding differs from the prepared query bank")
    previous = existing[1] if existing is not None else None
    configuration = StreamConfiguration(
        implementation="wikivector.screened-selected-stream.v1"
        if screened_corpus
        else "wikivector.selected-stream.v1",
        plan_sha256=plan.plan_sha256,
        prepared_id=prepared.prepared_id,
        query_spec_id=query.query_spec_id,
        pipeline=pipeline,
        base_configuration=previous.base_configuration
        if previous
        else base.configuration_ref
        if base
        else None,
        base_checkpoint=previous.base_checkpoint
        if previous
        else base.checkpoint_ref
        if base
        else None,
        base_counts=previous.base_counts
        if previous
        else base.checkpoint.counts
        if base
        else DumpCounts(),
        base_cursor=previous.base_cursor
        if previous
        else base.checkpoint.cursor
        if base
        else DumpCursor(),
        screened_corpus=str(screened_corpus.resolve()) if screened_corpus else None,
        screened_manifest=screened_ref,
        screened_candidates=screened_candidates,
        screened_counts=screened_counts,
        screened_source_complete=screened_complete,
    )
    if previous is not None and previous != configuration:
        raise ArtifactConflictError("selected-stream configuration differs from the pinned run")
    save_record(store, "configuration.json", configuration)
    return configuration


def _replay_base(
    plan: CampaignPlan, shard: CampaignShard, config: StreamConfiguration, connection: Any
) -> None:
    if config.base_checkpoint is None:
        if (
            config.base_configuration is not None
            or config.base_counts != DumpCounts()
            or config.base_cursor != DumpCursor()
        ):
            raise IntegrityError("stream without archive base has nonempty base accounting")
        return
    if config.base_configuration is None:
        raise IntegrityError("archive checkpoint lacks its pinned configuration")
    source = shard_store(plan, shard)
    configuration = _read(source, config.base_configuration, DumpPipelineConfiguration)
    checkpoint = _read(source, config.base_checkpoint, DumpCheckpoint)
    if (
        checkpoint.counts != config.base_counts
        or checkpoint.cursor != config.base_cursor
        or checkpoint.configuration_sha256 != configuration.configuration_sha256
        or configuration.inventory != config.pipeline.inventory
        or configuration.input_policy != config.pipeline.input_policy
        or configuration.chunking_policy != config.pipeline.chunking_policy
        or configuration.parser_spec != config.pipeline.parser_spec
        or configuration.read_policy != config.pipeline.read_policy
        or configuration.options != config.pipeline.options
        or configuration.embedding != config.pipeline.embedding
    ):
        raise IntegrityError("archive base differs from its pinned stream configuration")
    snapshot = _Snapshot(
        shard,
        source,
        shard_prefix(plan, shard),
        config.base_configuration,
        configuration,
        config.base_checkpoint,
        checkpoint,
    )
    for batch in _batches(snapshot):
        for outcome in batch.outcomes:
            _remember(connection, outcome)
    connection.commit()


def _after(before: DumpCursor, counts: DumpCounts, file_done: str | None) -> DumpCursor:
    return (
        DumpCursor(file_index=before.file_index + 1)
        if file_done is not None
        else DumpCursor(
            file_index=before.file_index, next_ordinal=before.next_ordinal + counts.outcomes
        )
    )


def _check_outcomes(
    config: StreamConfiguration,
    receipt: StreamBatchReceipt,
    outcomes: tuple[DumpOutcome, ...],
    *,
    previous_source_ordinal: int = 0,
) -> None:
    if (
        _delta(outcomes, receipt.file_done) != receipt.counts
        or receipt.counts.outcomes > config.pipeline.options.batch_records
        or receipt.candidate_passages != receipt.counts.passages
        or receipt.candidate_passages > config.pipeline.options.batch_passages
        or receipt.selected_passages + receipt.rejected_passages != receipt.candidate_passages
        or receipt.after != _after(receipt.before, receipt.counts, receipt.file_done)
        or receipt.before.file_index >= len(config.pipeline.inventory.files)
    ):
        raise IntegrityError("stream batch counts, bounds or source cursor differ")
    if receipt.file_done is None and not outcomes:
        raise IntegrityError("empty nonterminal stream batch cannot advance the journal")
    source_file = config.pipeline.inventory.files[receipt.before.file_index]
    source = source_file.snapshot
    source_ordinal = previous_source_ordinal
    for offset, outcome in enumerate(outcomes):
        if (
            (
                outcome.ordinal != receipt.before.next_ordinal + offset
                if config.screened_manifest is None
                else outcome.ordinal <= source_ordinal
            )
            or outcome.source_ref.snapshot_id != source.snapshot_id
            or outcome.source_ref.file_sha256 != source.dump.sha256
            or outcome.source_ref.path != source.dump.path
            or outcome.occurrence_id
            != stable_id(
                "source-occurrence",
                {
                    "snapshot_id": source.snapshot_id,
                    "scope": outcome.scope,
                    "ordinal": outcome.ordinal,
                },
            )
        ):
            raise IntegrityError("stream outcome differs from pinned source identity or ordinal")
        source_ordinal = outcome.ordinal
        if outcome.scope == "page" and outcome.source_ref.page_ordinal != outcome.ordinal:
            raise IntegrityError("stream page outcome differs from its XML ordinal")
        if outcome.scope == "stream" and outcome.source_ref.page_ordinal is not None:
            raise IntegrityError("stream failure cannot invent a page occurrence")
        if outcome.revision is not None and (
            outcome.revision.wiki,
            outcome.revision.language,
            outcome.revision.page_id,
            outcome.revision.source_revision_id,
        ) != (
            config.pipeline.inventory.wiki,
            config.pipeline.inventory.language,
            outcome.page_id,
            outcome.source_revision_id,
        ):
            raise IntegrityError("stream outcome revision differs from pinned source identity")
        if outcome.terminal and (offset != len(outcomes) - 1 or receipt.file_done != "incomplete"):
            raise IntegrityError("terminal failure must close an incomplete source file")
    if receipt.file_done == "incomplete" and not any(row.terminal for row in outcomes):
        raise IntegrityError("incomplete source lacks a terminal failure")
    if receipt.file_done == "complete" and any(row.terminal for row in outcomes):
        raise IntegrityError("terminal source failure cannot be complete")
    if (
        receipt.file_done == "complete"
        and config.screened_manifest is None
        and source_file.expected_page_count is not None
        and source_file.expected_page_count
        != receipt.before.next_ordinal - 1 + sum(row.scope == "page" for row in outcomes)
    ):
        raise IntegrityError("completed stream page count differs from pinned expected count")
    if (
        receipt.file_done == "complete"
        and config.screened_manifest is not None
        and config.screened_candidates != receipt.before.next_ordinal - 1 + len(outcomes)
    ):
        raise IntegrityError("screened candidate count differs from the pinned prepass manifest")


def _verify_batch(
    store: FilesystemArtifactStore,
    config: StreamConfiguration,
    receipt: StreamBatchReceipt,
    query: QuerySpec,
    phrase_vectors: npt.NDArray[np.float32],
    *,
    previous_source_ordinal: int = 0,
) -> tuple[tuple[DumpOutcome, ...], tuple[StreamSelectedPassage, ...]]:
    options = config.pipeline.options
    outcomes = tuple(
        _lines(store.verified_path(receipt.outcomes), DumpOutcome, max_rows=options.batch_records)
    )
    _check_outcomes(config, receipt, outcomes, previous_source_ordinal=previous_source_ordinal)
    rows = tuple(
        _lines(
            store.verified_path(receipt.selected_rows),
            StreamSelectedPassage,
            max_rows=options.batch_passages,
        )
    )
    vectors = np.load(
        store.verified_path(receipt.selected_vectors), mmap_mode="r", allow_pickle=False
    )
    validate_encoder_output(
        vectors, specification=config.pipeline.embedding, expected_rows=receipt.selected_passages
    )
    if len(rows) != receipt.selected_passages:
        raise IntegrityError("selected stream row count differs from its receipt")
    outcomes_by_revision = {
        row.revision.revision_id: row
        for row in outcomes
        if row.status == "successful" and row.revision is not None
    }
    selected_per_revision: Counter[str] = Counter()
    categories_by_revision: dict[str, tuple[str, ...]] = {}
    ids: set[str] = set()
    input_policy = config.pipeline.input_policy
    chunking = declared_chunking_spec(
        config.pipeline.chunking_policy, input_policy, config.pipeline.tokenizer_spec
    )
    for start in range(0, len(rows), 256):
        scores = score_matrix(vectors[start : start + 256], phrase_vectors)
        for offset, item in enumerate(rows[start : start + 256]):
            index = start + offset
            passage = item.traceable_passage.passage
            rendered = item.traceable_passage.embedding_input
            outcome = outcomes_by_revision.get(item.source_revision.revision_id)
            matches = tuple(
                phrase.phrase_id
                for phrase, score in zip(query.phrases, scores[offset], strict=True)
                if phrase.threshold is not None and score >= phrase.threshold
            )
            if (
                item.vector_row != index
                or passage.passage_id in ids
                or outcome is None
                or outcome.revision != item.source_revision
                or outcome.source_ref != item.source_xml
                or passage.revision_id != item.source_revision.revision_id
                or passage.document_id != item.source_revision.document_id
                or passage.canonical_document_id
                != canonical_document_id(
                    item.source_revision.revision_id, config.pipeline.parser_spec.parser_spec_id
                )
                or passage.chunking_spec_id != chunking.chunking_spec_id
                or (passage.title, passage.language, passage.namespace, passage.is_redirect)
                != (
                    item.source_revision.title,
                    item.source_revision.language,
                    item.source_revision.namespace,
                    item.source_revision.is_redirect,
                )
                or rendered.input_spec_id != input_policy.specification.input_spec_id
                or rendered.policy_id != input_policy.policy_id
                or rendered.tokenizer_spec != config.pipeline.tokenizer_spec
                or rendered.text != input_policy.passage_prefix + rendered.metadata + passage.text
                or rendered.token_count > input_policy.max_tokens
                or rendered.metadata_tokens > input_policy.metadata_max_tokens
                or rendered.content_tokens > config.pipeline.chunking_policy.target_tokens
                or item.traceable_passage.overlap_with_previous_tokens
                > config.pipeline.chunking_policy.overlap_tokens
                or item.traceable_passage.source_url != item.source_revision.source_url
                or tuple(float(value) for value in scores[offset]) != item.scores
                or matches != item.matching_phrase_ids
                or not matches
                or not matches_filter(query.filters, passage.filter_metadata())
            ):
                raise IntegrityError(
                    "selected stream row differs from its source/vector/query binding"
                )
            ids.add(passage.passage_id)
            if (
                categories_by_revision.setdefault(passage.revision_id, passage.categories)
                != passage.categories
            ):
                raise IntegrityError(
                    "selected passages disagree about their source document categories"
                )
            selected_per_revision[item.source_revision.revision_id] += 1
    if any(selected_per_revision[key] > row.passages for key, row in outcomes_by_revision.items()):
        raise IntegrityError("selected source counts exceed accepted candidate counts")
    return outcomes, rows


def _checkpoint(store: FilesystemArtifactStore, config: StreamConfiguration, state: _State) -> None:
    assert state.last is not None
    save_record(
        store,
        f"checkpoints/{state.batches - 1:012d}.json",
        StreamCheckpoint(
            configuration_sha256=config.configuration_sha256,
            sequence=state.batches - 1,
            receipt=state.last,
            cursor=state.cursor,
            counts=state.counts,
            selected_passages=state.selected,
        ),
    )


def _advance(
    state: _State,
    reference: ArtifactRef,
    receipt: StreamBatchReceipt,
    outcomes: tuple[DumpOutcome, ...],
) -> None:
    state.cursor = receipt.after
    state.counts = _sum_counts(state.counts, receipt.counts)
    state.selected += receipt.selected_passages
    state.batches += 1
    state.last = reference
    if outcomes:
        state.last_source_ordinal = outcomes[-1].ordinal
    state.failures.update(str(row.reason) for row in outcomes if row.status == "failed")


def _append_corpus(
    handle: Any,
    rows: tuple[StreamSelectedPassage, ...],
    reference: ArtifactRef,
    receipt: StreamBatchReceipt,
) -> None:
    for row in rows:
        handle.write(
            json.dumps(
                {
                    "selected_passage": row.model_dump(mode="json"),
                    "vectors": receipt.selected_vectors.model_dump(mode="json"),
                    "batch_receipt": reference.model_dump(mode="json"),
                },
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def _publish_batch(
    plan: CampaignPlan,
    store: FilesystemArtifactStore,
    config: StreamConfiguration,
    state: _State,
    outcomes: list[DumpOutcome],
    passages: list[TraceablePassage],
    query: QuerySpec,
    phrase_vectors: npt.NDArray[np.float32],
    encoder: DumpEncoder | None,
    *,
    file_done: Literal["complete", "incomplete"] | None,
    fault_hook: Callable[[str, int], None] | None,
) -> tuple[ArtifactRef, StreamBatchReceipt, dict[str, float]]:
    selected: list[StreamSelectedPassage] = []
    retained_vectors: list[npt.NDArray[np.float32]] = []
    encoding_seconds = selection_seconds = 0.0
    outcomes_by_revision = {
        row.revision.revision_id: row
        for row in outcomes
        if row.status == "successful" and row.revision is not None
    }
    for start in range(0, len(passages), plan.encode_batch_rows):
        assert encoder is not None
        batch = passages[start : start + plan.encode_batch_rows]
        encoded_started = time.monotonic()
        vectors = encoder.encode_prepared([row.embedding_input for row in batch])
        validate_encoder_output(
            vectors, specification=config.pipeline.embedding, expected_rows=len(batch)
        )
        encoding_seconds += time.monotonic() - encoded_started
        selection_started = time.monotonic()
        scores = score_matrix(cast(npt.NDArray[np.float32], vectors), phrase_vectors)
        for index, traceable in enumerate(batch):
            matches = tuple(
                phrase.phrase_id
                for phrase, score in zip(query.phrases, scores[index], strict=True)
                if phrase.threshold is not None and score >= phrase.threshold
            )
            if not matches or not matches_filter(
                query.filters, traceable.passage.filter_metadata()
            ):
                continue
            outcome = outcomes_by_revision[traceable.passage.revision_id]
            assert outcome.revision is not None
            selected.append(
                StreamSelectedPassage(
                    vector_row=len(selected),
                    traceable_passage=traceable,
                    source_revision=outcome.revision,
                    source_xml=outcome.source_ref,
                    scores=tuple(float(value) for value in scores[index]),
                    matching_phrase_ids=matches,
                )
            )
            retained_vectors.append(np.array(vectors[index], dtype=np.float32, copy=True))
        selection_seconds += time.monotonic() - selection_started
    publication_started = time.monotonic()
    counts = _delta(outcomes, file_done)
    with tempfile.TemporaryDirectory(prefix="selected-batch-", dir=plan.state_root) as temporary:
        root = Path(temporary)
        for name, records in (("outcomes.jsonl", outcomes), ("selected.jsonl", selected)):
            with (root / name).open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(record.model_dump_json() + "\n")
        output_vectors = (
            np.stack(retained_vectors)
            if retained_vectors
            else np.empty((0, config.pipeline.embedding.dimension), dtype=np.float32)
        )
        np.save(root / "selected.npy", output_vectors.astype("<f4", copy=False), allow_pickle=False)
        check_disk(plan, publication_bytes=sum(path.stat().st_size for path in root.iterdir()))
        outcome_ref = publish_file(
            store, root / "outcomes.jsonl", media_type="application/x-ndjson"
        )
        rows_ref = publish_file(store, root / "selected.jsonl", media_type="application/x-ndjson")
        vector_ref = publish_file(store, root / "selected.npy", media_type="application/x-npy")
    if fault_hook is not None:
        fault_hook("after_selected_payloads", state.batches)
    receipt = StreamBatchReceipt(
        configuration_sha256=config.configuration_sha256,
        sequence=state.batches,
        previous_receipt=state.last,
        before=state.cursor,
        after=_after(state.cursor, counts, file_done),
        file_done=file_done,
        counts=counts,
        candidate_passages=len(passages),
        selected_passages=len(selected),
        rejected_passages=len(passages) - len(selected),
        outcomes=outcome_ref,
        selected_rows=rows_ref,
        selected_vectors=vector_ref,
    )
    reference = save_record(store, f"receipts/{state.batches:012d}.json", receipt)
    if fault_hook is not None:
        fault_hook("after_batch_receipt", state.batches)
    return (
        reference,
        receipt,
        {
            "encoding_seconds": encoding_seconds,
            "selection_seconds": selection_seconds,
            "publication_seconds": time.monotonic() - publication_started,
        },
    )


def _run_shard(
    plan: CampaignPlan,
    shard: CampaignShard,
    prepared: PreparedQueryBank,
    phrase_vectors: npt.NDArray[np.float32],
    query: QuerySpec,
    root: Path,
    encoder_factory: Callable[[], tuple[EmbeddingInputBuilder, DumpEncoder]],
    *,
    after_committed: bool,
    screened_corpus: Path | None,
    max_batches: int | None,
    workers: int,
    prefetch: int,
    fault_hook: Callable[[str, int], None] | None,
) -> dict[str, Any]:
    store = FilesystemArtifactStore(root / "shards" / shard.shard_id)
    config = _configuration(
        plan,
        shard,
        prepared,
        query,
        store,
        after_committed=after_committed,
        screened_corpus=screened_corpus,
    )
    state = _State(cursor=config.base_cursor)
    plan.state_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (
        _ledger(plan.state_root / "selected-streams", str(store.root)) as connection,
        tempfile.TemporaryDirectory(prefix="stream-corpus-", dir=plan.state_root) as temporary,
    ):
        _replay_base(plan, shard, config, connection)
        corpus_path = Path(temporary) / "selected-passages.jsonl"
        with corpus_path.open("w", encoding="utf-8") as corpus:
            while (
                saved := _optional(store, f"receipts/{state.batches:012d}.json", StreamBatchReceipt)
            ) is not None:
                reference, receipt = saved
                if (
                    receipt.configuration_sha256 != config.configuration_sha256
                    or receipt.sequence != state.batches
                    or receipt.previous_receipt != state.last
                    or receipt.before != state.cursor
                ):
                    raise IntegrityError("stream receipt sequence/configuration/cursor differs")
                outcomes, selected = _verify_batch(
                    store,
                    config,
                    receipt,
                    query,
                    phrase_vectors,
                    previous_source_ordinal=state.last_source_ordinal,
                )
                for outcome in outcomes:
                    _remember(connection, outcome)
                # Re-establish receipt durability before repairing a checkpoint
                # after a crash between link publication and directory fsync.
                save_record(store, reference.path, receipt)
                _advance(state, reference, receipt, outcomes)
                _checkpoint(store, config, state)
                _append_corpus(corpus, selected, reference, receipt)
            if (
                _optional(store, f"checkpoints/{state.batches:012d}.json", StreamCheckpoint)
                is not None
            ):
                raise IntegrityError("stream checkpoint exists without its accepted batch")
            connection.commit()
            initial_batches = state.batches
            if config.screened_candidates == 0 and state.cursor.file_index == 0:
                # A complete screen can admit no articles. Publish its empty,
                # accounted selection without loading a tokenizer or encoder.
                reference, receipt, _ = _publish_batch(
                    plan,
                    store,
                    config,
                    state,
                    [],
                    [],
                    query,
                    phrase_vectors,
                    None,
                    file_done="complete",
                    fault_hook=fault_hook,
                )
                outcomes, selected = _verify_batch(store, config, receipt, query, phrase_vectors)
                _advance(state, reference, receipt, outcomes)
                _checkpoint(store, config, state)
                _append_corpus(corpus, selected, reference, receipt)
            if state.cursor.file_index < len(config.pipeline.inventory.files):
                check_disk(plan)
                builder, encoder = encoder_factory()
                if (
                    encoder.specification != prepared.embedding
                    or builder.policy != prepared.input_policy
                    or builder.tokenizer_spec != prepared.tokenizer_spec
                ):
                    raise IntegrityError(
                        "stream encoder differs from the pinned query embedding space"
                    )
                timing = _Timing()
                reader = XmlSource(
                    plan.source_root,
                    wiki=plan.wiki,
                    language=plan.language,
                    base_url=plan.base_url,
                    policy=plan.read_policy,
                )
                pool_context = (
                    _preparation_pool(builder, config.pipeline, workers)
                    if workers > 1
                    else nullcontext(None)
                )
                with pool_context as pool:
                    while state.cursor.file_index < len(config.pipeline.inventory.files) and (
                        max_batches is None or state.batches - initial_batches < max_batches
                    ):
                        file_index = state.cursor.file_index
                        if screened_corpus is None:
                            stream = reader.iter_outcomes(
                                config.pipeline.inventory.files[file_index]
                            )
                        else:
                            from wikivector.campaign_screen import iter_screened_outcomes

                            stream = iter_screened_outcomes(screened_corpus, shard.shard_id)
                        prepared_pages: Iterator[_Page] | None = None
                        pending: _Page | None = None
                        try:
                            for _ in range(state.cursor.next_ordinal - 1):
                                try:
                                    next(stream)
                                except StopIteration as error:
                                    raise IntegrityError(
                                        "source ended before the stream resume cursor"
                                    ) from error
                            prepared_pages = _prepared_pages(
                                stream,
                                connection=connection,
                                builder=builder,
                                configuration=config.pipeline,
                                timing=timing,
                                pool=pool,
                                prefetch=prefetch,
                            )
                            while state.cursor.file_index == file_index and (
                                max_batches is None or state.batches - initial_batches < max_batches
                            ):
                                check_disk(plan)
                                batch_started = time.monotonic()
                                cpu_before = timing.prepared_cpu_seconds
                                outcomes_list: list[DumpOutcome] = []
                                passages: list[TraceablePassage] = []
                                source_bytes = artifact_bytes = 0
                                file_done: Literal["complete", "incomplete"] | None = None
                                while len(outcomes_list) < plan.batch_records:
                                    try:
                                        page = (
                                            pending if pending is not None else next(prepared_pages)
                                        )
                                        pending = None
                                    except StopIteration:
                                        file_done = "complete"
                                        break
                                    previous_ordinal = (
                                        outcomes_list[-1].ordinal
                                        if outcomes_list
                                        else state.last_source_ordinal
                                    )
                                    if (
                                        page.outcome.ordinal
                                        != state.cursor.next_ordinal + len(outcomes_list)
                                        if screened_corpus is None
                                        else page.outcome.ordinal <= previous_ordinal
                                    ):
                                        raise IntegrityError(
                                            "prepared source ordinal is discontinuous"
                                        )
                                    if page.artifact_bytes > plan.batch_artifact_bytes:
                                        values = page.outcome.model_dump()
                                        values.update(
                                            status="failed",
                                            reason="staging_artifact_limit",
                                            message="One source outcome exceeds stream staging limits",
                                            revision=None,
                                            duplicate_of=None,
                                            passages=0,
                                            title=(page.outcome.title or "")[:256],
                                            title_truncated=True,
                                        )
                                        page = _Page(DumpOutcome.model_validate(values))
                                    if outcomes_list and (
                                        source_bytes + len(page.source) > plan.batch_source_bytes
                                        or artifact_bytes + page.artifact_bytes
                                        > plan.batch_artifact_bytes
                                        or len(passages) + len(page.passages) > plan.batch_passages
                                    ):
                                        pending = page
                                        break
                                    outcomes_list.append(page.outcome)
                                    passages.extend(
                                        TraceablePassage.model_validate_json(raw)
                                        for raw in page.passages
                                    )
                                    source_bytes += len(page.source)
                                    artifact_bytes += page.artifact_bytes
                                    _remember(connection, page.outcome)
                                    if page.outcome.terminal:
                                        file_done = "incomplete"
                                        break
                                preparation_seconds = time.monotonic() - batch_started
                                reference, receipt, batch_timing = _publish_batch(
                                    plan,
                                    store,
                                    config,
                                    state,
                                    outcomes_list,
                                    passages,
                                    query,
                                    phrase_vectors,
                                    encoder,
                                    file_done=file_done,
                                    fault_hook=fault_hook,
                                )
                                acceptance_started = time.monotonic()
                                checked_outcomes, selected = _verify_batch(
                                    store,
                                    config,
                                    receipt,
                                    query,
                                    phrase_vectors,
                                    previous_source_ordinal=state.last_source_ordinal,
                                )
                                _advance(state, reference, receipt, checked_outcomes)
                                connection.commit()
                                _checkpoint(store, config, state)
                                _append_corpus(corpus, selected, reference, receipt)
                                publication_acceptance_seconds = (
                                    batch_timing["publication_seconds"]
                                    + time.monotonic()
                                    - acceptance_started
                                )
                                progress(
                                    "stream_batch_committed",
                                    shard=shard.shard_id,
                                    sequence=receipt.sequence,
                                    pages=state.counts.pages,
                                    candidates=state.counts.passages,
                                    selected=state.selected,
                                    rejected=state.counts.passages - state.selected,
                                    failed=state.counts.failed,
                                    cpu_workers=workers,
                                    batch_candidate_passages=receipt.candidate_passages,
                                    batch_selected_passages=receipt.selected_passages,
                                    prepare_seconds=preparation_seconds,
                                    prepared_cpu_seconds=timing.prepared_cpu_seconds - cpu_before,
                                    encoding_seconds=batch_timing["encoding_seconds"],
                                    selection_seconds=batch_timing["selection_seconds"],
                                    publication_acceptance_seconds=publication_acceptance_seconds,
                                    batch_seconds=time.monotonic() - batch_started,
                                    elapsed_seconds=time.monotonic() - started,
                                )
                        finally:
                            if isinstance(prepared_pages, Generator):
                                prepared_pages.close()
                            if isinstance(stream, Generator):
                                stream.close()
        snapshot_id = config_hash(
            {
                "configuration": config.configuration_sha256,
                "head": state.last.model_dump(mode="json") if state.last else None,
            }
        )
        check_disk(plan, publication_bytes=corpus_path.stat().st_size)
        corpus_ref = publish_file(
            store,
            corpus_path,
            path=f"snapshots/{snapshot_id}/selected-passages.jsonl",
            media_type="application/x-ndjson",
        )
    source_exhausted = state.cursor.file_index == len(config.pipeline.inventory.files)
    scope_complete = (
        source_exhausted
        and config.base_checkpoint is None
        and not state.counts.failed
        and not state.counts.incomplete_files
        and config.screened_source_complete is not False
    )
    summary = {
        "mode": "screened-selected-only-stream" if screened_corpus else "selected-only-stream",
        "configuration_sha256": config.configuration_sha256,
        "query_spec_id": query.query_spec_id,
        "prepared_id": prepared.prepared_id,
        "shard_id": shard.shard_id,
        "source_exhausted": source_exhausted,
        "source_complete_without_failures": source_exhausted
        and not state.counts.failed
        and not config.base_counts.failed
        and not state.counts.incomplete_files
        and not config.base_counts.incomplete_files
        and config.screened_source_complete is not False,
        "selection_complete_for_original_shard": scope_complete and screened_corpus is None,
        "selection_complete_for_configured_scope": scope_complete,
        "screened_corpus": config.screened_corpus,
        "screened_manifest": config.screened_manifest.model_dump(mode="json")
        if config.screened_manifest
        else None,
        "screening_counts": config.screened_counts,
        "screening_source_complete": config.screened_source_complete,
        "counts_scope": "screened-candidates"
        if screened_corpus
        else "source-outcomes-after-base"
        if config.base_checkpoint
        else "source-outcomes",
        "cursor_kind": "screened-candidate-index" if screened_corpus else "source-outcome-ordinal",
        "last_original_source_ordinal": state.last_source_ordinal,
        "base_archive_checkpoint": config.base_checkpoint.model_dump(mode="json")
        if config.base_checkpoint
        else None,
        "base_archive_counts": config.base_counts.model_dump(mode="json"),
        "base_selection_included": False,
        "counts": state.counts.model_dump(mode="json"),
        "candidate_passages": state.counts.passages,
        "selected_passages": state.selected,
        "selected_passages_counting": "source occurrences in this stream",
        "rejected_passages": state.counts.passages - state.selected,
        "failure_reason_counts": dict(sorted(state.failures.items())),
        "batches": state.batches,
        "head_receipt": state.last.model_dump(mode="json") if state.last else None,
        "cursor": state.cursor.model_dump(mode="json"),
        "corpus": corpus_ref.model_dump(mode="json"),
        "retention": "selected text, traceability, vectors and scores; rejected candidate text/vectors are not retained",
    }
    manifest_ref = save_json(store, f"snapshots/{snapshot_id}/manifest.json", summary)
    save_json(
        store,
        f"snapshots/{snapshot_id}/completion.json",
        {"manifest": manifest_ref.model_dump(mode="json")},
    )
    return {
        **summary,
        "output": str(store.root),
        "manifest": manifest_ref.model_dump(mode="json"),
        "new_batches": state.batches - initial_batches,
        "elapsed_seconds": time.monotonic() - started,
    }


def _audit_stream_sources(plan: CampaignPlan, results: list[dict[str, Any]]) -> dict[str, int]:
    """Check cross-shard source identity using only retained outcome metadata."""
    with tempfile.TemporaryDirectory(
        prefix="stream-source-audit-", dir=plan.state_root
    ) as temporary:
        with sqlite3.connect(Path(temporary) / "identities.sqlite") as connection:
            connection.execute(
                "CREATE TABLE revisions (document TEXT PRIMARY KEY, revision TEXT, content TEXT)"
            )
            connection.execute(
                "CREATE TABLE native_revisions (wiki TEXT, revision INTEGER, document TEXT, PRIMARY KEY (wiki, revision))"
            )
            connection.execute(
                "CREATE TABLE selected_passages (id TEXT PRIMARY KEY, content_sha256 TEXT)"
            )
            occurrences = duplicates = 0
            for result in results:
                store = FilesystemArtifactStore(result["output"])
                previous: ArtifactRef | None = None
                progress("stream_audit_source_identities", shard=result["shard_id"])
                for sequence in range(result["batches"]):
                    saved = _optional(store, f"receipts/{sequence:012d}.json", StreamBatchReceipt)
                    if saved is None:
                        raise IntegrityError("source audit encountered a missing stream receipt")
                    reference, receipt = saved
                    if (
                        receipt.sequence != sequence
                        or receipt.previous_receipt != previous
                        or receipt.configuration_sha256 != result["configuration_sha256"]
                    ):
                        raise IntegrityError("source audit encountered a mismatched stream receipt")
                    for outcome in _lines(
                        store.verified_path(receipt.outcomes),
                        DumpOutcome,
                        max_rows=plan.batch_records,
                    ):
                        revision = outcome.revision
                        if outcome.status != "successful" or revision is None:
                            continue
                        occurrences += 1
                        native = connection.execute(
                            "SELECT document FROM native_revisions WHERE wiki=? AND revision=?",
                            (revision.wiki, revision.source_revision_id),
                        ).fetchone()
                        if native is not None and native[0] != revision.document_id:
                            raise IntegrityError(
                                "conflicting native source revision IDs across selected streams"
                            )
                        connection.execute(
                            "INSERT OR IGNORE INTO native_revisions VALUES (?, ?, ?)",
                            (revision.wiki, revision.source_revision_id, revision.document_id),
                        )
                        prior = connection.execute(
                            "SELECT revision, content FROM revisions WHERE document=?",
                            (revision.document_id,),
                        ).fetchone()
                        value = (revision.revision_id, revision.content_sha256)
                        if prior is not None:
                            if prior != value:
                                raise IntegrityError(
                                    "conflicting current source revisions across selected streams"
                                )
                            duplicates += 1
                        else:
                            connection.execute(
                                "INSERT INTO revisions VALUES (?, ?, ?)",
                                (revision.document_id, *value),
                            )
                    previous = reference
                    for selected in _lines(
                        store.verified_path(receipt.selected_rows),
                        StreamSelectedPassage,
                        max_rows=plan.batch_passages,
                    ):
                        passage = selected.traceable_passage.passage
                        content_sha256 = config_hash(
                            {
                                "passage": passage.model_dump(mode="json"),
                                "scores": list(selected.scores),
                                "matching_phrase_ids": list(selected.matching_phrase_ids),
                            }
                        )
                        prior_passage = connection.execute(
                            "SELECT content_sha256 FROM selected_passages WHERE id=?",
                            (passage.passage_id,),
                        ).fetchone()
                        if prior_passage is not None and prior_passage[0] != content_sha256:
                            raise IntegrityError(
                                "same selected passage ID has conflicting metadata or scores across streams"
                            )
                        connection.execute(
                            "INSERT OR IGNORE INTO selected_passages VALUES (?, ?)",
                            (passage.passage_id, content_sha256),
                        )
                if previous is None or previous.model_dump(mode="json") != result["head_receipt"]:
                    raise IntegrityError("source audit stream head differs from its snapshot")
                connection.commit()
            unique_selected = int(
                connection.execute("SELECT COUNT(*) FROM selected_passages").fetchone()[0]
            )
    return {
        "source_occurrences": occurrences,
        "unique_documents": occurrences - duplicates,
        "duplicate_source_occurrences": duplicates,
        "unique_selected_passages": unique_selected,
    }


def run_stream_campaign(
    plan: CampaignPlan,
    prepared: PreparedQueryBank,
    vectors: npt.NDArray[np.float32],
    query: QuerySpec,
    *,
    encoder_factory: Callable[[], tuple[EmbeddingInputBuilder, DumpEncoder]],
    shard_id: str | None = None,
    max_batches: int | None = None,
    max_shards: int | None = None,
    cpu_workers: int | str = 1,
    cpu_prefetch: int | None = None,
    after_committed: bool = False,
    screened_corpus: Path | None = None,
    fault_hook: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Run bounded exact selection before durable publication on selected shards.

    after_committed pins and skips an existing archive checkpoint. Its selected
    prefix is deliberately not claimed as part of this new stream's output.
    """
    for name, value in (("max-batches", max_batches), ("max-shards", max_shards)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if type(after_committed) is not bool:
        raise ValueError("after-committed must be a boolean")
    if screened_corpus is not None:
        if after_committed:
            raise ValueError("screened-corpus and after-committed cannot be combined")
        screened_corpus = screened_corpus.resolve()
    workers = resolve_cpu_workers(cpu_workers)
    prefetch = resolve_prefetch(workers, cpu_prefetch)
    validate_selection_query(plan, prepared, vectors, query)
    if prepared.input_policy != plan.input_policy or any(
        phrase.threshold is None for phrase in query.phrases
    ):
        raise ValueError(
            "selected streaming requires matching input policy and explicit phrase thresholds"
        )
    resolve_query(query, corpus_embedding=prepared.embedding, encoder_embedding=prepared.embedding)
    inventory = load_inventory(plan)
    shards = choose_shards(inventory, shard_id)
    skipped: list[str] = []
    if not after_committed and screened_corpus is None:
        archived = tuple(
            shard
            for shard in shards
            if (
                shard_store(plan, shard).root / shard_prefix(plan, shard) / "configuration.json"
            ).exists()
        )
        if archived and shard_id is not None:
            raise ValueError(
                "selected shard already has archive work; use --after-committed to continue after its checkpoint"
            )
        skipped = [shard.shard_id for shard in archived]
        shards = tuple(shard for shard in shards if shard.shard_id not in skipped)
    if max_shards is not None:
        shards = shards[:max_shards]
    root = stream_directory(
        plan, prepared, query, after_committed=after_committed, screened_corpus=screened_corpus
    )
    root_store = FilesystemArtifactStore(root)
    save_record(root_store, "query.json", query)
    save_record(root_store, "prepared-query.json", prepared)
    query_store = FilesystemArtifactStore(query_directory(plan))
    for reference in (prepared.bank, prepared.vectors, prepared.vector_ids):
        publish_file(
            root_store,
            query_store.verified_path(reference),
            path=reference.path,
            media_type=reference.media_type,
        )
    encoder_pair: tuple[EmbeddingInputBuilder, DumpEncoder] | None = None

    def shared_encoder() -> tuple[EmbeddingInputBuilder, DumpEncoder]:
        nonlocal encoder_pair
        if encoder_pair is None:
            encoder_pair = encoder_factory()
        return encoder_pair

    results: list[dict[str, Any]] = []
    for shard in shards:
        result = _run_shard(
            plan,
            shard,
            prepared,
            vectors,
            query,
            root,
            shared_encoder,
            after_committed=after_committed,
            screened_corpus=screened_corpus,
            max_batches=max_batches,
            workers=workers,
            prefetch=prefetch,
            fault_hook=fault_hook,
        )
        results.append(result)
        if not result["source_exhausted"]:
            break
    covered = {row["shard_id"] for row in results if row["selection_complete_for_configured_scope"]}
    complete = len(covered) == len(inventory.shards)
    source_audit = _audit_stream_sources(plan, results) if complete else None
    summary = {
        "mode": "screened-selected-only-stream" if screened_corpus else "selected-only-stream",
        "screened_corpus": str(screened_corpus) if screened_corpus else None,
        "campaign": plan.campaign_name,
        "output": str(root),
        "cpu_workers": workers,
        "cpu_prefetch": prefetch,
        "query_spec_id": query.query_spec_id,
        "prepared_id": prepared.prepared_id,
        "campaign_complete": complete,
        "source_audit": source_audit,
        "skipped_archived_shards": skipped,
        "shards": results,
        "candidate_passages": sum(row["candidate_passages"] for row in results),
        "selected_passages": sum(row["selected_passages"] for row in results),
        "selected_passages_counting": "source occurrences; source_audit.unique_selected_passages deduplicates passage IDs when the complete campaign is audited",
        "rejected_passages": sum(row["rejected_passages"] for row in results),
    }
    # The run index links immutable shard snapshots; timing stays in the CLI
    # response and never changes the identity of an otherwise identical result.
    index = {
        key: value
        for key, value in summary.items()
        if key not in {"output", "shards", "cpu_workers", "cpu_prefetch"}
    }
    index["shards"] = [
        {"shard_id": row["shard_id"], "manifest": row["manifest"]} for row in results
    ]
    index_ref = save_json(root_store, f"runs/{config_hash(index)}.json", index)
    return {**summary, "run_manifest": index_ref.model_dump(mode="json")}
