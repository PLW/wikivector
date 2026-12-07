"""Sequential XML ingestion with bounded staging and durable replayable receipts.

Only immutable accepted batch receipts advance the source cursor. A prepared
receipt preserves parse/chunk outputs, and an encoded receipt preserves vectors,
so recovery can finish publication without repeating acknowledged computation.
The SQLite index lives on instance scratch and is reconstructed from the journal.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import signal
import sqlite3
import tempfile
import time
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from multiprocessing.pool import ApplyResult, Pool
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from wikivector import __version__
from wikivector.contracts import (
    ArtifactRef,
    EmbeddingSpec,
    ParserSpec,
    Record,
    SourceRevision,
    StageReceipt,
)
from wikivector.embedding.input import EmbeddingInputBuilder, RenderedInput
from wikivector.identity import canonical_json, stable_id
from wikivector.parallel import (
    resolve_cpu_workers,
    resolve_prefetch,
    spawn_cpu_pool,
    wait_for_pool_task,
)
from wikivector.pipeline import AuditCount, PassageBuildReceipt
from wikivector.pipeline_records import (
    DumpArtifactBinding,
    DumpBatchReceipt,
    DumpCheckpoint,
    DumpCounts,
    DumpCursor,
    DumpOutcome,
    DumpPipelineConfiguration,
    DumpPipelineOptions,
    DumpPipelineResult,
    DumpRunManifest,
    DumpRunReport,
    DumpRunVerification,
    EncodedDumpBatch,
    PreparedDumpBatch,
)
from wikivector.protocols import VectorBatch, validate_encoder_output
from wikivector.resources import runtime_limits
from wikivector.source.chunk import (
    ChunkingPolicy,
    TraceablePassage,
    chunk_document,
    effective_chunking_spec,
)
from wikivector.source.fixtures import snapshot_for_jsonl
from wikivector.source.inventory import DumpInventory, verify_inventory
from wikivector.source.parse import default_parser_spec, parse_source
from wikivector.source.records import ParsedDocument
from wikivector.source.xml_reader import XmlReadPolicy, XmlSource, XmlSourceOutcome
from wikivector.storage.base import (
    ArtifactConflictError,
    IntegrityError,
    check_no_symlink_components,
    open_regular,
    publish_bytes,
    publish_file,
    ref_for_file,
)
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import VectorRowIds, publish_passage_run
from wikivector.storage.manifests import (
    ReleaseReader,
    StorageRelease,
    publish_stage,
    record_bytes,
    validate_build_counts,
)

MAX_JOURNAL_BYTES = 16 * 1024**2
MAX_BUILD_LINE_BYTES = 16 * 1024**2
FaultHook = Callable[[str, int], None]


class DumpEncoder(Protocol):
    @property
    def specification(self) -> EmbeddingSpec: ...

    def encode_prepared(self, inputs: Sequence[RenderedInput], /) -> VectorBatch: ...


@dataclass(frozen=True, slots=True)
class DumpBatchProgress:
    """A bounded notification for newly accepted, checkpointed work.

    References and counters are immutable snapshots; no passage bodies or
    vectors are retained. Recovery does not replay notifications for receipts
    already accepted by an earlier invocation.
    """

    sequence: int
    receipt: ArtifactRef
    release: ArtifactRef | None
    cursor: DumpCursor
    counts: DumpCounts
    newly_committed_batches: int
    preparation_workers: int = 1
    stage_seconds: dict[str, float] = field(default_factory=dict)
    prepared_cpu_seconds: float = 0.0


@dataclass
class _Progress:
    cursor: DumpCursor = field(default_factory=DumpCursor)
    counts: DumpCounts = field(default_factory=DumpCounts)
    batches: int = 0
    last: ArtifactRef | None = None
    releases: int = 0


@dataclass
class _Timing:
    recovery: float = 0.0
    parse_chunk: float = 0.0
    encoding: float = 0.0
    publication: float = 0.0
    preparing: float = 0.0
    acceptance: float = 0.0
    preparation_workers: int = 1
    prepared_cpu_seconds: float = 0.0
    new_batches: int = 0
    encoded_rows: int = 0
    source_high_water: int = 0
    artifact_high_water: int = 0
    records_high_water: int = 0
    passages_high_water: int = 0

    def report(self, started: float) -> DumpRunReport:
        return DumpRunReport(
            elapsed_seconds=time.monotonic() - started,
            recovery_seconds=self.recovery,
            parse_chunk_seconds=self.parse_chunk,
            encoding_seconds=self.encoding,
            publication_seconds=self.publication,
            newly_committed_batches=self.new_batches,
            encoded_rows=self.encoded_rows,
            staged_source_high_water_bytes=self.source_high_water,
            staged_artifact_high_water_bytes=self.artifact_high_water,
            staged_records_high_water=self.records_high_water,
            staged_passages_high_water=self.passages_high_water,
        )


def _prefix(run_name: str, namespace: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_name) is None:
        raise ValueError("run_name must be 1-96 letters, digits, dots, underscores or hyphens")
    if namespace not in {"dev", "prod"}:
        raise ValueError("namespace must be dev or prod")
    return f"namespaces/{namespace}/dump-runs/{run_name}"


def _key(prefix: str, kind: str, sequence: int) -> str:
    return f"{prefix}/{kind}/{sequence:012d}.json"


def _parse[T: Record](raw: bytes, schema: type[T]) -> T:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise IntegrityError("duplicate JSON field in dump journal")
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise IntegrityError(f"nonfinite JSON value in dump journal: {value}")

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    return schema.model_validate_json(canonical_json(value))


def _read[T: Record](store: FilesystemArtifactStore, reference: ArtifactRef, schema: type[T]) -> T:
    return _parse(
        store.read_bytes(reference, max_bytes=runtime_limits().artifact_json_bytes), schema
    )


def _optional[T: Record](
    store: FilesystemArtifactStore, key: str, schema: type[T]
) -> tuple[ArtifactRef, T] | None:
    try:
        raw = store.read_key(key, max_bytes=runtime_limits().artifact_json_bytes)
    except FileNotFoundError:
        return None
    reference = ArtifactRef(
        path=key,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        media_type="application/json",
    )
    return reference, _parse(raw, schema)


def _save(store: FilesystemArtifactStore, key: str, record: Record) -> ArtifactRef:
    return publish_bytes(store, record_bytes(record), path=key)


def _sum_counts(first: DumpCounts, second: DumpCounts) -> DumpCounts:
    return DumpCounts.model_validate(
        {
            key: int(getattr(first, key)) + int(getattr(second, key))
            for key in DumpCounts.model_fields
            if key != "schema_version"
        }
    )


def _delta(outcomes: Sequence[DumpOutcome], file_done: str | None = None) -> DumpCounts:
    return DumpCounts(
        successful=sum(row.status == "successful" for row in outcomes),
        excluded=sum(row.status == "excluded" for row in outcomes),
        failed=sum(row.status == "failed" for row in outcomes),
        pages=sum(row.scope == "page" for row in outcomes),
        stream_errors=sum(row.scope == "stream" for row in outcomes),
        passages=sum(row.passages for row in outcomes),
        completed_files=int(file_done == "complete"),
        incomplete_files=int(file_done == "incomplete"),
    )


def _lines[T: Record](
    path: Path,
    schema: type[T],
    *,
    max_rows: int | None = None,
    max_line_bytes: int | None = None,
) -> Iterator[T]:
    max_line_bytes = (
        runtime_limits().canonical_line_bytes if max_line_bytes is None else max_line_bytes
    )
    with path.open("rb") as source:
        for ordinal, raw in enumerate(iter(lambda: source.readline(max_line_bytes + 1), b""), 1):
            if not raw.strip() or len(raw) > max_line_bytes:
                raise IntegrityError("invalid or oversized dump JSONL row")
            if max_rows is not None and ordinal > max_rows:
                raise IntegrityError("dump JSONL artifact exceeds its declared row bound")
            yield _parse(raw, schema)


@contextmanager
def _ledger(state_root: Path, prefix: str) -> Iterator[sqlite3.Connection]:
    """One local writer; immutable guard keys also reject cross-host conflicts."""
    check_no_symlink_components(state_root)
    local = state_root / hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    local.mkdir(parents=True, exist_ok=True)
    check_no_symlink_components(local)
    with (local / "writer.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "another ingestion/verification owns this local run state"
            ) from error
        # Nothing in this file is authoritative. Recreate even after a corrupt
        # SQLite write or loss of the complete instance SSD.
        database = local / "index.sqlite3"
        for suffix in ("", "-wal", "-shm", "-journal"):
            (Path(str(database) + suffix)).unlink(missing_ok=True)
        connection = sqlite3.connect(database)
        try:
            connection.executescript("""
                PRAGMA journal_mode=DELETE;
                PRAGMA temp_store=FILE;
                PRAGMA cache_size=-8192;
                CREATE TABLE accepted (
                    document_id TEXT PRIMARY KEY,
                    revision_id TEXT UNIQUE NOT NULL,
                    native_revision TEXT UNIQUE NOT NULL,
                    occurrence_id TEXT UNIQUE NOT NULL,
                    passages INTEGER NOT NULL
                );
                CREATE TABLE occurrences (occurrence_id TEXT PRIMARY KEY);
                CREATE TABLE vector_rows (
                    passage_id TEXT PRIMARY KEY,
                    revision_id TEXT NOT NULL
                );
            """)
            yield connection
        finally:
            connection.close()
            fcntl.flock(lock, fcntl.LOCK_UN)


def _duplicate(connection: sqlite3.Connection, revision: SourceRevision) -> tuple[str, str] | None:
    row = connection.execute(
        "SELECT revision_id, occurrence_id FROM accepted WHERE document_id=?",
        (revision.document_id,),
    ).fetchone()
    if row is not None:
        return (
            "duplicate_revision" if row[0] == revision.revision_id else "document_conflict",
            row[1],
        )
    row = connection.execute(
        "SELECT occurrence_id FROM accepted WHERE native_revision=?",
        (f"{revision.wiki}:{revision.source_revision_id}",),
    ).fetchone()
    return ("revision_conflict", row[0]) if row is not None else None


def _remember(connection: sqlite3.Connection, outcome: DumpOutcome) -> None:
    try:
        connection.execute("INSERT INTO occurrences VALUES (?)", (outcome.occurrence_id,))
        if outcome.status == "successful":
            revision = outcome.revision
            assert revision is not None
            connection.execute(
                "INSERT INTO accepted VALUES (?, ?, ?, ?, ?)",
                (
                    revision.document_id,
                    revision.revision_id,
                    f"{revision.wiki}:{revision.source_revision_id}",
                    outcome.occurrence_id,
                    outcome.passages,
                ),
            )
        if outcome.duplicate_of is not None:
            row = connection.execute(
                "SELECT revision_id FROM accepted WHERE occurrence_id=?", (outcome.duplicate_of,)
            ).fetchone()
            if row is None or outcome.revision is None or row[0] != outcome.revision.revision_id:
                raise IntegrityError("duplicate outcome does not resolve to its accepted revision")
    except sqlite3.IntegrityError as error:
        raise IntegrityError(
            "source occurrence or accepted source identity was committed twice"
        ) from error


def _classified(
    row: XmlSourceOutcome,
    status: Literal["successful", "excluded", "failed"],
    *,
    reason: str | None = None,
    message: str | None = None,
    duplicate_of: str | None = None,
    passages: int = 0,
    include_revision: bool = True,
) -> DumpOutcome:
    return DumpOutcome(
        occurrence_id=row.occurrence_id,
        ordinal=row.ordinal,
        source_ref=row.source_ref,
        scope=row.scope,
        status=status,
        page_id=row.page_id,
        source_revision_id=row.source_revision_id,
        title=row.title[:1024] if row.title is not None else None,
        title_truncated=row.title is not None and len(row.title) > 1024,
        namespace=row.namespace,
        revision=(
            row.record.revision
            if row.record is not None and include_revision and status != "failed"
            else None
        ),
        reason=reason if reason is not None else row.reason,
        message=message if message is not None else (row.message or None),
        terminal=row.terminal,
        duplicate_of=duplicate_of,
        passages=passages,
    )


@dataclass(frozen=True)
class _Page:
    outcome: DumpOutcome
    source: bytes = b""
    document: bytes = b""
    passages: tuple[bytes, ...] = ()
    empty_document: int = 0
    eligible: int = 0
    excluded: int = 0
    raw_exclusions: int = 0
    maximum_tokens: int = 0
    flags: tuple[tuple[str, int], ...] = ()

    @property
    def artifact_bytes(self) -> int:
        return (
            len(self.document)
            + sum(len(row) for row in self.passages)
            + len(record_bytes(self.outcome))
        )


def _duplicate_page(row: XmlSourceOutcome, connection: sqlite3.Connection) -> _Page | None:
    if row.record is None:
        return None
    duplicate = _duplicate(connection, row.record.revision)
    if duplicate is None:
        return None
    reason, first = duplicate
    return _Page(
        _classified(
            row,
            "excluded" if reason == "duplicate_revision" else "failed",
            reason=reason,
            message="Source identity already appeared in this current-revision inventory",
            duplicate_of=first if reason == "duplicate_revision" else None,
        )
    )


def _prepare_page(
    row: XmlSourceOutcome,
    *,
    connection: sqlite3.Connection,
    builder: EmbeddingInputBuilder,
    configuration: DumpPipelineConfiguration,
    timing: _Timing,
) -> _Page:
    duplicate = _duplicate_page(row, connection)
    if duplicate is not None:
        return duplicate
    return _prepare_content(row, builder=builder, configuration=configuration, timing=timing)


def _prepare_content(
    row: XmlSourceOutcome,
    *,
    builder: EmbeddingInputBuilder,
    configuration: DumpPipelineConfiguration,
    timing: _Timing,
) -> _Page:
    """Pure per-page preparation; identity admission remains in source order."""
    limits = runtime_limits()
    if row.status != "record":
        return _Page(_classified(row, row.status))
    record = row.record
    assert record is not None
    source = (record.model_dump_json() + "\n").encode("utf-8")
    if len(source) > min(limits.source_line_bytes, configuration.options.batch_source_bytes):
        return _Page(
            _classified(
                row,
                "failed",
                reason="staging_source_limit",
                message="Escaped source JSONL row exceeds the declared bounded adapter limit",
                include_revision=False,
            )
        )
    started = time.monotonic()
    cpu_started = time.process_time()
    try:
        parsed = parse_source(record.to_source_item(), configuration.parser_spec)
        chunked = chunk_document(parsed, builder, configuration.chunking_policy)
        document = (parsed.model_dump_json() + "\n").encode("utf-8")
        passages = tuple(
            (item.model_dump_json() + "\n").encode("utf-8") for item in chunked.passages
        )
        if (
            len(passages) > configuration.options.batch_passages
            or len(document) > limits.canonical_line_bytes
            or any(len(item) > limits.canonical_line_bytes for item in passages)
            or len(document) + sum(map(len, passages)) > configuration.options.batch_artifact_bytes
        ):
            return _Page(
                _classified(
                    row,
                    "failed",
                    reason="staging_artifact_limit",
                    message="One source record exceeds declared passage/artifact staging limits",
                )
            )
        flags: Counter[str] = Counter(flag.code for flag in parsed.quality_flags)
        flags.update(flag for item in chunked.passages for flag in item.quality_flags)
        return _Page(
            outcome=_classified(row, "successful", passages=len(passages)),
            source=source,
            document=document,
            passages=passages,
            empty_document=int(parsed.document is None),
            eligible=sum(block.eligible for block in parsed.blocks),
            excluded=sum(not block.eligible for block in parsed.blocks),
            raw_exclusions=len(parsed.exclusions),
            maximum_tokens=max(
                (item.embedding_input.token_count for item in chunked.passages), default=0
            ),
            flags=tuple(sorted(flags.items())),
        )
    except (ValueError, TypeError, RecursionError) as error:
        # Infrastructure errors, OOM, KeyboardInterrupt, and encoder errors abort
        # the attempt; they are never relabeled as successful source processing.
        return _Page(
            _classified(
                row,
                "failed",
                reason="parse_chunk_error",
                message=f"{type(error).__name__}: {str(error)[:1000]}",
            )
        )
    finally:
        timing.parse_chunk += time.monotonic() - started
        timing.prepared_cpu_seconds += time.process_time() - cpu_started


_worker_builder: EmbeddingInputBuilder | None = None
_worker_configuration: DumpPipelineConfiguration | None = None


def _initialize_preparation_worker(
    builder: EmbeddingInputBuilder, configuration: DumpPipelineConfiguration
) -> None:
    # The parent owns cancellation, CUDA, the ledger, and publication. Workers
    # are spawned fresh, never forked from a loaded CUDA/model runtime.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    global _worker_builder, _worker_configuration
    _worker_builder = builder
    _worker_configuration = configuration


def _prepare_in_worker(row: XmlSourceOutcome) -> tuple[_Page, float, float]:
    assert _worker_builder is not None and _worker_configuration is not None
    timing = _Timing()
    result = _prepare_content(
        row, builder=_worker_builder, configuration=_worker_configuration, timing=timing
    )
    return result, timing.parse_chunk, timing.prepared_cpu_seconds


@contextmanager
def _preparation_pool(
    builder: EmbeddingInputBuilder, configuration: DumpPipelineConfiguration, workers: int
) -> Iterator[Pool]:
    with spawn_cpu_pool(
        workers, initializer=_initialize_preparation_worker, initargs=(builder, configuration)
    ) as pool:
        yield pool


def _wait_prepared(result: ApplyResult[object], pool: Pool) -> None:
    wait_for_pool_task(result, pool)


def _prepared_pages(
    stream: Iterator[XmlSourceOutcome],
    *,
    connection: sqlite3.Connection,
    builder: EmbeddingInputBuilder,
    configuration: DumpPipelineConfiguration,
    timing: _Timing,
    pool: Pool | None,
    prefetch: int,
) -> Iterator[_Page]:
    """Bounded speculative CPU work, consumed and admitted in XML source order.

    Workers cannot resolve identities: an earlier page may fail or be accepted
    while a later duplicate is already in flight. The parent checks the current
    ledger at consumption, before using that speculative result. This preserves
    serial duplicate/error semantics and immutable batch boundaries.
    """
    if pool is None:
        for row in stream:
            yield _prepare_page(
                row,
                connection=connection,
                builder=builder,
                configuration=configuration,
                timing=timing,
            )
        return
    pending: deque[tuple[XmlSourceOutcome, ApplyResult[tuple[_Page, float, float]]]] = deque()
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < prefetch:
            try:
                row = next(stream)
            except StopIteration:
                exhausted = True
                break
            pending.append((row, pool.apply_async(_prepare_in_worker, (row,))))
        if not pending:
            break
        row, future = pending.popleft()
        duplicate = _duplicate_page(row, connection)
        wait_for_pool_task(future, pool)
        if duplicate is not None:
            # Do not release the bounded slot while speculative work is still
            # running. Ignore its result/errors as serial duplicate admission
            # would never parse this page, but wait for it to leave the pool.
            yield duplicate
        else:
            page, elapsed, cpu_seconds = future.get()
            timing.parse_chunk += elapsed
            timing.prepared_cpu_seconds += cpu_seconds
            yield page


class _Staging:
    def __init__(self, root: Path, configuration: DumpPipelineConfiguration) -> None:
        self.root = root
        self.configuration = configuration
        self.run = root / "run"
        (self.run / "source").mkdir(parents=True)
        self.source = self.run / "source" / "records.jsonl"
        self.documents = self.run / "documents.jsonl"
        self.passages = self.run / "passages.jsonl"
        self.outcomes = root / "outcomes.jsonl"
        for path in (self.source, self.documents, self.passages, self.outcomes):
            path.touch(exist_ok=False)
        self.rows: list[DumpOutcome] = []  # At most batch_records metadata rows.
        self.source_bytes = 0
        self.artifact_bytes = 0
        self.passage_count = 0
        self.empty_documents = self.eligible = self.excluded = self.raw_exclusions = 0
        self.maximum_tokens = 0
        self.flags: Counter[str] = Counter()

    def full(self, page: _Page) -> bool:
        options = self.configuration.options
        return bool(self.rows) and (
            len(self.rows) >= options.batch_records
            or self.source_bytes + len(page.source) > options.batch_source_bytes
            or self.artifact_bytes + page.artifact_bytes > options.batch_artifact_bytes
            or self.passage_count + len(page.passages) > options.batch_passages
        )

    def append(self, page: _Page) -> None:
        for path, data in (
            (self.source, page.source),
            (self.documents, page.document),
            (self.passages, b"".join(page.passages)),
            (self.outcomes, record_bytes(page.outcome)),
        ):
            with path.open("ab") as output:
                output.write(data)
        self.rows.append(page.outcome)
        self.source_bytes += len(page.source)
        self.artifact_bytes += page.artifact_bytes
        self.passage_count += len(page.passages)
        self.empty_documents += page.empty_document
        self.eligible += page.eligible
        self.excluded += page.excluded
        self.raw_exclusions += page.raw_exclusions
        self.maximum_tokens = max(self.maximum_tokens, page.maximum_tokens)
        self.flags.update(dict(page.flags))

    def finish_build(
        self, builder: EmbeddingInputBuilder, sequence: int
    ) -> PassageBuildReceipt | None:
        documents = sum(row.status == "successful" for row in self.rows)
        if not documents:
            return None
        snapshot = snapshot_for_jsonl(
            self.source,
            wiki=self.configuration.inventory.wiki,
            name=f"{self.configuration.run_name}/batch-{sequence:012d}",
        )
        snapshot_path = self.run / "source-snapshot.json"
        snapshot_path.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
        receipt = PassageBuildReceipt(
            package_version=self.configuration.package_version,
            source_snapshot=snapshot,
            parser_spec=self.configuration.parser_spec,
            input_policy=self.configuration.input_policy,
            chunking_policy=self.configuration.chunking_policy,
            chunking_spec=effective_chunking_spec(builder, self.configuration.chunking_policy),
            tokenizer_spec=self.configuration.tokenizer_spec,
            documents=documents,
            empty_documents=self.empty_documents,
            passages=self.passage_count,
            eligible_blocks=self.eligible,
            covered_blocks=self.eligible,
            excluded_blocks=self.excluded,
            raw_exclusions=self.raw_exclusions,
            maximum_input_tokens=self.maximum_tokens,
            quality_flags=tuple(
                AuditCount(code=code, count=count) for code, count in sorted(self.flags.items())
            ),
            artifacts=tuple(
                ref_for_file(path, name, media_type)
                for path, name, media_type in (
                    (self.source, "source/records.jsonl", "application/x-ndjson"),
                    (snapshot_path, "source-snapshot.json", "application/json"),
                    (self.documents, "documents.jsonl", "application/x-ndjson"),
                    (self.passages, "passages.jsonl", "application/x-ndjson"),
                )
            ),
        )
        (self.run / "run.json").write_text(
            receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return receipt


def _publish_prepared(
    store: FilesystemArtifactStore,
    stage: _Staging,
    *,
    builder: EmbeddingInputBuilder,
    prefix: str,
    progress: _Progress,
    file_done: Literal["complete", "incomplete"] | None,
    timing: _Timing,
) -> tuple[ArtifactRef, PreparedDumpBatch]:
    started = time.monotonic()
    receipt = stage.finish_build(builder, progress.batches)
    bindings: list[DumpArtifactBinding] = []
    build_reference: ArtifactRef | None = None
    if receipt is not None:
        for artifact in receipt.artifacts:
            bindings.append(
                DumpArtifactBinding(
                    relative_path=artifact.path,
                    artifact=publish_file(
                        store, stage.run / artifact.path, media_type=artifact.media_type
                    ),
                )
            )
        build_reference = publish_file(store, stage.run / "run.json", media_type="application/json")
    delta = _delta(stage.rows, file_done)
    after = (
        DumpCursor(file_index=progress.cursor.file_index + 1)
        if file_done is not None
        else DumpCursor(
            file_index=progress.cursor.file_index,
            next_ordinal=progress.cursor.next_ordinal + delta.outcomes,
        )
    )
    prepared = PreparedDumpBatch(
        configuration_sha256=stage.configuration.configuration_sha256,
        sequence=progress.batches,
        previous_receipt=progress.last,
        before=progress.cursor,
        after=after,
        file_done=file_done,
        delta=delta,
        outcomes=publish_file(store, stage.outcomes, media_type="application/x-ndjson"),
        build_receipt=build_reference,
        build_artifacts=tuple(bindings),
    )
    reference = _save(store, _key(prefix, "prepared", progress.batches), prepared)
    timing.publication += time.monotonic() - started
    timing.source_high_water = max(timing.source_high_water, stage.source_bytes)
    timing.artifact_high_water = max(timing.artifact_high_water, stage.artifact_bytes)
    timing.records_high_water = max(timing.records_high_water, len(stage.rows))
    timing.passages_high_water = max(timing.passages_high_water, stage.passage_count)
    return reference, prepared


def _restore_build(store: FilesystemArtifactStore, prepared: PreparedDumpBatch, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if prepared.build_receipt is None:
        return
    store.restore(prepared.build_receipt, root / "run.json")
    for binding in prepared.build_artifacts:
        store.restore(binding.artifact, root / binding.relative_path)


def _preflight_build_capacity(root: Path, receipt: PassageBuildReceipt) -> None:
    """Reject an incompatible prepared batch before any new encoder call.

    The batching options remain pinned run semantics. A runtime reader policy
    may be smaller, including when resuming prepared work, so it is checked
    independently instead of silently changing that batching policy.
    """
    limits = runtime_limits()

    def bounded(value: int, maximum: int, field: str, item: str) -> None:
        if value > maximum:
            raise ValueError(
                f"dump batch {item} is {value:,} and exceeds configured {field}={maximum:,}; "
                "batch rejected before new encoding; use smaller declared batches "
                "or a reviewed larger resource policy"
            )

    bounded(receipt.documents, limits.source_revisions, "source_revisions", "source records")
    bounded(receipt.documents, limits.reader_rows, "reader_rows", "document rows")
    bounded(receipt.passages, limits.reader_rows, "reader_rows", "passage rows")
    artifacts = {artifact.path: artifact for artifact in receipt.artifacts}
    for name, expected_rows, byte_field, byte_limit, line_field, line_limit in (
        (
            "source/records.jsonl",
            receipt.documents,
            "source_jsonl_bytes",
            limits.source_jsonl_bytes,
            "source_line_bytes",
            limits.source_line_bytes,
        ),
        (
            "documents.jsonl",
            receipt.documents,
            "canonical_jsonl_bytes",
            limits.canonical_jsonl_bytes,
            "canonical_line_bytes",
            limits.canonical_line_bytes,
        ),
        (
            "passages.jsonl",
            receipt.passages,
            "canonical_jsonl_bytes",
            limits.canonical_jsonl_bytes,
            "canonical_line_bytes",
            limits.canonical_line_bytes,
        ),
    ):
        bounded(artifacts[name].size_bytes, byte_limit, byte_field, f"{name} bytes")
        rows = 0
        with open_regular(root / name) as stream:
            while raw := stream.readline(line_limit + 1):
                rows += 1
                bounded(len(raw), line_limit, line_field, f"{name} line {rows} bytes")
        if rows != expected_rows:
            raise IntegrityError(f"prepared {name} row count differs from its build receipt")


def _encode(
    store: FilesystemArtifactStore,
    prepared_ref: ArtifactRef,
    prepared: PreparedDumpBatch,
    *,
    run_root: Path,
    encoder: DumpEncoder,
    configuration: DumpPipelineConfiguration,
    prefix: str,
    timing: _Timing,
) -> tuple[ArtifactRef, EncodedDumpBatch]:
    existing = _optional(store, _key(prefix, "encoded", prepared.sequence), EncodedDumpBatch)
    if existing is not None:
        reference, encoded = existing
        if (
            encoded.prepared != prepared_ref
            or encoded.embedding_space_id != configuration.embedding.embedding_space_id
        ):
            raise IntegrityError(
                "encoded receipt differs from its prepared batch or embedding space"
            )
        if encoded.rows != prepared.delta.passages:
            raise IntegrityError("encoded receipt row count differs from prepared passages")
        for artifact in (encoded.vectors, encoded.vector_ids):
            if artifact is not None:
                store.verify(artifact)
        # An acknowledgement may have failed after link() but before directory
        # fsync. Republish identical bytes to complete that durability boundary.
        _save(store, reference.path, encoded)
        return reference, encoded
    vectors_ref = ids_ref = None
    started = time.monotonic()
    if prepared.delta.passages:
        vector_path = run_root.parent / "vectors.npy"
        matrix = np.lib.format.open_memmap(
            vector_path,
            mode="w+",
            dtype=np.dtype("<f4"),
            shape=(prepared.delta.passages, configuration.embedding.dimension),
        )
        identifiers: list[str] = []  # Bounded by batch_passages.
        inputs: list[RenderedInput] = []
        position = 0

        def flush() -> None:
            nonlocal position
            if not inputs:
                return
            output = encoder.encode_prepared(inputs)
            validate_encoder_output(
                output, specification=configuration.embedding, expected_rows=len(inputs)
            )
            matrix[position : position + len(inputs)] = output
            position += len(inputs)
            timing.encoded_rows += len(inputs)
            inputs.clear()

        for passage in _lines(run_root / "passages.jsonl", TraceablePassage):
            identifiers.append(passage.passage.passage_id)
            inputs.append(passage.embedding_input)
            if len(inputs) == configuration.options.encode_batch_rows:
                flush()
        flush()
        if position != prepared.delta.passages:
            raise IntegrityError("encoded row count differs from prepared passage count")
        matrix.flush()
        del matrix
        ids_path = run_root.parent / "vector-ids.json"
        ids_path.write_bytes(record_bytes(VectorRowIds(passage_ids=tuple(identifiers))))
        vectors_ref = publish_file(store, vector_path, media_type="application/x-npy")
        ids_ref = publish_file(store, ids_path, media_type="application/json")
    timing.encoding += time.monotonic() - started
    encoded = EncodedDumpBatch(
        prepared=prepared_ref,
        embedding_space_id=configuration.embedding.embedding_space_id,
        rows=prepared.delta.passages,
        vectors=vectors_ref,
        vector_ids=ids_ref,
    )
    return _save(store, _key(prefix, "encoded", prepared.sequence), encoded), encoded


def _event(hook: FaultHook | None, event: str, sequence: int) -> None:
    if hook is not None:
        hook(event, sequence)


def _finish_batch(
    store: FilesystemArtifactStore,
    prepared_ref: ArtifactRef,
    prepared: PreparedDumpBatch,
    *,
    configuration: DumpPipelineConfiguration,
    configuration_ref: ArtifactRef,
    prefix: str,
    state_root: Path,
    encoder: DumpEncoder,
    timing: _Timing,
    fault_hook: FaultHook | None,
) -> tuple[ArtifactRef, DumpBatchReceipt]:
    with tempfile.TemporaryDirectory(prefix="dump-publish-", dir=state_root) as temporary:
        root = Path(temporary)
        run_root = root / "run"
        restore_started = time.monotonic()
        _restore_build(store, prepared, run_root)
        if prepared.build_receipt is not None:
            build = _read(store, prepared.build_receipt, PassageBuildReceipt)
            _preflight_build_capacity(run_root, build)
        timing.publication += time.monotonic() - restore_started
        encoded_ref, encoded = _encode(
            store,
            prepared_ref,
            prepared,
            run_root=run_root,
            encoder=encoder,
            configuration=configuration,
            prefix=prefix,
            timing=timing,
        )
        _event(fault_hook, "after_encoded_receipt", prepared.sequence)
        started = time.monotonic()
        release: ArtifactRef | None = None
        if encoded.rows:
            assert encoded.vectors is not None and encoded.vector_ids is not None
            vectors_path = root / "vectors.npy"
            ids_path = root / "vector-ids.json"
            # _encode may already have these local files; restore still verifies
            # exact immutable bytes and safely accepts an identical destination.
            store.restore(encoded.vectors, vectors_path)
            store.restore(encoded.vector_ids, ids_path)
            # Keep full publication validation, then the independent acceptance
            # reconciliation below; avoid only the immediate duplicate read.
            publication = publish_passage_run(
                store,
                run_root=run_root,
                vectors_path=vectors_path,
                vector_ids_path=ids_path,
                embedding=configuration.embedding,
                namespace=configuration.options.namespace,
                partition_rows=configuration.options.partition_rows,
                scratch_root=root,
                repeat_verification=False,
            )
            release = publication.release
        _event(fault_hook, "after_release", prepared.sequence)
        outputs = [prepared.outcomes]
        if prepared.build_receipt is not None:
            outputs.append(prepared.build_receipt)
            outputs.extend(binding.artifact for binding in prepared.build_artifacts)
        if release is not None:
            outputs.append(release)
        # Content-addressed empty files may have identical references. Stage
        # semantics require one reference per logical immutable key.
        unique_outputs = tuple({item.path: item for item in outputs}.values())
        stage = StageReceipt.create(
            stage="ingest",
            implementation="wikivector.dump.sequential",
            implementation_version="1",
            configuration_sha256=configuration.configuration_sha256,
            inputs=(configuration_ref, prepared_ref, encoded_ref),
            outputs=unique_outputs,
        )
        stage_ref = publish_stage(store, stage, namespace=configuration.options.namespace)
        _event(fault_hook, "after_stage_receipt", prepared.sequence)
        receipt = DumpBatchReceipt(
            configuration_sha256=configuration.configuration_sha256,
            sequence=prepared.sequence,
            previous_receipt=prepared.previous_receipt,
            prepared=prepared_ref,
            encoded=encoded_ref,
            release=release,
            stage_receipt=stage_ref,
        )
        result = _save(store, _key(prefix, "receipts", prepared.sequence), receipt)
        timing.publication += time.monotonic() - started
        _event(fault_hook, "after_batch_receipt", prepared.sequence)
        return result, receipt


def _check_prepared(
    store: FilesystemArtifactStore,
    reference: ArtifactRef,
    prepared: PreparedDumpBatch,
    *,
    configuration: DumpPipelineConfiguration,
    prefix: str,
    progress: _Progress,
) -> tuple[DumpOutcome, ...]:
    if reference.path != _key(prefix, "prepared", progress.batches):
        raise IntegrityError("prepared batch is outside its numbered journal slot")
    if (
        prepared.configuration_sha256 != configuration.configuration_sha256
        or prepared.sequence != progress.batches
        or prepared.previous_receipt != progress.last
        or prepared.before != progress.cursor
    ):
        raise IntegrityError("prepared batch configuration, predecessor, or cursor differs")
    if prepared.before.file_index >= len(configuration.inventory.files):
        raise IntegrityError("batch cursor exceeds the source inventory")
    if prepared.delta.outcomes > configuration.options.batch_records:
        raise IntegrityError("batch exceeds the declared source outcome bound")
    if prepared.delta.passages > configuration.options.batch_passages:
        raise IntegrityError("batch exceeds the declared passage bound")
    if prepared.outcomes.size_bytes > configuration.options.batch_artifact_bytes:
        raise IntegrityError("outcome bytes exceed the configured staging bound")
    outcomes = tuple(
        _lines(
            store.verified_path(prepared.outcomes),
            DumpOutcome,
            max_rows=configuration.options.batch_records,
        )
    )
    if (
        len(outcomes) > configuration.options.batch_records
        or _delta(outcomes, prepared.file_done) != prepared.delta
    ):
        raise IntegrityError("batch source accounting differs from its durable outcomes")
    source_file = configuration.inventory.files[prepared.before.file_index]
    for offset, outcome in enumerate(outcomes):
        if outcome.ordinal != prepared.before.next_ordinal + offset:
            raise IntegrityError("source outcome ordinal was omitted or duplicated")
        source = outcome.source_ref
        if (
            source.snapshot_id != source_file.snapshot.snapshot_id
            or source.path != source_file.snapshot.dump.path
            or source.file_sha256 != source_file.snapshot.dump.sha256
        ):
            raise IntegrityError("outcome source reference differs from the pinned XML inventory")
        expected_id = stable_id(
            "source-occurrence",
            {
                "snapshot_id": source.snapshot_id,
                "scope": outcome.scope,
                "ordinal": outcome.ordinal,
            },
        )
        if outcome.occurrence_id != expected_id:
            raise IntegrityError("source outcome identity differs from snapshot/scope/ordinal")
        if outcome.scope == "page" and source.page_ordinal != outcome.ordinal:
            raise IntegrityError("outcome page ordinal differs from raw XML provenance")
        if outcome.scope == "stream" and source.page_ordinal is not None:
            raise IntegrityError("stream error cannot invent a page occurrence")
        if outcome.terminal and (offset != len(outcomes) - 1 or prepared.file_done != "incomplete"):
            raise IntegrityError("terminal source error must close an incomplete file")
        if outcome.revision is not None:
            revision = outcome.revision
            if (
                revision.wiki,
                revision.language,
                revision.page_id,
                revision.source_revision_id,
            ) != (
                configuration.inventory.wiki,
                configuration.inventory.language,
                outcome.page_id,
                outcome.source_revision_id,
            ):
                raise IntegrityError("outcome revision differs from its source identity")
    if prepared.file_done == "incomplete" and not any(row.terminal for row in outcomes):
        raise IntegrityError("incomplete input lacks its terminal failure outcome")
    if prepared.file_done == "complete" and any(row.terminal for row in outcomes):
        raise IntegrityError("a terminally failed file cannot be called complete")
    if prepared.file_done == "complete" and source_file.expected_page_count is not None:
        observed_pages = (
            prepared.before.next_ordinal - 1 + sum(row.scope == "page" for row in outcomes)
        )
        if observed_pages != source_file.expected_page_count:
            raise IntegrityError("completed file count differs from its pinned expected page count")
    if prepared.build_receipt is None:
        return outcomes
    build = _read(store, prepared.build_receipt, PassageBuildReceipt)
    if (
        build.package_version != configuration.package_version
        or build.parser_spec != configuration.parser_spec
        or build.chunking_policy != configuration.chunking_policy
        or build.input_policy != configuration.input_policy
        or build.tokenizer_spec != configuration.tokenizer_spec
        or build.documents != prepared.delta.successful
        or build.passages != prepared.delta.passages
    ):
        raise IntegrityError("passage build differs from the run configuration or outcome totals")
    bindings = {binding.relative_path: binding.artifact for binding in prepared.build_artifacts}
    if set(bindings) != {item.path for item in build.artifacts}:
        raise IntegrityError("bound passage files differ from their build receipt")
    for item in build.artifacts:
        bound = bindings[item.path]
        if (item.sha256, item.size_bytes, item.media_type) != (
            bound.sha256,
            bound.size_bytes,
            bound.media_type,
        ):
            raise IntegrityError("bound passage artifact differs from the original build artifact")
        store.verify(bound)
    from wikivector.source.fixtures import JsonlSourceRecord

    if bindings["source/records.jsonl"].size_bytes > configuration.options.batch_source_bytes:
        raise IntegrityError("source JSONL bytes exceed the configured staging bound")
    if (
        bindings["documents.jsonl"].size_bytes
        + bindings["passages.jsonl"].size_bytes
        + prepared.outcomes.size_bytes
        > configuration.options.batch_artifact_bytes
    ):
        raise IntegrityError("prepared artifact bytes exceed the configured staging bound")
    sources = tuple(
        _lines(
            store.verified_path(bindings["source/records.jsonl"]),
            JsonlSourceRecord,
            max_rows=configuration.options.batch_records,
            max_line_bytes=runtime_limits().source_line_bytes,
        )
    )
    documents = tuple(
        _lines(
            store.verified_path(bindings["documents.jsonl"]),
            ParsedDocument,
            max_rows=configuration.options.batch_records,
        )
    )
    passages = tuple(
        _lines(
            store.verified_path(bindings["passages.jsonl"]),
            TraceablePassage,
            max_rows=configuration.options.batch_passages,
        )
    )
    successful = tuple(row for row in outcomes if row.status == "successful")
    if tuple(row.revision for row in sources) != tuple(row.revision for row in successful):
        raise IntegrityError("successful source outcomes differ from preserved raw source records")
    if tuple(row.source for row in documents) != tuple(row.revision for row in successful):
        raise IntegrityError("successful source outcomes differ from canonical documents")
    by_revision = Counter(row.passage.revision_id for row in passages)
    if any(
        row.revision is None or by_revision[row.revision.revision_id] != row.passages
        for row in successful
    ):
        raise IntegrityError("per-revision passage counts differ from source accounting")
    validate_build_counts(build, documents, passages)
    return outcomes


def _check_encoded(
    store: FilesystemArtifactStore,
    reference: ArtifactRef,
    encoded: EncodedDumpBatch,
    prepared_ref: ArtifactRef,
    prepared: PreparedDumpBatch,
    configuration: DumpPipelineConfiguration,
    prefix: str,
) -> None:
    if (
        reference.path != _key(prefix, "encoded", prepared.sequence)
        or encoded.prepared != prepared_ref
        or encoded.embedding_space_id != configuration.embedding.embedding_space_id
        or encoded.rows != prepared.delta.passages
    ):
        raise IntegrityError("encoded batch identity/space/row count does not reconcile")
    if not encoded.rows:
        return
    assert encoded.vectors is not None and encoded.vector_ids is not None
    vectors = np.load(store.verified_path(encoded.vectors), mmap_mode="r", allow_pickle=False)
    validate_encoder_output(
        vectors, specification=configuration.embedding, expected_rows=encoded.rows
    )
    identifiers = _read(store, encoded.vector_ids, VectorRowIds)
    bindings = {binding.relative_path: binding.artifact for binding in prepared.build_artifacts}
    passage_ids = tuple(
        row.passage.passage_id
        for row in _lines(
            store.verified_path(bindings["passages.jsonl"]),
            TraceablePassage,
            max_rows=configuration.options.batch_passages,
        )
    )
    if identifiers.passage_ids != passage_ids:
        raise IntegrityError("encoded row order differs from prepared passage IDs")


def _check_receipt(
    store: FilesystemArtifactStore,
    reference: ArtifactRef,
    receipt: DumpBatchReceipt,
    *,
    configuration: DumpPipelineConfiguration,
    configuration_ref: ArtifactRef,
    prefix: str,
    progress: _Progress,
    connection: sqlite3.Connection,
    remember: bool,
) -> PreparedDumpBatch:
    if (
        reference.path != _key(prefix, "receipts", progress.batches)
        or receipt.configuration_sha256 != configuration.configuration_sha256
        or receipt.sequence != progress.batches
        or receipt.previous_receipt != progress.last
    ):
        raise IntegrityError(
            "accepted receipt has a conflicting predecessor/configuration/sequence"
        )
    prepared = _read(store, receipt.prepared, PreparedDumpBatch)
    outcomes = _check_prepared(
        store,
        receipt.prepared,
        prepared,
        configuration=configuration,
        prefix=prefix,
        progress=progress,
    )
    encoded = _read(store, receipt.encoded, EncodedDumpBatch)
    _check_encoded(
        store, receipt.encoded, encoded, receipt.prepared, prepared, configuration, prefix
    )
    if (receipt.release is None) != (prepared.delta.passages == 0):
        raise IntegrityError("nonempty batches require an immutable vector release")
    expected_outputs = [prepared.outcomes]
    if prepared.build_receipt is not None:
        expected_outputs.append(prepared.build_receipt)
        expected_outputs.extend(binding.artifact for binding in prepared.build_artifacts)
    if receipt.release is not None:
        expected_outputs.append(receipt.release)
    expected_stage = StageReceipt.create(
        stage="ingest",
        implementation="wikivector.dump.sequential",
        implementation_version="1",
        configuration_sha256=configuration.configuration_sha256,
        inputs=(configuration_ref, receipt.prepared, receipt.encoded),
        outputs=tuple({item.path: item for item in expected_outputs}.values()),
    )
    from wikivector.storage.manifests import stage_key

    if receipt.stage_receipt.path != stage_key(
        expected_stage, namespace=configuration.options.namespace
    ):
        raise IntegrityError("batch stage receipt is outside its logical guard key")
    if _read(store, receipt.stage_receipt, StageReceipt) != expected_stage:
        raise IntegrityError(
            "accepted batch stage receipt differs from its exact immutable outputs"
        )
    if remember:
        for outcome in outcomes:
            _remember(connection, outcome)
    if receipt.release is not None:
        release = _read(store, receipt.release, StorageRelease)
        if (
            release.embedding != configuration.embedding
            or release.source_receipt != prepared.build_receipt
        ):
            raise IntegrityError(
                "vector release differs from the accepted build or embedding specification"
            )
        if len(release.stage_receipts) != 1:
            raise IntegrityError(
                "dump batch vector release must have one original publication stage"
            )
        vector_stage = _read(store, release.stage_receipts[0], StageReceipt)
        if vector_stage.inputs != (prepared.build_receipt, encoded.vectors, encoded.vector_ids):
            raise IntegrityError("release vector inputs differ from the durable encoding receipt")
        assert encoded.vectors is not None
        vectors = np.load(store.verified_path(encoded.vectors), mmap_mode="r", allow_pickle=False)
        row_count = 0
        # This independent Phase 3 reader verifies all partitions before rows.
        for row in ReleaseReader(store).iter_rows(receipt.release):
            if not np.array_equal(row.vector, vectors[row.global_row_index]):
                raise IntegrityError("released vector rows differ from preserved encoder output")
            accepted = connection.execute(
                "SELECT document_id FROM accepted WHERE revision_id=?",
                (row.source_revision.revision_id,),
            ).fetchone()
            if accepted is None or accepted[0] != row.source_revision.document_id:
                raise IntegrityError("vector row does not resolve to an accepted source revision")
            try:
                connection.execute(
                    "INSERT INTO vector_rows VALUES (?, ?)",
                    (row.passage.passage_id, row.source_revision.revision_id),
                )
            except sqlite3.IntegrityError as error:
                raise IntegrityError("vector passage was committed more than once") from error
            row_count += 1
        if row_count != prepared.delta.passages:
            raise IntegrityError("released vector rows do not reconcile with source accounting")
    return prepared


def _advance(progress: _Progress, reference: ArtifactRef, prepared: PreparedDumpBatch) -> None:
    progress.cursor = prepared.after
    progress.counts = _sum_counts(progress.counts, prepared.delta)
    progress.batches += 1
    progress.last = reference
    progress.releases += int(prepared.delta.passages > 0)


def _checkpoint(
    store: FilesystemArtifactStore,
    configuration: DumpPipelineConfiguration,
    prefix: str,
    progress: _Progress,
    *,
    publish: bool,
) -> None:
    assert progress.last is not None
    checkpoint = DumpCheckpoint(
        configuration_sha256=configuration.configuration_sha256,
        sequence=progress.batches - 1,
        receipt=progress.last,
        cursor=progress.cursor,
        counts=progress.counts,
    )
    key = _key(prefix, "checkpoints", checkpoint.sequence)
    existing = _optional(store, key, DumpCheckpoint)
    if existing is not None and existing[1] != checkpoint:
        raise IntegrityError("checkpoint conflicts with the authoritative receipt chain")
    if publish:
        _save(store, key, checkpoint)


def _recover(
    store: FilesystemArtifactStore,
    *,
    configuration: DumpPipelineConfiguration,
    configuration_ref: ArtifactRef,
    prefix: str,
    connection: sqlite3.Connection,
    repair_checkpoints: bool,
    on_recovery: Callable[[int, DumpCounts, float], None] | None = None,
) -> _Progress:
    progress = _Progress()
    started = last_update = time.monotonic()
    if on_recovery is not None:
        on_recovery(0, progress.counts, 0.0)
    while (
        found := _optional(store, _key(prefix, "receipts", progress.batches), DumpBatchReceipt)
    ) is not None:
        reference, receipt = found
        prepared = _check_receipt(
            store,
            reference,
            receipt,
            configuration=configuration,
            configuration_ref=configuration_ref,
            prefix=prefix,
            progress=progress,
            connection=connection,
            remember=True,
        )
        if repair_checkpoints:
            # Re-establish a possibly uncertain receipt link before a checkpoint
            # can name it; reading/checksumming alone does not fsync its directory.
            _save(store, reference.path, receipt)
        _advance(progress, reference, prepared)
        _checkpoint(store, configuration, prefix, progress, publish=repair_checkpoints)
        connection.commit()
        now = time.monotonic()
        if on_recovery is not None and now - last_update >= 5.0:
            on_recovery(progress.batches, progress.counts, now - started)
            last_update = now
    # A checkpoint cannot make unaccepted work committed.
    if _optional(store, _key(prefix, "checkpoints", progress.batches), DumpCheckpoint) is not None:
        raise IntegrityError("checkpoint exists without its preceding accepted batch receipt")
    if on_recovery is not None:
        on_recovery(progress.batches, progress.counts, time.monotonic() - started)
    return progress


def _manifest(
    store: FilesystemArtifactStore,
    *,
    configuration: DumpPipelineConfiguration,
    configuration_ref: ArtifactRef,
    prefix: str,
    progress: _Progress,
    publish: bool,
) -> ArtifactRef | None:
    key = f"{prefix}/manifest.json"
    existing = _optional(store, key, DumpRunManifest)
    exhausted = progress.cursor.file_index == len(configuration.inventory.files)
    if not exhausted:
        if existing is not None:
            raise IntegrityError(
                "final manifest exists before the complete source cursor is accounted for"
            )
        return None
    if progress.last is None:
        raise IntegrityError("an exhausted nonempty inventory has no source receipts")
    manifest = DumpRunManifest(
        configuration=configuration_ref,
        configuration_sha256=configuration.configuration_sha256,
        last_receipt=progress.last,
        batches=progress.batches,
        counts=progress.counts,
        cursor=progress.cursor,
        complete=progress.counts.incomplete_files == 0,
    )
    if existing is not None and existing[1] != manifest:
        raise IntegrityError("final manifest differs from its independently reconciled journal")
    if publish:
        return _save(store, key, manifest)
    return existing[0] if existing is not None else None


def run_dump_pipeline(
    *,
    store: FilesystemArtifactStore,
    source_root: str | Path,
    inventory: DumpInventory,
    builder: EmbeddingInputBuilder,
    encoder: DumpEncoder,
    state_root: str | Path,
    run_name: str,
    options: DumpPipelineOptions | None = None,
    read_policy: XmlReadPolicy | None = None,
    parser_spec: ParserSpec | None = None,
    chunking_policy: ChunkingPolicy | None = None,
    max_batches: int | None = None,
    cpu_workers: int | str = 1,
    cpu_prefetch: int | None = None,
    on_batch: Callable[[DumpBatchProgress], None] | None = None,
    on_recovery: Callable[[int, DumpCounts, float], None] | None = None,
    before_batch: Callable[[], None] | None = None,
    fault_hook: FaultHook | None = None,
) -> DumpPipelineResult:
    """Create/resume a pinned run with ordered commits and bounded CPU preparation.

    ``max_batches`` is a controlled invocation limit, not part of source admission
    or run identity. The encoder is supplied already loaded. Reusing ``run_name``
    with changed inputs/configuration fails before any source outcome is accepted.

    CPU preparation workers and prefetch are operational settings. Multiple
    spawned processes may parse/chunk ahead, but identity admission, GPU encoding
    and immutable publication retain their original single-writer source order.
    Recovery callbacks report checked historical batches, never new commits.

    Operational callbacks do not change run identity. Before each new or pending
    batch, before_batch may raise to stop before staging/encoding more work;
    bounded lookahead parsing and inventory/recovery checks may already have run.
    on_batch runs synchronously only after acceptance verification, the ledger
    commit and durable checkpoint. Callback exceptions propagate without undoing
    committed work, so the same run can resume. Notifications are not an external
    exactly-once queue: a coordinator must reconcile accepted receipts on restart.
    """
    started = time.monotonic()
    timing = _Timing()
    preparation_workers = resolve_cpu_workers(cpu_workers)
    prefetch = resolve_prefetch(preparation_workers, cpu_prefetch)
    timing.preparation_workers = preparation_workers
    actual_options = DumpPipelineOptions.model_validate(options or DumpPipelineOptions())
    prefix = _prefix(run_name, actual_options.namespace)
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("max_batches must be a positive integer when supplied")
    for name, callback in (
        ("on_batch", on_batch),
        ("before_batch", before_batch),
        ("on_recovery", on_recovery),
    ):
        if callback is not None and not callable(callback):
            raise ValueError(f"{name} must be callable when supplied")
    inventory = DumpInventory.model_validate(inventory)
    specification = EmbeddingSpec.model_validate(encoder.specification)
    if (
        specification.input != builder.specification
        or specification.tokenizer_repository != builder.tokenizer_spec.repository
        or specification.tokenizer_revision != builder.tokenizer_spec.revision
        or specification.vector_dtype != "float32"
    ):
        raise ValueError(
            "dump encoder must use the shared builder/tokenizer and float32 output space"
        )
    configuration = DumpPipelineConfiguration(
        package_version=__version__,
        run_name=run_name,
        inventory=inventory,
        read_policy=read_policy or XmlReadPolicy(),
        parser_spec=parser_spec or default_parser_spec(),
        input_policy=builder.policy,
        tokenizer_spec=builder.tokenizer_spec,
        chunking_policy=chunking_policy or ChunkingPolicy(),
        embedding=specification,
        options=actual_options,
        pyarrow_version=importlib.metadata.version("pyarrow"),
        numpy_version=np.__version__,
    )
    # Existing guard is checked before re-reading large source bytes so a simple
    # configuration mismatch fails promptly and cannot start another logical run.
    existing_config = _optional(store, f"{prefix}/configuration.json", DumpPipelineConfiguration)
    if existing_config is not None and existing_config[1] != configuration:
        raise ArtifactConflictError(
            "run_name already pins different inventory bytes or configuration; choose a new run_name"
        )
    verify_inventory(source_root, inventory)
    configuration_ref = _save(store, f"{prefix}/configuration.json", configuration)
    state = Path(state_root).resolve()
    if state.is_relative_to(store.root) or store.root.is_relative_to(state):
        raise ValueError(
            "state_root and immutable store root must be separate nonoverlapping directories"
        )
    state.mkdir(parents=True, exist_ok=True)
    with _ledger(state, prefix) as connection, ExitStack() as resources:
        recovery_started = time.monotonic()
        progress = _recover(
            store,
            configuration=configuration,
            configuration_ref=configuration_ref,
            prefix=prefix,
            connection=connection,
            repair_checkpoints=True,
            on_recovery=on_recovery,
        )
        timing.recovery = time.monotonic() - recovery_started
        initial_batches = progress.batches

        def accept(
            prepared_ref: ArtifactRef, prepared: PreparedDumpBatch, *, remembered: bool
        ) -> None:
            reference, receipt = _finish_batch(
                store,
                prepared_ref,
                prepared,
                configuration=configuration,
                configuration_ref=configuration_ref,
                prefix=prefix,
                state_root=state,
                encoder=encoder,
                timing=timing,
                fault_hook=fault_hook,
            )
            acceptance_started = time.monotonic()
            _check_receipt(
                store,
                reference,
                receipt,
                configuration=configuration,
                configuration_ref=configuration_ref,
                prefix=prefix,
                progress=progress,
                connection=connection,
                remember=not remembered,
            )
            _advance(progress, reference, prepared)
            connection.commit()
            timing.new_batches += 1
            _checkpoint(store, configuration, prefix, progress, publish=True)
            timing.acceptance += time.monotonic() - acceptance_started
            _event(fault_hook, "after_checkpoint", prepared.sequence)
            if on_batch is not None:
                on_batch(
                    DumpBatchProgress(
                        sequence=prepared.sequence,
                        receipt=reference,
                        release=receipt.release,
                        cursor=progress.cursor,
                        counts=progress.counts,
                        newly_committed_batches=timing.new_batches,
                        preparation_workers=preparation_workers,
                        stage_seconds={
                            "preparing": timing.preparing,
                            "encoding": timing.encoding,
                            "publication": timing.publication,
                            "acceptance": timing.acceptance,
                            "recovery": timing.recovery,
                        },
                        prepared_cpu_seconds=timing.prepared_cpu_seconds,
                    )
                )

        # A crash can leave prepared or encoded work beyond the accepted head.
        # Finish it before reopening XML; accepted IDs are replayed into SQLite.
        while max_batches is None or timing.new_batches < max_batches:
            pending = _optional(
                store, _key(prefix, "prepared", progress.batches), PreparedDumpBatch
            )
            if pending is None:
                break
            if before_batch is not None:
                before_batch()
            prepared_ref, prepared = pending
            _check_prepared(
                store,
                prepared_ref,
                prepared,
                configuration=configuration,
                prefix=prefix,
                progress=progress,
            )
            _save(store, prepared_ref.path, prepared)
            accept(prepared_ref, prepared, remembered=False)

        reader = XmlSource(
            source_root,
            wiki=inventory.wiki,
            language=inventory.language,
            base_url=inventory.base_url,
            policy=configuration.read_policy,
        )
        pool = None
        if (
            preparation_workers > 1
            and progress.cursor.file_index < len(inventory.files)
            and (max_batches is None or timing.new_batches < max_batches)
        ):
            pool = resources.enter_context(
                _preparation_pool(builder, configuration, preparation_workers)
            )
        while progress.cursor.file_index < len(inventory.files) and (
            max_batches is None or timing.new_batches < max_batches
        ):
            file_index = progress.cursor.file_index
            stream = reader.iter_outcomes(inventory.files[file_index])
            pending_page: _Page | None = None
            try:
                # Sequential multistream decompression cannot seek a logical XML
                # record safely. Only the active file prefix is read again; its
                # records are never parsed, chunked, encoded, or counted twice.
                for _ in range(progress.cursor.next_ordinal - 1):
                    try:
                        next(stream)
                    except StopIteration as error:
                        raise IntegrityError(
                            "source ended before its committed resume cursor"
                        ) from error
                pages = _prepared_pages(
                    stream,
                    connection=connection,
                    builder=builder,
                    configuration=configuration,
                    timing=timing,
                    pool=pool,
                    prefetch=prefetch,
                )
                while progress.cursor.file_index == file_index and (
                    max_batches is None or timing.new_batches < max_batches
                ):
                    if before_batch is not None:
                        before_batch()
                    with tempfile.TemporaryDirectory(prefix="dump-stage-", dir=state) as temporary:
                        stage = _Staging(Path(temporary), configuration)
                        file_done: Literal["complete", "incomplete"] | None = None
                        while len(stage.rows) < actual_options.batch_records:
                            if pending_page is not None:
                                page = pending_page
                                pending_page = None
                            else:
                                preparation_started = time.monotonic()
                                try:
                                    page = next(pages)
                                except StopIteration:
                                    file_done = "complete"
                                    break
                                finally:
                                    timing.preparing += time.monotonic() - preparation_started
                                expected = progress.cursor.next_ordinal + len(stage.rows)
                                if page.outcome.ordinal != expected:
                                    raise IntegrityError(
                                        "XML reader omitted or repeated a source ordinal"
                                    )
                            if page.artifact_bytes > actual_options.batch_artifact_bytes:
                                values = page.outcome.model_dump()
                                values.update(
                                    status="failed",
                                    reason="staging_artifact_limit",
                                    message="One source outcome exceeds the declared staging byte bound",
                                    revision=None,
                                    duplicate_of=None,
                                    passages=0,
                                    title=(page.outcome.title or "")[:256],
                                    title_truncated=page.outcome.title_truncated
                                    or len(page.outcome.title or "") > 256,
                                )
                                page = _Page(DumpOutcome.model_validate(values))
                            if stage.full(page):
                                pending_page = page
                                break
                            stage.append(page)
                            _remember(connection, page.outcome)
                            if page.outcome.terminal:
                                file_done = "incomplete"
                                break
                        prepared_ref, prepared = _publish_prepared(
                            store,
                            stage,
                            builder=builder,
                            prefix=prefix,
                            progress=progress,
                            file_done=file_done,
                            timing=timing,
                        )
                        _event(fault_hook, "after_prepared_receipt", prepared.sequence)
                        accept(prepared_ref, prepared, remembered=True)
            finally:
                if isinstance(stream, Generator):
                    stream.close()
        manifest = _manifest(
            store,
            configuration=configuration,
            configuration_ref=configuration_ref,
            prefix=prefix,
            progress=progress,
            publish=True,
        )
        exhausted = progress.cursor.file_index == len(inventory.files)
        return DumpPipelineResult(
            run_name=run_name,
            configuration=configuration_ref,
            manifest=manifest,
            counts=progress.counts,
            cursor=progress.cursor,
            batches=progress.batches,
            complete=exhausted and progress.counts.incomplete_files == 0,
            source_exhausted=exhausted,
            reused=initial_batches > 0 and timing.new_batches == 0,
            report=timing.report(started),
        )


def verify_dump_run(
    store: FilesystemArtifactStore,
    *,
    run_name: str,
    namespace: Literal["dev", "prod"] = "dev",
    state_root: str | Path,
) -> DumpRunVerification:
    """Independently reconcile source outcomes, receipts and every vector row.

    This reads immutable journal data only. It does not load a tokenizer/model,
    contact a database, trust SQLite state, or repair/write immutable receipts.
    """
    prefix = _prefix(run_name, namespace)
    found = _optional(store, f"{prefix}/configuration.json", DumpPipelineConfiguration)
    if found is None:
        raise FileNotFoundError("dump run configuration is not published")
    configuration_ref, configuration = found
    if configuration.run_name != run_name or configuration.options.namespace != namespace:
        raise IntegrityError("run configuration differs from the selected namespace/name")
    state = Path(state_root).resolve()
    if state.is_relative_to(store.root) or store.root.is_relative_to(state):
        raise ValueError(
            "state_root and immutable store root must be separate nonoverlapping directories"
        )
    with _ledger(state, prefix) as connection:
        progress = _recover(
            store,
            configuration=configuration,
            configuration_ref=configuration_ref,
            prefix=prefix,
            connection=connection,
            repair_checkpoints=False,
        )
        manifest = _manifest(
            store,
            configuration=configuration,
            configuration_ref=configuration_ref,
            prefix=prefix,
            progress=progress,
            publish=False,
        )
        exhausted = progress.cursor.file_index == len(configuration.inventory.files)
        return DumpRunVerification(
            run_name=run_name,
            configuration=configuration_ref,
            manifest=manifest,
            counts=progress.counts,
            cursor=progress.cursor,
            batches=progress.batches,
            vector_releases=progress.releases,
            complete=manifest is not None and exhausted and progress.counts.incomplete_files == 0,
            source_exhausted=exhausted,
        )


def iter_dump_receipts(
    store: FilesystemArtifactStore,
    *,
    run_name: str,
    namespace: Literal["dev", "prod"] = "dev",
) -> Iterator[tuple[ArtifactRef, DumpBatchReceipt]]:
    """Stream the ordered accepted journal; call verify_dump_run before use."""
    prefix = _prefix(run_name, namespace)
    sequence = 0
    previous: ArtifactRef | None = None
    while (
        found := _optional(store, _key(prefix, "receipts", sequence), DumpBatchReceipt)
    ) is not None:
        reference, receipt = found
        if receipt.sequence != sequence or receipt.previous_receipt != previous:
            raise IntegrityError("dump receipt chain is discontinuous")
        yield reference, receipt
        previous = reference
        sequence += 1


def iter_dump_releases(
    store: FilesystemArtifactStore,
    *,
    run_name: str,
    namespace: Literal["dev", "prod"] = "dev",
) -> Iterator[ArtifactRef]:
    """Yield one bounded Phase 3 vector release for each nonempty accepted batch."""
    for _, receipt in iter_dump_receipts(store, run_name=run_name, namespace=namespace):
        if receipt.release is not None:
            yield receipt.release


def iter_dump_outcomes(
    store: FilesystemArtifactStore,
    *,
    run_name: str,
    namespace: Literal["dev", "prod"] = "dev",
) -> Iterator[DumpOutcome]:
    for _, receipt in iter_dump_receipts(store, run_name=run_name, namespace=namespace):
        prepared = _read(store, receipt.prepared, PreparedDumpBatch)
        yield from _lines(store.verified_path(prepared.outcomes), DumpOutcome)


def _prepared_references(prepared: PreparedDumpBatch) -> Iterator[ArtifactRef]:
    yield prepared.outcomes
    if prepared.build_receipt is not None:
        yield prepared.build_receipt
    for binding in prepared.build_artifacts:
        yield binding.artifact


def _encoded_references(encoded: EncodedDumpBatch) -> Iterator[ArtifactRef]:
    if encoded.vectors is not None:
        yield encoded.vectors
    if encoded.vector_ids is not None:
        yield encoded.vector_ids


def iter_verified_dump_artifacts(
    store: FilesystemArtifactStore,
    *,
    run_name: str,
    namespace: Literal["dev", "prod"] = "dev",
    state_root: str | Path,
) -> Iterator[ArtifactRef]:
    """Yield verified journal roots, accepted payloads and resumable head work.

    The legacy inventory reader uses this bounded validator rather than guessing
    that every file beneath a dump-runs path is committed. Prepared/encoded head
    work is retained for recovery; yielding it does not mark a batch accepted.
    Temporary SQLite state is local, disposable, and never an artifact root.
    """
    prefix = _prefix(run_name, namespace)
    found = _optional(store, f"{prefix}/configuration.json", DumpPipelineConfiguration)
    if found is None:
        raise IntegrityError("dump journal exists without its pinned configuration")
    configuration_ref, configuration = found
    if configuration.run_name != run_name or configuration.options.namespace != namespace:
        raise IntegrityError("dump journal namespace/name differs from its configuration")
    yield configuration_ref
    with _ledger(Path(state_root), prefix) as connection:
        progress = _Progress()
        while (
            found_receipt := _optional(
                store, _key(prefix, "receipts", progress.batches), DumpBatchReceipt
            )
        ) is not None:
            reference, receipt = found_receipt
            prepared = _check_receipt(
                store,
                reference,
                receipt,
                configuration=configuration,
                configuration_ref=configuration_ref,
                prefix=prefix,
                progress=progress,
                connection=connection,
                remember=True,
            )
            yield reference
            yield receipt.prepared
            yield receipt.encoded
            yield receipt.stage_receipt
            yield from _prepared_references(prepared)
            encoded = _read(store, receipt.encoded, EncodedDumpBatch)
            yield from _encoded_references(encoded)
            if receipt.release is not None:
                yield receipt.release
            _advance(progress, reference, prepared)
            _checkpoint(store, configuration, prefix, progress, publish=False)
            checkpoint = _optional(
                store, _key(prefix, "checkpoints", progress.batches - 1), DumpCheckpoint
            )
            if checkpoint is not None:
                yield checkpoint[0]
            connection.commit()
        if (
            _optional(store, _key(prefix, "checkpoints", progress.batches), DumpCheckpoint)
            is not None
        ):
            raise IntegrityError("checkpoint exists without an accepted batch receipt")
        pending = _optional(store, _key(prefix, "prepared", progress.batches), PreparedDumpBatch)
        encoded_pending = _optional(
            store, _key(prefix, "encoded", progress.batches), EncodedDumpBatch
        )
        if pending is None and encoded_pending is not None:
            raise IntegrityError("encoded work has no durable prepared batch")
        if pending is not None:
            prepared_ref, prepared = pending
            outcomes = _check_prepared(
                store,
                prepared_ref,
                prepared,
                configuration=configuration,
                prefix=prefix,
                progress=progress,
            )
            for outcome in outcomes:
                _remember(connection, outcome)
            yield prepared_ref
            yield from _prepared_references(prepared)
            if encoded_pending is not None:
                encoded_ref, encoded = encoded_pending
                _check_encoded(
                    store, encoded_ref, encoded, prepared_ref, prepared, configuration, prefix
                )
                yield encoded_ref
                yield from _encoded_references(encoded)
        manifest = _manifest(
            store,
            configuration=configuration,
            configuration_ref=configuration_ref,
            prefix=prefix,
            progress=progress,
            publish=False,
        )
        if manifest is not None:
            yield manifest
