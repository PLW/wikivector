"""Resumable, bounded orchestration over independent immutable dump stores.

Dump receipts and selection receipts are authoritative. Status reports and SQLite
audit indexes are derived. A campaign never loads the whole corpus into Python.
"""

from __future__ import annotations

import fcntl
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, field_validator, model_validator

from wikivector.campaign_queries import PreparedQueryBank, load_prepared_bank
from wikivector.config import load_record, resolve_query
from wikivector.contracts import ArtifactRef, NonBlank, ParserSpec, QuerySpec, Record, Sha256
from wikivector.dump_pipeline import (
    DumpBatchProgress,
    DumpEncoder,
    iter_dump_outcomes,
    iter_dump_receipts,
    run_dump_pipeline,
    verify_dump_run,
)
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.identity import config_hash
from wikivector.parallel import resolve_cpu_workers, resolve_prefetch
from wikivector.pipeline_records import (
    DumpCheckpoint,
    DumpCounts,
    DumpPipelineConfiguration,
    DumpPipelineOptions,
    DumpRunManifest,
    DumpRunVerification,
)
from wikivector.selection.export import ExportPublication, SelectionExportReader, export_selection
from wikivector.selection.records import SelectedPassage, SelectionResult
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import from_storage_releases
from wikivector.source.chunk import ChunkingPolicy
from wikivector.source.inventory import DumpInventory, inventory_files, validate_base_url
from wikivector.source.parse import default_parser_spec
from wikivector.source.xml_reader import XmlReadPolicy
from wikivector.storage.base import (
    ArtifactConflictError,
    IntegrityError,
    publish_bytes,
    publish_file,
    sha256_file,
)
from wikivector.storage.fs import FilesystemArtifactStore


class CampaignPlan(Record):
    campaign_name: NonBlank
    source_root: Path
    source_glob: NonBlank
    expected_shards: int = Field(ge=1, le=10000)
    checksum_manifest: Path
    checksum_manifest_url: NonBlank
    wiki: NonBlank = "enwiki"
    language: NonBlank = "en"
    base_url: NonBlank = "https://en.wikipedia.org"
    artifact_root: Path
    state_root: Path
    report_root: Path
    query_bank: Path
    cache_dir: Path
    namespace: Literal["dev", "prod"] = "prod"
    passage_device: Literal["cpu", "cuda"] = "cuda"
    cpu_threads: int = Field(default=4, ge=1, le=256)
    batch_records: int = Field(default=64, ge=1, le=10000)
    batch_source_bytes: int = Field(default=16 * 1024**2, ge=1024, le=64 * 1024**2)
    batch_artifact_bytes: int = Field(default=64 * 1024**2, ge=16384, le=256 * 1024**2)
    batch_passages: int = Field(default=8192, ge=1, le=65536)
    encode_batch_rows: int = Field(default=32, ge=1, le=4096)
    partition_rows: int = Field(default=4096, ge=1, le=65536)
    minimum_free_disk_gib: float = Field(default=150.0, ge=0)
    input_policy: InputPolicy = InputPolicy()
    chunking_policy: ChunkingPolicy = ChunkingPolicy()
    read_policy: XmlReadPolicy = XmlReadPolicy()
    parser_spec: ParserSpec = Field(default_factory=default_parser_spec)

    _base_url = field_validator("base_url")(validate_base_url)

    @model_validator(mode="after")
    def safe_paths_and_names(self) -> Self:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,69}", self.campaign_name) is None:
            raise ValueError("campaign_name must be a safe 1-70 character name")
        if "/" in self.source_glob or "\\" in self.source_glob or ".." in self.source_glob:
            raise ValueError("source_glob must match filenames directly inside source_root")
        roots = [
            self.source_root,
            self.artifact_root,
            self.state_root,
            self.report_root,
            self.cache_dir,
        ]
        for path in [*roots, self.query_bank, self.checksum_manifest]:
            if not path.is_absolute():
                raise ValueError("campaign paths must be absolute in the execution environment")
        for index, first in enumerate(roots):
            for second in roots[index + 1 :]:
                if first.resolve().is_relative_to(
                    second.resolve()
                ) or second.resolve().is_relative_to(first.resolve()):
                    raise ValueError(
                        "campaign source, artifact, state, report and cache roots must be separate"
                    )
        for source in (self.query_bank, self.checksum_manifest):
            if any(
                source.resolve().is_relative_to(root.resolve())
                for root in (self.artifact_root, self.state_root, self.report_root)
            ):
                raise ValueError("campaign input files must be outside its writable roots")
        if not self.checksum_manifest_url.startswith("https://"):
            raise ValueError("checksum_manifest_url must identify an HTTPS source")
        return self

    @property
    def plan_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))

    @property
    def pipeline_options(self) -> DumpPipelineOptions:
        fields = (
            "namespace",
            "batch_records",
            "batch_source_bytes",
            "batch_artifact_bytes",
            "batch_passages",
            "encode_batch_rows",
            "partition_rows",
        )
        return DumpPipelineOptions.model_validate({key: getattr(self, key) for key in fields})


class CampaignShard(Record):
    shard_id: NonBlank
    run_name: NonBlank
    source_file: NonBlank
    inventory: ArtifactRef

    @model_validator(mode="after")
    def safe_names(self) -> Self:
        if re.fullmatch(r"shard[0-9]{2,5}", self.shard_id) is None:
            raise ValueError("invalid campaign shard ID")
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", self.run_name) is None:
            raise ValueError("invalid campaign run name")
        ArtifactRef.safe_relative_path(self.source_file)
        if Path(self.source_file).name != self.source_file:
            raise ValueError("campaign source_file must be a flat filename")
        return self


class CampaignInventory(Record):
    plan_sha256: Sha256
    checksum_manifest: ArtifactRef
    shards: tuple[CampaignShard, ...] = Field(min_length=1, max_length=10000)


class SelectionUnit(Record):
    query_spec_id: NonBlank
    prepared_id: NonBlank
    shard_id: NonBlank
    source_store: NonBlank
    source_receipt: ArtifactRef
    source_release: ArtifactRef
    publication: ExportPublication


class DiskReserveError(RuntimeError):
    """Stop before beginning another batch; committed work remains resumable."""


def progress(event: str, **values: object) -> None:
    print(
        "[campaign] " + json.dumps({"event": event, **values}, allow_nan=False),
        file=sys.stderr,
        flush=True,
    )


def save_record(store: FilesystemArtifactStore, path: str, value: Record) -> ArtifactRef:
    return publish_bytes(store, (value.model_dump_json(indent=2) + "\n").encode(), path=path)


def save_json(store: FilesystemArtifactStore, path: str, value: dict[str, Any]) -> ArtifactRef:
    return publish_bytes(
        store,
        (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        path=path,
    )


def report(plan: CampaignPlan, name: str, value: dict[str, Any]) -> None:
    from wikivector.cli import _write_report

    _write_report(plan.report_root / name, json.dumps(value, indent=2, allow_nan=False))


@contextmanager
def campaign_lock(plan: CampaignPlan) -> Iterator[None]:
    plan.state_root.mkdir(parents=True, exist_ok=True)
    with (plan.state_root / "campaign.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another campaign operation holds this state root") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def check_disk(plan: CampaignPlan, *, publication_bytes: int = 0) -> None:
    reserve = int(plan.minimum_free_disk_gib * 1024**3)
    for root in (plan.artifact_root, plan.state_root, plan.report_root):
        ancestor = root
        while not ancestor.exists():
            ancestor = ancestor.parent
        free = shutil.disk_usage(ancestor).free
        required = reserve + (publication_bytes if root == plan.artifact_root else 0)
        if free < required:
            raise DiskReserveError(
                f"{root}: {free / 1024**3:.1f} GiB free cannot cover the "
                f"{plan.minimum_free_disk_gib:g} GiB reserve and pending publication "
                f"({publication_bytes / 1024**3:.1f} GiB); resume after freeing or archiving space"
            )


def query_directory(plan: CampaignPlan) -> Path:
    digest, _ = sha256_file(plan.query_bank)
    return plan.artifact_root / "queries" / digest


def shard_store(plan: CampaignPlan, shard: CampaignShard) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(plan.artifact_root / "shards" / shard.shard_id / "store")


def shard_prefix(plan: CampaignPlan, shard: CampaignShard) -> str:
    return f"namespaces/{plan.namespace}/dump-runs/{shard.run_name}"


def choose_shards(inventory: CampaignInventory, shard_id: str | None) -> tuple[CampaignShard, ...]:
    if shard_id is None:
        return inventory.shards
    if shard_id == "first":
        return inventory.shards[:1]
    chosen = tuple(item for item in inventory.shards if item.shard_id == shard_id)
    if not chosen:
        raise ValueError(f"unknown shard ID {shard_id!r}; use status to list pinned shards")
    return chosen


def load_inventory(plan: CampaignPlan) -> CampaignInventory:
    store = FilesystemArtifactStore(plan.artifact_root)
    pinned = CampaignPlan.model_validate_json(store.read_key("plan.json"))
    if pinned != plan:
        raise ArtifactConflictError(
            "campaign plan differs from the pinned plan; use a new campaign root"
        )
    inventory = CampaignInventory.model_validate_json(store.read_key("inventory.json"))
    if inventory.plan_sha256 != plan.plan_sha256 or len(inventory.shards) != plan.expected_shards:
        raise IntegrityError("campaign inventory does not match its plan")
    ids = [item.shard_id for item in inventory.shards]
    files = [item.source_file for item in inventory.shards]
    if len(set(ids)) != len(ids) or len(set(files)) != len(files):
        raise IntegrityError("campaign inventory repeats a shard or source file")
    store.verified_path(inventory.checksum_manifest)
    return inventory


def _checksum_entries(path: Path) -> dict[str, str]:
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("checksum manifest exceeds the 16 MiB metadata limit")
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9A-Fa-f]{64}) [ *](.+)", line)
        if match is None:
            raise ValueError("checksum manifest must contain SHA256SUMS lines")
        name = match[2].removeprefix("./")
        if name in entries or Path(name).name != name:
            raise ValueError("checksum manifest requires unique flat relative filenames")
        entries[name] = match[1].lower()
    return entries


def _source_order(path: Path) -> tuple[int, str]:
    match = re.search(r"-p([0-9]+)p[0-9]+\.xml(?:\.bz2)?$", path.name)
    return (int(match[1]) if match else 0, path.name)


def create_inventory(plan: CampaignPlan) -> CampaignInventory:
    check_disk(plan)
    if not plan.source_root.is_dir():
        raise ValueError("source_root is not a directory")
    sources = sorted(plan.source_root.glob(plan.source_glob), key=_source_order)
    if len(sources) != plan.expected_shards or any(
        not item.is_file() or item.is_symlink() for item in sources
    ):
        raise ValueError(
            f"expected {plan.expected_shards} regular source files; found {len(sources)}"
        )
    checksums = _checksum_entries(plan.checksum_manifest)
    if any(path.name not in checksums for path in sources):
        raise ValueError("a selected shard is missing from the supplied official checksum manifest")
    store = FilesystemArtifactStore(plan.artifact_root)
    save_record(store, "plan.json", plan)
    checksum_ref = publish_file(
        store, plan.checksum_manifest, path="inputs/SHA256SUMS", media_type="text/plain"
    )
    shards = []
    for index, path in enumerate(sources, start=1):
        shard_id = f"shard{index:02d}"
        run_name = f"{plan.campaign_name}-{shard_id}"
        progress("hash_source", shard=shard_id, file=path.name)
        inventory = inventory_files(
            plan.source_root,
            [path.name],
            wiki=plan.wiki,
            language=plan.language,
            base_url=plan.base_url,
            name=run_name,
            source_urls={path.name: plan.checksum_manifest_url.rsplit("/", 1)[0] + "/" + path.name},
        )
        if inventory.files[0].snapshot.dump.sha256 != checksums[path.name]:
            raise IntegrityError(f"source checksum differs from SHA256SUMS: {path.name}")
        ref = save_record(store, f"inputs/{shard_id}.inventory.json", inventory)
        shards.append(
            CampaignShard(
                shard_id=shard_id, run_name=run_name, source_file=path.name, inventory=ref
            )
        )
    result = CampaignInventory(
        plan_sha256=plan.plan_sha256, checksum_manifest=checksum_ref, shards=tuple(shards)
    )
    save_record(store, "inventory.json", result)
    return result


def status(plan: CampaignPlan) -> dict[str, Any]:
    inventory = load_inventory(plan)
    rows: list[dict[str, Any]] = []
    for shard in inventory.shards:
        root = plan.artifact_root / "shards" / shard.shard_id / "store"
        prefix = root / shard_prefix(plan, shard)
        row: dict[str, Any] = {
            "shard_id": shard.shard_id,
            "source_file": shard.source_file,
            "store_root": str(root),
            "state": "pending",
            "batches": 0,
        }
        manifest = prefix / "manifest.json"
        if manifest.is_file():
            item = load_record(manifest, DumpRunManifest)
            row.update(
                state="complete" if item.complete and not item.counts.failed else "failed",
                batches=item.batches,
                counts=item.counts.model_dump(mode="json"),
            )
        elif prefix.is_dir():
            checkpoints = sorted((prefix / "checkpoints").glob("*.json"))
            row["state"] = "in_progress"
            if checkpoints:
                checkpoint = load_record(checkpoints[-1], DumpCheckpoint)
                row.update(
                    batches=checkpoint.sequence + 1,
                    counts=checkpoint.counts.model_dump(mode="json"),
                )
        rows.append(row)
    return {
        "campaign": plan.campaign_name,
        "shards": rows,
        "ingestion_complete": all(row["state"] == "complete" for row in rows),
        "authority": "status only; use campaign verify for an independent audit",
    }


def verify_shard(plan: CampaignPlan, shard: CampaignShard) -> DumpRunVerification:
    progress("verify_shard", shard=shard.shard_id)
    verified = verify_dump_run(
        shard_store(plan, shard),
        run_name=shard.run_name,
        namespace=plan.namespace,
        state_root=plan.state_root / "shards" / shard.shard_id,
    )
    configuration = DumpPipelineConfiguration.model_validate_json(
        shard_store(plan, shard).read_bytes(verified.configuration)
    )
    pinned = DumpInventory.model_validate_json(
        FilesystemArtifactStore(plan.artifact_root).read_bytes(shard.inventory)
    )
    if (
        configuration.inventory != pinned
        or configuration.input_policy != plan.input_policy
        or configuration.options != plan.pipeline_options
        or configuration.chunking_policy != plan.chunking_policy
        or configuration.read_policy != plan.read_policy
        or configuration.parser_spec != plan.parser_spec
    ):
        raise IntegrityError("shard configuration differs from the pinned campaign plan")
    if not verified.complete or not verified.source_exhausted or verified.counts.failed:
        raise ValueError(
            f"{shard.shard_id} has incomplete or failed source outcomes; inspect its report"
        )
    return verified


def _audit_source_identities(plan: CampaignPlan, shards: Sequence[CampaignShard]) -> dict[str, int]:
    """Disk-backed cross-store current-revision consistency audit."""
    plan.state_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="source-audit-", dir=plan.state_root) as temporary:
        with sqlite3.connect(str(Path(temporary) / "identities.sqlite")) as connection:
            connection.execute(
                "CREATE TABLE revisions (document TEXT PRIMARY KEY, revision TEXT, content TEXT)"
            )
            connection.execute(
                "CREATE TABLE native_revisions (wiki TEXT, revision INTEGER, document TEXT, "
                "PRIMARY KEY (wiki, revision))"
            )
            occurrences = duplicates = 0
            for shard in shards:
                progress("audit_source_identities", shard=shard.shard_id)
                for outcome in iter_dump_outcomes(
                    shard_store(plan, shard), run_name=shard.run_name, namespace=plan.namespace
                ):
                    revision = outcome.revision
                    if revision is None or outcome.status != "successful":
                        continue
                    occurrences += 1
                    native = connection.execute(
                        "SELECT document FROM native_revisions WHERE wiki=? AND revision=?",
                        (revision.wiki, revision.source_revision_id),
                    ).fetchone()
                    if native is not None and native[0] != revision.document_id:
                        raise IntegrityError(
                            "conflicting native source revision IDs across shard stores"
                        )
                    connection.execute(
                        "INSERT OR IGNORE INTO native_revisions VALUES (?, ?, ?)",
                        (revision.wiki, revision.source_revision_id, revision.document_id),
                    )
                    previous = connection.execute(
                        "SELECT revision, content FROM revisions WHERE document=?",
                        (revision.document_id,),
                    ).fetchone()
                    value = (revision.revision_id, revision.content_sha256)
                    if previous is not None:
                        if previous != value:
                            raise IntegrityError(
                                "conflicting current source revisions across shard stores"
                            )
                        duplicates += 1
                    else:
                        connection.execute(
                            "INSERT INTO revisions VALUES (?, ?, ?)", (revision.document_id, *value)
                        )
                connection.commit()
            return {
                "source_occurrences": occurrences,
                "unique_documents": occurrences - duplicates,
                "duplicate_source_occurrences": duplicates,
            }


def run_campaign(
    plan: CampaignPlan,
    *,
    encoder_factory: Callable[[], tuple[EmbeddingInputBuilder, DumpEncoder]],
    shard_id: str | None = None,
    max_batches: int | None = None,
    max_shards: int | None = None,
    cpu_workers: int | str = 1,
    cpu_prefetch: int | None = None,
    selection: tuple[PreparedQueryBank, npt.NDArray[np.float32], QuerySpec] | None = None,
) -> dict[str, Any]:
    workers = resolve_cpu_workers(cpu_workers)
    prefetch = resolve_prefetch(workers, cpu_prefetch)
    inventory = load_inventory(plan)
    shards = choose_shards(inventory, shard_id)
    if max_shards is not None:
        if max_shards < 1:
            raise ValueError("max-shards must be positive")
        shards = shards[:max_shards]
    if max_batches is not None and max_batches < 1:
        raise ValueError("max-batches must be positive")
    encoder_pair: tuple[EmbeddingInputBuilder, DumpEncoder] | None = None
    verifications: dict[str, DumpRunVerification] = {}
    started = time.monotonic()
    root_store = FilesystemArtifactStore(plan.artifact_root)
    if selection is not None:
        validate_selection_query(plan, *selection)
    selection_target = _selection_target(plan, selection[0], selection[2]) if selection else None
    for shard in shards:
        check_disk(plan)
        store = shard_store(plan, shard)
        if not (store.root / shard_prefix(plan, shard) / "manifest.json").is_file():
            if encoder_pair is None:
                progress("load_passage_encoder", device=plan.passage_device)
                encoder_pair = encoder_factory()
            builder, encoder = encoder_pair
            if builder.policy != plan.input_policy:
                raise ValueError("encoder builder input policy differs from the campaign plan")
            pinned = DumpInventory.model_validate_json(root_store.read_bytes(shard.inventory))

            def accepted(event: DumpBatchProgress, active: CampaignShard = shard) -> None:
                progress(
                    "batch_committed",
                    shard=active.shard_id,
                    sequence=event.sequence,
                    passages=event.counts.passages,
                    pages=event.counts.pages,
                    failed=event.counts.failed,
                    preparation_workers=event.preparation_workers,
                    stage_seconds={
                        key: round(value, 3) for key, value in event.stage_seconds.items()
                    },
                    prepared_cpu_seconds=round(event.prepared_cpu_seconds, 3),
                )
                if selection is not None and event.release is not None:
                    assert selection_target is not None
                    _select_batch(
                        plan,
                        active,
                        *selection,
                        target=selection_target,
                        receipt_ref=event.receipt,
                        release=event.release,
                        sequence=event.sequence,
                    )

            def recovering(
                batches: int, counts: DumpCounts, elapsed: float, active_id: str = shard.shard_id
            ) -> None:
                progress(
                    "recovering_archive",
                    shard=active_id,
                    checked_batches=batches,
                    checked_passages=counts.passages,
                    elapsed_seconds=round(elapsed, 3),
                )

            progress(
                "ingest_shard",
                shard=shard.shard_id,
                file=shard.source_file,
                preparation_workers=workers,
                cpu_prefetch=prefetch,
            )
            result = run_dump_pipeline(
                store=store,
                source_root=plan.source_root,
                inventory=pinned,
                builder=builder,
                encoder=encoder,
                state_root=plan.state_root / "shards" / shard.shard_id,
                run_name=shard.run_name,
                options=plan.pipeline_options,
                read_policy=plan.read_policy,
                parser_spec=plan.parser_spec,
                chunking_policy=plan.chunking_policy,
                max_batches=max_batches,
                cpu_workers=workers,
                cpu_prefetch=prefetch,
                on_batch=accepted,
                on_recovery=recovering,
                before_batch=lambda: check_disk(plan),
            )
            report(plan, f"{shard.shard_id}-ingestion.json", result.model_dump(mode="json"))
            if not result.complete:
                if result.source_exhausted:
                    raise ValueError(
                        f"{shard.shard_id} exhausted its source with {result.counts.failed} failed "
                        f"outcomes and {result.counts.incomplete_files} incomplete files"
                    )
                payload = {
                    "campaign": plan.campaign_name,
                    "state": "paused",
                    "shard_id": shard.shard_id,
                    "reason": "max_batches",
                    "preparation_workers": workers,
                    "cpu_prefetch": prefetch,
                    "elapsed_seconds": time.monotonic() - started,
                    **result.model_dump(mode="json"),
                }
                report(plan, "last-run.json", payload)
                return payload
            if result.counts.failed:
                raise ValueError(
                    f"{shard.shard_id} recorded {result.counts.failed} failed source outcomes"
                )
        verified = verify_shard(plan, shard)
        verifications[shard.shard_id] = verified
        save_record(root_store, f"shards/{shard.shard_id}/verified.json", verified)
        if selection is not None:
            prepared, vectors, query = selection
            select_shard(plan, shard, prepared, vectors, query, verified=verified)
    state = status(plan)
    if (
        selection is None
        and state["ingestion_complete"]
        and len(verifications) == len(inventory.shards)
    ):
        audit = _audit_source_identities(plan, inventory.shards)
        save_json(
            root_store,
            "ingestion-complete.json",
            {
                "plan_sha256": plan.plan_sha256,
                "shards": [item.shard_id for item in inventory.shards],
                **audit,
            },
        )
    payload = {
        **state,
        "state": "complete" if state["ingestion_complete"] else "partial",
        "preparation_workers": workers,
        "cpu_prefetch": prefetch,
        "elapsed_seconds": time.monotonic() - started,
    }
    if selection is not None:
        payload["selection"] = aggregate_selection(
            plan, inventory, selection[0], selection[2], verifications=verifications
        )
    report(plan, "last-run.json", payload)
    return payload


def selection_directory(plan: CampaignPlan, prepared: PreparedQueryBank, query: QuerySpec) -> Path:
    digest = config_hash(
        {
            "prepared_id": prepared.prepared_id,
            "query": query.model_dump(mode="json"),
            "implementation": "wikivector.campaign.selection.v1",
        }
    )
    return plan.artifact_root / "selections" / digest


def validate_selection_query(
    plan: CampaignPlan,
    prepared: PreparedQueryBank,
    vectors: npt.NDArray[np.float32],
    query: QuerySpec,
) -> None:
    saved, saved_vectors = load_prepared_bank(query_directory(plan))
    if (
        saved != prepared
        or vectors.dtype != saved_vectors.dtype
        or not np.array_equal(vectors, saved_vectors)
    ):
        raise IntegrityError("selection query vectors differ from the pinned prepared bank")
    if (
        query.embedding != prepared.embedding
        or query.query_id != prepared.bank_id
        or tuple((phrase.phrase_id, phrase.text) for phrase in query.phrases)
        != tuple((phrase.phrase_id, phrase.text) for phrase in prepared.phrases)
    ):
        raise IntegrityError("selection query text, IDs or embedding differ from the prepared bank")


def read_unit_result(
    target: FilesystemArtifactStore, unit: SelectionUnit, query: QuerySpec, *, max_rows: int
) -> SelectionResult:
    result = SelectionExportReader(target, max_rows=max_rows).read_result(unit.publication.artifact)
    if (
        result.query.query != query
        or len(result.bindings) != 1
        or result.bindings[0].release != unit.source_release
    ):
        raise IntegrityError("saved selection export differs from its bound query/source release")
    return result


def _selection_target(
    plan: CampaignPlan, prepared: PreparedQueryBank, query: QuerySpec
) -> FilesystemArtifactStore:
    target = FilesystemArtifactStore(selection_directory(plan, prepared, query))
    save_record(target, "query.json", query)
    save_record(target, "prepared-query.json", prepared)
    query_store = FilesystemArtifactStore(query_directory(plan))
    for reference in (prepared.bank, prepared.vectors, prepared.vector_ids):
        publish_file(
            target,
            query_store.verified_path(reference),
            path=reference.path,
            media_type=reference.media_type,
        )
    return target


def _select_batch(
    plan: CampaignPlan,
    shard: CampaignShard,
    prepared: PreparedQueryBank,
    vectors: npt.NDArray[np.float32],
    query: QuerySpec,
    *,
    target: FilesystemArtifactStore,
    receipt_ref: ArtifactRef,
    release: ArtifactRef,
    sequence: int,
) -> SelectionUnit:
    """Publish one accepted release's selection without waiting for shard EOF."""
    check_disk(plan)
    key = f"shards/{shard.shard_id}/batches/{sequence:012d}.json"
    if (target.root / key).exists():
        unit = SelectionUnit.model_validate_json(target.read_key(key))
        if (
            unit.source_receipt != receipt_ref
            or unit.source_release != release
            or unit.query_spec_id != query.query_spec_id
            or unit.prepared_id != prepared.prepared_id
            or unit.source_store != f"shards/{shard.shard_id}/store"
            or unit.shard_id != shard.shard_id
        ):
            raise IntegrityError("selection receipt differs from its source/query binding")
        read_unit_result(target, unit, query, max_rows=plan.batch_passages)
    else:
        resolved = resolve_query(
            query, corpus_embedding=prepared.embedding, encoder_embedding=prepared.embedding
        )
        data = from_storage_releases(
            shard_store(plan, shard),
            [release],
            query=resolved,
            phrase_ids=prepared.phrase_ids,
            phrase_vectors=vectors,
            max_rows=plan.batch_passages,
            repeat_verification=False,
        )
        result = blocked_select(data, passage_block_size=256, phrase_batch_size=32)
        publication = export_selection(result, target, part_rows=1000)
        unit = SelectionUnit(
            query_spec_id=query.query_spec_id,
            prepared_id=prepared.prepared_id,
            shard_id=shard.shard_id,
            source_store=f"shards/{shard.shard_id}/store",
            source_receipt=receipt_ref,
            source_release=release,
            publication=publication,
        )
        save_record(target, key, unit)
    progress(
        "release_selected",
        shard=shard.shard_id,
        sequence=sequence,
        selected=unit.publication.manifest.member_count,
    )
    return unit


def select_shard(
    plan: CampaignPlan,
    shard: CampaignShard,
    prepared: PreparedQueryBank,
    vectors: npt.NDArray[np.float32],
    query: QuerySpec,
    *,
    verified: DumpRunVerification | None = None,
) -> dict[str, Any]:
    validate_selection_query(plan, prepared, vectors, query)
    verified = verified or verify_shard(plan, shard)
    source = shard_store(plan, shard)
    target = _selection_target(plan, prepared, query)
    selected = releases = 0
    for receipt_ref, receipt in iter_dump_receipts(
        source, run_name=shard.run_name, namespace=plan.namespace
    ):
        if receipt.release is None:
            continue
        unit = _select_batch(
            plan,
            shard,
            prepared,
            vectors,
            query,
            target=target,
            receipt_ref=receipt_ref,
            release=receipt.release,
            sequence=receipt.sequence,
        )
        selected += unit.publication.manifest.occurrence_count
        releases += 1
    if releases != verified.vector_releases:
        raise IntegrityError("selection release coverage differs from verified ingestion")
    result_summary = {
        "shard_id": shard.shard_id,
        "source_store": f"shards/{shard.shard_id}/store",
        "source_manifest": verified.manifest.model_dump(mode="json") if verified.manifest else None,
        "query_spec_id": query.query_spec_id,
        "prepared_id": prepared.prepared_id,
        "releases": releases,
        "selected_occurrences": selected,
        "input_passages": verified.counts.passages,
        "complete": True,
    }
    save_json(target, f"shards/{shard.shard_id}/manifest.json", result_summary)
    return result_summary


def aggregate_selection(
    plan: CampaignPlan,
    inventory: CampaignInventory,
    prepared: PreparedQueryBank,
    query: QuerySpec,
    *,
    verifications: dict[str, DumpRunVerification] | None = None,
) -> dict[str, Any]:
    """Publish a deduplicated JSONL corpus only after every shard selection completes."""
    target = FilesystemArtifactStore(selection_directory(plan, prepared, query))
    missing = [
        shard.shard_id
        for shard in inventory.shards
        if not (target.root / "shards" / shard.shard_id / "manifest.json").is_file()
    ]
    if missing:
        return {"complete": False, "missing_shards": missing, "output": str(target.root)}
    check_disk(plan)
    verifications = dict(verifications or {})
    for shard in inventory.shards:
        if shard.shard_id not in verifications:
            verifications[shard.shard_id] = verify_shard(plan, shard)
    source_audit = _audit_source_identities(plan, inventory.shards)
    phrase_groups = {row.phrase_id: row.group_id for row in prepared.phrases}
    groups: Counter[str] = Counter()
    phrases: Counter[str] = Counter()
    occurrences = units = 0
    shard_refs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="selection-audit-", dir=plan.state_root) as temporary:
        with sqlite3.connect(str(Path(temporary) / "selected.sqlite")) as connection:
            connection.execute(
                "CREATE TABLE passages (id TEXT PRIMARY KEY, content TEXT, locations TEXT)"
            )
            for shard in inventory.shards:
                manifest_path = target.root / "shards" / shard.shard_id / "manifest.json"
                shard_summary = json.loads(manifest_path.read_bytes())
                verified = verifications[shard.shard_id]
                if (
                    shard_summary.get("query_spec_id") != query.query_spec_id
                    or shard_summary.get("prepared_id") != prepared.prepared_id
                    or shard_summary.get("shard_id") != shard.shard_id
                    or shard_summary.get("source_store") != f"shards/{shard.shard_id}/store"
                    or shard_summary.get("source_manifest")
                    != (verified.manifest.model_dump(mode="json") if verified.manifest else None)
                    or shard_summary.get("input_passages") != verified.counts.passages
                    or shard_summary.get("complete") is not True
                ):
                    raise IntegrityError(
                        "aggregate shard summary differs from its verified source/query"
                    )
                shard_refs.append(publish_file(target, manifest_path).model_dump(mode="json"))
                source = shard_store(plan, shard)
                shard_units = shard_occurrences = 0
                for receipt_ref, receipt in iter_dump_receipts(
                    source, run_name=shard.run_name, namespace=plan.namespace
                ):
                    if receipt.release is None:
                        continue
                    check_disk(plan)
                    key = f"shards/{shard.shard_id}/batches/{receipt.sequence:012d}.json"
                    unit = SelectionUnit.model_validate_json(target.read_key(key))
                    if (
                        unit.source_receipt != receipt_ref
                        or unit.source_release != receipt.release
                        or unit.query_spec_id != query.query_spec_id
                        or unit.prepared_id != prepared.prepared_id
                        or unit.shard_id != shard.shard_id
                        or unit.source_store != f"shards/{shard.shard_id}/store"
                    ):
                        raise IntegrityError("aggregate encountered a mismatched selection receipt")
                    units += 1
                    shard_units += 1
                    result = read_unit_result(target, unit, query, max_rows=plan.batch_passages)
                    for member in result.members:
                        occurrences += len(member.occurrences)
                        shard_occurrences += len(member.occurrences)
                        location = {
                            "shard_id": shard.shard_id,
                            "source_store": unit.source_store,
                            "source_release": unit.source_release.model_dump(mode="json"),
                            "selection_export": unit.publication.artifact.model_dump(mode="json"),
                        }
                        prior = connection.execute(
                            "SELECT content, locations FROM passages WHERE id=?",
                            (member.passage_id,),
                        ).fetchone()
                        if prior is None:
                            connection.execute(
                                "INSERT INTO passages VALUES (?, ?, ?)",
                                (
                                    member.passage_id,
                                    member.model_dump_json(),
                                    json.dumps([location], sort_keys=True),
                                ),
                            )
                            phrases.update(match.phrase_id for match in member.matches)
                            groups.update(
                                {phrase_groups[match.phrase_id] for match in member.matches}
                            )
                        else:
                            previous = SelectedPassage.model_validate_json(prior[0])
                            if (
                                previous.passage != member.passage
                                or previous.matches != member.matches
                            ):
                                raise IntegrityError(
                                    "same passage identity has conflicting content or query scores"
                                )
                            merged = previous.model_copy(
                                update={
                                    "occurrences": tuple(
                                        sorted(
                                            set(previous.occurrences) | set(member.occurrences),
                                            key=lambda row: row.key,
                                        )
                                    )
                                }
                            )
                            locations = json.loads(prior[1])
                            if location not in locations:
                                locations.append(location)
                            connection.execute(
                                "UPDATE passages SET content=?, locations=? WHERE id=?",
                                (
                                    merged.model_dump_json(),
                                    json.dumps(locations, sort_keys=True),
                                    member.passage_id,
                                ),
                            )
                    connection.commit()
                if (
                    shard_units != verified.vector_releases
                    or shard_units != shard_summary.get("releases")
                    or shard_occurrences != shard_summary.get("selected_occurrences")
                ):
                    raise IntegrityError(
                        "aggregate selection coverage differs from the shard summary"
                    )
            unique = int(connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0])
            corpus = Path(temporary) / "selected-passages.jsonl"
            with corpus.open("w", encoding="utf-8") as handle:
                for index, (content, locations) in enumerate(
                    connection.execute("SELECT content, locations FROM passages ORDER BY id")
                ):
                    if index % 1000 == 0:
                        check_disk(plan)
                    row = {
                        "selected_passage": json.loads(content),
                        "locations": json.loads(locations),
                    }
                    handle.write(
                        json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                    )
            check_disk(plan, publication_bytes=corpus.stat().st_size)
            corpus_ref = publish_file(
                target, corpus, path="selected-passages.jsonl", media_type="application/x-ndjson"
            )
    summary = {
        "complete": True,
        "plan_sha256": plan.plan_sha256,
        "prepared_id": prepared.prepared_id,
        "query_spec_id": query.query_spec_id,
        "unique_passages": unique,
        "source_occurrences": occurrences,
        "release_exports": units,
        "source_audit": source_audit,
        "query_matches": dict(sorted(phrases.items())),
        "group_matches": dict(sorted(groups.items())),
        "shards": shard_refs,
        "corpus": corpus_ref.model_dump(mode="json"),
    }
    save_json(target, "manifest.json", summary)
    return {**summary, "output": str(target.root)}


def select_campaign(
    plan: CampaignPlan,
    prepared: PreparedQueryBank,
    vectors: npt.NDArray[np.float32],
    query: QuerySpec,
    *,
    shard_id: str | None = None,
) -> dict[str, Any]:
    inventory = load_inventory(plan)
    verifications = {}
    for shard in choose_shards(inventory, shard_id):
        verified = verify_shard(plan, shard)
        verifications[shard.shard_id] = verified
        select_shard(plan, shard, prepared, vectors, query, verified=verified)
    result = aggregate_selection(plan, inventory, prepared, query, verifications=verifications)
    report(plan, "last-selection.json", result)
    return result


def verify_campaign(plan: CampaignPlan, *, shard_id: str | None = None) -> dict[str, Any]:
    inventory = load_inventory(plan)
    shards = choose_shards(inventory, shard_id)
    verified = [verify_shard(plan, shard) for shard in shards]
    result = {
        "campaign": plan.campaign_name,
        "verified_shards": len(verified),
        "campaign_complete": len(verified) == len(inventory.shards),
        "counts": {
            name: sum(getattr(item.counts, name) for item in verified)
            for name in DumpCounts.model_fields
        },
        **_audit_source_identities(plan, shards),
    }
    report(plan, "verification.json", result)
    return result
