"""Select a frozen, checkpointed prefix without replaying a whole dump run.

This path validates journal metadata and outcome accounting, then independently
validates each selected storage release once. It does not replace the full dump
audit and never publishes a full-shard or full-campaign completion marker.
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from wikivector.campaign import (
    CampaignPlan,
    CampaignShard,
    SelectionUnit,
    check_disk,
    choose_shards,
    load_inventory,
    progress,
    query_directory,
    read_unit_result,
    save_json,
    save_record,
    selection_directory,
    shard_prefix,
    shard_store,
    validate_selection_query,
)
from wikivector.campaign_queries import PreparedQueryBank
from wikivector.config import resolve_query
from wikivector.contracts import ArtifactRef, QuerySpec, StageReceipt
from wikivector.dump_pipeline import _delta, _key, _lines, _optional, _read, _sum_counts
from wikivector.identity import config_hash, stable_id
from wikivector.pipeline import PassageBuildReceipt
from wikivector.pipeline_records import (
    DumpBatchReceipt,
    DumpCheckpoint,
    DumpCounts,
    DumpCursor,
    DumpOutcome,
    DumpPipelineConfiguration,
    EncodedDumpBatch,
    PreparedDumpBatch,
)
from wikivector.selection.export import export_selection
from wikivector.selection.records import SelectedPassage, SelectionResult
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import from_storage_releases
from wikivector.source.inventory import DumpInventory
from wikivector.storage.base import IntegrityError, check_no_symlink_components, publish_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import StorageRelease, stage_key


@dataclass(frozen=True)
class _Snapshot:
    shard: CampaignShard
    store: FilesystemArtifactStore
    prefix: str
    configuration_ref: ArtifactRef
    configuration: DumpPipelineConfiguration
    checkpoint_ref: ArtifactRef
    checkpoint: DumpCheckpoint


@dataclass(frozen=True)
class _Batch:
    reference: ArtifactRef
    receipt: DumpBatchReceipt
    prepared: PreparedDumpBatch
    outcomes: tuple[DumpOutcome, ...]


def _snapshot(plan: CampaignPlan, shard_id: str) -> _Snapshot:
    if not isinstance(shard_id, str) or not shard_id:
        raise ValueError("committed-prefix operations require one explicit shard")
    shard = choose_shards(load_inventory(plan), shard_id)[0]
    store = shard_store(plan, shard)
    prefix = shard_prefix(plan, shard)
    found = _optional(store, f"{prefix}/configuration.json", DumpPipelineConfiguration)
    if found is None:
        raise ValueError("the selected shard has no published dump configuration")
    configuration_ref, configuration = found
    pinned = DumpInventory.model_validate_json(
        FilesystemArtifactStore(plan.artifact_root).read_bytes(shard.inventory)
    )
    if (
        configuration.run_name != shard.run_name
        or configuration.inventory != pinned
        or configuration.input_policy != plan.input_policy
        or configuration.options != plan.pipeline_options
        or configuration.chunking_policy != plan.chunking_policy
        or configuration.read_policy != plan.read_policy
        or configuration.parser_spec != plan.parser_spec
    ):
        raise IntegrityError("shard configuration differs from the pinned campaign plan")
    directory = store.root / prefix / "checkpoints"
    check_no_symlink_components(directory)
    sequence = -1
    if directory.is_dir():
        for path in directory.iterdir():
            if re.fullmatch(r"[0-9]{12}\.json", path.name):
                sequence = max(sequence, int(path.stem))
    if sequence < 0:
        raise ValueError("the selected shard has no checkpointed committed batches")
    found_checkpoint = _optional(store, _key(prefix, "checkpoints", sequence), DumpCheckpoint)
    assert found_checkpoint is not None
    checkpoint_ref, checkpoint = found_checkpoint
    if (
        checkpoint.sequence != sequence
        or checkpoint.configuration_sha256 != configuration.configuration_sha256
        or checkpoint.receipt.path != _key(prefix, "receipts", sequence)
    ):
        raise IntegrityError("checkpoint slot, configuration or receipt binding differs")
    return _Snapshot(
        shard, store, prefix, configuration_ref, configuration, checkpoint_ref, checkpoint
    )


def _outcomes(snapshot: _Snapshot, prepared: PreparedDumpBatch) -> tuple[DumpOutcome, ...]:
    configuration = snapshot.configuration
    options = configuration.options
    if (
        prepared.delta.outcomes > options.batch_records
        or prepared.delta.passages > options.batch_passages
        or prepared.outcomes.size_bytes > options.batch_artifact_bytes
        or prepared.before.file_index >= len(configuration.inventory.files)
    ):
        raise IntegrityError("prepared batch exceeds its source or configured bounds")
    rows = tuple(
        _lines(
            snapshot.store.verified_path(prepared.outcomes),
            DumpOutcome,
            max_rows=options.batch_records,
        )
    )
    if _delta(rows, prepared.file_done) != prepared.delta:
        raise IntegrityError("batch source accounting differs from its durable outcomes")
    source_file = configuration.inventory.files[prepared.before.file_index]
    for offset, row in enumerate(rows):
        source = row.source_ref
        if (
            row.ordinal != prepared.before.next_ordinal + offset
            or source.snapshot_id != source_file.snapshot.snapshot_id
            or source.path != source_file.snapshot.dump.path
            or source.file_sha256 != source_file.snapshot.dump.sha256
            or row.occurrence_id
            != stable_id(
                "source-occurrence",
                {"snapshot_id": source.snapshot_id, "scope": row.scope, "ordinal": row.ordinal},
            )
        ):
            raise IntegrityError("outcome identity, ordinal or source inventory differs")
        if row.scope == "page" and source.page_ordinal != row.ordinal:
            raise IntegrityError("outcome page ordinal differs from its source provenance")
        if row.scope == "stream" and source.page_ordinal is not None:
            raise IntegrityError("stream failure cannot invent a page occurrence")
        if row.terminal and (offset != len(rows) - 1 or prepared.file_done != "incomplete"):
            raise IntegrityError("terminal failure must close an incomplete input file")
        if row.revision is not None and (
            row.revision.wiki,
            row.revision.language,
            row.revision.page_id,
            row.revision.source_revision_id,
        ) != (
            configuration.inventory.wiki,
            configuration.inventory.language,
            row.page_id,
            row.source_revision_id,
        ):
            raise IntegrityError("outcome revision differs from its source identity")
    if prepared.file_done == "incomplete" and not any(row.terminal for row in rows):
        raise IntegrityError("incomplete file lacks a terminal failure outcome")
    if prepared.file_done == "complete":
        if any(row.terminal for row in rows):
            raise IntegrityError("terminal failure cannot be a completed input file")
        expected = source_file.expected_page_count
        if expected is not None and expected != (
            prepared.before.next_ordinal - 1 + sum(row.scope == "page" for row in rows)
        ):
            raise IntegrityError("completed input count differs from its pinned expected count")
    return rows


def _batch_metadata(snapshot: _Snapshot, receipt: DumpBatchReceipt) -> PreparedDumpBatch:
    store, configuration = snapshot.store, snapshot.configuration
    prepared = _read(store, receipt.prepared, PreparedDumpBatch)
    encoded = _read(store, receipt.encoded, EncodedDumpBatch)
    if (
        receipt.prepared.path != _key(snapshot.prefix, "prepared", receipt.sequence)
        or receipt.encoded.path != _key(snapshot.prefix, "encoded", receipt.sequence)
        or prepared.sequence != receipt.sequence
        or prepared.configuration_sha256 != configuration.configuration_sha256
        or prepared.previous_receipt != receipt.previous_receipt
        or encoded.prepared != receipt.prepared
        or encoded.embedding_space_id != configuration.embedding.embedding_space_id
        or encoded.rows != prepared.delta.passages
        or (receipt.release is None) != (prepared.delta.passages == 0)
    ):
        raise IntegrityError("accepted batch prepared/encoded/release metadata differs")
    outputs = [prepared.outcomes]
    if prepared.build_receipt is not None:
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
            raise IntegrityError("batch passage build differs from configuration/outcome totals")
        bindings = {item.relative_path: item.artifact for item in prepared.build_artifacts}
        if set(bindings) != {item.path for item in build.artifacts}:
            raise IntegrityError("batch build bindings differ from its build receipt")
        for original in build.artifacts:
            bound = bindings[original.path]
            if (bound.sha256, bound.size_bytes, bound.media_type) != (
                original.sha256,
                original.size_bytes,
                original.media_type,
            ):
                raise IntegrityError("bound build artifact differs from its original bytes")
        outputs.append(prepared.build_receipt)
        outputs.extend(binding.artifact for binding in prepared.build_artifacts)
    if receipt.release is not None:
        release = _read(store, receipt.release, StorageRelease)
        if (
            release.embedding != configuration.embedding
            or release.source_receipt != prepared.build_receipt
            or len(release.stage_receipts) != 1
        ):
            raise IntegrityError("accepted release differs from its build or embedding")
        vector_stage = _read(store, release.stage_receipts[0], StageReceipt)
        if vector_stage.inputs != (prepared.build_receipt, encoded.vectors, encoded.vector_ids):
            raise IntegrityError("release inputs differ from the accepted encoding receipt")
        outputs.append(receipt.release)
    expected_stage = StageReceipt.create(
        stage="ingest",
        implementation="wikivector.dump.sequential",
        implementation_version="1",
        configuration_sha256=configuration.configuration_sha256,
        inputs=(snapshot.configuration_ref, receipt.prepared, receipt.encoded),
        outputs=tuple({item.path: item for item in outputs}.values()),
    )
    if (
        receipt.stage_receipt.path
        != stage_key(expected_stage, namespace=configuration.options.namespace)
        or _read(store, receipt.stage_receipt, StageReceipt) != expected_stage
    ):
        raise IntegrityError("accepted ingest stage differs from its exact batch outputs")
    return prepared


def _batches(snapshot: _Snapshot) -> Iterator[_Batch]:
    """Stream one bounded metadata/outcome batch; consume through the frozen head."""
    previous: ArtifactRef | None = None
    cursor = DumpCursor()
    counts = DumpCounts()
    for sequence in range(snapshot.checkpoint.sequence + 1):
        found = _optional(
            snapshot.store, _key(snapshot.prefix, "receipts", sequence), DumpBatchReceipt
        )
        if found is None:
            raise IntegrityError("checkpointed receipt chain contains a missing batch")
        reference, receipt = found
        if (
            receipt.sequence != sequence
            or receipt.previous_receipt != previous
            or receipt.configuration_sha256 != snapshot.configuration.configuration_sha256
        ):
            raise IntegrityError("accepted receipt predecessor, sequence or configuration differs")
        prepared = _batch_metadata(snapshot, receipt)
        if prepared.before != cursor:
            raise IntegrityError("accepted batch source cursor is discontinuous")
        outcomes = _outcomes(snapshot, prepared)
        cursor = prepared.after
        counts = _sum_counts(counts, prepared.delta)
        previous = reference
        yield _Batch(reference, receipt, prepared, outcomes)
    if (
        snapshot.checkpoint.receipt != previous
        or snapshot.checkpoint.cursor != cursor
        or snapshot.checkpoint.counts != counts
    ):
        raise IntegrityError("checkpoint head, counts or cursor differs from accepted receipts")


def inspect_failures(
    plan: CampaignPlan, *, shard_id: str = "first", limit: int = 100
) -> dict[str, Any]:
    """Audit checkpointed outcomes without loading passage bodies or vectors."""
    if type(limit) is not int or not 0 <= limit <= 10000:
        raise ValueError("failure limit must be an integer between 0 and 10000")
    snapshot = _snapshot(plan, shard_id)
    reasons: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    for batch in _batches(snapshot):
        for row in batch.outcomes:
            if row.status != "failed":
                continue
            reasons[str(row.reason)] += 1
            if len(failures) < limit:
                failures.append(
                    {"batch_sequence": batch.receipt.sequence, **row.model_dump(mode="json")}
                )
    return {
        "campaign": plan.campaign_name,
        "shard_id": snapshot.shard.shard_id,
        "scope": "checkpointed-prefix",
        "configuration": snapshot.configuration_ref.model_dump(mode="json"),
        "checkpoint": snapshot.checkpoint_ref.model_dump(mode="json"),
        "through_sequence": snapshot.checkpoint.sequence,
        "counts": snapshot.checkpoint.counts.model_dump(mode="json"),
        "failed_outcomes": sum(reasons.values()),
        "reason_counts": dict(sorted(reasons.items())),
        "failures": failures,
        "failure_details_truncated": sum(reasons.values()) > len(failures),
        "limit": limit,
        "source_exhausted_at_checkpoint": snapshot.checkpoint.cursor.file_index
        == len(snapshot.configuration.inventory.files),
        "full_dump_audit_performed": False,
    }


def _add_result(
    connection: sqlite3.Connection,
    result: SelectionResult,
    unit: SelectionUnit,
    phrase_groups: dict[str, str],
    phrases: Counter[str],
    groups: Counter[str],
) -> int:
    occurrences = 0
    location = {
        "shard_id": unit.shard_id,
        "source_store": unit.source_store,
        "source_release": unit.source_release.model_dump(mode="json"),
        "selection_export": unit.publication.artifact.model_dump(mode="json"),
    }
    for member in result.members:
        occurrences += len(member.occurrences)
        prior = connection.execute(
            "SELECT content, locations FROM passages WHERE id=?", (member.passage_id,)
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
            groups.update({phrase_groups[match.phrase_id] for match in member.matches})
        else:
            previous = SelectedPassage.model_validate_json(prior[0])
            if previous.passage != member.passage or previous.matches != member.matches:
                raise IntegrityError("same passage ID has conflicting content or query scores")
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
    return occurrences


def select_committed_campaign(
    plan: CampaignPlan,
    prepared: PreparedQueryBank,
    vectors: npt.NDArray[np.float32],
    query: QuerySpec,
    *,
    shard_id: str,
    max_releases: int | None = None,
) -> dict[str, Any]:
    """Publish a usable partial corpus from one frozen shard prefix, without encoding."""
    if max_releases is not None and (type(max_releases) is not int or max_releases < 1):
        raise ValueError("max-releases must be a positive integer")
    validate_selection_query(plan, prepared, vectors, query)
    snapshot = _snapshot(plan, shard_id)
    if prepared.input_policy != snapshot.configuration.input_policy:
        raise IntegrityError("prepared queries differ from the accepted passage input policy")
    resolved = resolve_query(
        query,
        corpus_embedding=snapshot.configuration.embedding,
        encoder_embedding=prepared.embedding,
    )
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
    plan.state_root.mkdir(parents=True, exist_ok=True)
    reasons: Counter[str] = Counter()
    phrases: Counter[str] = Counter()
    groups: Counter[str] = Counter()
    phrase_groups = {phrase.phrase_id: phrase.group_id for phrase in prepared.phrases}
    counts = DumpCounts()
    included_counts = DumpCounts()
    included_head: ArtifactRef | None = None
    included_sequence = -1
    observed_releases = selected_releases = selected_occurrences = reused_units = 0
    units: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix="committed-selection-", dir=plan.state_root
    ) as temporary:
        scratch = Path(temporary)
        failures_path = scratch / "failed-outcomes.jsonl"
        with (
            sqlite3.connect(scratch / "selected.sqlite") as connection,
            failures_path.open("w", encoding="utf-8") as failures,
        ):
            connection.execute(
                "CREATE TABLE passages (id TEXT PRIMARY KEY, content TEXT, locations TEXT)"
            )
            for batch in _batches(snapshot):
                counts = _sum_counts(counts, batch.prepared.delta)
                for row in batch.outcomes:
                    if row.status == "failed":
                        reasons[str(row.reason)] += 1
                        failures.write(
                            json.dumps(
                                {
                                    "batch_sequence": batch.receipt.sequence,
                                    **row.model_dump(mode="json"),
                                },
                                sort_keys=True,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        )
                release_ref = batch.receipt.release
                if release_ref is None:
                    continue
                observed_releases += 1
                if max_releases is not None and selected_releases >= max_releases:
                    continue
                check_disk(plan)
                data = from_storage_releases(
                    snapshot.store,
                    [release_ref],
                    query=resolved,
                    phrase_ids=prepared.phrase_ids,
                    phrase_vectors=vectors,
                    max_rows=plan.batch_passages,
                    repeat_verification=False,
                )
                expected = {
                    row.revision.revision_id: row
                    for row in batch.outcomes
                    if row.status == "successful" and row.revision is not None
                }
                actual: Counter[str] = Counter()
                for selected_row in data.rows:
                    revision = selected_row.occurrence.revision
                    if (
                        revision.revision_id not in expected
                        or expected[revision.revision_id].revision != revision
                    ):
                        raise IntegrityError(
                            "released row differs from its accepted source outcome"
                        )
                    actual[revision.revision_id] += 1
                if len(data.rows) != batch.prepared.delta.passages or any(
                    actual[key] != row.passages for key, row in expected.items()
                ):
                    raise IntegrityError(
                        "released passage counts differ from accepted source outcomes"
                    )
                key = f"shards/{snapshot.shard.shard_id}/batches/{batch.receipt.sequence:012d}.json"
                saved = _optional(target, key, SelectionUnit)
                if saved is not None:
                    unit_ref, unit = saved
                    if (
                        unit.source_receipt != batch.reference
                        or unit.source_release != release_ref
                        or unit.query_spec_id != query.query_spec_id
                        or unit.prepared_id != prepared.prepared_id
                        or unit.shard_id != snapshot.shard.shard_id
                        or unit.source_store != f"shards/{snapshot.shard.shard_id}/store"
                    ):
                        raise IntegrityError(
                            "saved selection unit differs from its source/query binding"
                        )
                    result = read_unit_result(target, unit, query, max_rows=plan.batch_passages)
                    if result.input_sha256 != data.input_sha256:
                        raise IntegrityError(
                            "saved selection input differs from verified source/query bytes"
                        )
                    reused_units += 1
                else:
                    result = blocked_select(data, passage_block_size=256, phrase_batch_size=32)
                    publication = export_selection(result, target, part_rows=1000)
                    unit = SelectionUnit(
                        query_spec_id=query.query_spec_id,
                        prepared_id=prepared.prepared_id,
                        shard_id=snapshot.shard.shard_id,
                        source_store=f"shards/{snapshot.shard.shard_id}/store",
                        source_receipt=batch.reference,
                        source_release=release_ref,
                        publication=publication,
                    )
                    unit_ref = save_record(target, key, unit)
                selected_occurrences += _add_result(
                    connection, result, unit, phrase_groups, phrases, groups
                )
                units.append(unit_ref.model_dump(mode="json"))
                selected_releases += 1
                included_counts = counts
                included_head = batch.reference
                included_sequence = batch.receipt.sequence
                progress(
                    "prefix_release_selected",
                    shard=snapshot.shard.shard_id,
                    sequence=included_sequence,
                    releases=selected_releases,
                    selected_occurrences=selected_occurrences,
                )
            if max_releases is None or observed_releases <= max_releases:
                included_head = snapshot.checkpoint.receipt
                included_sequence = snapshot.checkpoint.sequence
                included_counts = counts
            assert included_head is not None
            descriptor = {
                "implementation": "wikivector.campaign.committed-prefix.v1",
                "plan_sha256": plan.plan_sha256,
                "prepared_id": prepared.prepared_id,
                "query_spec_id": query.query_spec_id,
                "shard_id": snapshot.shard.shard_id,
                "configuration": snapshot.configuration_ref.model_dump(mode="json"),
                "observed_checkpoint": snapshot.checkpoint_ref.model_dump(mode="json"),
                "included_head": included_head.model_dump(mode="json"),
                "max_releases": max_releases,
            }
            output = FilesystemArtifactStore(
                target.root / "committed-prefixes" / config_hash(descriptor)
            )
            unique = int(connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0])
            corpus_path = scratch / "selected-passages.jsonl"
            with corpus_path.open("w", encoding="utf-8") as handle:
                for index, (content, locations) in enumerate(
                    connection.execute("SELECT content, locations FROM passages ORDER BY id")
                ):
                    if index % 1000 == 0:
                        check_disk(plan)
                    handle.write(
                        json.dumps(
                            {
                                "selected_passage": json.loads(content),
                                "locations": json.loads(locations),
                            },
                            sort_keys=True,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
        check_disk(
            plan, publication_bytes=corpus_path.stat().st_size + failures_path.stat().st_size
        )
        corpus_ref = publish_file(
            output, corpus_path, path="selected-passages.jsonl", media_type="application/x-ndjson"
        )
        failures_ref = publish_file(
            output, failures_path, path="failed-outcomes.jsonl", media_type="application/x-ndjson"
        )
    summary = {
        **descriptor,
        "mode": "committed-prefix",
        "publication_complete": True,
        "corpus_complete": False,
        "complete": False,
        "full_dump_audit_performed": False,
        "source_store": f"shards/{snapshot.shard.shard_id}/store",
        "selection_store": str(target.root),
        "observed_through_sequence": snapshot.checkpoint.sequence,
        "included_through_sequence": included_sequence,
        "observed_counts": snapshot.checkpoint.counts.model_dump(mode="json"),
        "included_counts": included_counts.model_dump(mode="json"),
        "source_exhausted_at_checkpoint": snapshot.checkpoint.cursor.file_index
        == len(snapshot.configuration.inventory.files),
        "truncated_by_limit": included_sequence != snapshot.checkpoint.sequence,
        "observed_releases": observed_releases,
        "release_exports": selected_releases,
        "input_passages": included_counts.passages,
        "unique_passages": unique,
        "source_occurrences": selected_occurrences,
        "query_matches": dict(sorted(phrases.items())),
        "group_matches": dict(sorted(groups.items())),
        "failed_outcomes": sum(reasons.values()),
        "failure_reason_counts": dict(sorted(reasons.items())),
        "failure_scope": "observed-checkpointed-prefix",
        "failures": failures_ref.model_dump(mode="json"),
        "selection_units": units,
        "corpus": corpus_ref.model_dump(mode="json"),
    }
    manifest_ref = save_json(output, "manifest.json", summary)
    save_json(output, "completion.json", {"manifest": manifest_ref.model_dump(mode="json")})
    return {**summary, "output": str(output.root), "reused_release_exports": reused_units}
