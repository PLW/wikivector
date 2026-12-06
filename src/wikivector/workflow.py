"""A bounded source-to-selection application with immutable, replayable results.

Only an explicitly supplied encoder executes models. Replay uses the published
source release and saved query vectors, so no tokenizer, model, GPU, service or
network access is needed to re-establish exact selection membership.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from wikivector import __version__
from wikivector.config import require_embedding_compatibility, resolve_query
from wikivector.contracts import (
    ArtifactRef,
    EmbeddingSpec,
    ParserSpec,
    QuerySpec,
    Record,
    ResolvedQuery,
    SourceSnapshot,
)
from wikivector.embedding.cache import ModelCacheManifest
from wikivector.embedding.input import EmbeddingInputBuilder, RenderedInput
from wikivector.identity import canonical_json, config_hash
from wikivector.pipeline import PassageBuildReceipt, build_passages
from wikivector.progress import ProgressReporter
from wikivector.protocols import VectorBatch, validate_encoder_output
from wikivector.resources import runtime_limits
from wikivector.selection.export import (
    ExportPublication,
    SelectionExportReader,
    export_selection,
)
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.records import SelectionResult
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import QueryVectorIds, from_storage_releases, load_query_vectors
from wikivector.source.chunk import ChunkingPolicy
from wikivector.source.fixtures import JsonlSource
from wikivector.source.parse import default_parser_spec
from wikivector.storage.base import (
    IntegrityError,
    check_no_symlink_components,
    publish_bytes,
    publish_file,
)
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import (
    VectorRowIds,
    load_passage_run,
    load_vector_row_ids,
    publication_configuration_for_receipt,
    publish_passage_run,
)
from wikivector.storage.manifests import ReleaseReader, StorageRelease
from wikivector.validation import WorkflowValidationEvidence, WorkflowValidationPolicy
from wikivector.workflow_records import (
    PreparedQueries,
    PreparedQuery,
    WorkflowCommands,
    WorkflowConfiguration,
    WorkflowManifest,
    WorkflowOptions,
    WorkflowQueryPlan,
    WorkflowReplay,
)

MAX_WORKFLOW_METADATA_BYTES = 16 * 1024 * 1024


class WorkflowEncoder(Protocol):
    """Prepared-input encoder boundary; the fake implements this without Torch."""

    @property
    def specification(self) -> EmbeddingSpec: ...

    def encode_prepared(self, inputs: Sequence[RenderedInput], /) -> VectorBatch: ...

    def execution_report(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class WorkflowRun:
    root: Path
    manifest: WorkflowManifest
    reused: bool


@dataclass(frozen=True)
class WorkflowReplayResult:
    root: Path
    manifest: WorkflowManifest
    replay: WorkflowReplay
    publication: ExportPublication | None


def _record_bytes(record: Record) -> bytes:
    return (canonical_json(record.model_dump(mode="json")) + "\n").encode("utf-8")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate workflow JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"nonfinite workflow JSON value: {value}")


def _object(raw: bytes) -> dict[str, object]:
    value: object = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant
    )
    if not isinstance(value, dict):
        raise ValueError("workflow metadata must be a JSON object")
    return value


def _parse[T: Record](raw: bytes, schema: type[T]) -> T:
    return schema.model_validate_json(canonical_json(_object(raw)))


def _read[T: Record](
    store: FilesystemArtifactStore,
    reference: ArtifactRef,
    schema: type[T],
    *,
    max_bytes: int | None = None,
) -> T:
    limit = runtime_limits().artifact_json_bytes if max_bytes is None else max_bytes
    return _parse(store.read_bytes(reference, max_bytes=limit), schema)


def _save(store: FilesystemArtifactStore, name: str, record: Record) -> ArtifactRef:
    return publish_bytes(store, _record_bytes(record), media_type="application/json", path=name)


def _save_object(
    store: FilesystemArtifactStore, name: str, value: dict[str, object]
) -> ArtifactRef:
    return publish_bytes(
        store,
        (canonical_json(value) + "\n").encode("utf-8"),
        media_type="application/json",
        path=name,
    )


def _overlap(first: Path, second: Path) -> bool:
    left, right = first.resolve(), second.resolve()
    return left.is_relative_to(right) or right.is_relative_to(left)


def _environment(validation: WorkflowValidationPolicy | None = None) -> dict[str, object]:
    limits = runtime_limits().model_dump(mode="json")
    versions: dict[str, str] = {}
    for package in ("numpy", "pyarrow", "pydantic", "torch", "transformers", "tokenizers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    result: dict[str, object] = {
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": versions,
        "canonical_jsonl_max_bytes": limits["canonical_jsonl_bytes"],
        "resource_limits": limits,
        "resource_limits_sha256": config_hash(limits),
        "image_id": os.environ.get("WV_IMAGE_ID") or None,
        "image_digest": os.environ.get("WV_IMAGE_DIGEST") or None,
        "source_revision": os.environ.get("WV_SOURCE_REVISION") or None,
        "lock_sha256": os.environ.get("WV_LOCK_SHA256") or None,
    }
    if validation is not None:
        result["validation_policy"] = validation.model_dump(mode="json")
        result["validation_policy_sha256"] = validation.policy_sha256
    return result


def _commands(
    config: WorkflowConfiguration, *, include_validation_policy: bool = False
) -> WorkflowCommands:
    options = config.options
    # Input paths are relative to the completed workflow directory. The raw
    # source and the exact plans/policies are included in its verified inventory.
    regenerate = [
        "wikivector",
        "workflow",
        "run",
        "--source-root",
        "source",
        "--snapshot",
        "source-snapshot.json",
        "--query",
        "query-plan.json",
        "--input-policy",
        "input-policy.json",
        "--chunking-policy",
        "chunking-policy.json",
        "--parser-spec",
        "parser-spec.json",
        "--output",
        "NEW_RUN_ROOT",
        "--cache-dir",
        "PINNED_MODEL_CACHE",
        "--passage-device",
        options.passage_device,
        "--namespace",
        options.namespace,
    ]
    for name in (
        "embedding_batch_size",
        "query_batch_size",
        "cpu_threads",
        "minimum_documents",
        "maximum_documents",
        "maximum_passages",
        "shard_rows",
        "passage_block_size",
        "phrase_batch_size",
        "part_rows",
    ):
        regenerate.extend(("--" + name.replace("_", "-"), str(getattr(options, name))))
    if include_validation_policy:
        regenerate.extend(("--validation-policy", "validation-policy.json"))
    return WorkflowCommands(
        regenerate=tuple(regenerate),
        replay=("wikivector", "workflow", "replay", "--manifest", "workflow.json", "--json"),
    )


def _model_matches(manifest: ModelCacheManifest | None, specification: EmbeddingSpec) -> None:
    if specification.encoder_kind == "test-fake":
        if manifest is not None:
            raise ValueError("fake workflow must not claim a real model cache receipt")
    elif manifest is None or (
        manifest.repository != specification.model_repository
        or manifest.revision != specification.model_revision
        or manifest.repository != specification.tokenizer_repository
        or manifest.revision != specification.tokenizer_revision
    ):
        raise ValueError("real workflow requires the matching pinned model/tokenizer cache receipt")


def _execution_matches(
    report: dict[str, object], config: WorkflowConfiguration, *, role: str, rows: int
) -> None:
    device = config.options.query_device if role == "query" else config.options.passage_device
    if report.get("device") != device:
        raise ValueError(f"{role} execution device differs from its declared workflow device")
    if report.get("embedding_space_id") != config.embedding.embedding_space_id:
        raise ValueError(f"{role} execution embedding space differs from its declared space")
    count = report.get("encoded_rows")
    before = report.get("encoded_rows_before")
    scoped = report.get("workflow_encoded_rows")
    if (
        type(count) is not int
        or type(before) is not int
        or before < 0
        or type(scoped) is not int
        or scoped != rows
        or count - before != rows
    ):
        raise ValueError(f"{role} encoder row accounting differs from the complete input")
    if config.embedding.encoder_kind == "huggingface":
        batch_size = (
            config.options.query_batch_size
            if role == "query"
            else config.options.embedding_batch_size
        )
        if (
            report.get("downloads_attempted") is not False
            or type(report.get("model_loads")) is not int
            or report.get("model_loads") != 1
            or report.get("compute_dtype") != "float32"
            or report.get("inference_mode") is not True
            or report.get("batch_size") != batch_size
            or report.get("cpu_threads") != config.options.cpu_threads
        ):
            raise ValueError(
                f"{role} real encoder execution does not satisfy the declared baseline"
            )


def _encode_with_evidence(
    encoder: WorkflowEncoder, inputs: Sequence[RenderedInput]
) -> tuple[VectorBatch, dict[str, object]]:
    """Keep lifetime model counters and explicit per-workflow row accounting."""
    before = encoder.execution_report().get("encoded_rows")
    if type(before) is not int or before < 0:
        raise ValueError("encoder must report a nonnegative lifetime encoded_rows counter")
    values = encoder.encode_prepared(inputs)
    report = {
        **encoder.execution_report(),
        "encoded_rows_before": before,
        "workflow_encoded_rows": len(inputs),
    }
    return values, report


def _write_npy(path: Path, vectors: VectorBatch, specification: EmbeddingSpec, rows: int) -> None:
    validate_encoder_output(vectors, specification=specification, expected_rows=rows)
    with path.open("xb") as handle:
        np.lib.format.write_array(
            handle, np.ascontiguousarray(vectors, dtype="<f4"), version=(1, 0), allow_pickle=False
        )
        handle.flush()
        os.fsync(handle.fileno())


def _replay_evidence(
    result: SelectionResult, *, passage_block_size: int, phrase_batch_size: int
) -> WorkflowReplay:
    return WorkflowReplay(
        selection_id=result.selection_id,
        members_sha256=result.members_sha256,
        total_rows=result.coverage.total_rows,
        selected_passages=len(result.members),
        source_occurrences=sum(len(member.occurrences) for member in result.members),
        compared_pairs=result.coverage.compared_pairs,
        passage_block_size=passage_block_size,
        phrase_batch_size=phrase_batch_size,
    )


def _equal_selection(first: SelectionResult, second: SelectionResult) -> None:
    if (
        first.selection_id != second.selection_id
        or first.input_sha256 != second.input_sha256
        or first.members != second.members
        or first.members_sha256 != second.members_sha256
    ):
        raise IntegrityError("saved-vector replay differs from the original exact selection")


def _verified_inputs(
    root: Path, manifest: WorkflowManifest
) -> tuple[SelectionInput, SelectionResult]:
    """Reconcile every referenced byte and every cross-stage identity without a model."""
    store = FilesystemArtifactStore(root)
    refs = {reference.path: reference for reference in manifest.artifacts}
    for reference in manifest.artifacts:
        store.verify(reference)
    config = manifest.configuration
    expected_records: tuple[tuple[str, Record], ...] = (
        ("configuration.json", config),
        ("source-snapshot.json", config.source_snapshot),
        ("query-plan.json", config.query_plan),
        ("input-policy.json", config.input_policy),
        ("chunking-policy.json", config.chunking_policy),
        ("parser-spec.json", config.parser_spec),
        ("query.json", config.query_plan.bind(config.embedding)),
        (
            "commands.json",
            _commands(config, include_validation_policy=manifest.validation is not None),
        ),
    )
    for name, expected in expected_records:
        if store.read_bytes(
            refs[name], max_bytes=runtime_limits().artifact_json_bytes
        ) != _record_bytes(expected):
            raise IntegrityError(f"workflow metadata differs from its configuration: {name}")
    query = _read(store, refs["query.json"], QuerySpec)
    resolved = _read(store, refs["resolved-query.json"], ResolvedQuery)
    if resolved != resolve_query(
        query, corpus_embedding=config.embedding, encoder_embedding=config.embedding
    ):
        raise IntegrityError("saved resolved query differs from its explicit plan")
    prepared = _read(store, refs["rendered-queries.json"], PreparedQueries)
    if tuple(row.phrase_id for row in prepared.rows) != tuple(
        phrase.phrase_id for phrase in query.phrases
    ):
        raise IntegrityError("prepared query rows differ from the declared phrase order")
    for row, phrase in zip(prepared.rows, query.phrases, strict=True):
        item = row.embedding_input
        if (
            item.content != phrase.text
            or item.text != config.input_policy.query_prefix + phrase.text
            or item.policy_id != config.input_policy.policy_id
            or item.input_spec_id != config.embedding.input.input_spec_id
            or item.tokenizer_spec.repository != config.embedding.tokenizer_repository
            or item.tokenizer_spec.revision != config.embedding.tokenizer_revision
            or item.token_count > config.input_policy.max_tokens
        ):
            raise IntegrityError("saved query rendering differs from its input policy or phrase")
    model = (
        _read(store, refs["model-cache.json"], ModelCacheManifest)
        if "model-cache.json" in refs
        else None
    )
    _model_matches(model, config.embedding)
    environment = _object(store.read_bytes(refs["environment.json"]))
    if environment.get("package_version") != manifest.package_version:
        raise IntegrityError("environment package version differs from workflow receipt")
    if manifest.validation is not None:
        policy = _read(store, refs["validation-policy.json"], WorkflowValidationPolicy)
        validation_report = _object(store.read_bytes(refs["validation.json"]))
        if (
            policy != manifest.validation.policy
            or validation_report.get("policy") != policy.model_dump(mode="json")
            or validation_report.get("policy_sha256") != policy.policy_sha256
            or validation_report.get("final_workflow_audit_requested")
            is not policy.final_workflow_audit
            or environment.get("validation_policy") != policy.model_dump(mode="json")
            or environment.get("validation_policy_sha256") != policy.policy_sha256
        ):
            raise IntegrityError("saved validation policy differs from workflow evidence")
    for role, count in (
        ("query", len(query.phrases)),
        ("passage", manifest.publication.verification.vector_rows),
    ):
        report = _object(store.read_bytes(refs[role + "-execution.json"]))
        _execution_matches(report, config, role=role, rows=count)
    source_rows = tuple(JsonlSource(root / "source").iter_records(config.source_snapshot))
    if len(source_rows) != manifest.publication.verification.source_revisions:
        raise IntegrityError("workflow source row count differs from its published release")
    source_store = FilesystemArtifactStore(root / manifest.source_store)
    verified = ReleaseReader(source_store, max_rows=config.options.maximum_passages).verify(
        manifest.publication.release
    )
    if verified != manifest.publication.verification:
        raise IntegrityError("source release verification differs from the workflow receipt")
    release = _read(source_store, manifest.publication.release, StorageRelease)
    if (
        release.embedding != config.embedding
        or release.sources[0].snapshot != config.source_snapshot
        or manifest.publication.stage_receipt not in release.stage_receipts
    ):
        raise IntegrityError("source release configuration differs from the workflow")
    passage_receipt = _read(source_store, release.source_receipt, PassageBuildReceipt)
    if (
        passage_receipt.input_policy != config.input_policy
        or passage_receipt.chunking_policy != config.chunking_policy
        or passage_receipt.parser_spec != config.parser_spec
    ):
        raise IntegrityError("source passage build policies differ from the workflow")
    versions = environment.get("package_versions")
    if not isinstance(versions, dict) or not isinstance(versions.get("pyarrow"), str):
        raise IntegrityError("workflow environment omits the actual PyArrow writer version")
    if release.configuration_sha256 != publication_configuration_for_receipt(
        passage_receipt,
        config.embedding,
        partition_rows=config.options.shard_rows,
        pyarrow_version=versions["pyarrow"],
    ):
        raise IntegrityError("source release partition/writer configuration differs from workflow")
    phrase_ids, vectors = load_query_vectors(
        store.verified_path(refs["query-vectors.npy"]),
        store.verified_path(refs["query-vector-ids.json"]),
        resolved,
    )
    data = from_storage_releases(
        source_store,
        (manifest.publication.release,),
        query=resolved,
        phrase_ids=phrase_ids,
        phrase_vectors=vectors,
        max_rows=config.options.maximum_passages,
    )
    export_store = FilesystemArtifactStore(root / manifest.selection_store)
    export_verified = SelectionExportReader(export_store).verify(manifest.selection.artifact)
    if manifest.export_verification is not None and export_verified != manifest.export_verification:
        raise IntegrityError("export verification differs from the workflow receipt")
    if (
        export_verified.export_id != manifest.selection.manifest.export_id
        or export_verified.selection_id != manifest.selection.manifest.selection_id
        or export_verified.members_sha256 != manifest.selection.manifest.members_sha256
        or export_verified.member_count != manifest.selection.manifest.member_count
        or export_verified.occurrence_count != manifest.selection.manifest.occurrence_count
    ):
        raise IntegrityError("verified export differs from the workflow selection")
    original = _read(
        export_store,
        manifest.selection.manifest.result,
        SelectionResult,
        max_bytes=runtime_limits().selection_result_bytes,
    )
    if (
        original.query != resolved
        or original.bindings != data.bindings
        or original.input_sha256 != data.input_sha256
    ):
        raise IntegrityError("selection input fingerprint differs from the complete stored inputs")
    if (
        manifest.replay is not None
        and original.coverage.compared_pairs != manifest.replay.compared_pairs
    ):
        raise IntegrityError("replay comparison accounting differs from the selected input")
    expected_blocks = tuple(
        (start, min(start + config.options.passage_block_size, len(data.rows)))
        for start in range(0, len(data.rows), config.options.passage_block_size)
    )
    expected_batches = tuple(
        (start, min(start + config.options.phrase_batch_size, len(query.phrases)))
        for start in range(0, len(query.phrases), config.options.phrase_batch_size)
    )
    if (
        tuple((block.row_start, block.row_stop) for block in original.coverage.blocks)
        != expected_blocks
    ):
        raise IntegrityError("original selection passage blocks differ from recorded execution")
    if any(
        tuple((batch.phrase_start, batch.phrase_stop) for batch in block.batches)
        != expected_batches
        for block in original.coverage.blocks
    ):
        raise IntegrityError("original selection phrase batches differ from recorded execution")
    return data, original


def load_workflow_manifest(path: Path) -> WorkflowManifest:
    """Open only the caller-selected final receipt; missing means incomplete."""
    path = Path(os.path.abspath(path))
    if path.name != "workflow.json":
        raise ValueError("select the final workflow.json completion record")
    check_no_symlink_components(path)
    if not path.is_file():
        raise ValueError("workflow is incomplete: workflow.json completion record is absent")
    store = FilesystemArtifactStore(path.parent)
    return _parse(
        store.read_key(path.name, max_bytes=runtime_limits().artifact_json_bytes), WorkflowManifest
    )


def replay_workflow(
    manifest_path: Path,
    *,
    passage_block_size: int = 127,
    phrase_batch_size: int = 2,
    part_rows: int = 500,
    output: Path | None = None,
    progress: ProgressReporter | None = None,
) -> WorkflowReplayResult:
    """Recompute exact membership from verified saved vectors; never load an encoder."""
    for name, value in (
        ("passage_block_size", passage_block_size),
        ("phrase_batch_size", phrase_batch_size),
        ("part_rows", part_rows),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    manifest_path = Path(os.path.abspath(manifest_path))
    root = manifest_path.parent
    if output is not None and _overlap(root, output):
        raise ValueError("replay export output must be separate from the immutable workflow")
    progress = progress or ProgressReporter()
    with progress.stage("audit_saved_workflow"):
        manifest = load_workflow_manifest(manifest_path)
        # Replay is an explicit independent audit, regardless of the creation
        # policy. A skipped creation-time check is never treated as evidence.
        data, original = _verified_inputs(root, manifest)
    with progress.stage("replay_selection", passages=len(data.rows), phrases=len(data.phrase_ids)):
        result = blocked_select(
            data, passage_block_size=passage_block_size, phrase_batch_size=phrase_batch_size
        )
        _equal_selection(original, result)
    publication = None
    if output is not None:
        with progress.stage("publish_replay_export", selected=len(result.members)):
            publication = export_selection(
                result, FilesystemArtifactStore(output), part_rows=part_rows
            )
    return WorkflowReplayResult(
        root=root,
        manifest=manifest,
        replay=_replay_evidence(
            result, passage_block_size=passage_block_size, phrase_batch_size=phrase_batch_size
        ),
        publication=publication,
    )


def run_workflow(
    *,
    source_root: Path,
    snapshot: SourceSnapshot,
    query_plan: WorkflowQueryPlan,
    output: Path,
    builder: EmbeddingInputBuilder,
    passage_encoder: WorkflowEncoder,
    query_encoder: WorkflowEncoder,
    options: WorkflowOptions | None = None,
    chunking_policy: ChunkingPolicy | None = None,
    parser_spec: ParserSpec | None = None,
    model_manifest: ModelCacheManifest | None = None,
    scratch_root: Path | None = None,
    validation: WorkflowValidationPolicy | None = None,
    progress: ProgressReporter | None = None,
) -> WorkflowRun:
    """Run the bounded pilot and record exactly which additional checks ran.

    Completed identical runs are verified and reused without encoder execution.
    An incomplete output is retained for inspection; retry with a fresh run name.
    No partial run or source release is treated as a completed workflow. Schemas,
    alignment, complete selection coverage and verified publication are mandatory;
    the explicit policy controls repeated verification and optional audits.
    """
    validation = WorkflowValidationPolicy.model_validate(validation or WorkflowValidationPolicy())
    progress = progress or ProgressReporter(enabled=validation.progress)
    source_root = Path(os.path.abspath(source_root))
    destination = Path(os.path.abspath(output))
    if _overlap(source_root, destination):
        raise ValueError("source root and workflow output must be separate directories")
    check_no_symlink_components(source_root)
    check_no_symlink_components(destination)
    specification = EmbeddingSpec.model_validate(passage_encoder.specification)
    require_embedding_compatibility(
        query_encoder.specification, specification, label="query/passage encoder"
    )
    builder.validate_encoder(specification)
    config = WorkflowConfiguration(
        source_snapshot=SourceSnapshot.model_validate(snapshot),
        query_plan=WorkflowQueryPlan.model_validate(query_plan),
        embedding=specification,
        input_policy=builder.policy,
        chunking_policy=chunking_policy or ChunkingPolicy(),
        parser_spec=parser_spec or default_parser_spec(),
        options=options or WorkflowOptions(),
    )
    options = config.options
    _model_matches(model_manifest, specification)
    query = query_plan.bind(specification)
    resolved = resolve_query(query, corpus_embedding=specification, encoder_embedding=specification)
    # Reject an overlong phrase before output creation, parsing or any inference.
    prepared_queries = PreparedQueries(
        rows=tuple(
            PreparedQuery(
                phrase_id=phrase.phrase_id, embedding_input=builder.render_query(phrase.text)
            )
            for phrase in query.phrases
        )
    )
    with progress.stage("validate_sources"):
        source_rows = tuple(JsonlSource(source_root).iter_records(snapshot))
        if not options.minimum_documents <= len(source_rows) <= options.maximum_documents:
            raise ValueError(
                "source article count is outside the declared workflow document bounds"
            )
    if destination.exists():
        existing = load_workflow_manifest(destination / "workflow.json")
        if existing.configuration != config:
            raise ValueError(
                "completed output has a different workflow configuration; use a new name"
            )
        if existing.validation is not None and existing.validation.policy != validation:
            raise ValueError("completed output has a different validation policy; use a new name")
        if existing.validation is None and validation != WorkflowValidationPolicy():
            raise ValueError(
                "legacy completed output has the full validation policy; use a new name"
            )
        replay_workflow(destination / "workflow.json", progress=progress)
        return WorkflowRun(destination, existing, True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()  # Exclusive attempt ownership; never replace existing user content.
    root_store = FilesystemArtifactStore(destination)
    source_store = FilesystemArtifactStore(destination / "store")
    export_store = FilesystemArtifactStore(destination / "selection")
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wikivector-workflow-", dir=scratch_root) as directory:
        scratch = Path(directory)
        run_root = scratch / "passages"
        with progress.stage("parse_and_chunk", documents=len(source_rows)):
            build_passages(
                source_root=source_root,
                snapshot=snapshot,
                builder=builder,
                output=run_root,
                chunking_policy=config.chunking_policy,
                parser_spec=config.parser_spec,
            )
        with progress.stage("validate_passage_run"):
            passage_run = load_passage_run(run_root)
            if len(passage_run.passages) > options.maximum_passages:
                raise ValueError("passage count exceeds the explicit workflow row limit")
        # Row mappings are data artifacts, not small configuration files. Prove
        # their actual serialized bytes fit the downstream reader before any
        # CPU query or CUDA passage inference is executed.
        ids = VectorRowIds(
            passage_ids=tuple(row.passage.passage_id for row in passage_run.passages)
        )
        ids_path = scratch / "passage-vector-ids.json"
        ids_path.write_bytes(_record_bytes(ids))
        if load_vector_row_ids(ids_path) != ids:
            raise IntegrityError("prepared vector row IDs differ after serialization")
        with progress.stage("validate_encoder_inputs", passages=len(passage_run.passages)):
            prepared_passages = tuple(
                builder.validate_prepared(row.embedding_input) for row in passage_run.passages
            )
        # One encoder instance per role remains alive through all its internal
        # length-bucketed batches. Returned row order is the caller's source order.
        with progress.stage("encode_queries", phrases=len(prepared_queries.rows)):
            query_vectors, query_report = _encode_with_evidence(
                query_encoder, tuple(row.embedding_input for row in prepared_queries.rows)
            )
        with progress.stage("encode_passages", passages=len(prepared_passages)):
            passage_vectors, passage_report = _encode_with_evidence(
                passage_encoder, prepared_passages
            )
        # A backend must not change its advertised compatibility after execution.
        require_embedding_compatibility(passage_encoder.specification, specification)
        require_embedding_compatibility(query_encoder.specification, specification)
        vectors_path = scratch / "passage-vectors.npy"
        queries_path = scratch / "query-vectors.npy"
        _write_npy(vectors_path, passage_vectors, specification, len(prepared_passages))
        _write_npy(queries_path, query_vectors, specification, len(prepared_queries.rows))
        _execution_matches(passage_report, config, role="passage", rows=len(prepared_passages))
        _execution_matches(query_report, config, role="query", rows=len(prepared_queries.rows))
        with progress.stage(
            "publish_corpus",
            passages=len(prepared_passages),
            repeat_verification=validation.repeat_release_verification,
        ):
            publication = publish_passage_run(
                source_store,
                run_root=run_root,
                vectors_path=vectors_path,
                vector_ids_path=ids_path,
                embedding=specification,
                namespace=options.namespace,
                partition_rows=options.shard_rows,
                scratch_root=scratch,
                repeat_verification=validation.repeat_release_verification,
            )
        if not validation.repeat_release_verification:
            progress.skip("repeat_release_verification", "publication verification reused")
        artifacts = [
            _save(root_store, name, record)
            for name, record in (
                ("configuration.json", config),
                ("source-snapshot.json", snapshot),
                ("query-plan.json", query_plan),
                ("input-policy.json", config.input_policy),
                ("chunking-policy.json", config.chunking_policy),
                ("parser-spec.json", config.parser_spec),
                ("query.json", query),
                ("resolved-query.json", resolved),
                ("rendered-queries.json", prepared_queries),
                (
                    "query-vector-ids.json",
                    QueryVectorIds(
                        embedding=specification,
                        phrase_ids=tuple(phrase.phrase_id for phrase in query.phrases),
                    ),
                ),
                ("commands.json", _commands(config, include_validation_policy=True)),
                ("validation-policy.json", validation),
            )
        ]
        artifacts.extend(
            (
                publish_file(
                    root_store,
                    run_root / "source" / snapshot.dump.path,
                    path="source/" + snapshot.dump.path,
                    media_type="application/x-ndjson",
                ),
                publish_file(
                    root_store,
                    queries_path,
                    path="query-vectors.npy",
                    media_type="application/x-npy",
                ),
                _save_object(root_store, "passage-execution.json", passage_report),
                _save_object(root_store, "query-execution.json", query_report),
                _save_object(root_store, "environment.json", _environment(validation)),
            )
        )
        if model_manifest is not None:
            artifacts.append(_save(root_store, "model-cache.json", model_manifest))
    # Select only the published release and stored query vectors. This proves the
    # persisted row mapping, not merely the encoder's transient arrays.
    phrase_ids, saved_queries = load_query_vectors(
        destination / "query-vectors.npy", destination / "query-vector-ids.json", resolved
    )
    with progress.stage(
        "load_selection_inputs",
        passages=publication.verification.vector_rows,
        repeat_verification=validation.repeat_selection_input_verification,
    ):
        data = from_storage_releases(
            source_store,
            (publication.release,),
            query=resolved,
            phrase_ids=phrase_ids,
            phrase_vectors=saved_queries,
            max_rows=options.maximum_passages,
            repeat_verification=validation.repeat_selection_input_verification,
        )
    if not validation.repeat_selection_input_verification:
        progress.skip("repeat_selection_input_verification", "verified reader snapshot reused")
    with progress.stage("select", passages=len(data.rows), phrases=len(data.phrase_ids)):
        selected = blocked_select(
            data,
            passage_block_size=options.passage_block_size,
            phrase_batch_size=options.phrase_batch_size,
        )
    with progress.stage("publish_selection", selected=len(selected.members)):
        # Export publication always round-trips both formats and verifies the
        # complete output inventory before exposing its completion manifest.
        selection = export_selection(selected, export_store, part_rows=options.part_rows)
    verification = None
    if validation.verify_export:
        with progress.stage("verify_export"):
            verification = SelectionExportReader(export_store).verify(selection.artifact)
    else:
        progress.skip("verify_export", "disabled by validation policy; publication checks retained")
    replay = None
    if validation.replay_selection:
        with progress.stage("replay_selection"):
            # A distinct partitioning must reproduce every member and its evidence.
            replay_block = 127 if options.passage_block_size != 127 else 113
            replay_batch = 2 if options.phrase_batch_size != 2 else 1
            replayed = blocked_select(
                data, passage_block_size=replay_block, phrase_batch_size=replay_batch
            )
            _equal_selection(selected, replayed)
            replay = _replay_evidence(
                replayed, passage_block_size=replay_block, phrase_batch_size=replay_batch
            )
    else:
        progress.skip("replay_selection", "disabled by validation policy")
    artifacts.append(
        _save_object(
            root_store,
            "validation.json",
            {
                "schema_version": 1,
                "policy": validation.model_dump(mode="json"),
                "policy_sha256": validation.policy_sha256,
                "progress": progress.as_dict(),
                "timing_scope": "through selection export and optional replay; before final audit",
                "final_workflow_audit_requested": validation.final_workflow_audit,
            },
        )
    )
    manifest = WorkflowManifest.create(
        schema_version=2,
        package_version=__version__,
        configuration=config,
        configuration_sha256=config.configuration_sha256,
        artifacts=tuple(sorted(artifacts, key=lambda item: item.path)),
        publication=publication,
        selection=selection,
        export_verification=verification,
        replay=replay,
        validation=WorkflowValidationEvidence.for_policy(validation),
    )
    if validation.final_workflow_audit:
        with progress.stage("final_workflow_audit"):
            checked_inputs, original = _verified_inputs(destination, manifest)
            if checked_inputs.input_sha256 != data.input_sha256:
                raise IntegrityError("stored workflow inputs changed before completion")
            _equal_selection(selected, original)
    else:
        progress.skip("final_workflow_audit", "disabled by validation policy")
    # Only now does the evidence become committed. A failed enabled check above
    # cannot leave a completion record claiming it passed.
    with progress.stage("publish_workflow_completion"):
        _save(root_store, "workflow.json", manifest)
    return WorkflowRun(destination, manifest, False)
