#!/usr/bin/env python3
"""Verify Phase 6 schemas and the reviewed XML-to-selection oracle offline.

--write updates generated examples/schemas only. The source XML, handwritten
membership expectations, and genuine dump download pins remain review inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pydantic import BaseModel

from wikivector.config import load_record, resolve_query
from wikivector.contracts import QueryPhrase, QuerySpec
from wikivector.dump_pipeline import (
    iter_dump_outcomes,
    iter_dump_receipts,
    iter_dump_releases,
    run_dump_pipeline,
    verify_dump_run,
)
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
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
from wikivector.selection.export import SelectionExportReader, export_selection
from wikivector.selection.reference import reference_select
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import from_storage_releases
from wikivector.source.dump_sample import (
    DumpDownloadPin,
    DumpSampleManifest,
    DumpSampleReceipt,
    DumpShardPin,
)
from wikivector.source.inventory import (
    DumpFile,
    DumpInventory,
    MultistreamIndexPage,
    MultistreamIndexUnit,
    inventory_files,
)
from wikivector.source.xml_reader import SourceXmlRef, XmlReadPolicy, XmlSourceOutcome
from wikivector.storage.fs import FilesystemArtifactStore

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/phase6"
SCHEMAS = ROOT / "schemas/phase6"
FIXTURE = ROOT / "tests/fixtures/hand_authored/current-revisions.xml"
HAND_AUTHORED = (FIXTURE, EXAMPLES / "expected.json", ROOT / "configs/phase6-dump-sample.json")
MODELS: tuple[type[BaseModel], ...] = (
    DumpFile,
    DumpInventory,
    MultistreamIndexPage,
    MultistreamIndexUnit,
    XmlReadPolicy,
    SourceXmlRef,
    XmlSourceOutcome,
    DumpPipelineOptions,
    DumpPipelineConfiguration,
    DumpCursor,
    DumpCounts,
    DumpOutcome,
    DumpArtifactBinding,
    PreparedDumpBatch,
    EncodedDumpBatch,
    DumpBatchReceipt,
    DumpCheckpoint,
    DumpRunManifest,
    DumpRunReport,
    DumpPipelineResult,
    DumpRunVerification,
    DumpDownloadPin,
    DumpShardPin,
    DumpSampleManifest,
    DumpSampleReceipt,
)


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def build_examples() -> dict[Path, bytes]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.fakes import PreparedFakeEncoder
    from tests.tokenization_fakes import CodepointTokenizer

    expected = json.loads((EXAMPLES / "expected.json").read_bytes())
    sample = load_record(ROOT / "configs/phase6-dump-sample.json", DumpSampleManifest)
    if DumpSampleManifest.model_validate_json(sample.model_dump_json()) != sample:
        raise ValueError("reviewed dump sampling policy does not round-trip")
    generated = {
        SCHEMAS / f"{model.__name__}.schema.json": _json(model.model_json_schema())
        for model in MODELS
    }
    inventory = inventory_files(
        FIXTURE.parent,
        [FIXTURE.name],
        wiki="fixturewiki",
        language="en",
        base_url="https://example.org",
        name="phase6-reviewed-current-revisions",
        expected_page_counts={FIXTURE.name: expected["source_pages"]},
    )
    policy = XmlReadPolicy(
        attribution="WikiVector project fixture authors",
        license="CC0-1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
    )
    builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))
    encoder = PreparedFakeEncoder(
        builder,
        {text: tuple(values) for text, values in expected["passage_vectors"].items()},
    )
    options = DumpPipelineOptions(batch_records=2, encode_batch_rows=1, partition_rows=1)
    for name, record in (("inventory", inventory), ("read-policy", policy), ("options", options)):
        if type(record).model_validate_json(record.model_dump_json()) != record:
            raise ValueError(f"reviewed {name} does not round-trip")
        generated[EXAMPLES / f"{name}.json"] = _json(record.model_dump(mode="json"))
    # Freeze only the fixture's originally reviewed stage version; runtime runs
    # always bind the package version actually executing their code.
    with (
        tempfile.TemporaryDirectory(prefix="wikivector-phase6-examples-") as temporary,
        patch("wikivector.dump_pipeline.__version__", "0.7.0"),
    ):
        root = Path(temporary)
        store = FilesystemArtifactStore(root / "store")
        result = run_dump_pipeline(
            store=store,
            source_root=FIXTURE.parent,
            inventory=inventory,
            builder=builder,
            encoder=encoder,
            state_root=root / "state",
            run_name="reviewed-current-revisions",
            options=options,
            read_policy=policy,
        )
        verification = verify_dump_run(
            store, run_name=result.run_name, state_root=root / "verify-state"
        )
        if not result.complete or not verification.complete or result.counts != verification.counts:
            raise ValueError("reviewed XML run did not reconcile")
        for field in ("successful", "excluded", "failed", "passages"):
            if getattr(result.counts, field) != expected[field]:
                raise ValueError(f"reviewed XML {field} count changed")
        outcomes = tuple(iter_dump_outcomes(store, run_name=result.run_name))
        if [row.page_id for row in outcomes if row.status == "successful"] != expected[
            "successful_page_ids"
        ]:
            raise ValueError("reviewed successful source identities changed")
        if [row.reason for row in outcomes if row.status == "excluded"] != expected[
            "excluded_reasons"
        ]:
            raise ValueError("reviewed source exclusions changed")
        generated[EXAMPLES / "outcomes.jsonl"] = b"".join(
            (row.model_dump_json() + "\n").encode() for row in outcomes
        )
        generated[EXAMPLES / "verification.json"] = _json(verification.model_dump(mode="json"))
        assert result.manifest is not None
        manifest = load_record(store.verified_path(result.manifest), DumpRunManifest)
        configuration = load_record(
            store.verified_path(result.configuration), DumpPipelineConfiguration
        )
        generated[EXAMPLES / "manifest.json"] = _json(manifest.model_dump(mode="json"))
        generated[EXAMPLES / "configuration.json"] = _json(configuration.model_dump(mode="json"))
        first_ref, first = next(iter_dump_receipts(store, run_name=result.run_name))
        generated[EXAMPLES / "first-receipt.json"] = _json(first.model_dump(mode="json"))
        for name, reference, model in (
            ("first-prepared", first.prepared, PreparedDumpBatch),
            ("first-encoded", first.encoded, EncodedDumpBatch),
        ):
            generated[EXAMPLES / f"{name}.json"] = _json(
                load_record(store.verified_path(reference), model).model_dump(mode="json")
            )
        checkpoint_path = first_ref.path.replace("/receipts/", "/checkpoints/")
        generated[EXAMPLES / "first-checkpoint.json"] = _json(
            load_record(store.root / checkpoint_path, DumpCheckpoint).model_dump(mode="json")
        )
        phrase = expected["query"]
        query = QuerySpec(
            query_id="phase6-reviewed-vector-definition",
            embedding=encoder.specification,
            phrases=(
                QueryPhrase(
                    phrase_id=phrase["phrase_id"],
                    text=phrase["text"],
                    threshold=phrase["threshold"],
                ),
            ),
        )
        resolved = resolve_query(
            query,
            corpus_embedding=encoder.specification,
            encoder_embedding=encoder.specification,
        )
        data = from_storage_releases(
            store,
            tuple(iter_dump_releases(store, run_name=result.run_name)),
            query=resolved,
            phrase_ids=(phrase["phrase_id"],),
            phrase_vectors=np.asarray([phrase["vector"]], dtype=np.float32),
        )
        reference = reference_select(data)
        if [row.passage.text for row in reference.members] != expected["selected_texts"]:
            raise ValueError("dump releases changed the handwritten selection membership")
        if reference.members[0].best_score != expected["best_qualifying_score"]:
            raise ValueError("dump selection score changed")
        if (
            reference.members[0].occurrences[0].revision.source_url
            != expected["exact_revision_url"]
        ):
            raise ValueError("dump selection lost the exact revision link")
        for passage_rows, phrases in ((1, 1), (3, 2), (127, 32)):
            optimized = blocked_select(
                data, passage_block_size=passage_rows, phrase_batch_size=phrases
            )
            if (
                optimized.members != reference.members
                or optimized.selection_id != reference.selection_id
            ):
                raise ValueError("dump-backed selector changed numerical membership")
        exported = export_selection(
            reference, FilesystemArtifactStore(root / "selection"), part_rows=1
        )
        SelectionExportReader(FilesystemArtifactStore(root / "selection")).verify(exported.artifact)
        generated[EXAMPLES / "selection.json"] = _json(reference.model_dump(mode="json"))
        generated[EXAMPLES / "selection-manifest.json"] = _json(
            exported.manifest.model_dump(mode="json")
        )
        encoded_rows = encoder.encoded_rows
        replay = run_dump_pipeline(
            store=store,
            source_root=FIXTURE.parent,
            inventory=inventory,
            builder=builder,
            encoder=encoder,
            state_root=root / "fresh-state",
            run_name=result.run_name,
            options=options,
            read_policy=policy,
        )
        if (
            not replay.reused
            or replay.manifest != result.manifest
            or encoder.encoded_rows != encoded_rows
        ):
            raise ValueError("reviewed source run did not reuse its committed results")

    files = {**generated, **{path: path.read_bytes() for path in HAND_AUTHORED}}
    generated[EXAMPLES / "catalog.json"] = _json(
        {
            "schema_version": 1,
            "schemas": len(MODELS),
            "source_pages": 7,
            "successful": 3,
            "excluded": 4,
            "passages": 2,
            "selected": 1,
            "model_execution": False,
            "network_downloads": False,
            "files": [
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for path, raw in sorted(files.items())
            ],
        }
    )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    for path, raw in build_examples().items():
        if arguments.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        elif not path.is_file() or path.read_bytes() != raw:
            raise SystemExit(f"Phase 6 derived example differs; review before regenerating: {path}")
    print(
        f"Phase 6: {len(MODELS)} schemas; 7 source outcomes; 2 vectors; 1 exact selected passage; recovery verified; no downloads/models."
    )


if __name__ == "__main__":
    main()
