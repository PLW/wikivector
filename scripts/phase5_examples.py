#!/usr/bin/env python3
"""Check additive schemas, reviewed pins, and a complete controlled workflow.

The offline example uses explicitly assigned basis vectors in tests/fakes.py.
It proves application plumbing, not semantic quality. --write regenerates only
derived examples/schemas, never the reviewed model checksums or source pins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel

from wikivector.config import load_record
from wikivector.contracts import QueryPhrase, SourceRevision, SourceSnapshot
from wikivector.embedding.cache import ModelCacheManifest
from wikivector.embedding.e5 import e5_specification
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.identity import document_id, revision_id, sha256_text
from wikivector.selection.export import SelectionExportReader
from wikivector.selection.records import SelectionResult
from wikivector.source.chunk import ChunkingPolicy
from wikivector.source.fixtures import JsonlSourceRecord, SourceAttribution, write_jsonl_snapshot
from wikivector.source.smoke import SmokeFetchReceipt, SmokeSourceManifest, SmokeSourcePin
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.workflow import replay_workflow, run_workflow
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

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples" / "phase5"
SCHEMAS = REPO / "schemas" / "phase5"
MODELS: tuple[type[BaseModel], ...] = (
    ModelCacheManifest,
    SmokeSourcePin,
    SmokeSourceManifest,
    SmokeFetchReceipt,
    WorkflowQueryPlan,
    WorkflowOptions,
    WorkflowConfiguration,
    PreparedQuery,
    PreparedQueries,
    WorkflowCommands,
    WorkflowReplay,
    WorkflowManifest,
)
HAND_AUTHORED = (
    REPO / "configs" / "phase5-smoke-sources.json",
    REPO / "configs" / "phase5-smoke-query.json",
    EXAMPLES / "model-cache.json",
    EXAMPLES / "source-snapshot.json",
    EXAMPLES / "smoke-fetch-receipt.json",
)


def _json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def _reviewed_inputs() -> WorkflowQueryPlan:
    source = load_record(HAND_AUTHORED[0], SmokeSourceManifest)
    plan = load_record(HAND_AUTHORED[1], WorkflowQueryPlan)
    model = load_record(HAND_AUTHORED[2], ModelCacheManifest)
    snapshot = load_record(HAND_AUTHORED[3], SourceSnapshot)
    receipt = load_record(HAND_AUTHORED[4], SmokeFetchReceipt)
    if len(source.articles) != 24 or Counter(item.topic_role for item in source.articles) != {
        "primary": 8,
        "supporting": 13,
        "unrelated-control": 3,
    }:
        raise ValueError("reviewed smoke corpus must retain all 24 declared articles and roles")
    if receipt.documents != 24 or receipt.configuration_sha256 != source.configuration_sha256:
        raise ValueError("reviewed smoke receipt differs from the complete source manifest")
    if receipt.source_snapshot != snapshot:
        raise ValueError("reviewed smoke receipt differs from the pinned JSONL snapshot")
    manifest_bytes = (source.model_dump_json(indent=2) + "\n").encode()
    reference = next(item for item in receipt.artifacts if item.path == "source-manifest.json")
    if (reference.size_bytes, reference.sha256) != (
        len(manifest_bytes),
        hashlib.sha256(manifest_bytes).hexdigest(),
    ):
        raise ValueError("source manifest checksum differs from the recorded explicit fetch")
    space = e5_specification()
    if (model.repository, model.revision) != (space.model_repository, space.model_revision):
        raise ValueError("reviewed model cache receipt differs from the E5 revision")
    for path, schema in zip(
        HAND_AUTHORED,
        (
            SmokeSourceManifest,
            WorkflowQueryPlan,
            ModelCacheManifest,
            SourceSnapshot,
            SmokeFetchReceipt,
        ),
        strict=True,
    ):
        record = load_record(path, schema)
        if schema.model_validate_json(record.model_dump_json()) != record:
            raise ValueError(f"reviewed JSON does not round-trip: {path.name}")
    return plan


def _controlled_source(text: str, page: int, title: str) -> JsonlSourceRecord:
    doc = document_id("fixturewiki", page)
    sha = sha256_text(text)
    record = SourceRevision.model_validate_json(
        json.dumps(
            {
                "document_id": doc,
                "revision_id": revision_id(doc, page + 40, sha),
                "wiki": "fixturewiki",
                "page_id": page,
                "source_revision_id": page + 40,
                "content_sha256": sha,
                "timestamp": "2025-01-01T00:00:00Z",
                "source_url": f"https://example.org/w/index.php?oldid={page + 40}",
                "title": title,
                "language": "en",
                "namespace": 0,
            }
        )
    )
    return JsonlSourceRecord(
        revision=record,
        text=text,
        attribution=SourceAttribution(
            attribution="WikiVector project fixture authors",
            license="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            modifications="Original project-authored test text; not a Wikipedia article.",
        ),
    )


def build_examples() -> dict[Path, bytes]:
    # Only the deliberately offline example harness imports repository test
    # doubles. Adding the repository root does not select src/ over the installed
    # application package, so the container gate still checks its packaged code.
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tests.fakes import PreparedFakeEncoder
    from tests.tokenization_fakes import CodepointTokenizer

    plan = _reviewed_inputs()
    generated = {
        SCHEMAS / f"{model.__name__}.schema.json": _json(model.model_json_schema())
        for model in MODELS
    }
    generated[EXAMPLES / "e5-embedding-spec.json"] = _json(
        e5_specification().model_dump(mode="json")
    )
    generated[EXAMPLES / "query.json"] = _json(
        plan.bind(e5_specification()).model_dump(mode="json")
    )
    # These legacy examples bind Phase 5's original stage implementation version.
    # Keep their reviewed identities stable when a later package adds modules.
    # Runtime workflows still record the actual installed package version.
    with (
        tempfile.TemporaryDirectory(prefix="wikivector-phase5-examples-") as directory,
        patch("wikivector.pipeline.__version__", "0.6.0"),
        patch("wikivector.workflow.__version__", "0.6.0"),
    ):
        root = Path(directory)
        texts = ("A vector has coordinates.", "A harbor shelters vessels.", "An orchard has trees.")
        titles = ("Vector", "Harbor", "Orchard")
        snapshot = write_jsonl_snapshot(
            root / "source" / "source.jsonl",
            [
                _controlled_source(text, index + 1, titles[index])
                for index, text in enumerate(texts)
            ],
            wiki="fixturewiki",
            name="phase5-controlled-basis-vectors",
        )
        builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))
        vectors = {
            texts[0]: (1.0, 0.0, 0.0),
            texts[1]: (0.0, 1.0, 0.0),
            texts[2]: (0.0, 0.0, 1.0),
            "vector definition": (1.0, 0.0, 0.0),
            "harbor definition": (0.0, 1.0, 0.0),
        }
        query = WorkflowQueryPlan(
            query_id="phase5-controlled-basis-vectors",
            phrases=(
                QueryPhrase(phrase_id="vector", text="vector definition", threshold=0.9),
                QueryPhrase(phrase_id="harbor", text="harbor definition", threshold=0.9),
            ),
        )
        outcome = run_workflow(
            source_root=root / "source",
            snapshot=snapshot,
            query_plan=query,
            output=root / "workflow",
            builder=builder,
            passage_encoder=PreparedFakeEncoder(builder, dict(vectors)),
            query_encoder=PreparedFakeEncoder(builder, dict(vectors)),
            options=WorkflowOptions(
                passage_device="test",
                query_device="test",
                shard_rows=1,
                passage_block_size=2,
                phrase_batch_size=1,
                part_rows=1,
            ),
            chunking_policy=ChunkingPolicy(target_tokens=96, overlap_tokens=8),
        )
        store = FilesystemArtifactStore(outcome.root / "selection")
        reader = SelectionExportReader(store)
        rows = tuple(reader.iter_rows(outcome.manifest.selection.artifact))
        expected = {texts[0]: "vector", texts[1]: "harbor"}
        if {row.passage.text: row.best_phrase_id for row in rows} != expected:
            raise ValueError("controlled workflow differs from the handwritten membership oracle")
        if any(row.best_score != 1.0 or len(row.matches) != 1 for row in rows):
            raise ValueError(
                "controlled workflow score/reason differs from basis-vector arithmetic"
            )
        for block, batch in ((1, 1), (3, 2), (127, 32)):
            replay = replay_workflow(
                outcome.root / "workflow.json",
                passage_block_size=block,
                phrase_batch_size=batch,
            )
            if replay.replay.selected_passages != 2:
                raise ValueError("controlled workflow replay did not preserve membership")
        original = load_record(
            store.verified_path(outcome.manifest.selection.manifest.result), SelectionResult
        )
        generated[EXAMPLES / "controlled-configuration.json"] = _json(
            outcome.manifest.configuration.model_dump(mode="json")
        )
        generated[EXAMPLES / "controlled-selection.json"] = _json(original.model_dump(mode="json"))
        generated[EXAMPLES / "controlled-replay.json"] = _json(
            outcome.manifest.replay.model_dump(mode="json")
        )
    inventory = {**generated, **{path: path.read_bytes() for path in HAND_AUTHORED}}
    generated[EXAMPLES / "catalog.json"] = _json(
        {
            "schema_version": 1,
            "schemas": len(MODELS),
            "smoke_articles": 24,
            "smoke_phrases": len(plan.phrases),
            "controlled_passages": 3,
            "controlled_selected": 2,
            "replay_batchings": [[1, 1], [3, 2], [127, 32]],
            "model_execution": False,
            "files": [
                {
                    "path": path.relative_to(REPO).as_posix(),
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                for path, data in sorted(inventory.items())
            ],
        }
    )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    for path, content in build_examples().items():
        if arguments.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        elif not path.is_file() or path.read_bytes() != content:
            raise SystemExit(f"Phase 5 derived example differs; review and regenerate: {path}")
    print(
        f"Phase 5: {len(MODELS)} schemas; 24 pinned articles; 5 explicit phrases; "
        "3 controlled passages -> 2 selected; 3 saved-vector replay batchings; no model/downloads."
    )


if __name__ == "__main__":
    main()
