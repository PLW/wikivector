#!/usr/bin/env python3
"""Qualify a bounded real-dump sample with a process kill and fresh-process recovery.

Downloads are separate. This script uses an explicitly cached real E5 encoder,
kills a worker after a nonempty batch receipt but before its checkpoint, resumes
in another process, removes only its own disposable local state, and replays
using an encoder that raises if any stored row is re-encoded.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from wikivector.cli import _write_report
from wikivector.config import load_record
from wikivector.contracts import ArtifactRef
from wikivector.dump_pipeline import (
    iter_dump_outcomes,
    iter_dump_releases,
    run_dump_pipeline,
    verify_dump_run,
)
from wikivector.embedding.input import EmbeddingInputBuilder
from wikivector.pipeline_records import (
    DumpBatchReceipt,
    DumpPipelineConfiguration,
    DumpPipelineOptions,
    EncodedDumpBatch,
)
from wikivector.source.inventory import DumpInventory, verify_inventory
from wikivector.storage.base import ref_for_file, verify_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import ReleaseReader

RUN_NAME = "recovery-qualification"
PREFIX = f"namespaces/dev/dump-runs/{RUN_NAME}"


def _json(path: Path, value: object) -> None:
    _write_report(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


class _RejectEncoding:
    """A recovery assertion, deliberately incapable of computing new vectors."""

    def __init__(self, configuration: DumpPipelineConfiguration) -> None:
        self.specification = configuration.embedding

    def encode_prepared(self, inputs: object) -> Any:
        raise AssertionError("recovery attempted to re-encode committed source records")


def _worker(arguments: argparse.Namespace) -> int:
    store = FilesystemArtifactStore(arguments.output / "store")
    inventory = load_record(arguments.inventory, DumpInventory)
    options = DumpPipelineOptions(
        batch_records=arguments.batch_records,
        encode_batch_rows=arguments.encode_batch_rows,
        partition_rows=2048,
    )
    mode = arguments.worker
    if mode == "replay":
        from wikivector.embedding.tokenization import PinnedTokenizer

        configuration = load_record(
            store.root / PREFIX / "configuration.json", DumpPipelineConfiguration
        )
        tokenizer = PinnedTokenizer.from_cache(arguments.cache_dir)
        builder = EmbeddingInputBuilder(tokenizer, configuration.input_policy)
        encoder: Any = _RejectEncoding(configuration)
        execution: dict[str, Any] = {"model_loaded": False, "new_encoding_forbidden": True}
    else:
        from wikivector.embedding.e5 import E5Encoder

        encoder = E5Encoder.from_cache(
            arguments.cache_dir,
            device=arguments.passage_device,
            batch_size=arguments.encode_batch_rows,
            cpu_threads=arguments.cpu_threads,
        )
        builder = encoder.builder
        execution = {}

    def crash(event: str, sequence: int) -> None:
        if mode != "crash" or event != "after_batch_receipt":
            return
        receipt_path = store.root / PREFIX / "receipts" / f"{sequence:012d}.json"
        receipt = load_record(receipt_path, DumpBatchReceipt)
        encoded = EncodedDumpBatch.model_validate_json(store.read_bytes(receipt.encoded))
        if not encoded.rows:
            return
        _json(
            arguments.output / "crash-boundary.json",
            {
                "event": event,
                "sequence": sequence,
                "encoded_rows": encoded.rows,
                "signal": "SIGKILL",
                "encoder": encoder.execution_report(),
            },
        )
        os.kill(os.getpid(), signal.SIGKILL)

    result = run_dump_pipeline(
        store=store,
        source_root=arguments.source_root,
        inventory=inventory,
        builder=builder,
        encoder=encoder,
        state_root=arguments.state_root / "local",
        run_name=RUN_NAME,
        options=options,
        fault_hook=crash,
    )
    if mode == "crash":
        raise AssertionError("sample did not reach a nonempty publication for the crash test")
    if mode != "replay":
        execution = encoder.execution_report()
    _json(
        arguments.output / f"worker-{mode}.json",
        {"result": result.model_dump(mode="json"), "encoder": execution},
    )
    return 0


def _spawn(arguments: argparse.Namespace, mode: str) -> subprocess.CompletedProcess[bytes]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        "--source-root",
        str(arguments.source_root),
        "--inventory",
        str(arguments.inventory),
        "--output",
        str(arguments.output),
        "--state-root",
        str(arguments.state_root),
        "--cache-dir",
        str(arguments.cache_dir),
        "--passage-device",
        arguments.passage_device,
        "--batch-records",
        str(arguments.batch_records),
        "--encode-batch-rows",
        str(arguments.encode_batch_rows),
        "--cpu-threads",
        str(arguments.cpu_threads),
        "--report",
        str(arguments.report),
    ]
    environment = dict(os.environ)
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (arguments.output / f"worker-{mode}.log").open("wb") as log:
        result = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=False
        )
    if mode != "crash" and result.returncode != 0:
        raise RuntimeError(
            f"fresh {mode} worker failed ({result.returncode}); inspect "
            f"{arguments.output / f'worker-{mode}.log'}"
        )
    return result


def _independent_sources(
    root: Path, inventory: DumpInventory
) -> dict[tuple[str, int], dict[str, Any]]:
    """A separate standard-library XML reader for this explicitly bounded gate."""
    records: dict[tuple[str, int], dict[str, Any]] = {}
    remaining = [128 * 1024**2]

    class LimitedReader:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def read(self, size: int = -1) -> bytes:
            wanted = remaining[0] + 1 if size < 0 else min(size, remaining[0] + 1)
            block: bytes = self.stream.read(wanted)
            remaining[0] -= len(block)
            if remaining[0] < 0:
                raise ValueError("qualification XML exceeds the total 128 MiB decompressed bound")
            return block

    seen: dict[int, int] = {}
    for source in inventory.files:
        opener = bz2.open if source.compression == "bz2" else open
        ordinal = 0
        with opener(root / source.snapshot.dump.path, "rb") as stream:
            context = ElementTree.iterparse(LimitedReader(stream), events=("start", "end"))
            _, document = next(context)
            for event, element in context:
                if event != "end" or element.tag.rsplit("}", 1)[-1] != "page":
                    continue
                ordinal += 1
                if len(records) >= 10_000:
                    raise ValueError("recovery qualification is limited to 10,000 sample pages")
                ns = element.tag.removesuffix("page")
                page_id = int(element.findtext(ns + "id") or "0")
                namespace = int(element.findtext(ns + "ns") or "0")
                revision = element.find(ns + "revision")
                if revision is None:
                    raise ValueError("qualification sample has no revision")
                revision_id = int(revision.findtext(ns + "id") or "0")
                title = element.findtext(ns + "title")
                text = revision.find(ns + "text")
                reason = None
                if namespace != 0:
                    reason = "namespace_excluded"
                elif element.find(ns + "redirect") is not None:
                    reason = "redirect_excluded"
                elif revision.findtext(ns + "model", "wikitext") != "wikitext":
                    reason = "content_model_excluded"
                elif text is not None and "deleted" in text.attrib:
                    reason = "deleted_text"
                elif page_id in seen:
                    if seen[page_id] != revision_id:
                        raise ValueError(
                            "qualification sample contains conflicting current revisions"
                        )
                    reason = "duplicate_revision"
                if reason is None:
                    if text is None:
                        raise ValueError("qualification sample has missing text")
                    seen[page_id] = revision_id
                records[(source.snapshot.snapshot_id, ordinal)] = {
                    "page_id": page_id,
                    "source_revision_id": revision_id,
                    "title": title,
                    "status": "excluded" if reason else "successful",
                    "reason": reason,
                    "content_sha256": hashlib.sha256((text.text or "").encode()).hexdigest()
                    if text is not None
                    else None,
                }
                document.clear()
        if source.expected_page_count is None or ordinal != source.expected_page_count:
            raise ValueError(
                "qualification requires an independently declared page count for every file"
            )
    return records


def qualify(arguments: argparse.Namespace) -> dict[str, Any]:
    paths = [arguments.output, arguments.state_root, arguments.source_root, arguments.cache_dir]
    for index, first in enumerate(paths):
        for second in paths[index + 1 :]:
            if first.is_relative_to(second) or second.is_relative_to(first):
                raise ValueError(
                    "qualification source, output, local state and cache must be separate"
                )
    if any(arguments.report.is_relative_to(root) for root in paths):
        raise ValueError(
            "qualification report must be outside source, output, state and cache roots"
        )
    if arguments.report == arguments.inventory:
        raise ValueError("qualification report must not replace its input inventory")
    inventory = load_record(arguments.inventory, DumpInventory)
    if sum(item.snapshot.dump.size_bytes for item in inventory.files) > 128 * 1024**2:
        raise ValueError("recovery qualification accepts a bounded sample of at most 128 MiB")
    verify_inventory(arguments.source_root, inventory)
    expected = _independent_sources(arguments.source_root, inventory)
    arguments.output.mkdir(parents=True, exist_ok=False)
    arguments.state_root.mkdir(parents=True, exist_ok=False)
    print("Qualifying crash after durable nonempty batch receipt, before checkpoint.", flush=True)
    killed = _spawn(arguments, "crash")
    if killed.returncode != -signal.SIGKILL:
        raise RuntimeError(
            f"crash worker did not reach SIGKILL ({killed.returncode}); inspect worker-crash.log"
        )
    boundary = json.loads((arguments.output / "crash-boundary.json").read_text())
    store = FilesystemArtifactStore(arguments.output / "store")
    checkpoint = store.root / PREFIX / "checkpoints" / f"{boundary['sequence']:012d}.json"
    if checkpoint.exists():
        raise AssertionError("kill did not occur before the checkpoint")
    before = verify_dump_run(
        store, run_name=RUN_NAME, state_root=arguments.state_root / "verification"
    )
    retained: list[ArtifactRef] = [
        ref_for_file(path, path.relative_to(store.root).as_posix())
        for path in sorted(store.root.rglob("*"))
        if path.is_file()
    ]
    print(
        f"Durable prefix: {before.counts.pages} pages; {before.counts.passages} vector rows. Resuming.",
        flush=True,
    )
    _spawn(arguments, "resume")
    resumed = json.loads((arguments.output / "worker-resume.json").read_text())
    result = resumed["result"]
    if not result["complete"] or result["counts"]["failed"]:
        raise AssertionError("resumed sample is incomplete or has failed source outcomes")
    if result["report"]["encoded_rows"] != result["counts"]["passages"] - before.counts.passages:
        raise AssertionError("resume re-encoded or omitted previously committed passage rows")
    for reference in retained:
        verify_file(store.root / reference.path, reference)
    if not checkpoint.is_file():
        raise AssertionError("resume did not repair the missing checkpoint")
    final = verify_dump_run(
        store, run_name=RUN_NAME, state_root=arguments.state_root / "verification"
    )
    actual = {}
    revisions = {}
    reasons: Counter[str] = Counter()
    for outcome in iter_dump_outcomes(store, run_name=RUN_NAME):
        key = (outcome.source_ref.snapshot_id, outcome.ordinal)
        if key in actual or key not in expected or outcome.scope != "page":
            raise AssertionError("unexpected, duplicated or unaccounted source outcome")
        wanted = expected[key]
        for field in ("page_id", "source_revision_id", "title", "status", "reason"):
            if getattr(outcome, field) != wanted[field]:
                raise AssertionError(
                    f"source outcome differs from independent XML at {key}: {field}"
                )
        if outcome.revision is not None and outcome.status == "successful":
            revision = outcome.revision
            if revision.content_sha256 != wanted["content_sha256"]:
                raise AssertionError("source revision text differs from independent XML")
            if (
                revision.source_url
                != f"{inventory.base_url}/w/index.php?oldid={wanted['source_revision_id']}"
            ):
                raise AssertionError("source revision URL does not resolve the exact revision")
            revisions[revision.revision_id] = outcome
        reasons[outcome.reason or "successful"] += 1
        actual[key] = outcome
    if actual.keys() != expected.keys() or final.counts.pages != len(expected):
        raise AssertionError("final receipts omit expected source pages")
    reader = ReleaseReader(store)
    passage_ids: set[str] = set()
    per_revision: Counter[str] = Counter()
    releases = list(iter_dump_releases(store, run_name=RUN_NAME))
    for reference in releases:
        reader.verify(reference)
        for row in reader.iter_rows(reference):
            if (
                row.passage.passage_id in passage_ids
                or row.source_revision.revision_id not in revisions
            ):
                raise AssertionError("duplicate vector row or unaccounted source revision")
            outcome = revisions[row.source_revision.revision_id]
            if row.source_revision != outcome.revision:
                raise AssertionError("vector row resolves to the wrong source revision")
            passage_ids.add(row.passage.passage_id)
            per_revision[row.source_revision.revision_id] += 1
    if len(passage_ids) != final.counts.passages:
        raise AssertionError("vector inventory differs from source passage accounting")
    if any(per_revision[key] != value.passages for key, value in revisions.items()):
        raise AssertionError("one or more source revisions lost passage rows")

    print(
        "Verified every source outcome and vector row. Rebuilding after complete local-state loss.",
        flush=True,
    )
    # Only this invocation's freshly created local directory is disposable.
    shutil.rmtree(arguments.state_root / "local")
    _spawn(arguments, "replay")
    replayed = json.loads((arguments.output / "worker-replay.json").read_text())
    if not replayed["result"]["reused"] or replayed["result"]["report"]["encoded_rows"] != 0:
        raise AssertionError("state-loss replay did not reuse committed vectors")
    if replayed["result"]["manifest"] != result["manifest"]:
        raise AssertionError("state-loss recovery changed the committed manifest")
    for reference in retained:
        verify_file(store.root / reference.path, reference)
    after = verify_dump_run(
        store, run_name=RUN_NAME, state_root=arguments.state_root / "verification"
    )
    if after != final:
        raise AssertionError("fresh-state verification differs from the resumed run")
    return {
        "schema_version": 1,
        "status": "pass",
        "real_model": True,
        "passage_device": arguments.passage_device,
        "network_downloads": False,
        "inventory_id": inventory.inventory_id,
        "expected_pages": len(expected),
        "outcomes_by_reason": dict(sorted(reasons.items())),
        "crash": boundary,
        "crash_return_code": killed.returncode,
        "checkpoint_absent_at_crash": True,
        "checkpoint_repaired": True,
        "retained_artifacts_unchanged": len(retained),
        "prefix": before.model_dump(mode="json"),
        "final": final.model_dump(mode="json"),
        "resume": resumed,
        "state_loss_replay": replayed,
        "independent_vector_rows": len(passage_ids),
        "source_revisions": len(revisions),
        "releases": [reference.model_dump(mode="json") for reference in releases],
        "output": str(arguments.output),
        "filesystem_qualification": "This test covers process interruption, not host power loss or cross-region durability.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "inventory", "output", "state-root", "cache-dir", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--passage-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-records", type=int, default=8)
    parser.add_argument("--encode-batch-rows", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--worker", choices=("crash", "resume", "replay"), help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    for name in ("source_root", "inventory", "output", "state_root", "cache_dir", "report"):
        setattr(arguments, name, getattr(arguments, name).resolve())
    try:
        if arguments.worker:
            return _worker(arguments)
        report = qualify(arguments)
        _json(arguments.report, report)
        print(f"Recovery qualification: PASS; {arguments.report}")
        return 0
    except (ValueError, OSError, RuntimeError, AssertionError) as error:
        print(f"Recovery qualification failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
