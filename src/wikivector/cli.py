"""Explicit environment inspection and traceable passage construction."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from wikivector import __version__
from wikivector.config import ConfigError, load_config
from wikivector.doctor import CheckResult, Device, DoctorReport, make_report, run_doctor


def _write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".doctor-",
            suffix=".json",
            dir=path.parent,
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(content + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _print_report(report: DoctorReport, *, as_json: bool) -> None:
    if as_json:
        print(report.model_dump_json(indent=2))
        return
    print(
        f"WikiVector doctor: {report.status.upper()} (target={report.target}, device={report.device})"
    )
    for check in report.checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.message}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wikivector", description="Wikipedia passage infrastructure tools"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser(
        "doctor", help="Check the selected environment without downloading models"
    )
    doctor.add_argument(
        "--config", type=Path, help="Target YAML; defaults to WV_CONFIG or configs/a10.yaml"
    )
    doctor.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    doctor.add_argument(
        "--services", action="store_true", help="Also contact configured PostgreSQL and Qdrant"
    )
    doctor.add_argument(
        "--require-cache",
        action="store_true",
        help="Fail when pinned model cache files are missing",
    )
    doctor.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Write the complete JSON report to stdout",
    )
    doctor.add_argument(
        "--output", type=Path, help="Also atomically save the JSON report at this path"
    )
    passages = commands.add_parser(
        "passages",
        help="Build traceable passages from a pinned JSONL source using a cached tokenizer",
    )
    passages.add_argument("--source-root", type=Path, required=True)
    passages.add_argument("--snapshot", type=Path, required=True, help="SourceSnapshot JSON record")
    passages.add_argument(
        "--output", type=Path, required=True, help="New directory; never overwritten"
    )
    passages.add_argument("--config", type=Path)
    passages.add_argument("--cache-dir", type=Path, help="Override the configured tokenizer cache")
    passages.add_argument("--input-policy", type=Path)
    passages.add_argument("--chunking-policy", type=Path)
    passages.add_argument("--parser-spec", type=Path)
    passages.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _passages(arguments: argparse.Namespace) -> int:
    # Keep parser/tokenizer/pipeline imports independent of basic CPU/GPU doctor.
    from wikivector.config import load_record
    from wikivector.contracts import ParserSpec, SourceSnapshot
    from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
    from wikivector.embedding.tokenization import PinnedTokenizer
    from wikivector.pipeline import build_passages
    from wikivector.source.chunk import ChunkingPolicy

    try:
        config = load_config(arguments.config)
        if config.model.revision is None:
            raise ValueError("Pin model.revision before constructing passages")
        cache = arguments.cache_dir or config.paths.cache_root / config.model.cache_subdir
        tokenizer = PinnedTokenizer.from_cache(
            cache, repository=config.model.repository, revision=config.model.revision
        )
        snapshot = load_record(arguments.snapshot, SourceSnapshot)
        input_policy = (
            load_record(arguments.input_policy, InputPolicy) if arguments.input_policy else None
        )
        chunking_policy = (
            load_record(arguments.chunking_policy, ChunkingPolicy)
            if arguments.chunking_policy
            else None
        )
        parser_spec = (
            load_record(arguments.parser_spec, ParserSpec) if arguments.parser_spec else None
        )
        receipt = build_passages(
            source_root=arguments.source_root,
            snapshot=snapshot,
            builder=EmbeddingInputBuilder(tokenizer, input_policy),
            output=arguments.output,
            chunking_policy=chunking_policy,
            parser_spec=parser_spec,
        )
    except (ConfigError, ValueError, OSError) as error:
        print(f"Passage build failed: {error}", file=sys.stderr)
        return 2
    if arguments.as_json:
        print(receipt.model_dump_json(indent=2))
    else:
        print(
            f"Built {receipt.passages} passages from {receipt.documents} documents; "
            f"covered {receipt.covered_blocks}/{receipt.eligible_blocks} eligible blocks."
        )
        print(f"Receipt: {arguments.output / 'run.json'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "passages":
        return _passages(arguments)
    device = cast(Device, arguments.device)
    try:
        config = load_config(arguments.config)
    except ConfigError as error:
        report = make_report(
            target=None,
            device=device,
            checks=[CheckResult(name="configuration", status="fail", message=str(error))],
        )
        exit_code = 2
    else:
        report = run_doctor(
            config,
            device=device,
            services=arguments.services,
            require_cache=arguments.require_cache,
        )
        exit_code = report.exit_code
    _print_report(report, as_json=arguments.as_json)
    if arguments.output is not None:
        try:
            _write_report(arguments.output, report.model_dump_json(indent=2))
        except OSError as error:
            print(f"Unable to save environment report ({type(error).__name__})", file=sys.stderr)
            return 2
    return exit_code
