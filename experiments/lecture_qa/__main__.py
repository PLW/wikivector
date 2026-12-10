"""CPU orchestration for the optional lecture QA experiment.

Training has its own entry point and environment. No model is imported or
downloaded by prepare, generate, freeze, bind, index, or matrix.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

from .bm25 import build_index
from .common import file_sha256, fingerprint, load_config, read_jsonl, write_json, write_jsonl
from .data import prepare_corpus, resolve_stream_manifest
from .generate import freeze_qa, generate_bank
from .matrix import expand_matrix

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPOSITORY / "configs/lecture-qa-experiment-v1.json"
DEFAULT_TRAINING = REPOSITORY / "configs/lecture-qa-training-v1.json"
DEFAULT_MATRIX = REPOSITORY / "configs/lecture-qa-matrix-v1.json"


def absolute(value: str | Path, base: Path) -> str:
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def experiment_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = load_config(config_path)
    config["output_dir"] = absolute(config["output_dir"], config_path.parent)
    source = config.setdefault("source", {})
    source["inputs"] = [absolute(item, config_path.parent) for item in source.get("inputs", [])]
    if "exclude_corpora" in source:
        if not isinstance(source["exclude_corpora"], list) or any(
            not isinstance(item, str) or not item.strip() for item in source["exclude_corpora"]
        ):
            raise ValueError("source.exclude_corpora must be an array of nonempty paths")
        source["exclude_corpora"] = [
            absolute(item, config_path.parent) for item in source["exclude_corpora"]
        ]
    if source.get("stream_root"):
        source["stream_root"] = absolute(source["stream_root"], config_path.parent)
    for section, keys in (
        ("bm25", ("corpus_path", "index_path")),
        (
            "evaluation",
            ("training_config", "qa_bank", "index_path", "adapter_path", "accepted_cohort"),
        ),
    ):
        for key in keys:
            if config.get(section, {}).get(key):
                config[section][key] = absolute(config[section][key], config_path.parent)
    return config


def bind_data(
    config: dict[str, Any], training_template: str | Path, qa_bank: str | Path
) -> dict[str, Any]:
    """Bind checked-in templates to frozen files, without editing the templates."""
    config = copy.deepcopy(config)
    root = Path(config["output_dir"]).resolve()
    bank = Path(qa_bank).expanduser().resolve()
    manifest_path = bank / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("all", "train", "dev", "test", "validation"):
        if file_sha256(bank / f"{name}.jsonl") != manifest["files"][name]:
            raise ValueError(f"QA bank {name} differs from its frozen manifest")
    corpus = root / "corpus/corpus.jsonl"
    if file_sha256(corpus) != manifest["corpus_sha256"]:
        raise ValueError("QA bank and prepared passage corpus differ")
    training = load_config(training_template)
    training["data"]["train_jsonl"] = str(bank / "train.jsonl")
    training["data"]["validation_jsonl"] = str(bank / "validation.jsonl")
    if not read_jsonl(training["data"]["train_jsonl"]) or not read_jsonl(
        training["data"]["validation_jsonl"]
    ):
        raise ValueError(
            "The bound bank needs nonempty train and article-dev validation data; generate more QA"
        )
    identity = fingerprint(
        {
            "experiment": config,
            "training": training,
            "qa_manifest_sha256": file_sha256(manifest_path),
        }
    )
    output = root / "bound" / identity
    training["outputdir"] = str(root / "training" / identity)
    training_path = output / "training.json"

    bm25 = config["bm25"]
    scope = bm25.get("corpus_scope", "training_qa_sources")
    if bm25.get("partitions", ["train"]) != ["train"]:
        raise ValueError("The controlled comparison binds only the train article partition")
    rows = read_jsonl(corpus)
    if scope == "training_qa_sources":
        source_ids = {
            source for row in read_jsonl(bank / "train.jsonl") for source in row["source_ids"]
        }
        rows = [
            row
            for row in rows
            if row["passage_id"] in source_ids and row["source_partition"] == "train"
        ]
        if {row["passage_id"] for row in rows} != source_ids:
            raise ValueError("Training QA references a missing or non-training passage")
    elif scope == "all_train_articles":
        rows = [row for row in rows if row["source_partition"] == "train"]
    else:
        raise ValueError("bm25.corpus_scope must be training_qa_sources or all_train_articles")
    retrieval_corpus = output / "retrieval-corpus.jsonl"
    rows.sort(key=lambda row: row["passage_id"])
    write_jsonl(retrieval_corpus, rows)
    bm25["corpus_path"] = str(retrieval_corpus)
    bm25["index_path"] = str(output / "bm25.sqlite")
    evaluation = config["evaluation"]
    evaluation.update(
        qa_bank=str(bank),
        training_config=str(training_path),
        index_path=bm25["index_path"],
        adapter_path=str(Path(training["outputdir"]) / "train/adapter"),
    )
    write_json(training_path, training)
    experiment_path = output / "experiment.json"
    write_json(experiment_path, config)
    report = {
        "operation": "bind-lecture-qa",
        "identity": identity,
        "training_config": str(training_path),
        "experiment_config": str(experiment_path),
        "qa_bank": str(bank),
        "retrieval_corpus": str(retrieval_corpus),
        "retrieval_scope": scope,
        "retrieval_passages": len(rows),
        "index_path": bm25["index_path"],
        "training_output": training["outputdir"],
        "note": "Matched-source retrieval still exposes full passage text, while SFT sees generated QA. Report this representation difference.",
    }
    write_json(output / "binding.json", report)
    return report


def nonempty_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError(
            "Path is empty; set the shell variable or use a report file"
        )
    return Path(value).expanduser()


def artifact_directory(path: Path | None, report_path: Path | None, *, kind: str) -> Path:
    if report_path is not None:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        value = report.get("output") if isinstance(report, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Report has no nonempty output directory: {report_path}")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = report_path.resolve().parent / path
    if path is None:
        raise ValueError(f"Supply the {kind} directory or its saved report")
    path = path.resolve()
    filename = "configuration.json" if kind == "generation" else "manifest.json"
    if not (path / filename).is_file():
        raise ValueError(f"Missing {filename} in {kind} directory: {path}")
    return path


def review_import_directory(path: Path | None, report_path: Path | None) -> Path:
    """Resolve an imported review while rejecting a report for another operation."""
    from .review_import import IMPORT_VERSION

    report = None
    if report_path is not None:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or report.get("operation") != "import-qa-browser-review"
            or report.get("version") != IMPORT_VERSION
        ):
            raise ValueError("Expected a review-import report, not a bank or generation report")
    directory = artifact_directory(path, report_path, kind="review import")
    if report is not None:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or any(
            not isinstance(report.get(key), str) or report[key] != manifest.get(key)
            for key in ("identity", "packet_identity")
        ):
            raise ValueError("Review-import report identity differs from its import manifest")
    return directory


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in (
        "prepare",
        "prepare-screened",
        "generate",
        "build",
        "generation-status",
        "retry-failed",
        "generation-review",
        "generation-assess",
        "review-ui",
        "review-import",
        "review-findings",
        "revise-bank",
        "relevance-audit",
        "semantic-audit",
        "freeze",
        "data-review",
        "bind",
        "index",
        "matrix",
        "evaluate",
    ):
        command = commands.add_parser(name)
        if name not in {"review-ui", "review-import", "review-findings"}:
            command.add_argument("--config", type=nonempty_path, default=DEFAULT_CONFIG)
        if name == "prepare":
            command.add_argument("--input", type=Path, action="append", default=[])
            command.add_argument("--stream-root", type=Path)
            command.add_argument("--run-manifest", type=Path)
        elif name == "prepare-screened":
            command.add_argument("--screened-root", type=Path, required=True)
        elif name == "generate":
            command.add_argument("--max-requests", type=int)
        elif name == "build":
            command.add_argument("--max-batches", type=int)
        elif name in {"generation-review", "generation-status", "retry-failed", "freeze"}:
            group = command.add_mutually_exclusive_group(required=True)
            group.add_argument("--generation-dir", type=nonempty_path)
            group.add_argument("--generation-report", type=nonempty_path)
            if name == "generation-review":
                command.add_argument("--output", type=nonempty_path)
                command.add_argument("--rubric", type=nonempty_path)
            elif name == "freeze":
                command.add_argument("--allow-partial", action="store_true")
            elif name == "retry-failed":
                command.add_argument("--error-code", action="append", required=True)
        elif name == "generation-assess":
            command.add_argument("--packet-dir", type=Path, required=True)
            command.add_argument("--source-csv", type=Path, required=True)
            command.add_argument("--qa-csv", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        elif name in {"review-ui", "review-import"}:
            command.add_argument("--packet-dir", type=nonempty_path, required=True)
            command.add_argument("--output", type=nonempty_path)
            if name == "review-import":
                command.add_argument("--judgments", type=nonempty_path, required=True)
        elif name in {"review-findings", "revise-bank"}:
            command.add_argument("--packet-dir", type=nonempty_path, required=True)
            imports = command.add_mutually_exclusive_group(required=True)
            imports.add_argument("--review-import", type=nonempty_path)
            imports.add_argument("--review-import-report", type=nonempty_path)
            if name == "revise-bank":
                banks = command.add_mutually_exclusive_group(required=True)
                banks.add_argument("--qa-bank", type=nonempty_path)
                banks.add_argument("--bank-report", type=nonempty_path)
                command.add_argument("--output", type=nonempty_path)
                command.add_argument(
                    "--dry-run",
                    action="store_true",
                    help="Validate and report the revision without publishing a bank",
                )
                command.add_argument(
                    "--orphan-policy",
                    choices=("error", "exclude"),
                    default="error",
                    help="Handle known-source dev/test rows lacking retained training sources (default: error)",
                )
                command.add_argument(
                    "--exclude-unusable-sources",
                    action="store_true",
                    help="Also exclude QAs from exact passages marked unusable in verified current and prior reviews",
                )
                semantic = command.add_mutually_exclusive_group()
                semantic.add_argument("--semantic-audit-dir", type=nonempty_path)
                semantic.add_argument("--semantic-audit-report", type=nonempty_path)
                command.add_argument(
                    "--semantic-threshold",
                    type=float,
                    help="Apply an inclusive cosine cutoff from a verified saved semantic audit",
                )
                command.add_argument(
                    "--semantic-policy",
                    choices=("both", "qa", "passage"),
                    default="both",
                    help="Require both QA and source scores (default), QA only, or source only",
                )
        elif name == "semantic-audit":
            banks = command.add_mutually_exclusive_group(required=True)
            banks.add_argument("--qa-bank", type=nonempty_path)
            banks.add_argument("--bank-report", type=nonempty_path)
            command.add_argument("--output", type=nonempty_path)
            command.add_argument(
                "--cache-dir",
                type=nonempty_path,
                default=Path(os.environ.get("WV_MODEL_CACHE", "/data/cache/huggingface/hub")),
                help="Existing pinned E5 cache; this command never downloads a model",
            )
            command.add_argument(
                "--query-bank",
                type=nonempty_path,
                default=REPOSITORY / "docs/modern-ai-query-bank-v1.csv",
            )
            command.add_argument("--lexical-audit-dir", type=nonempty_path)
            command.add_argument("--packet-dir", type=nonempty_path)
            imports = command.add_mutually_exclusive_group()
            imports.add_argument("--review-import", type=nonempty_path)
            imports.add_argument("--review-import-report", type=nonempty_path)
            command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
            command.add_argument("--batch-size", type=int, default=32)
            command.add_argument("--cpu-threads", type=int)
            command.add_argument(
                "--thresholds",
                type=float,
                nargs="+",
                help="Candidate cosine cutoffs for diagnostics; no filtering is performed",
            )
        elif name in {"bind", "data-review", "relevance-audit"}:
            group = command.add_mutually_exclusive_group(required=True)
            group.add_argument("--qa-bank", type=nonempty_path)
            group.add_argument("--bank-report", type=nonempty_path)
            if name == "bind":
                command.add_argument("--training-template", type=Path, default=DEFAULT_TRAINING)
            else:
                command.add_argument("--output", type=nonempty_path)
                command.add_argument("--max-examples", type=int)
                command.add_argument("--seed", help="Override the deterministic review sample seed")
                if name == "relevance-audit":
                    command.add_argument(
                        "--policy",
                        type=nonempty_path,
                        default=REPOSITORY / "configs/lecture-qa-relevance-v1.json",
                    )
                    command.add_argument(
                        "--screened-root",
                        type=nonempty_path,
                        help="Host archive path for verified original match evidence",
                    )
        elif name == "matrix":
            command.add_argument("--matrix-config", type=Path, default=DEFAULT_MATRIX)
            command.add_argument("--output", type=Path)
        elif name == "evaluate":
            command.add_argument("--adapter", type=Path)
            command.add_argument("--qa-split", choices=("dev", "test"))
            command.add_argument(
                "--arms", nargs="+", choices=("base", "bm25", "qlora", "qlora_bm25")
            )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "review-findings":
        from .review_findings import summarize_findings

        report = summarize_findings(
            args.packet_dir, review_import_directory(args.review_import, args.review_import_report)
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    if args.command in {"review-ui", "review-import"}:
        from .review_import import import_browser_review, render_review_ui

        if args.command == "review-ui":
            report = render_review_ui(args.packet_dir, output=args.output)
        else:
            report = import_browser_review(args.packet_dir, args.judgments, output=args.output)
        print(json.dumps(report, indent=2))
        return 0
    config = experiment_config(args.config)
    root = Path(config["output_dir"])
    if args.command in {"generation-review", "generation-status", "retry-failed", "freeze"}:
        args.generation_dir = artifact_directory(
            args.generation_dir, args.generation_report, kind="generation"
        )
    if args.command in {"bind", "data-review", "revise-bank", "relevance-audit", "semantic-audit"}:
        args.qa_bank = artifact_directory(args.qa_bank, args.bank_report, kind="QA bank")
    if args.command == "prepare":
        source = config["source"]
        inputs = args.input or [Path(item) for item in source.get("inputs", [])]
        stream = args.stream_root or source.get("stream_root")
        run = args.run_manifest or source.get("run_manifest")
        if bool(stream) != bool(run) or (inputs and stream):
            raise ValueError(
                "Choose explicit --input exports OR both --stream-root and --run-manifest"
            )
        if stream:
            inputs = resolve_stream_manifest(Path(stream), Path(run))
        if not inputs:
            raise ValueError("Supply a frozen selected-passage export or one stream run manifest")
        report = prepare_corpus(
            inputs,
            root / "corpus",
            seed=source.get("seed", "lecture-qa-v1"),
            partition_fractions=source.get("partition_fractions", (0.8, 0.1, 0.1)),
            max_passages=source.get("max_passages", 20000),
            max_per_document=source.get("max_per_document", 8),
            expected_sha256=source.get("expected_sha256"),
        )
    elif args.command == "prepare-screened":
        from .screened_source import prepare_screened

        report = prepare_screened(config, args.screened_root)
    elif args.command == "generate":
        report = generate_bank(config, max_requests=args.max_requests)
    elif args.command == "build":
        from .build import build_qa

        report = build_qa(config, max_batches=args.max_batches)
    elif args.command == "generation-status":
        from .cost import estimate_cost
        from .generate import generation_statistics

        statistics = generation_statistics(config, args.generation_dir)
        report = {
            "operation": "qa-generation-status",
            "output": str(args.generation_dir),
            "observed_usage": statistics,
            "cost_estimate": estimate_cost(config, statistics),
        }
    elif args.command == "retry-failed":
        from .recovery import archive_failed_jobs

        report = archive_failed_jobs(config, args.generation_dir, error_codes=args.error_code)
    elif args.command == "generation-review":
        from .generation_review import build_review

        report = build_review(
            config, args.generation_dir, output=args.output, rubric_path=args.rubric
        )
    elif args.command == "generation-assess":
        from .generation_review import summarize_review

        report = summarize_review(
            args.packet_dir,
            source_csv=args.source_csv,
            qa_csv=args.qa_csv,
            output=args.output,
        )
    elif args.command == "freeze":
        report = freeze_qa(config, args.generation_dir, allow_partial=args.allow_partial)
    elif args.command == "data-review":
        from .bank_quality import build_bank_review

        report = build_bank_review(
            config,
            args.qa_bank,
            output=args.output,
            max_examples=args.max_examples,
            seed=args.seed,
        )
    elif args.command == "relevance-audit":
        from .relevance_audit import audit_relevance

        report = audit_relevance(
            config,
            args.qa_bank,
            policy_path=args.policy,
            output=args.output,
            screened_root=args.screened_root,
            max_examples=args.max_examples,
            seed=args.seed,
        )
    elif args.command == "revise-bank":
        from .bank_revision import revise_bank

        semantic_dir = (
            artifact_directory(
                args.semantic_audit_dir, args.semantic_audit_report, kind="semantic audit"
            )
            if args.semantic_audit_dir is not None or args.semantic_audit_report is not None
            else None
        )
        report = revise_bank(
            config,
            args.qa_bank,
            args.packet_dir,
            review_import_directory(args.review_import, args.review_import_report),
            output=args.output,
            dry_run=args.dry_run,
            orphan_policy=args.orphan_policy,
            exclude_unusable_sources=args.exclude_unusable_sources,
            semantic_audit_dir=semantic_dir,
            semantic_threshold=args.semantic_threshold,
            semantic_policy=args.semantic_policy,
        )
    elif args.command == "semantic-audit":
        from .semantic_audit import audit_semantic_relevance

        imported = (
            review_import_directory(args.review_import, args.review_import_report)
            if args.review_import is not None or args.review_import_report is not None
            else None
        )
        settings = {"thresholds": args.thresholds} if args.thresholds is not None else {}
        report = audit_semantic_relevance(
            config,
            args.qa_bank,
            cache_dir=args.cache_dir,
            query_bank_path=args.query_bank,
            lexical_audit_dir=args.lexical_audit_dir,
            review_packet_dir=args.packet_dir,
            review_import_dir=imported,
            output=args.output,
            device=args.device,
            batch_size=args.batch_size,
            cpu_threads=args.cpu_threads,
            **settings,
        )
    elif args.command == "bind":
        report = bind_data(config, args.training_template, args.qa_bank)
    elif args.command == "index":
        bm25 = config["bm25"]
        if not bm25.get("corpus_path") or not bm25.get("index_path"):
            raise ValueError("Run bind first, then use its experiment_config for index")
        report = build_index(
            Path(bm25["corpus_path"]),
            Path(bm25["index_path"]),
            partitions=bm25.get("partitions", ["train"]),
            k1=bm25.get("k1", 1.2),
            b=bm25.get("b", 0.75),
            stopwords=bm25.get("stopwords", []),
            include_title=bm25.get("include_title", True),
        )
    elif args.command == "matrix":
        if not config["evaluation"].get("training_config"):
            raise ValueError("Run bind first, then use its experiment_config for matrix")
        matrix_config = load_config(args.matrix_config)
        matrix_id = fingerprint({"experiment": config, "matrix": matrix_config})
        report = expand_matrix(
            config["evaluation"]["training_config"],
            config,
            matrix_config,
            args.output or root / "matrices" / matrix_id,
        )
    else:
        from .evaluate import run_evaluation

        if args.qa_split:
            config["evaluation"]["qa_split"] = args.qa_split
        if args.arms:
            config["evaluation"]["arms"] = args.arms
        report = run_evaluation(config, adapter_path=str(args.adapter) if args.adapter else None)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.command == "revise-bank" and report.get("ready") is False:
        return 1
    if args.command == "evaluate":
        return 0 if report.get("complete") is True else 1
    return 1 if report.get("errors") else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "Interrupted. Saved teacher responses and evaluation predictions are retained.",
            file=sys.stderr,
        )
        raise SystemExit(130) from None
