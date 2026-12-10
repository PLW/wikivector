"""Prepare a reviewed held-out comparison without loading a model or changing training."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from typing import Any

from .bm25 import BM25Index, _stopwords, build_index
from .common import file_sha256, fingerprint, read_json, read_jsonl, write_json, write_jsonl
from .reviewed_cohort import build_reviewed_cohort
from .train import read_config

VERSION = "lecture-qa-reviewed-evaluation-preparation.v1"
PARTITIONS = ["train", "dev", "test"]


def latest_exploratory_run(log_directory: Path) -> Path:
    """Resolve an explicitly requested 'latest' run from its saved launcher plan."""
    candidates = []
    for path in log_directory.glob("exploratory-finetune.*"):
        plan_path = path / "exploratory-plan.json"
        if not plan_path.is_file():
            continue
        plan = read_json(plan_path)
        if (
            plan.get("operation") == "bounded-exploratory-finetuning"
            and isinstance(plan.get("created_at"), str)
            and (path / "training.json").is_file()
            and (path / "experiment.json").is_file()
        ):
            candidates.append((plan["created_at"], path))
    if not candidates:
        raise ValueError("No exploratory run found; pass --config and --original-root explicitly")
    candidates.sort(key=lambda item: (item[0], str(item[1])))
    return candidates[-1][1].resolve()


def prepare_evaluation(
    config_path: str | Path,
    *,
    output: str | Path,
    original_root: str | Path,
    training_config: str | Path | None = None,
    corpus_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
    prebuilt_index: str | Path | None = None,
    max_questions: int = 20,
    max_new_tokens: int = 256,
    top_k: int = 3,
    seed: int = 3407,
) -> dict[str, Any]:
    """Freeze accepted questions and an original-source BM25 index on CPU only.

    The original prepared corpus includes held-out source articles. This is an
    open-book retrieval comparison, not a matched-source-knowledge experiment.
    Neither training configuration nor bank is rewritten. The adapter may still
    be training; only the later evaluate command requires its completed files.
    """
    from .__main__ import experiment_config

    for name, value in (
        ("max_questions", max_questions),
        ("max_new_tokens", max_new_tokens),
        ("top_k", top_k),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    target = Path(output).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Evaluation output already exists: {target}; use a new directory")
    original = Path(original_root).expanduser().resolve()
    source_config = Path(config_path).expanduser().resolve()
    config = experiment_config(source_config)
    training_path = Path(training_config or config["evaluation"]["training_config"])
    training_path = training_path.expanduser().resolve()
    training = read_config(training_path)
    bank = Path(config["evaluation"]["qa_bank"]).resolve()
    corpus = Path(corpus_path or original / "corpus/corpus.jsonl").expanduser().resolve()
    corpus_hash = file_sha256(corpus)
    training_hash = file_sha256(training_path)
    experiment_hash = file_sha256(source_config)
    bank_manifest = read_json(bank / "manifest.json")
    if corpus_hash != bank_manifest.get("corpus_sha256"):
        raise ValueError("Original passage corpus differs from the QA bank's recorded corpus")
    cohort = build_reviewed_cohort(
        bank, training, corpus, original, max_questions=max_questions, seed=seed
    )
    selected_ids = [row["qa_id"] for row in cohort["questions"]]
    evaluation_rows = {row["qa_id"]: row for row in read_jsonl(bank / "dev.jsonl")}
    adapter = Path(adapter_path or Path(training["outputdir"]) / "train/adapter")
    adapter = adapter.expanduser().resolve()
    bm25 = copy.deepcopy(config.get("bm25", {}))
    index_path = target / "original-passages.sqlite"
    imported_index = None
    if prebuilt_index is None:
        index = build_index(
            corpus,
            index_path,
            partitions=PARTITIONS,
            k1=bm25.get("k1", 1.2),
            b=bm25.get("b", 0.75),
            stopwords=bm25.get("stopwords", []),
            include_title=bm25.get("include_title", True),
        )
    else:
        source_index = Path(prebuilt_index).expanduser().resolve()
        source_index_hash = file_sha256(source_index)
        with BM25Index(source_index) as existing:
            index = dict(existing.metadata)
        expected = {
            "source_jsonl_sha256": corpus_hash,
            "partitions": sorted(PARTITIONS),
            "k1": float(bm25.get("k1", 1.2)),
            "b": float(bm25.get("b", 0.75)),
            "stopwords": sorted(_stopwords(bm25.get("stopwords", []))),
            "include_title": bm25.get("include_title", True),
        }
        if any(index.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Prebuilt BM25 index differs from the original corpus or BM25 settings"
            )
        target.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source_index, index_path)
        if (
            file_sha256(index_path) != source_index_hash
            or file_sha256(source_index) != source_index_hash
        ):
            raise ValueError(
                "Prebuilt BM25 index changed during transfer; use a new output directory"
            )
        imported_index = {"path": str(source_index), "sha256": source_index_hash}
    if index.get("source_jsonl_sha256") != corpus_hash or file_sha256(corpus) != corpus_hash:
        raise ValueError("Original corpus changed during evaluation preparation; use a new output")
    bm25.update(
        corpus_scope="original_sources_open_book",
        corpus_path=str(corpus),
        index_path=str(index_path),
        partitions=PARTITIONS,
        top_k=top_k,
    )
    config["bm25"] = bm25
    config["output_dir"] = str(target)
    config["evaluation"].update(
        training_config=str(training_path),
        adapter_path=str(adapter),
        qa_bank=str(bank),
        index_path=str(index_path),
        accepted_cohort=str(target / "accepted-cohort.json"),
        arms=["base", "qlora", "bm25"],
        tracks=["heldout_article"],
        qa_split="dev",
        max_questions_per_track=len(selected_ids),
        review_questions_per_track=len(selected_ids),
        max_new_tokens=max_new_tokens,
        few_shot_count=0,
        seed=seed,
        top_k=top_k,
        bm25=bm25,
        answer_format="harmony_final",
        retrieval_partitions_by_track={"heldout_article": PARTITIONS},
        retrieval_scope="original_sources_open_book",
    )
    if file_sha256(training_path) != training_hash or file_sha256(source_config) != experiment_hash:
        raise ValueError("Source training or experiment configuration changed during preparation")
    write_json(target / "accepted-cohort.json", cohort)
    write_jsonl(target / "case-plan.jsonl", [evaluation_rows[key] for key in selected_ids])
    write_json(target / "experiment.json", config)
    write_json(target / "index-report.json", index)
    report = {
        "version": VERSION,
        "status": "prepared",
        "training_started": False,
        "generation_started": False,
        "qualification_granted": False,
        "source_experiment_config": str(source_config),
        "source_experiment_sha256": experiment_hash,
        "training_config": str(training_path),
        "training_configuration_sha256": training_hash,
        "expected_adapter": str(adapter),
        "cohort_identity": cohort["identity"],
        "candidate_questions": cohort["candidate_count"],
        "selected_questions": len(selected_ids),
        "planned_generations": 3 * len(selected_ids),
        "max_new_tokens_per_answer": max_new_tokens,
        "qa_split": "dev",
        "tracks": ["heldout_article"],
        "arms": ["base", "qlora", "bm25"],
        "retrieval_scope": "original_sources_open_book",
        "source_corpus": str(corpus),
        "source_corpus_sha256": corpus_hash,
        "source_partitions": PARTITIONS,
        "output": str(target),
        "experiment_config": str(target / "experiment.json"),
        "accepted_cohort": str(target / "accepted-cohort.json"),
        "case_plan": str(target / "case-plan.jsonl"),
        "index": str(index_path),
        "imported_index": imported_index,
        "notes": [
            "Questions were explicitly accepted in verified manual review and held out from gradient updates.",
            "These dev questions may have been used for validation loss; this is not an untouched test set.",
            "BM25 indexes original passage text, including held-out source articles, never QA references.",
            "Full-source RAG has evidence access unavailable to QLoRA alone; report this as open-book retrieval.",
            "Wait for the training launcher and its automatic quick evaluation to finish before GPU evaluation.",
        ],
    }
    report["identity"] = fingerprint(report)
    write_json(target / "preparation-report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run-dir", help="Exploratory run directory, or 'latest'")
    inputs.add_argument("--config", type=Path, help="Existing bound experiment configuration")
    parser.add_argument("--training-config", type=Path)
    parser.add_argument("--original-root", type=Path)
    parser.add_argument("--corpus", type=Path, help="Original prepared passage corpus JSONL")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prebuilt-index", type=Path, help="Verified BM25 index built on the A10")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-questions", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args(argv)
    original = args.original_root
    training = args.training_config
    output = args.output
    if args.run_dir:
        run = (
            latest_exploratory_run(Path.home() / "wikivector-run-logs")
            if args.run_dir == "latest"
            else Path(args.run_dir).expanduser().resolve()
        )
        config = run / "experiment.json"
        training = training or run / "training.json"
        output = output or run / "accepted-evaluation"
        if original is None:
            from .__main__ import experiment_config

            plan = read_json(run / "exploratory-plan.json")
            original = Path(experiment_config(plan["source_experiment_config"])["output_dir"])
    else:
        config = args.config
        if original is None or output is None:
            parser.error("--config requires --original-root and --output")
    report = prepare_evaluation(
        config,
        training_config=training,
        output=output,
        original_root=original,
        corpus_path=args.corpus,
        adapter_path=args.adapter,
        prebuilt_index=args.prebuilt_index,
        max_questions=args.max_questions,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
