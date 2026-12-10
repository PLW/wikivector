#!/usr/bin/env bash
# Run on the H100 after copying the filtered bank and prepared corpus.
set -Eeuo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$repo_root"
qa_python="${WV_QA_PYTHON:-$HOME/.venvs/wikivector-gptoss/bin/python}"
if [[ ! -x "$qa_python" ]]; then
  printf 'Training Python is unavailable: %s\nSet WV_QA_PYTHON to the existing pinned H100 environment.\n' "$qa_python" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$qa_python" - "$repo_root" "$@" <<'WV_H100_PYTHON'
"""One resumable first-trial coordinator; GPU work runs in separate processes."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

VERSION = "lecture-qa-h100-trial.v1"
SMOKE_STEPS = 20
COMPLETED_STAGES = {
    "bind_and_index", "inspect", "smoke", "smoke_reload", "train", "train_reload", "dev_evaluation"
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def progress(event, **values):
    print("[h100-trial] " + json.dumps({"event": event, **values}), flush=True)


def filtered_bank(root, report_path):
    """Resolve only the local canonical bank; an A10 report.output is not a path input."""
    from experiments.lecture_qa.common import fingerprint

    report = read(report_path)
    identity = report.get("identity", "")
    require(isinstance(identity, str) and re.fullmatch(r"[0-9a-f]{64}", identity),
            "Bank report must contain a canonical SHA-256 identity")
    bank = root / "qa-banks" / identity
    manifest = read(bank / "manifest.json")
    revision = manifest.get("revision", {})
    stored_report = bank / "revision.json"
    require(manifest.get("identity") == identity, "Transferred bank identity differs from report")
    require(read(stored_report) == report, "Bank report differs from the transferred revision.json")
    require(digest(stored_report) == revision.get("report_sha256"),
            "Transferred bank revision report checksum differs")
    spec = {key: value for key, value in revision.items()
            if key not in {"report", "report_sha256"}}
    require(fingerprint(spec) == identity, "Bank identity differs from its revision policy")
    require(report.get("operation") == "revise-qa-bank"
            and report.get("published") is True and report.get("ready") is True
            and report.get("blockers") == [], "Bank revision is not a published ready revision")
    require(report.get("semantic_filtering_applied") is True
            and report.get("source_filtering_applied") is True,
            "This trial requires the source-cleaned, semantically filtered bank")
    policy = revision.get("policy", {})
    selection = policy.get("semantic_selection", {})
    require(policy == report.get("policy")
            and policy.get("exclude_unusable_sources") is True
            and policy.get("orphan_policy") == "exclude"
            and selection.get("threshold") == 0.76
            and selection.get("channels") == "both"
            and selection.get("comparison") == ">="
            and selection.get("scope") == "retained_train_dev_qa",
            "Expected the authorized 0.76/both semantic policy and source cleanup")
    return bank, manifest


def h100_device(env):
    """Check the selected device without importing Torch ahead of Unsloth."""
    visible = env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    require(bool(visible) and "," not in visible and visible != "all",
            "Expose exactly one H100 with CUDA_VISIBLE_DEVICES=0 (or its GPU UUID)")
    result = subprocess.run(
        ["nvidia-smi", f"--id={visible}", "--query-gpu=name,memory.total",
         "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True,
    )
    lines = result.stdout.strip().splitlines()
    require(len(lines) == 1, "Expected exactly one selected H100 device")
    name, memory = (part.strip() for part in lines[0].rsplit(",", 1))
    require("H100" in name and float(memory) >= 75000,
            f"Run this trial on the H100 80 GB instance; selected device is {name}, {memory} MiB")
    return {"name": name, "memory_mib": float(memory), "visible_device": visible}


def preflight_valid(path, config):
    report = read(path)
    require(report.get("status") == "passed" and report.get("errors") == [],
            f"Preflight did not pass: {path}")
    for key in ("model", "model_revision"):
        require(report.get(key) == config[key], f"Preflight {key} differs from this trial")
    for split in ("train", "validation"):
        require(report.get(f"{split}_sha256") == digest(config["data"][f"{split}_jsonl"]),
                f"Preflight {split} dataset differs from the bound bank")
        require(report.get(split, {}).get("accepted", 0) > 0,
                f"Preflight accepted no {split} examples")
    return report


def completed_training(directory, mode, config):
    """An existing partial directory never triggers another training attempt."""
    if not directory.exists() or not any(directory.iterdir()):
        return None
    report_path = directory / "training_report.json"
    require(report_path.is_file(),
            f"Partial {mode} run preserved at {directory}. Inspect its logs/failure_report.json. "
            "To start a deliberately new trial, rerun with a new --trial-tag; nothing is deleted.")
    report = read(report_path)
    require(read(directory / "config.json") == config,
            f"Existing {mode} configuration differs; choose a new --trial-tag")
    require(report.get("status") == "training_completed_reload_required"
            and report.get("mode") == mode
            and report.get("observed_nonzero_lora_gradient") is True
            and report.get("optimizer_steps", 0) > 0,
            f"Existing {mode} report is not a completed training run")
    if mode == "smoke":
        require(report["optimizer_steps"] == SMOKE_STEPS,
                "Existing smoke run did not complete the required 20 optimizer steps")
    require(math.isfinite(report.get("validation", {}).get("eval_loss", float("nan"))),
            f"Existing {mode} validation loss is not finite")
    preflight_valid(directory / "preflight.json", config)
    adapter = directory / "adapter"
    runtime = read(adapter / "runtime_manifest.json")
    require(runtime.get("config") == config and runtime.get("model") == config["model"]
            and runtime.get("model_revision") == config["model_revision"],
            f"Existing {mode} adapter does not belong to this configuration")
    for split in ("train", "validation"):
        require(runtime.get(f"{split}_sha256") == digest(config["data"][f"{split}_jsonl"]),
                f"Existing {mode} adapter dataset differs from this bank")
    adapter_config = read(adapter / "adapter_config.json")
    require(adapter_config.get("revision") == config["model_revision"],
            "Adapter base-model revision is not pinned correctly")
    weights = adapter / "adapter_model.safetensors"
    require(weights.is_file() and weights.stat().st_size > 0,
            f"Saved {mode} adapter weights are missing")
    require(Path(report.get("adapter_path", "")).resolve() == adapter.resolve(),
            f"Existing {mode} report names another adapter")
    return report


def reload_valid(path):
    report = read(path)
    require(report.get("status") == "passed" and bool(report.get("answer", "").strip())
            and report.get("ended_with_turn_token") is True,
            f"Adapter reload did not pass: {path}. The saved adapter is preserved; "
            "resolve this reload failure before starting another training trial.")
    return report


def record_stage(state, name, paths, state_path):
    from experiments.lecture_qa.common import write_json

    hashes = {str(path.resolve()): digest(path) for path in paths}
    previous = state["stages"].get(name)
    require(previous is None or previous["files"] == hashes,
            f"Recorded {name} artifacts changed; refusing to reuse them")
    state["stages"][name] = {"status": "completed", "files": hashes}
    write_json(state_path, state, replace=True)


def verify_recorded(state):
    for name, stage in state["stages"].items():
        for path, expected in stage["files"].items():
            require(Path(path).is_file() and digest(path) == expected,
                    f"Recorded {name} artifact changed or disappeared: {path}")


def ensure_index(binding, settings):
    from experiments.lecture_qa.bm25 import BM25Index, _stopwords, build_index

    path = Path(binding["index_path"])
    if path.exists():
        with BM25Index(path) as index:
            metadata = dict(index.metadata)
        expected = {
            "source_jsonl_sha256": digest(binding["retrieval_corpus"]),
            "partitions": ["train"], "k1": settings["k1"], "b": settings["b"],
            "stopwords": sorted(_stopwords(settings.get("stopwords", []))),
            "include_title": settings.get("include_title", True),
        }
        require(all(metadata.get(key) == value for key, value in expected.items()),
                "Existing BM25 index differs from this trial's retained training sources")
        return metadata
    return build_index(Path(binding["retrieval_corpus"]), path, partitions=["train"],
                       k1=settings["k1"], b=settings["b"],
                       stopwords=settings.get("stopwords", []),
                       include_title=settings.get("include_title", True))


PREFETCH = r'''
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
config = json.loads(Path(sys.argv[1]).read_text())
path = snapshot_download(repo_id=config["model"], revision=config["model_revision"],
                         cache_dir=sys.argv[2])
print("[h100-trial] pinned model cached at " + path, flush=True)
'''

EVALUATE = r'''
import sys
from experiments.lecture_qa.__main__ import experiment_config
from experiments.lecture_qa.common import write_json
from experiments.lecture_qa.evaluate import run_evaluation
report = run_evaluation(experiment_config(sys.argv[1]))
write_json(sys.argv[2], report, replace=True)
raise SystemExit(0 if report["complete"] else 1)
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--bank-report", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/lecture-qa-full-v1.json"))
    parser.add_argument("--trial-tag", default="threshold-076-v1")
    args = parser.parse_args(argv)
    require(sys.version_info[:2] == (3, 12), "Use the existing Python 3.12 H100 training venv")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.trial_tag),
            "trial-tag must contain only letters, digits, underscore, dot, or hyphen")
    from experiments.lecture_qa.__main__ import bind_data, experiment_config
    from experiments.lecture_qa.common import fingerprint, write_json
    from experiments.lecture_qa.train import check_recipe, read_config

    repo = args.repo.resolve()
    experiment = experiment_config(args.config)
    root = Path(experiment["output_dir"])
    bank, manifest = filtered_bank(root, args.bank_report.expanduser())
    trial = root / "h100-trials" / args.trial_tag
    trial.mkdir(parents=True, exist_ok=True)
    # One coordinator per experiment prevents concurrent model loads/duplicate training.
    lock = (trial.parent / ".gpu.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ValueError("Another H100 trial coordinator is active for this experiment") from error
    template = repo / "configs/lecture-qa-training-v1.json"
    experiment["h100_trial"] = {"version": VERSION, "tag": args.trial_tag}
    experiment["bm25"]["corpus_scope"] = "training_qa_sources"
    experiment["bm25"]["partitions"] = ["train"]
    experiment["evaluation"].update(qa_split="dev", arms=["base", "bm25", "qlora"])
    write_json(trial / "experiment-input.json", experiment)
    binding = bind_data(experiment, template, bank)
    write_json(trial / "binding.json", binding)
    config = read_config(binding["training_config"])
    identity_spec = {
        "version": VERSION, "tag": args.trial_tag, "bank_identity": manifest["identity"],
        "bank_manifest_sha256": digest(bank / "manifest.json"),
        "binding_identity": binding["identity"],
        "training_config_sha256": digest(binding["training_config"]),
        "training_implementation_sha256": digest(repo / "experiments/lecture_qa/train.py"),
        "model_snapshot_implementation_sha256": digest(repo / "experiments/lecture_qa/model_snapshot.py"),
        "evaluation_implementation_sha256": digest(repo / "experiments/lecture_qa/evaluate.py"),
    }
    state_path = trial / "trial-report.json"
    state = read(state_path) if state_path.exists() else {
        "identity": fingerprint(identity_spec), **identity_spec, "status": "running",
        "stages": {}, "binding": binding,
    }
    require(state["identity"] == fingerprint(identity_spec),
            "Existing trial belongs to different inputs/code; choose a new --trial-tag")
    verify_recorded(state)
    write_json(state_path, state, replace=True)
    progress("trial_started", bank_identity=manifest["identity"], output=str(trial))
    bound = read(binding["experiment_config"])
    index = ensure_index(binding, bound["bm25"])
    write_json(trial / "index.json", index)
    record_stage(state, "bind_and_index", [trial / "binding.json", trial / "index.json",
                 Path(binding["training_config"]), Path(binding["experiment_config"]),
                 Path(binding["index_path"])], state_path)
    if state.get("status") == "completed":
        require(set(state["stages"]) == COMPLETED_STAGES,
                "Completed trial ledger is missing required stage receipts")
        progress("trial_already_completed", report=str(state_path))
        return 0

    env = dict(os.environ)
    env["WV_QA_PYTHON"] = sys.executable
    from huggingface_hub import constants as hf_cache

    env.setdefault("HF_HOME", hf_cache.HF_HOME)
    env.setdefault("HF_HUB_CACHE", hf_cache.HF_HUB_CACHE)
    env["HF_HUB_CACHE"] = str(Path(env["HF_HUB_CACHE"]).expanduser().resolve())
    Path(env["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    state["gpu"] = h100_device(env)
    check_recipe()
    write_json(state_path, state, replace=True)
    output = Path(binding["training_output"])
    # Refuse an interrupted training directory before any model transfer/load.
    for mode in ("smoke", "train"):
        completed_training(output / mode, mode, config)
    progress("model_prefetch_started", model=config["model"], revision=config["model_revision"],
             cache=env["HF_HUB_CACHE"])
    online = {**env, "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
    subprocess.run([sys.executable, "-c", PREFETCH, binding["training_config"],
                    env["HF_HUB_CACHE"]], cwd=repo, env=online, check=True)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    def invoke(mode, *extra):
        progress("stage_started", stage=mode)
        subprocess.run(["bash", str(repo / "scripts/lecture_qa_runbook.sh"), mode,
                        "--config", binding["training_config"], *extra],
                       cwd=repo, env=env, check=True)

    preflight = output / "preflight.json"
    if not preflight.exists():
        invoke("inspect")
    preflight_valid(preflight, config)
    record_stage(state, "inspect", [preflight], state_path)
    for mode in ("smoke", "train"):
        directory = output / mode
        saved = completed_training(directory, mode, config)
        if saved is None:
            invoke(mode, *(["--max-steps", str(SMOKE_STEPS)] if mode == "smoke" else []))
            completed_training(directory, mode, config)
        else:
            progress("completed_training_reused", stage=mode, directory=str(directory))
        files = [directory / name for name in
                 ("config.json", "preflight.json", "training_report.json", "environment.json",
                  "adapter_placement.json", "requirements-observed.lock")]
        files.extend(path for path in sorted((directory / "adapter").rglob("*")) if path.is_file())
        record_stage(state, mode, files, state_path)
        reload_report = directory / "reload_report.json"
        if not reload_report.exists():
            invoke("reload", "--adapter", str(directory / "adapter"),
                   "--max-new-tokens", str(bound["evaluation"].get("max_new_tokens", 384)))
        reload_valid(reload_report)
        record_stage(state, f"{mode}_reload", [reload_report], state_path)

    evaluation_pointer = trial / "evaluation-report.json"
    if "dev_evaluation" not in state["stages"]:
        progress("stage_started", stage="dev_evaluation", arms=["base", "bm25", "qlora"])
        subprocess.run([sys.executable, "-c", EVALUATE, binding["experiment_config"],
                        str(evaluation_pointer)], cwd=repo, env=env, check=True)
        evaluation = read(evaluation_pointer)
        require(evaluation.get("complete") is True and evaluation.get("qa_split") == "dev",
                "Dev evaluation is incomplete; rerun this same trial to reuse saved predictions")
        evaluation_root = Path(evaluation["output"])
        record_stage(state, "dev_evaluation", [evaluation_pointer,
                     evaluation_root / "report.json", evaluation_root / "frozen-evaluation.json"],
                     state_path)
    state["status"] = "completed"
    state["training_report"] = str(output / "train/training_report.json")
    state["reload_report"] = str(output / "train/reload_report.json")
    state["evaluation_report"] = str(evaluation_pointer)
    write_json(state_path, state, replace=True)
    progress("trial_completed", report=str(state_path), **{
        key: state[key] for key in ("training_report", "reload_report", "evaluation_report")})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"[h100-trial] stopped: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
WV_H100_PYTHON
