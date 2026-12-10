#!/usr/bin/env bash
# Optional experiment; screened preparation uses project parser dependencies.
set -Eeuo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"
operation="${1:-help}"
if (($#)); then shift; fi
qa_python="${WV_QA_PYTHON:-python3}"

case "$operation" in
  help|-h|--help)
    cat <<'USAGE'
Lecture QA experiment runbook (details in docs/LECTURE_QA_RUNBOOK.md)
Five-source generation and review: docs/QA_GENERATION_SMOKE.md
Full training-bank construction: docs/QA_DATASET_RUNBOOK.md
Reviewed revision and relevance audit: docs/QA_RELEVANCE_RUNBOOK.md
First H100 training trial: docs/QA_H100_FIRST_TRIAL.md

CPU/data steps, in order:
  prepare --input SELECTED.jsonl [--config EXPERIMENT.json]
  prepare --stream-root STREAM --run-manifest RUN.json [--config EXPERIMENT.json]
  prepare-screened --screened-root SCREENED_ARCHIVE --config configs/lecture-qa-smoke-v1.json
  generate --max-requests 5 [--config EXPERIMENT.json]
  build --config configs/lecture-qa-full-v1.json [--max-batches N]
  generation-status --generation-report BUILD.json --config configs/lecture-qa-full-v1.json
  retry-failed --generation-report BUILD.json --error-code CODE --config configs/lecture-qa-full-v1.json
  generation-review --generation-dir GENERATION_DIR [--output HTML_DIR] [--config EXPERIMENT.json]
  generation-assess --packet-dir HTML_DIR --source-csv SOURCES.csv --qa-csv QA.csv --output SUMMARY.json
  review-ui --packet-dir HTML_DIR [--output REVIEW.html]
  review-import --packet-dir HTML_DIR --judgments REVIEW.json [--output IMPORT_DIR]
  review-findings --packet-dir HTML_DIR --review-import-report IMPORT.json
  revise-bank --config configs/lecture-qa-full-v1.json --bank-report BANK.json --packet-dir HTML_DIR --review-import-report IMPORT.json [--dry-run] [--orphan-policy error|exclude] [--exclude-unusable-sources] [--semantic-audit-report AUDIT.json --semantic-threshold 0.76 --semantic-policy both]
  relevance-audit --config configs/lecture-qa-full-v1.json --bank-report REVISED_BANK.json --screened-root HOST_ARCHIVE [--output HTML_DIR] [--max-examples 150] [--policy POLICY.json]
  semantic-audit --config configs/lecture-qa-full-v1.json --bank-report BANK.json --packet-dir HTML_DIR --review-import-report IMPORT.json [--cache-dir E5_CACHE] [--device cuda|cpu] [--output AUDIT_DIR]
  freeze --generation-dir GENERATION_DIR [--allow-partial] [--config EXPERIMENT.json]
  data-review --bank-report BANK.json [--output HTML_DIR] [--seed SAMPLE_SEED] --config configs/lecture-qa-full-v1.json
  bind --qa-bank BANK_DIR [--config EXPERIMENT.json]
  index --config BOUND_EXPERIMENT.json
  matrix --config BOUND_EXPERIMENT.json

Isolated H100 environment and qualification:
  setup-training                  installs into WV_TRAIN_VENV (explicit operation)
  h100-restart --bank-report SELECTED_BANK.json [--log-dir LOG_DIR]
                                  stops this experiment's old work and starts a fresh detached trial
  h100-trial --bank-report SELECTED_BANK.json [--trial-tag TAG]
                                  runs the selected first trial through dev comparison
  inspect --config BOUND_TRAINING.json
  smoke --config BOUND_TRAINING.json --max-steps 20
  reload --config BOUND_TRAINING.json --adapter SMOKE_ADAPTER_DIR
  diagnose-generation --config BOUND_TRAINING.json --adapter SMOKE_ADAPTER_DIR --output NEW_DIR [--dev-panel-policy POLICY.json] [--max-new-tokens 384]
                                  compares base and saved adapter without rerunning training
  train --config BOUND_TRAINING.json
  reload --config BOUND_TRAINING.json --adapter TRAIN_ADAPTER_DIR
  evaluate --config BOUND_EXPERIMENT.json --qa-split dev
  prepare-evaluation --run-dir EXPLORATORY_DIR_OR_latest [--max-questions 20]
                                  freezes manually accepted held-out dev QA and original-source BM25 on CPU
  review --review-csv SCORED.csv --review-key KEY.csv --output SUMMARY.json

Use dev to select settings. Run the frozen test comparison after settings are fixed.
WV_QA_PYTHON selects Python for all commands; activate the training venv or set it
to that venv's Python before inspect/smoke/train/reload/diagnose-generation/evaluate.
diagnose-generation writes a separate diagnostic report and preserves the saved
adapter and failed reload report. It does not qualify a model or advance training.
It records raw output tokens separately and parses the final-channel answer.
The optional dev-panel policy fixes held-out questions before generation and
keeps its explicitly identified out-of-scope control separate from that panel.
setup-training uses WV_TRAIN_PYTHON (default python3.12) to create its venv.
Generation calls the configured paid teacher; its default cap is five requests.
For the fixed five-passage smoke test, pass --config configs/lecture-qa-smoke-v1.json
to prepare, generate, and generation-review. This config pins five distinct
articles and at most one API submission per passage. Saved response IDs resume
by polling; an unacknowledged submission is reported rather than submitted again.
generation-review and generation-assess are local, CPU-only human-review tools.
They make no API calls and do not create or approve a training bank.
review-ui adds an interactive review.html to an existing packet. Browser drafts
save locally; Download review JSON saves a file on the browser's computer.
Copy that JSON to the A10 and use review-import to create reviewed CSVs and an
assessment in a separate directory. Original templates and frozen QA stay intact.
review-ui, review-import and review-findings do not take --config.
review-findings verifies an imported review and reports its train/dev findings.
revise-bank excludes reviewed edit/reject QA into a new immutable bank. It keeps
unreviewed QA; it does not correct answers or approve the full bank. Start with
--dry-run and inspect ready/blockers. The default orphan policy refuses a bank
whose remaining training passages no longer support a known-source dev/test row.
Blocked dry runs print their plan and exit 1; no bank is published.
Explicit --orphan-policy exclude removes those rows by source-ID metadata and
defines a revised evaluation cohort; compare all arms on that same new bank.
With --exclude-unusable-sources, revise-bank also excludes every QA referencing
an exact passage marked Unusable in verified current and prior review evidence.
It does not broaden that judgment to an entire article or to Needs context.
The dry run reports source exclusions and any conflicting human judgments.
To apply a chosen semantic cutoff, supply --semantic-audit-report and
--semantic-threshold together. The default --semantic-policy both requires the
QA and its source passage to meet the inclusive cutoff. Saved score artifacts
are verified against the exact parent bank and corpus; no embedding is rerun.
Human exclusions take precedence. Accepted human examples below the chosen
trial cutoff are reported separately, with their original judgments preserved.
The threshold applies to train/dev QA only; test rows can change only through
the explicitly selected known-source coverage policy. It does not score test QA.
These operations make no teacher calls and do not start training.
prepare-screened uses the existing WikiVector parser to extract five bounded
passages from the regex-screened articles. It needs the project CPU dependencies,
but no encoder, tokenizer cache, GPU, or API. Most other data/review steps use stdlib.
semantic-audit explicitly loads the pinned cached E5 encoder. It scores saved
train/dev excerpts and QAs against separate topical queries, with complete text
windows. Threshold diagnostics compare with saved human judgments; they never
filter the bank or approve unreviewed data. See QA_RELEVANCE_RUNBOOK.md for an
A10 GPU-container invocation that reuses the existing image and offline cache.
The full config prepares up to 3,000 passages, then build processes bounded
batches until complete, capped, only deferred responses remain, or an error stops
admission. An acknowledged queued/in-progress response that exceeds the local
polling deadline is deferred for this build invocation; a later build retrieves
the saved ID. Check complete and stop_reason even when the command exits zero.
teacher.progress_interval_seconds controls waiting messages (default 30 seconds).
See QA_DATASET_RUNBOOK.md for an eight-worker, 3,000-source work-group profile.
generation-status and
retry-failed are offline; retry-failed requires explicit terminal error codes
and preserves failed attempts before allowing a later explicit build to retry.
Review/freeze/status/retry also accept --generation-report instead of a directory.
Bind/data-review/revise-bank accept --bank-report instead of --qa-bank.
Review-findings/revise-bank accept --review-import DIR instead of --review-import-report.
data-review samples
only train/dev examples; use it for full-bank inspection without exposing test QA.
For a fresh audit after revision, use a different --seed and a new output name.
Different seeds can still select overlapping examples; report that overlap.
Matrix writes configurations and a manifest; it does not launch the grid.
USAGE
    ;;
  prepare|prepare-screened|generate|build|generation-status|retry-failed|generation-review|generation-assess|review-ui|review-import|review-findings|revise-bank|relevance-audit|semantic-audit|freeze|data-review|bind|index|matrix|evaluate)
    exec "$qa_python" -m experiments.lecture_qa "$operation" "$@"
    ;;
  h100-trial)
    exec bash "$repo_root/scripts/lecture_qa_h100_trial.sh" "$@"
    ;;
  h100-restart)
    exec bash "$repo_root/scripts/lecture_qa_h100_restart.sh" "$@"
    ;;
  inspect|smoke|train|reload)
    exec "$qa_python" -m experiments.lecture_qa.train --mode "$operation" "$@"
    ;;
  diagnose-generation)
    exec "$qa_python" -m experiments.lecture_qa.generation_diagnostics "$@"
    ;;
  prepare-evaluation)
    exec "$qa_python" -m experiments.lecture_qa.prepare_evaluation "$@"
    ;;
  review)
    exec "$qa_python" -m experiments.lecture_qa.review "$@"
    ;;
  setup-training)
    if (($#)); then printf 'setup-training takes no arguments; use WV_TRAIN_VENV.\n' >&2; exit 2; fi
    train_venv="${WV_TRAIN_VENV:-$HOME/.venvs/wikivector-gptoss}"
    train_python="${WV_TRAIN_PYTHON:-python3.12}"
    "$train_python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "The pinned training recipe requires Python 3.12")'
    "$train_python" -m venv "$train_venv"
    "$train_venv/bin/python" -m pip install --upgrade pip
    "$train_venv/bin/python" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
    "$train_venv/bin/python" -m pip install -r experiments/lecture_qa/requirements-training.txt
    "$train_venv/bin/python" -m pip check
    printf 'Use: export WV_QA_PYTHON=%q\n' "$train_venv/bin/python"
    ;;
  *) printf 'Unknown operation: %s. Run: bash scripts/lecture_qa_runbook.sh help\n' "$operation" >&2; exit 2 ;;
esac
