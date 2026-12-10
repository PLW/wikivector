# Compare the adapter with original-passage BM25

This workflow prepares a fixed set of **manually accepted, article-held-out
development questions** while the exploratory H100 training run is still in
progress. Preparation is CPU-only. It does not load a model, edit the training
configuration, rewrite the QA bank, or modify the running training directory.

## What is compared

| Arm | Model weights | Information available at inference |
|---|---|---|
| `base` | Pinned base, adapter disabled | Question and common instructions |
| `qlora` | Same base with the saved trained adapter | Same question and instructions |
| `bm25` | Same base, adapter disabled | Same question plus BM25-retrieved original passages |

All arms answer the same frozen question IDs with greedy decoding, the same
answer-token cap, and zero demonstrations. Reference answers and evidence quotes
are for grading; they are never inserted into a model prompt or indexed as QA.
BM25 queries use only the question. Its context contains actual passage text.

The retrieval index includes the original prepared source corpus, including the
held-out articles. This is an **open-book retrieval comparison**: the retrieval
arm can read material excluded from adapter gradient updates. It is useful for
comparing lecture-QA approaches, but is not a matched-source-knowledge test.
The preparation report names and hashes the exact corpus. Here “original” means
the prepared `corpus/corpus.jsonl` underlying this QA bank, not an unverified
larger upstream Wikipedia export.

## Accepted questions and split interpretation

Preparation verifies the revised bank's embedded manual review and portable
review ancestry. It selects only explicit effective `accept` decisions whose
question/reference records exactly match the current frozen bank. Unreviewed,
edited, rejected, and subsequently removed examples are not substitutes.

The primary cohort requires `qa_split=dev`, `eval_track=heldout_article`, and no
training question, article, or supporting-passage overlap. These questions may
have been used for teacher-forced validation loss. Describe the results as a
reviewed held-out **development** comparison, not an untouched final test.

The default cap is 20 accepted questions, selected deterministically before any
new predictions. If fewer qualify, all eligible questions are used and the count
is reported. No eligible accepted questions is an actionable preparation error;
the command never falls back to unreviewed examples.

## 1. Prepare now, while training continues

Use a separate checkout/worktree for this evaluation code while a training
launcher is active. Changing the code in that launcher's working directory can
change the evaluator it starts automatically after training.

In the evaluation checkout:

```bash
export WV_QA_PYTHON="$HOME/.venvs/wikivector-gptoss/bin/python"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

bash scripts/lecture_qa_runbook.sh prepare-evaluation \
  --run-dir latest \
  --max-questions 20 \
  --max-new-tokens 256 \
  --top-k 3
```

`latest` explicitly chooses the newest saved exploratory-launcher plan under
`~/wikivector-run-logs`. If several experiments are active, pass the exact
`exploratory-finetune.*` directory printed by the training launcher instead.
The command recovers the original experiment root from that launcher's saved
source configuration. It prints `experiment_config`, `selected_questions`, and
`planned_generations`; copy the exact printed configuration path for step 2.

The default output is `<run-directory>/accepted-evaluation`. Existing output is
never overwritten. To prepare another fixed configuration, provide a fresh
`--output` directory. This command does not require the adapter to exist yet.

For a run not created by the exploratory launcher, use explicit paths:

```bash
bash scripts/lecture_qa_runbook.sh prepare-evaluation \
  --config /absolute/path/to/bound/experiment.json \
  --training-config /absolute/path/to/actual/training.json \
  --original-root /absolute/path/to/lecture-qa-full-v1 \
  --output /absolute/path/to/new-accepted-evaluation
```

An optional `--corpus` must name the exact original prepared passage file whose
checksum is recorded in the selected bank. A different extraction requires a
separately defined source mapping and experiment.

### Optional: build BM25 on the A10 machine

BM25 runs on the CPU; it does not load a neural model or use either GPU. The
A10 host may have Python 3.10 while its existing WikiVector CPU container
supplies Python 3.12, matching the H100's Unicode tokenization metadata. Use
that container and the current checkout to build from the original prepared
corpus. Run the whole block so a failure stops before the success message:

```bash
mkdir -p "$HOME/wikivector-run-logs"
WV_BM25_DIR="$(mktemp -d "$HOME/wikivector-run-logs/bm25-original.XXXXXX")"
export WV_BM25_DIR

bash -euo pipefail <<'A10_BM25'
: "${WV_BM25_DIR:?BM25 output directory was not created}"
test -d "$WV_BM25_DIR"
cd "$HOME/dev/wikivector"
WV_BM25_CORPUS="$PWD/data/lecture-qa-full-v1/corpus/corpus.jsonl"
if [[ ! -r "$WV_BM25_CORPUS" ]]; then
  printf 'Corpus not readable: %s\n' "$WV_BM25_CORPUS" >&2
  exit 1
fi
printf 'Building BM25 index in: %s\n' "$WV_BM25_DIR"

bash scripts/compose.sh a10 run --rm --no-deps --pull never -T \
  --user "$(id -u):$(id -g)" \
  --volume "$PWD:/work:ro" \
  --volume "$WV_BM25_CORPUS:/input/corpus.jsonl:ro" \
  --volume "$WV_BM25_DIR:/output" \
  --workdir /work \
  -e PYTHONPATH=/work/src:/work \
  tool python -m experiments.lecture_qa.bm25 build \
    --corpus /input/corpus.jsonl \
    --output /output/original-passages.sqlite \
    --partitions train dev test \
    --k1 1.2 --b 0.75 \
  > "$WV_BM25_DIR/index-report.json" </dev/null

test -s "$WV_BM25_DIR/original-passages.sqlite"
printf 'Completed index: %s\n' "$WV_BM25_DIR/original-passages.sqlite"
cat "$WV_BM25_DIR/index-report.json"
A10_BM25
```

`WV_BM25_DIR` is assigned in the calling shell and exported to the child, so
`cat "$WV_BM25_DIR/index-report.json"` afterward inspects the new attempt.
The Compose command's stdin is explicitly closed: `-T` disables a terminal,
but by itself does not prevent Compose from consuming the remaining heredoc.
If an earlier invocation used a child-local output variable, inspect existing
attempts before rebuilding:

```bash
WV_BM25_DIR="$(ls -dt "$HOME/wikivector-run-logs"/bm25-original.*/ | head -n 1)"
printf 'Inspecting latest attempt: %s\n' "$WV_BM25_DIR"
ls -lh "$WV_BM25_DIR"
cat "$WV_BM25_DIR/index-report.json"
```

Change `WV_BM25_CORPUS` if the corpus lives elsewhere. This uses the installed
image without a rebuild or pull; the ordinary host `python3` is sufficient for
the Compose wrapper. The BM25 module exists on the original `main` already.
Copy the completed SQLite file to a fresh path on the H100, then supply it
during preparation:

```bash
bash scripts/lecture_qa_runbook.sh prepare-evaluation \
  --run-dir latest \
  --prebuilt-index /absolute/path/to/copied/original-passages.sqlite
```

Preparation checks the index's original-corpus checksum, source partitions,
tokenizer metadata and BM25 parameters, then copies it into the new evaluation
directory and verifies the transfer hash. The prepared corpus itself must still
be available on the H100 for manual-review provenance checks. The default recipe
uses titles, no stopwords, `k1=1.2`, and `b=0.75`; match any deliberate recipe
changes when building the external index.

The 120B model's answer generation stays on the H100. Retrieving a few dozen
queries from the transferred index is CPU work in the evaluation process.

Preparation writes:

| Artifact | Purpose |
|---|---|
| `accepted-cohort.json` | Frozen IDs, manual acceptance evidence and input hashes |
| `case-plan.jsonl` | Selected question/reference records for inspection |
| `original-passages.sqlite` | Separate BM25 index over original source passages |
| `index-report.json` | Index scope, parameters, counts and corpus hash |
| `experiment.json` | Evaluation-only configuration pointing at the actual trained adapter |
| `preparation-report.json` | Counts, paths and interpretation of the comparison |

## 2. Run after the current launcher finishes

Wait for both training and the launcher's automatic small comparison to finish,
so two model processes do not compete for the H100. Set this variable to the
exact `experiment_config` printed in step 1:

```bash
WV_ACCEPTED_EVAL_CONFIG=/absolute/path/printed/by/preparation/experiment.json
export CUDA_VISIBLE_DEVICES=0

bash scripts/lecture_qa_runbook.sh evaluate \
  --config "$WV_ACCEPTED_EVAL_CONFIG"
```

At the default cap this runs at most 60 answers (20 questions times three arms).
The existing evaluator saves each prediction and can resume using the same
configuration. It revalidates acceptance, input hashes, and model/data binding
before loading a model. It preserves failed, empty, repetitive, malformed, and
budget-limited outcomes in the results. A completed command is not a quality
endorsement.

The new profile uses the existing Harmony parser to score only assistant-final
answer text. Protocol flags remain visible; raw tokens and non-final channels
are saved in separate trace files. Training serialization and the shared
generation helper are unchanged.

## 3. Grade the answers and compare methods

The output `report.json` names the blinded `review_csv` and separate `review_key`.
The review CSV covers every selected question and every completed arm, with the
reference answer and source evidence beside each generated answer. Keep the arm
key away from the reviewer until scores have been entered. The existing 0–4
rubric scores correctness, grounding, and usefulness separately.

```bash
bash scripts/lecture_qa_runbook.sh review \
  --review-csv /absolute/path/to/scored-review.csv \
  --review-key /absolute/path/to/review-key.csv \
  --output /absolute/path/to/human-comparison.json
```

Report paired correctness/usefulness differences on the same questions as the
main quality evidence. Report termination, repetition, empty answers, protocol
anomalies, and latency alongside those scores. Exact match and token F1 are
secondary lexical diagnostics: a valid paraphrase need not match the reference.
For BM25 also inspect support availability, hit@k/MRR, and whether supporting
passages survived context packing. Missing source evidence, retrieval misses,
and incorrect answers given good evidence are different failure modes.

For a small cohort, show the question-by-question results and the actual number
of questions/articles. Do not delete questions after seeing model outputs or
generalize the cohort scores to the entire Wikipedia bank.
