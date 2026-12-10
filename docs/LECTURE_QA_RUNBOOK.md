# Grounded QA, GPT-OSS QLoRA, and BM25 comparison

This optional experiment starts from **frozen selected-passage exports**. It can
use a committed subset while the 19-shard extraction continues. It does not
change the extraction environment or the 40 independent selection queries.

The first result should answer: **for our modern-AI lecture questions, what does
adaptation add, what does retrieval add, and what does each cost?** A low training
loss is a runtime diagnostic, not the answer to that question.

Entry point:

```bash
bash scripts/lecture_qa_runbook.sh help
```

After the five-source generation smoke has passed review, use
[QA_DATASET_RUNBOOK.md](QA_DATASET_RUNBOOK.md) to build the first full training
bank from the screened archive. It provides the 3,000-passage configuration,
resumable batches, measured usage and cost reporting, and a train/dev review
sample that leaves final test answers out of routine inspection.

## 1. Freeze the experimental design

The three main arms use the same pinned base checkpoint, tokenizer, final-answer
prompt convention, answer-token limit, and deterministic decoding:

| Arm | Weights | Evidence available at inference |
|---|---|---|
| `base` | Frozen quantized GPT-OSS base | Question, plus the configured training-QA demonstrations |
| `bm25` | Same base | Same demonstrations, plus BM25 passage excerpts |
| `qlora` | Base plus trained adapter | Same demonstrations, without retrieved excerpts |
| `qlora_bm25` | Base plus adapter; optional | Same demonstrations and BM25 excerpts |

`few_shot_count` counts **worked question-answer demonstrations** in the prompt.
`top_k` counts **retrieved passages**. They are independent settings. When an
experiment uses two demonstrations, its closed-book control also gets two; the
demonstrations are chosen deterministically from training QA and exclude the
current question's article and source passage. No current reference answer is
used to form a retrieval query or model prompt.

The default retrieval corpus contains only the source passages underlying
training QA (`bm25.corpus_scope=training_qa_sources`). This matches source
material, not exact fact exposure: SFT sees derived QA; RAG can see the entire
passage. `all_train_articles` is a configurable broader practical comparison and
must be reported as such.

### Development and test questions

Articles, including all their revisions and overlapping passages, are assigned
to train/dev/test by a deterministic document hash, with default fractions
80/10/10. Exact normalized passage-text duplicates are removed across articles.
Generated questions are deduplicated globally after normalization.

For train-source articles, question hashes assign 70% to training, 10% to dev,
and 20% to test. These dev/test questions qualify for the `known_source` track
only if their source passage also supports an actual training QA example.
Questions from dev/test articles form the separate `heldout_article` track.

The bank's `validation.jsonl` contains only article-dev questions, so Trainer
validation is article-disjoint. `dev.jsonl` contains both evaluation tracks.
Use **dev for every architecture, rank, prompt, and retrieval decision**; use
test after those decisions are fixed. The matrix defaults to dev. Do not choose
a winner from the final test and report that same test as an unbiased estimate.

The held-out-article track's source articles are absent from the controlled
retrieval index too. It measures transfer under that restriction. A later
experiment may let RAG index new articles unavailable during training; label that
as a knowledge-access experiment. The runner separates known-support absence
from a retrieval miss. Neither track proves the base model never saw Wikipedia
during its original pretraining.

## 2. Configuration inventory

Templates are checked in:

- `configs/lecture-qa-experiment-v1.json`: source sample, GPT-6 Pro teacher,
  QA split, BM25 corpus and retrieval controls, evaluation budget.
- `configs/lecture-qa-training-v1.json`: model revision, stored quantization,
  sequence length, adapter placement/rank/alpha, optimizer and training budget.
- `configs/lecture-qa-matrix-v1.json`: bounded comparisons to expand into
  individual configurations.

| Dimension | First configuration | How to interpret it |
|---|---|---|
| Base model | Pinned `unsloth/gpt-oss-120b-unsloth-bnb-4bit` commit | Same checkpoint for all arms within a quantization profile |
| Quantization | Stored BitsAndBytes NF4; BF16 computation | Assert the checkpoint metadata; a flag cannot requantize stored weights |
| Attention placement | `q_proj`, `k_proj`, `v_proj`, `o_proj` | All matching attention layers |
| Expert placement | Optional fused `gate_up_proj`, `down_proj` in last four layers | Runtime resolves physical expert-module paths and checks every target group |
| Rank | 8 and 16 in the initial matrix | Report actual matrices and total trainable parameters, not rank alone |
| LoRA scale | `alpha/r = 2` | Hold the scaling ratio fixed during the first rank comparison |
| Training | One epoch, microbatch 1, accumulation 8, learning rate 1e-4 | Starting hypothesis; use measured token throughput to budget the run |
| Sequence length | 2,048 | Full examples only; overlength examples are dropped and counted |
| Retrieval | BM25 `k1=1.2`, `b=0.75`; `top_k` 1/3/5 | Lexical search; no implicit stemming or stopword removal |
| Demonstrations | 0 or 2 | Matched across arms; no silent removal to fit a prompt |
| Context | Up to 1,400 context tokens and 12,000 characters; at most two passages per article | The actual model tokenizer also enforces the full prompt plus answer budget |
| Answer | Up to 384 new tokens, greedy decoding | Report truncation/termination along with quality |

For an adapted weight with dimensions `d_out × d_in`, LoRA uses
`A: r × d_in` and `B: d_out × r`, giving `r(d_in + d_out)` trainable parameters
before any bias. GPT-OSS expert gate/up projections are fused in the pinned
linearized implementation. The runtime reports the **observed** shape, layer,
expert, and parameter count in `adapter_placement.json` before optimization.
Enabling every expert layer can greatly increase adapter and optimizer memory;
`expert_last_n_layers: null` explicitly requests all layers.

NF4 is the only active quantization profile initially. The disabled FP4 entry
needs a compatible checkpoint and immutable revision whose stored metadata says
FP4. Native GPT-OSS MXFP4 is a different format. Comparing BF16 or 8-bit base
weights on a single 80-GB GPU is outside this recipe. A meaningful quantization
comparison also needs matched base/BM25 controls for each profile.

The initial matrix contains four adapters (two placements × two ranks) and 16
dev evaluation configurations: two base controls, six base+BM25 configurations,
and eight adapter-only configurations. Optional adapter+BM25 adds 24, for 40
total. Explicit caps prevent an unnoticed large expansion. The output's token
budgets are planning assumptions, not measured runtimes or prices.

## 3. Prepare a frozen source sample on the A10

Run from the updated repository. CPU preparation, QA generation, and BM25 use
only the Python standard library; they need no training packages.

```bash
git fetch origin
git switch main
git pull --ff-only origin main

# Edit this template's output_dir if desired. Its default is ignored by Git:
# <repository>/data/lecture-qa-v1. Relative paths use the config directory.
export WV_QA_CONFIG="$PWD/configs/lecture-qa-experiment-v1.json"

# Use a real returned artifact reference, translated to its HOST path.
export WV_SELECTED_EXPORT=/absolute/host/path/to/selected-passages.jsonl
bash scripts/lecture_qa_runbook.sh prepare \
  --config "$WV_QA_CONFIG" --input "$WV_SELECTED_EXPORT"
```

Repeat `--input` for explicit nonoverlapping archive-prefix and stream-tail
exports if both belong in this experiment. For a selected-stream run, an
alternative is:

```bash
bash scripts/lecture_qa_runbook.sh prepare --config "$WV_QA_CONFIG" \
  --stream-root /absolute/host/path/to/selected-streams/CONFIGURATION_ID \
  --run-manifest runs/RUN_ID.json
```

The resolver follows that one run's checked shard snapshot references. Do not
glob every `snapshots/*/selected-passages.jsonl`: older snapshots contain earlier
prefixes of the same stream. Inspect the extraction manifest's failures,
coverage, and archive-prefix scope; freezing a partial campaign does not make it
a complete Wikipedia sample.

Preparation scans the explicitly chosen inputs, uses SQLite for bounded-memory
deduplication, samples by stable hash, caps passages per article, and writes
`corpus/corpus.jsonl` plus a manifest with source and output hashes. The default
limit is 20,000 passages and eight per article. A different source or sampling
policy requires a different experiment output directory.

## 4. Generate a small GPT-6 Pro pilot, inspect it, then expand

For the **fixed five-source generation smoke test**, follow
[QA_GENERATION_SMOKE.md](QA_GENERATION_SMOKE.md). That workflow accepts the
regex-screened article archive, extracts one canonical passage per article,
pins exactly five sources across restarts, and builds an HTML/CSV review packet
before any training-bank filtering. Use its separate
`configs/lecture-qa-smoke-v1.json`; the larger experiment configuration below
intentionally advances to additional sources when rerun.

The configured API request is `model=gpt-6-astra` with
`reasoning={"mode":"pro","effort":"high"}` through the Responses API. Model,
effort, concurrency, token budget, and request caps remain configurable. Pro
execution can use substantial reasoning tokens; review returned usage and
latency before raising the cap. A request-count limit is not a dollar budget.

Set `OPENAI_API_KEY` in your environment using your normal credential procedure.
Do not put it in the JSON configuration or commit it.

```bash
bash scripts/lecture_qa_runbook.sh generate --config "$WV_QA_CONFIG" \
  --max-requests 5 > /tmp/lecture-qa-pilot.json
cat /tmp/lecture-qa-pilot.json
```

The report's `output` is the exact generation directory. Inspect its
`responses/*.json`: each proposed example has a standalone question, answer,
and source quotes. Check question usefulness, factual correctness, answer
entailment, ambiguity, and diversity. Quote membership is checked mechanically;
it does **not** prove that the answer follows from the source. The teacher may
return fewer than three examples or none for a weak passage.

Once the pilot looks useful, process another bounded batch:

```bash
bash scripts/lecture_qa_runbook.sh generate --config "$WV_QA_CONFIG" \
  --max-requests 100 > /tmp/lecture-qa-progress.json
cat /tmp/lecture-qa-progress.json
```

Repeat as needed. Successful responses are reused. Background response IDs are
saved and polled on resume; a lost acknowledgement to the initial POST can still
cause a repeated paid request. Automatic HTTP retries default to zero. The
configuration limits the bank to 1,500 passages, not the entire 20,000-passage
sample. Availability, actual cost, and completion time need measurement on your
API account; no teacher calls are performed by merely checking out this code.

Freeze the exact responses you will use:

```bash
export WV_QA_GENERATION=/absolute/path/printed/in/generation/report
bash scripts/lecture_qa_runbook.sh freeze --config "$WV_QA_CONFIG" \
  --generation-dir "$WV_QA_GENERATION" > /tmp/lecture-qa-bank.json
cat /tmp/lecture-qa-bank.json
```

Use `--allow-partial` only when deliberately freezing the responses available
so far. The manifest records that choice and rejected example counts. The bank
contains `train.jsonl`, `validation.jsonl`, `dev.jsonl`, `test.jsonl`, `all.jsonl`,
and `rejected.jsonl`. Inspect the split and track counts; a five-request pilot
is generally insufficient for training and evaluation. Keep the final test
answers away from hyperparameter decisions.

## 5. Move the frozen data to the H100 and bind paths there

Copy the experiment's `corpus/`, chosen `qa-banks/BANK_ID/`, and provenance
manifests to the H100. Keep the generation responses for audit. Use your normal
file-transfer or shared-filesystem procedure. The H100 needs a repository
checkout at the same code revision and a configuration whose `output_dir`
points at its local copy. Re-run `bind` there: generated absolute paths from a
different host should not be reused accidentally.

```bash
export WV_QA_CONFIG="$PWD/configs/lecture-qa-experiment-v1.json"
export WV_QA_BANK=/absolute/H100/path/to/qa-banks/BANK_ID

bash scripts/lecture_qa_runbook.sh bind --config "$WV_QA_CONFIG" \
  --qa-bank "$WV_QA_BANK" > /tmp/lecture-qa-binding.json
cat /tmp/lecture-qa-binding.json

export WV_QA_BOUND_CONFIG="$(python3 -c \
  'import json; print(json.load(open("/tmp/lecture-qa-binding.json"))["experiment_config"])')"
export WV_TRAIN_CONFIG="$(python3 -c \
  'import json; print(json.load(open("/tmp/lecture-qa-binding.json"))["training_config"])')"
export WV_TRAIN_OUTPUT="$(python3 -c \
  'import json; print(json.load(open("/tmp/lecture-qa-binding.json"))["training_output"])')"

bash scripts/lecture_qa_runbook.sh index --config "$WV_QA_BOUND_CONFIG"
bash scripts/lecture_qa_runbook.sh matrix --config "$WV_QA_BOUND_CONFIG" \
  > /tmp/lecture-qa-matrix.json
```

Binding checks hashes, selects the controlled retrieval source pool, and writes
new bound configurations. It leaves the checked-in templates intact. Matrix
expansion writes per-trial configs and a manifest; it launches no GPU jobs.

## 6. Qualify the H100 training environment

**Status:** this is a source-checked qualification candidate, not a claim that
the 120B model has been trained or tested on your H100. Unsloth documents a
120B four-bit path around 65 GB VRAM; actual memory depends on sequence length,
adapter targets, batch size, kernels, and environment. Forward/backward,
adapter save, and a separate reload must succeed before the long run.

The requirements pin the Transformers-v4-era linearized expert recipe and
immutable Unsloth/Zoo/Triton-kernel commits. Use the separate venv below; do not
install these packages into the extraction container or its environment.

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
export WV_TRAIN_PYTHON=python3.12
export WV_TRAIN_VENV="$HOME/.venvs/wikivector-gptoss"
bash scripts/lecture_qa_runbook.sh setup-training
export WV_QA_PYTHON="$WV_TRAIN_VENV/bin/python"

# Cache the pinned tokenizer/config for the CPU inspection.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$WV_QA_PYTHON" - "$WV_TRAIN_CONFIG" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

config = json.loads(Path(sys.argv[1]).read_text())
print(snapshot_download(repo_id=config['model'], revision=config['model_revision'],
                        allow_patterns=['*.json', '*.jinja', '*.tiktoken']))
PY
bash scripts/lecture_qa_runbook.sh inspect --config "$WV_TRAIN_CONFIG"

# Cache the complete pinned checkpoint before GPU stages; reuse existing files.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$WV_QA_PYTHON" - "$WV_TRAIN_CONFIG" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

config = json.loads(Path(sys.argv[1]).read_text())
print(snapshot_download(repo_id=config['model'], revision=config['model_revision']))
PY
bash scripts/lecture_qa_runbook.sh smoke --config "$WV_TRAIN_CONFIG" --max-steps 20
bash scripts/lecture_qa_runbook.sh reload --config "$WV_TRAIN_CONFIG" \
  --adapter "$WV_TRAIN_OUTPUT/smoke/adapter"
```

`inspect` reads the cached pinned tokenizer/config without loading model weights. It
measures actual token lengths, checks article separation and answer-only loss
masks, and reports whole-example dropping. `smoke` loads the model and exercises
long real examples. It verifies frozen base weights, matched adapter groups,
finite loss, and nonzero LoRA gradients; it records trainable matrix shapes,
observed input/supervised tokens per second, and CUDA memory peaks. `reload`
uses a new process and requires a nonempty response with native Harmony turn
termination. A failed qualification is a concrete integration task; do not
infer that success importing packages proves the recipe works.

Inspection, training, reload, and evaluation resolve the configured immutable
revision to its local Hugging Face snapshot and use `local_files_only=True`.
The GPU stages also verify that the checkpoint's required weight shards are
present before importing the training stack. Keep the same `HF_HOME` and
`HF_HUB_CACHE` settings for prefetch and execution. The
[first-trial coordinator](QA_H100_FIRST_TRIAL.md) performs the complete prefetch
and these stages automatically.

The pinned GPT-OSS recipe uses Unsloth's public `FastModel` API throughout.
Training loads defer generation mode, attach the LoRA adapters, then enable
native GPT-OSS training mode. Loss-only validation uses the Trainer's ordinary
evaluation mode; independent adapter reload uses native inference mode. This
keeps PEFT attribute forwarding, gradient checkpointing, and logits policy
consistent across the training and generation paths.

The runtime uses the model's native Harmony template with a fixed template
date and an explicit final-answer channel. It trains only the assistant answer
and native termination token, without invented reasoning traces. No example is
silently truncated. If too many exceed 2,048 tokens, fix the dataset or increase
the limit and requalify memory; the default allowed drop fraction is 10%.

Generation in this first comparison starts directly in the final-answer
channel. It does not benchmark the model's unrestricted analysis-channel
reasoning. Keep that convention fixed across arms; a later reasoning-enabled
comparison needs its own prompt and generation budget.

After success, retain `environment.json`, `requirements-observed.lock`, model
revision, NVIDIA driver output, and the smoke/reload reports. If a trial needs
different memory settings, give it a distinct output directory. Existing run
directories are not overwritten.

## 7. Train the first adapter, then decide how much of the grid fits

```bash
bash scripts/lecture_qa_runbook.sh train --config "$WV_TRAIN_CONFIG"
bash scripts/lecture_qa_runbook.sh reload --config "$WV_TRAIN_CONFIG" \
  --adapter "$WV_TRAIN_OUTPUT/train/adapter"

bash scripts/lecture_qa_runbook.sh evaluate --config "$WV_QA_BOUND_CONFIG" \
  --qa-split dev
```

The default first adapter is attention-only, rank 16. Use measured token
throughput and peak memory to budget additional trials. The four generated
training configurations under the matrix output can be passed to the same
inspect/smoke/train/reload commands; each has its own output directory. Run one
120B process at a time on the H100. Each architecture needs a smoke check,
especially when expert adapters are enabled.

The matrix's `evaluation-configs/*.json` run one variant each. Feed each exact
file to `evaluate --config FILE`; they already select dev. Choose settings from
the quality/cost results, then create one final bound evaluation config with
the chosen training config, adapter, retrieval settings and demonstration count.
For its paired comparison, use `arms=["base","bm25","qlora"]`, adding
`"qlora_bm25"` if desired. Include the unadapted control for each quantization
profile you actually qualify.

For a BM25/base baseline before an adapter exists:

```bash
bash scripts/lecture_qa_runbook.sh evaluate --config "$WV_QA_BOUND_CONFIG" \
  --qa-split dev --arms base bm25
```

After fixing the final configuration:

```bash
bash scripts/lecture_qa_runbook.sh evaluate --config "$WV_QA_BOUND_CONFIG" \
  --qa-split test
```

Predictions resume from their immutable configuration/data/model identity.
Failures are reported separately and can be retried; partial results do not
silently become a complete comparison. Timing excludes model download/loading.
Report cold-start cost separately if it matters to deployment.

## 8. Score useful answers, not just matching strings

The evaluation directory records the frozen question IDs, model and adapter
hashes, index hash, effective settings, predictions, retrieval context, token
counts, timings, and per-track summaries. Automatic metrics include:

- Known-source support hit at `k` and reciprocal rank, conditional on the known
  support passage being present in the index. This is not exhaustive relevance
  recall: another passage may also answer the question.
- Whether that known source passage was actually included in the prompt after
  context limits; document caps and token limits can make this differ from hit@k.
- Lexical exact match and token F1, as secondary proxies. These can penalize
  correct paraphrases and reward superficially overlapping wrong answers.
- Token counts, latency, missing answers, and generation termination/capping.

For the primary quality result, fill the exported blinded `review-*.csv` using
the adjacent rubric. Score correctness, grounding in source material, and
usefulness for lecture QA independently from 0 to 4. Do not give the grader the
`review-key-*.csv` arm mapping. The reference answers are teacher proposals;
check the source when judging them. Default review sampling is 20 questions per
track, with all requested arms for each question; increase this when time allows.

Run the review summarizer on the scored CSV and its exact mapping:

```bash
"$WV_QA_PYTHON" -m experiments.lecture_qa.review \
  --review-csv /absolute/path/to/review-SUFFIX.csv \
  --review-key /absolute/path/to/review-key-SUFFIX.csv \
  --output /absolute/path/to/human-review-summary.json
```

It verifies the mapping against the evaluation report and reports missing scores,
per-track means, and paired method differences. Confidence intervals resample
articles, keeping related questions together; small article counts still mean
large uncertainty. A fraction of answers graded 4/4 is not an independently
established accuracy rate.

This first bank is a **passage-derived QA proxy**. It is useful for testing the
pipeline and comparing settings on our selected material. An independent gold
test should come from instructor-authored lecture questions, with rubric-based
answers checked by a knowledgeable reviewer and frozen before tuning. Include
explanation, misconception correction, comparison, and insufficient-evidence
questions. Wikipedia QA and exact source quotes do not by themselves establish
that gold standard.

## 9. Deadline priorities

First obtain a reviewed QA subset, one qualified attention-only adapter, and a
paired base/BM25/QLoRA result. Then use remaining time for the four-trial dev
sweep and the optional combined arm. Freeze the final settings before scoring
the locked test. Archive the complete config/data/model/environment identities,
raw predictions, human scores and uncertainty, including failures and coverage
limits. The larger sweep is configurable; completing every cell is not a
prerequisite for an honest first Thursday comparison.

## Primary references

- [Unsloth GPT-OSS fine-tuning tutorial](https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune/tutorial-how-to-fine-tune-gpt-oss)
- [Unsloth 120B training notebook](https://github.com/unslothai/notebooks/blob/main/python_scripts/gpt-oss-%28120B%29_A100-Fine-tuning.py)
- [Pinned model revision](https://huggingface.co/unsloth/gpt-oss-120b-unsloth-bnb-4bit/commit/13234b7e8100cf5513ef743648c325d85facdd8c)
- [Pinned fused expert implementation](https://github.com/unslothai/unsloth-zoo/blob/2a80d543b9e22f68e051e32029c8a47005102895/unsloth_zoo/temporary_patches/gpt_oss.py)
- [OpenAI reasoning mode and effort](https://developers.openai.com/api/docs/guides/reasoning)
- [OpenAI background responses](https://developers.openai.com/api/docs/guides/background)
- [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Lucene BM25 reference](https://lucene.apache.org/core/10_5_2/core/org/apache/lucene/search/similarities/BM25Similarity.html)
