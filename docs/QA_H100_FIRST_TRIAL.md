# First H100 trial from the 0.76 filtered bank

This run uses the authorized **0.76 threshold on both passage and QA scores**,
with the verified source exclusions, then trains the existing attention-only
QLoRA recipe. The coordinator runs model download, tokenization inspection,
20 optimizer steps of smoke training, an independent adapter reload, full
one-epoch training, another reload, and the development-set comparison in order.
Successful smoke and reload checks advance directly to full training.

The model is `unsloth/gpt-oss-120b-unsloth-bnb-4bit`, revision
`13234b7e8100cf5513ef743648c325d85facdd8c`, using BitsAndBytes NF4 weights and BF16
compute. The checked-in template uses rank 16, alpha 32, attention projections
`q_proj/k_proj/v_proj/o_proj`, sequence length 2,048, microbatch 1, accumulation
8, learning rate `1e-4`, and one epoch. The smoke test measures whether this
recipe executes on the H100; a completed download alone does not establish
training fit.

## 1. Finish the selected bank on the A10

Use the semantic-selection command in [QA_RELEVANCE_RUNBOOK.md](QA_RELEVANCE_RUNBOOK.md)
to publish the selected bank and save its report as:

```text
$HOME/lecture-qa-full-threshold-076-bank.json
```

The report must describe a published, ready revision with both
`semantic_filtering_applied` and `source_filtering_applied` true. Its policy must
record threshold `0.76`, channels `both`, and orphan policy `exclude`. The H100
launcher checks these fields, the revision identity, and the report checksum
before downloading or loading model weights.

## 2. Transfer the corpus, selected bank, and report

Run this block **on the A10** (`ubuntu@170.9.58.220`). It uses the existing SSH
connection to the H100 (`ubuntu@209.20.158.137`). Both hosts use the checkout at
`$HOME/dev/wikivector`.

```bash
bash -euo pipefail <<'A10_TRANSFER'
cd "$HOME/dev/wikivector"
export WV_H100=ubuntu@209.20.158.137

printf '[1/5] Reading the selected-bank report\n'
WV_BANK_ID="$(python3 - <<'PY'
import json
import re
from pathlib import Path

report = json.loads((Path.home() / 'lecture-qa-full-threshold-076-bank.json').read_text())
identifier = report['identity']
assert re.fullmatch(r'[0-9a-f]{64}', identifier), 'Invalid bank identity'
assert report['published'] and report['ready'] and not report['blockers']
assert report['semantic_filtering_applied'] and report['source_filtering_applied']
selection = report['policy']['semantic_selection']
assert selection['threshold'] == 0.76 and selection['channels'] == 'both'
assert (Path('data/lecture-qa-full-v1/qa-banks') / identifier / 'manifest.json').is_file()
print(identifier)
PY
)"
export WV_BANK_ID
printf 'Selected bank: %s\n' "$WV_BANK_ID"

printf '[2/5] Preparing the destination on %s\n' "$WV_H100"
ssh -n "$WV_H100" 'mkdir -p "$HOME/dev/wikivector/data/lecture-qa-full-v1/qa-banks"'

printf '[3/5] Transferring the prepared corpus\n'
rsync -a --info=progress2 \
  "$PWD/data/lecture-qa-full-v1/corpus/" \
  "$WV_H100:/home/ubuntu/dev/wikivector/data/lecture-qa-full-v1/corpus/"

printf '[4/5] Transferring the selected QA bank\n'
rsync -a --info=progress2 \
  "$PWD/data/lecture-qa-full-v1/qa-banks/$WV_BANK_ID/" \
  "$WV_H100:/home/ubuntu/dev/wikivector/data/lecture-qa-full-v1/qa-banks/$WV_BANK_ID/"

printf '[5/5] Transferring the bank report\n'
rsync -a "$HOME/lecture-qa-full-threshold-076-bank.json" \
  "$WV_H100:/home/ubuntu/lecture-qa-full-threshold-076-bank.json"
printf 'Transfer complete: all three rsync commands succeeded.\n'
A10_TRANSFER
```

The Python output is captured into `WV_BANK_ID`; the following `printf` displays
it. Keep `-n` on the standalone SSH command: it prevents SSH from consuming the
remaining here-document before Bash reaches the transfer commands. Do not add
`-n` to rsync's SSH transport, which needs its own standard input for the rsync
protocol. The stage messages and final completion line are printed even when
rsync has no changed files to transfer.

Use your existing Lambda SSH configuration or a dedicated transfer key whose
public key is authorized on the H100. The GitHub key is for repository access;
it does not need to be copied. If the A10 cannot connect directly to the H100,
use the same three rsync transfers in two legs through the workstation that
already connects to both instances. The source directories on the A10 remain
in place. The Wikipedia shards, screened archive and teacher jobs are not
inputs to this training run.

The launcher resolves the bank under the H100's local experiment directory
using its identity. It verifies the transferred `revision.json` against the
saved report; it does not follow the A10 absolute `output` path in that report.

## 3. Start or cleanly restart the trial on the H100

Run this block **on the H100**. It starts a fresh trial, including when an earlier
attempt was interrupted. Use the already installed training environment.
The GPU check rejects an A10 or a device substantially smaller than an H100
80 GB before the model download. It does not require an exact 80 GiB reading.

```bash
cd "$HOME/dev/wikivector"
git pull --ff-only origin main

export WV_QA_PYTHON="$HOME/.venvs/wikivector-gptoss/bin/python"
export CUDA_VISIBLE_DEVICES=0

if bash scripts/lecture_qa_runbook.sh h100-restart \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-threshold-076-bank.json"
then
  tail -n 30 -F "$HOME/wikivector-run-logs/h100-trial.latest.log"
fi
```

The restart command checks the selected bank, stops matching old coordinator
and worker processes, and starts a detached trial with a new tag, training
output directory, and log. It also identifies a model download left running
after its coordinator exited. Process matching is limited to this checkout,
experiment, and selected bank. Existing partial training is not resumed.

The command prints the new PID, tag, log path, and monitor command. The stable
`h100-trial.latest.log` link points to the new log, so old error lines do not
appear as current failures. `Ctrl-C` exits `tail`; it does not stop the detached
trial. The direct entry point is `bash scripts/lecture_qa_h100_restart.sh` with
the same arguments. No outer `nohup`, background `&`, or manual PID file is needed.

The launcher uses Hugging Face's standard cache defaults, including XDG
settings, and preserves explicit `HF_HOME` / `HF_HUB_CACHE` values. If the earlier
download used a custom path, restore those environment settings before launching.
Prefetch requests the same pinned snapshot and reuses cached files. Later stages
resolve that exact snapshot in the cache, verify the required files and weight
shards are present, and pass its local directory to the tokenizer and model
loaders with `local_files_only=True`. They run with Hugging Face offline mode
enabled. Adapter reload binds the base to the same snapshot using a temporary
local view; the saved adapter keeps its portable repository ID and pinned
revision. The launcher makes no teacher-generation requests.

### If an earlier run failed with `OfflineModeIsEnabled`

The previous loader passed the repository name to Unsloth after prefetching.
Our pinned Unsloth version performs a Hub file listing for a repository name,
which fails when offline mode is enabled even if the checkpoint is cached.
The current loader passes the pinned local snapshot instead, including during
adapter reload. Pull `main` and run the `h100-restart` block above to use the
correction. The existing model cache and selected bank are reused; the new trial
starts smoke training from scratch. The launcher controls offline mode for each
stage, so changing it in the interactive shell does not fix the earlier loader.

### If smoke failed with `_flag_for_generation` on a PEFT wrapper

The checkpoint can load successfully and then fail when an inherited Llama
helper tries to delete an attribute exposed through the PEFT wrapper. The
GPT-OSS recipe now uses Unsloth's public `FastModel` API consistently for loading,
adapter construction, and training/inference transitions. It loads training
bases without first entering generation mode, then enables training after the
adapters are attached. The pinned native GPT-OSS helpers handle PEFT forwarding
and the corresponding logits/checkpointing state.

Pull `main` and run `h100-restart` as above. The existing environment, model
cache, selected bank, and training hyperparameters are reused. Loss-only Trainer
validation uses ordinary evaluation mode; adapter reload and answer generation
use the native inference helper.

## 4. Reports and completion

The current launch details are:

```bash
cat "$HOME/wikivector-run-logs/h100-trial.latest.json"
```

This records `pid`, `trial_tag`, `log`, `bank_identity`, and `trial_report`.
It is a launch receipt; its initial `status: "launched"` is not a live process check.
The referenced trial report records the bank binding, selected GPU, and completed
stages. Its `status: "completed"` means all seven stages passed, including the
development comparison. Training and evaluation paths are recorded directly
in that report; the binding is also in `binding.json` alongside it.

| Stage | Artifact |
|---|---|
| Bank and BM25 binding | `h100-trials/<trial_tag>/binding.json`, `index.json` |
| Tokenization and masks | `<training_output>/preflight.json` |
| Smoke training | `<training_output>/smoke/training_report.json` |
| Smoke adapter reload | `<training_output>/smoke/reload_report.json` |
| Full training | `<training_output>/train/training_report.json` |
| Saved adapter | `<training_output>/train/adapter/` |
| Full adapter reload | `<training_output>/train/reload_report.json` |
| Development comparison | `h100-trials/<trial_tag>/evaluation-report.json` |

The comparison uses **base, BM25 RAG and QLoRA** on the same development questions,
up to the configured 100 per track. The BM25 index contains the retained
training-QA source passages. Current defaults use three retrieved passages and
zero few-shot QA demonstrations. Those are different parameters. Held-out
article and known-source results remain separate. Final test evaluation is not
launched by this script.

## Diagnose a repetitive answer after adapter reload

If the reload prints an answer, the model loaded and generated tokens. A report
with `ended_with_turn_token: false` and `generation_limit_reached: true` means
the generation check stopped at its token budget without a native end-of-turn
token. Repeated sentences are an additional quality problem. Neither low
teacher-forced validation loss nor successfully loading weights establishes
that free generation works well.

Keep the completed smoke adapter for diagnosis. Use the isolated command below;
it does not rerun training, change the reload result, or advance the coordinator.
It compares the same quantized base with its adapter disabled and enabled on
two saved questions: the failed reload question and an example from the actual
longest-128 smoke-training subset. Reference answers are recorded for inspection
and are never included in the generation prompt. The command verifies the saved
training/validation hashes and tokenizer template before comparing outputs.

Run **on the H100** after the failed trial has stopped:

```bash
bash -euo pipefail <<'H100_DIAGNOSE'
cd "$HOME/dev/wikivector"
git pull --ff-only origin main
export WV_QA_PYTHON="$HOME/.venvs/wikivector-gptoss/bin/python"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Resolve the latest trial's existing training configuration and saved adapter.
WV_TRAIN_CONFIG="$("$WV_QA_PYTHON" - <<'PY'
import json
from pathlib import Path

receipt = json.loads((Path.home() / 'wikivector-run-logs/h100-trial.latest.json').read_text())
trial = json.loads(Path(receipt['trial_report']).read_text())
config = Path(trial['binding']['training_config'])
assert config.is_file(), config
print(config)
PY
)"
WV_SMOKE_ADAPTER="$("$WV_QA_PYTHON" - "$WV_TRAIN_CONFIG" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
adapter = Path(config['outputdir']) / 'smoke/adapter'
assert (adapter / 'runtime_manifest.json').is_file(), adapter
assert (adapter.parent / 'reload_report.json').is_file(), adapter.parent
print(adapter)
PY
)"
mkdir -p "$HOME/wikivector-run-logs"
WV_DIAG_ROOT="$(mktemp -d "$HOME/wikivector-run-logs/generation-diagnostic.XXXXXX")"
printf 'Configuration: %s\nAdapter: %s\nDiagnostic directory: %s\n' \
  "$WV_TRAIN_CONFIG" "$WV_SMOKE_ADAPTER" "$WV_DIAG_ROOT"

bash scripts/lecture_qa_runbook.sh diagnose-generation \
  --config "$WV_TRAIN_CONFIG" \
  --adapter "$WV_SMOKE_ADAPTER" \
  --max-new-tokens 128 \
  --output "$WV_DIAG_ROOT/report" \
  2>&1 | tee "$WV_DIAG_ROOT/run.log"
printf 'Saved diagnostic report: %s\n' "$WV_DIAG_ROOT/report/report.json"
H100_DIAGNOSE
```

The log reports progress while waiting for GPU generation. The diagnostic saves
each result as it finishes. Its four generations have a total cap of 512 new
tokens; loading and the first generation can add overhead. A 128-token cutoff is
deliberately short: hitting it alone does not prove a fault. Inspect repetition,
answer content, and whether the native ending appears. The command finishing
successfully means the diagnostic completed, not that the adapter is qualified.

Version 2 records the actual continuation token IDs and raw decoded output in
separate `traces/` files. The displayed `answer` is the last identified assistant
final-channel body. The diagnostic parser begins inside the final-channel body
already supplied by our prompt, then follows native token boundaries; it does
not erase role/channel words using a text replacement. Inspect the accompanying
`harmony` flags: multiple finals, malformed structure, non-final-only output and
truncation remain visible. Raw analysis/commentary bodies are not included in
the main report. This diagnostic observation does not change the shared
generation helper, weights, prompt format, decoding settings, or coordinator.

| Observation on the identical prompts | Next investigation |
|---|---|
| Base is coherent; adapter repeats | Adapter behavior, training objective and optimization; verify with a fresh base-only load if necessary |
| Both repeat | Shared prompt/decoding path, inference implementation and base checkpoint |
| Training example works; failed validation question does not | Question/source relevance and generalization; inspect more dev examples before accepting the model |
| Both produce coherent, terminated answers | Reproduce the original budget and inspect further dev examples before qualifying reload |

These observations narrow the cause; two questions are not a quality benchmark.
The original reload check uses the first fitting validation row, which need not
be one of the 32 longest rows used for smoke validation. A biology question also
warrants inspecting its retained source; the cosine cutoff does not guarantee
that every retained example is relevant to modern AI.

### Follow up with a fixed held-out development panel

When a smoke-training example works but the first validation question fails,
test new validation examples before changing training hyperparameters. To run
this panel, replace the `diagnose-generation` invocation inside the H100 block
above with:

```bash
bash scripts/lecture_qa_runbook.sh diagnose-generation \
  --config "$WV_TRAIN_CONFIG" \
  --adapter "$WV_SMOKE_ADAPTER" \
  --dev-panel-policy configs/lecture-qa-generation-panel-v1.json \
  --max-new-tokens 384 \
  --output "$WV_DIAG_ROOT/report" \
  2>&1 | tee "$WV_DIAG_ROOT/run.log"
```

Use a fresh diagnostic directory for each invocation. The policy selects **four
lexical candidates from distinct validation articles**, verifies that their
articles and passages are absent from training, and prefers a spread of core
technical topics through a fixed group order and seeded QA hashes. It uses only
saved questions and reference answers, before any new generation. The policy
caps reference-answer length at 256 tokens; all prompts must fit the requested
384-token answer budget. Insufficient eligible articles stop the diagnostic;
the command never silently substitutes training examples or shrinks the panel.

The policy also identifies the already inspected cellular guard-theory question
by its exact QA ID as a **separate out-of-scope control**. It remains visible in
the results. The command does not remove it from the frozen bank or change the
original failed reload result. A different failed question requires its own
reviewed control policy; an arbitrary future reload row is never automatically
labeled off-topic.

The complete `case-plan.json`, including questions, references, selected IDs,
policy and hashes, is written before the first generation. Both base and adapter
then answer all five questions: ten calls and at most 3,840 new tokens. The
`report.json` contains final-answer text, termination and repetition measures,
Harmony diagnostics and links to the raw traces. Evaluate the four candidate
questions separately from the known off-topic control. A lexical match is not
human relevance approval, and this small, deliberately selected panel does not
estimate whole-bank accuracy. Successful diagnostic execution still grants no
qualification and launches no training.

The channel interpretation follows the
[OpenAI Harmony format](https://developers.openai.com/cookbook/articles/openai-harmony).
The helper is limited to the current final-prefilled text diagnostic; it is not
a general tool-call or multimodal Harmony implementation.

If an earlier diagnostic stopped with `Tokenizer must identify one unambiguous
native start token`, update `main` and repeat this diagnostic in a fresh output
directory with the same saved smoke adapter. That check could reject valid
backend special tokens missing from Transformers' class-level `all_special_ids`
list. The diagnostic now resolves the spelling family from the rendered prompt,
includes special `AddedToken` metadata, and verifies each token's encoding and
round trip. It saves the resolved control spellings and IDs in each raw trace.
This error occurred before generation; it does not call for rerunning training.

## Fresh restart versus continuation

Use `h100-restart` for the requested clean start: each invocation creates fresh
training outputs and a fresh log while using the selected bank and existing
model cache. It does not restore partial optimizer state or an earlier adapter.

The lower-level `h100-trial --trial-tag EXISTING_TAG` remains available when
continuation is intended. It verifies completed stages before reuse and can
resume an interrupted evaluation from its saved predictions. It refuses an
unfinished training directory because optimizer-state resume is not implemented.

A failed adapter reload also stops the sequence while preserving the adapter.
Its report distinguishes an empty answer, missing turn-ending token, or runtime
failure. Resolve that reload issue before beginning another training attempt.
