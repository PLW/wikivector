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

## 3. Launch the complete trial on the H100

Run this block **on the H100**. Use the already installed training environment.
The GPU check rejects an A10 or a device substantially smaller than an H100
80 GB before the model download. It does not require an exact 80 GiB reading.

```bash
cd "$HOME/dev/wikivector"
git pull --ff-only origin main

export WV_QA_PYTHON="$HOME/.venvs/wikivector-gptoss/bin/python"
export CUDA_VISIBLE_DEVICES=0

# Existing HF_HOME / HF_HUB_CACHE settings are honored automatically.

mkdir -p "$HOME/wikivector-run-logs"

nohup bash scripts/lecture_qa_runbook.sh h100-trial \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-threshold-076-bank.json" \
  --trial-tag threshold-076-v1 \
  >> "$HOME/wikivector-run-logs/threshold-076-v1.log" 2>&1 < /dev/null &

printf '%s\n' "$!" > "$HOME/wikivector-run-logs/threshold-076-v1.pid"
tail -f "$HOME/wikivector-run-logs/threshold-076-v1.log"
```

`Ctrl-C` exits `tail`; it does not stop the detached trial. The log is appended
on a later launch, preserving earlier diagnostics. The direct equivalent is
`bash scripts/lecture_qa_h100_trial.sh` with the same arguments.

The launcher uses Hugging Face's standard cache defaults, including XDG
settings, and preserves explicit `HF_HOME` / `HF_HUB_CACHE` values. If the earlier
download used a custom path, restore those environment settings before launching.
Prefetch requests the same pinned snapshot and reuses cached files. Later stages run with Hugging Face
offline mode enabled. The launcher makes no teacher-generation requests.

## 4. Reports and completion

The fixed trial report is:

```bash
cat "$HOME/dev/wikivector/data/lecture-qa-full-v1/h100-trials/threshold-076-v1/trial-report.json"
```

It records the bank identity, binding, selected GPU, and checksummed completed
stages. `status: "completed"` means all seven stages passed, including the
development comparison. Training and evaluation paths are recorded directly
in this report; the binding is also in `binding.json` alongside it.

| Stage | Artifact |
|---|---|
| Bank and BM25 binding | `h100-trials/threshold-076-v1/binding.json`, `index.json` |
| Tokenization and masks | `<training_output>/preflight.json` |
| Smoke training | `<training_output>/smoke/training_report.json` |
| Smoke adapter reload | `<training_output>/smoke/reload_report.json` |
| Full training | `<training_output>/train/training_report.json` |
| Saved adapter | `<training_output>/train/adapter/` |
| Full adapter reload | `<training_output>/train/reload_report.json` |
| Development comparison | `h100-trials/threshold-076-v1/evaluation-report.json` |

The comparison uses **base, BM25 RAG and QLoRA** on the same development questions,
up to the configured 100 per track. The BM25 index contains the retained
training-QA source passages. Current defaults use three retrieved passages and
zero few-shot QA demonstrations. Those are different parameters. Held-out
article and known-source results remain separate. Final test evaluation is not
launched by this script.

## Restart behavior

Rerun the same launch command after a completed stage or an interrupted
evaluation. The coordinator checks configuration, bank identity, dataset
hashes, report status and recorded adapter artifacts before reuse. It does not
train a second adapter merely because you launch it again. Evaluation reuses its
saved successful predictions.

An interrupted **training** stage leaves a partial directory, which the current
trainer cannot resume. The launcher stops and identifies that directory before
loading weights again. Inspect the failure first. If a new training attempt is
intended, choose a new explicit tag, for example `--trial-tag threshold-076-v2`,
and a corresponding new log filename. This starts a separate trial while
preserving the old checkpoints and reports. No directory is deleted or silently
overwritten.

A failed adapter reload also stops the sequence while preserving the adapter.
Its report distinguishes an empty answer, missing turn-ending token, or runtime
failure. Resolve that reload issue before beginning another training attempt.
