# First full lecture-QA training bank

After manual review, see [Publish and audit topical relevance](QA_RELEVANCE_RUNBOOK.md)
for the saved-data workflow before full training.

The five-source generation smoke has passed visual review. This run uses the
same GPT-6 Astra Pro/high teacher instructions to construct a first reproducible
training bank from the screened Wikipedia archive.

## Scope and defaults

The configuration is `configs/lecture-qa-full-v1.json`. It is separate from the
smoke configuration and writes under `<checkout>/data/lecture-qa-full-v1`.

| Control | Default |
|---|---|
| Prepared source passages | Up to 3,000 |
| Per article | At most 2 nonoverlapping passages |
| Minimum distinct articles | 1,000; preparation fails if this cannot be met |
| Candidate article pool | At most 6,000, selected reproducibly by hash |
| Excerpt length | 60–320 words, complete blocks within one section |
| Prior development material | Exclude every article in the five-source smoke corpus |
| Teacher | `gpt-6-astra`, Pro mode, high effort, same prompt as smoke |
| Requested examples | Up to 3 per passage; zero is allowed |
| Generation batch | 50 passages; 2 requests in flight |
| Full build | Up to 60 batches per invocation, within the same frozen corpus |
| Answer length accepted into bank | At most 150 words |
| Routine review sample | Up to 50 train/dev Q&A, at most 2 per article |

Three thousand sources yield **at most 9,000 proposals across all splits**. With
the existing 80/10/10 article partition and 70/10/20 question split within
training articles, about 56% of retained proposals would enter training under
the planning proportions: roughly 5,040 examples if every passage supplied three
valid unique examples. Actual counts depend on the hashed partitions, teacher
yield, validation, deduplication, and known-source evaluation requirements.

This is a bounded first experimental bank, not a claim that a particular example
count is optimal for GPT-OSS-120B. The source is the **regex-screened archive**;
the new excerpts have not passed embedding selection. Sampling is deterministic
and broad across articles, but is not a guaranteed balance across topic groups.
Observed screening-rule coverage is reported for inspection.

## 1. Update and prepare sources on the A10

```bash
cd "$HOME/dev/wikivector"
git fetch origin
git switch main
git pull --ff-only origin main

bash scripts/compose.sh a10 run --rm --no-deps -T \
  --volume "$PWD:/work" \
  --volume "$HOME/wikivector-data/a10/artifacts/modern-ai/modern-ai-20261101-v1/screened:/screened:ro" \
  --workdir /work \
  -e PYTHONPATH=/work/src:/work \
  tool python -m experiments.lecture_qa prepare-screened \
    --config /work/configs/lecture-qa-full-v1.json \
    --screened-root /screened/a530d11c710f6eb95ccf9530dfe8fe330b84ca4b8474bc1b5ee9bd74ccdf8017 \
  > "$HOME/lecture-qa-full-preparation.json"

cat "$HOME/lecture-qa-full-preparation.json"
```

The existing CPU container supplies parser dependencies. The mounted checkout
supplies the new experiment code. No GPU, tokenizer cache, passage embedding,
teacher call, or image rebuild is needed for preparation.

The smoke corpus is read from `/work/data/lecture-qa-smoke-v1/corpus/corpus.jsonl`.
Its manifest is verified before excluding its article IDs and excerpt texts.
If that corpus was placed elsewhere, update `source.exclude_corpora` in the new
configuration; do not silently drop the exclusion.

Preparation verifies the final shard manifests and their candidate objects.
The candidate heap keeps file offsets and hashes, not thousands of full article
texts. Only retained candidates are parsed. Complete, eligible blocks preserve
math/list/table content; raw, unsupported and overlong blocks are skipped. It
prefers an additional section for a second excerpt and keeps excerpts from the
same article nonoverlapping.

Inspect the report's actual passage/article counts, shortfall, exclusion counts,
screening-rule counts, and missing/incomplete shard disclosures. Up to 3,000 is a
cap; a smaller source supply is reported instead of padded with duplicates.

The host corpus lives at:

```text
/home/ubuntu/dev/wikivector/data/lecture-qa-full-v1/corpus/corpus.jsonl
/home/ubuntu/dev/wikivector/data/lecture-qa-full-v1/corpus/manifest.json
```

`/work/data/...` paths in the preparation report refer to that same host checkout.
The source corpus is frozen. Changing its sampling policy or exclusions requires
a new output directory, rather than replacing the corpus under an active build.

## 2. Build the full bank of teacher responses

Use the A10 host shell, with `OPENAI_API_KEY` set using your normal credential
procedure. A persistent terminal session is useful for the long-running build.
The command needs only the Python standard library and uses no H100 capacity.

```bash
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY in the A10 environment first}"

bash scripts/lecture_qa_runbook.sh build \
  --config configs/lecture-qa-full-v1.json \
  > "$HOME/lecture-qa-full-build.json"

cat "$HOME/lecture-qa-full-build.json"
```

`build` processes batches until the selected source corpus completes, the
configured batch limit is reached, only deferred background responses remain,
or an error stops the build. Progress goes to
stderr; completed batches also update `build-progress.json` in the generation
directory. Responses and background IDs are saved individually, so an interrupt
does not require paying again for successful requests. Repeat the same command
to resume pending work or continue after the batch cap. It never advances beyond
the frozen selected corpus after completion.

To inspect usage and throughput after an initial batch, add `--max-batches 1`.
That runs at most 50 sources. A later invocation without that override resumes
the same corpus. `complete: false` with `stop_reason: batch_limit` means the
requested bounded work finished and more sources remain; it is not an error.

The concurrency and per-batch count are configurable. Increasing concurrency
changes throughput and the rate at which credits are consumed, not the total
number of source passages. Measure this account's response latency and rate
limits before raising it. The initial teacher/model/prompt remain the successful
smoke settings; no cheaper replacement or additional judge is silently selected.

### Resume with a larger work group and eight workers

The 50-passage batch is a local work/checkpoint group. Each passage still uses its
own Responses API request; this is not the provider's Batch API. A batch waits
for its active workers before the next group starts, so one slow response near
the end of a group can leave other workers idle.

For the measured eight-worker run, use a work group that can admit the whole
remaining corpus. This changes scheduling and local polling time, while
preserving the source cap, teacher requests, completed response caches, and
generation identity. Existing acknowledged responses resume by retrieval.

First stop an active build with **one Ctrl-C** and wait for the shell prompt.
If it has already exited, proceed directly. Update the checkout before resuming:

```bash
cd "$HOME/dev/wikivector"
git fetch origin
git switch main
git pull --ff-only origin main

python3 - <<'PY'
import json
from pathlib import Path
from experiments.lecture_qa.__main__ import experiment_config
from experiments.lecture_qa.generate import teacher_settings

path = Path(".local/lecture-qa-full-v1-fast.json")
source = path if path.is_file() else Path("configs/lecture-qa-full-v1.json")
config = experiment_config(source)
config["teacher"].update(
    concurrency=8,
    max_wait_seconds=600,
    progress_interval_seconds=30,
)
config["build"]["batch_requests"] = 3000
teacher_settings(config)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
print("Configuration:", path.resolve())
print("Output:", config["output_dir"])
print("Passage cap:", config["teacher"]["max_passages"])
PY

bash scripts/lecture_qa_runbook.sh build \
  --config .local/lecture-qa-full-v1-fast.json \
  > "$HOME/lecture-qa-full-build.json"

cat "$HOME/lecture-qa-full-build.json"
```

`requests` in the startup event is the work-list length, while `concurrency` is
the number of client workers. With 2,294 completed passages, up to 706 sources
remain eligible; previously acknowledged pending IDs are retrieved, not posted
again. A group size of 3,000 does not add sources beyond the frozen corpus.

The example uses a **10-minute local polling deadline** for each response.
If an acknowledged response is still `queued` or `in_progress` when that
deadline expires, full-build mode defers it for the rest of the invocation and
lets other work proceed. The response remains active at the provider; deferral
does not cancel it or create a replacement request. As a result, deferred
provider jobs can remain outstanding alongside the eight actively polled jobs.
This mode still admits at most the selected 3,000 source passages.

Waiting messages appear approximately every 30 seconds while the scheduler
waits. `teacher.progress_interval_seconds` controls that interval and is excluded
from generation identity. Individual jobs and response caches save immediately;
the larger batch postpones its batch-level summary until it finishes or stops.

### When a background response outlives the local polling wait

Earlier versions stopped the build with:

```text
RuntimeError: Background response is still pending; resume to poll its saved ID
```

That message describes a local polling deadline, not a provider-declared
failure. Preserve the saved job and response ID, update the checkout, and resume
with the configuration above. `retry-failed` is for acknowledged provider
failures bearing explicit error codes; it does not apply to this timeout.

The updated full build attempts other eligible sources and does not poll a
deferred ID again in subsequent batches of the same invocation. If only deferred
responses remain, the report has `complete: false` and
`stop_reason: pending_responses`, with the outstanding source/response IDs.
It does not automatically start another polling cycle or freeze partial data.
A later explicit `build` retrieves those saved IDs again, without a new POST.

As with an intentional `batch_limit`, an incomplete `pending_responses` report
can have exit status zero because the bounded operation finished without a
fatal error. Check `complete` and `stop_reason` before freezing. HTTP failures,
provider-declared failures, invalid saved jobs, and ambiguous submissions still
stop new admissions. Smoke and legacy generation keep their existing timeout
failure behavior. Missing usage for pending jobs remains unknown in cost reports.

## 3. Read measured usage and cost before any larger campaign

The completed build report includes saved provider usage and a token-based cost
estimate. Obtain a fresh offline report at any point after a generation
directory exists:

```bash
bash scripts/lecture_qa_runbook.sh generation-status \
  --config configs/lecture-qa-full-v1.json \
  --generation-report "$HOME/lecture-qa-full-build.json" \
  > "$HOME/lecture-qa-full-status.json"

cat "$HOME/lecture-qa-full-status.json"
```

During an active build, the redirected final report may still be empty. Use the
generation directory printed in the `generation_started` progress event with
`--generation-dir /absolute/host/path` instead. The status command makes no API
calls. It verifies the corpus, request identities and saved job checksums.

Usage includes saved failed and incomplete responses and archived retry
attempts, deduplicated by provider response ID. Missing usage is unknown, not
zero cost. Reasoning tokens are part of output tokens and are not counted twice.

The initial price policy uses GPT-6 Astra Standard short-context rates:
**$10 per million uncached input tokens, $1 per million cached input tokens, and
$50 per million output tokens**. These are explicit configurable assumptions
from the [model pricing page](https://developers.openai.com/api/docs/models/gpt-6-astra).
OpenAI documents that [Pro mode aggregates model work and bills those tokens at
the selected model's rates](https://developers.openai.com/api/docs/guides/reasoning).
Use returned usage rather than estimating cost from visible answer length.

`estimated_cost_usd` is computed only when the required accounting fields are
available and compatible with that price policy. Otherwise it is null and the
report gives an incomplete known-usage estimate and limitations. These estimates
are not billing invoices; account adjustments, taxes, explicit cache writes,
and other service tiers need separate treatment. Compare the final API bill
before authorizing a larger source campaign. The first build remains capped at
3,000 source passages.

## 4. Recover visible failures without losing successful work

A full build stops admitting new work after an observed failure. Already active
requests can finish and save their results. Terminal failures are retained and
are not silently resubmitted. A later build with unresolved failed or ambiguous
jobs stops before starting further new requests.

If a saved, acknowledged response failed with `credit_balance_exhausted`, first
resolve the API billing problem. With no generator process running, explicitly
release only jobs bearing that error:

```bash
bash scripts/lecture_qa_runbook.sh retry-failed \
  --config configs/lecture-qa-full-v1.json \
  --generation-report "$HOME/lecture-qa-full-build.json" \
  --error-code credit_balance_exhausted
```

This command makes no API calls. It verifies the selected jobs, copies each
matching failed attempt into `attempts/`, and releases its reservation so the
next explicit `build` may submit a new attempt. Successful caches stay available;
archived attempts remain in usage accounting. The next build's first small batch
can be limited with `--max-batches 1`.

Other acknowledged terminal failures can be selected by their explicit provider
code after diagnosing the cause. Pending, ambiguous, incomplete, successful, or
unacknowledged HTTP failures are not released by this command. In particular, a
lost POST acknowledgement must be investigated before another paid submission.
Do not remove the full generation directory to recover a partially completed
bank. Use `freeze --allow-partial` only for an intentionally smaller bank whose
scope and failures you have inspected.

## 5. Freeze validated Q&A into training/evaluation files

When the build reports completion:

```bash
bash scripts/lecture_qa_runbook.sh freeze \
  --config configs/lecture-qa-full-v1.json \
  --generation-report "$HOME/lecture-qa-full-build.json" \
  > "$HOME/lecture-qa-full-bank.json"

cat "$HOME/lecture-qa-full-bank.json"
```

Freezing validates source identifiers, question/answer structure, source quote
membership, the 150-word answer limit, and nonempty teacher category. It removes
duplicate normalized questions and keeps rejected counts/reasons. Semantic
paraphrase deduplication and answer entailment are not automatically proven.

The returned `output` identifies an immutable `qa-banks/BANK_ID/` directory:

| File | Use |
|---|---|
| `train.jsonl` | SFT training conversations |
| `validation.jsonl` | Training validation from development articles only |
| `dev.jsonl` | Model/prompt/retrieval decisions, with both evaluation tracks labeled |
| `test.jsonl` | Final evaluation after decisions are frozen |
| `all.jsonl` | Full retained bank; includes test answers, so not a routine review file |
| `rejected.jsonl` | Rejected-example source IDs and reasons |
| `quality.json` | Actual counts, source coverage, category/length distributions and mechanical checks |
| `manifest.json` | Configuration identities, completeness and file hashes |

All excerpts/revisions of an article share its source partition. Train-article
QA has additional question-level dev/test holdouts only when a source passage
also supplied a training example. Those are the `known_source` track. Questions
from article-dev/article-test partitions are the separate `heldout_article`
track. Known-source questions can share facts/articles with training; the
article-held-out track measures a different form of transfer. None establishes
that the base model never encountered Wikipedia during pretraining.

Each SFT record already has system/user/assistant `messages`: the student sees
the question and target answer. Source quotes and provenance remain metadata;
the existing training loader computes loss on assistant output. This bank
supports the initial technical knowledge experiment. Lecture-transcript context
and explicit uncertainty/refusal behavior should be evaluated separately before
claiming performance on the complete pause-and-ask product workflow.

## 6. Inspect a bounded train/dev sample

```bash
bash scripts/lecture_qa_runbook.sh data-review \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-bank.json" \
  --output "$HOME/web/qa-full-v1"
```

Open `http://localhost:8001/qa-full-v1/` using the existing server and tunnel.
The default packet contains up to 50 Q&A sampled reproducibly from train/dev,
with no more than two per article. It includes each selected source passage,
questions, answers, quotes, and the same correctness/support/clarity/usefulness
rubric as the smoke test. It does not copy test questions/answers or test-article
text. Known-source test facts can overlap with training passages by design;
that distinction is stated in the packet.

The page now includes 0–2 score selectors, source suitability, issue flags,
accept/edit/reject decisions, notes, browser draft saving, and JSON export.
For an existing packet generated before this interface was added, run:

```bash
bash scripts/lecture_qa_runbook.sh review-ui \
  --packet-dir "$HOME/web/qa-full-v1"
```

Open `http://localhost:8001/qa-full-v1/review.html`. The original packet and CSV
templates remain intact. Export the scored JSON on the browser's computer,
copy it to the A10, and use `review-import` to produce reviewed CSVs and an
assessment. See [the browser review runbook](QA_REVIEW_UI.md) for the complete
save, transfer, import, and resume commands.

Manual CSV editing also remains supported. Edit `sources.csv` and `qa.csv`,
preserving identifiers and original content, then summarize:

```bash
bash scripts/lecture_qa_runbook.sh generation-assess \
  --config configs/lecture-qa-full-v1.json \
  --packet-dir "$HOME/web/qa-full-v1" \
  --source-csv "$HOME/web/qa-full-v1/sources.csv" \
  --qa-csv "$HOME/web/qa-full-v1/qa.csv" \
  --output "$HOME/lecture-qa-full-review.json"
```

This is a sampled quality audit. It does not label the entire bank as human
reviewed, turn an edit into approved training data, or alter the frozen bank.
Use a new output name after changing judgments or the packet snapshot. If
material problems appear, revise/filter into a new bank before training. Do not
use the all-source `generation-review` page to tune the full bank: it includes
test answers and is intended for the development-only smoke fixture.

### Inspect and apply a completed sampled review

For the current review, 37 examples were accepted, 1 needs an edit, and 12 were
rejected. Preserve those counts as the result of the original 50-example audit.
They do not establish population accuracy, and exclusion does not turn the
audit into a 37-of-37 success result.

Inspect the verified findings and plan a revision on the A10:

```bash
bash scripts/lecture_qa_runbook.sh review-findings \
  --packet-dir "$HOME/web/qa-full-v1" \
  --review-import-report "$HOME/lecture-qa-full-review-import.json" \
  > "$HOME/lecture-qa-full-review-findings.json"
cat "$HOME/lecture-qa-full-review-findings.json"

bash scripts/lecture_qa_runbook.sh revise-bank \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-bank.json" \
  --packet-dir "$HOME/web/qa-full-v1" \
  --review-import-report "$HOME/lecture-qa-full-review-import.json" \
  --dry-run \
  > "$HOME/lecture-qa-full-revision-plan.json"
cat "$HOME/lecture-qa-full-revision-plan.json"
```

The dry run prints its plan even when blocked and exits with status 1 in that
case. Inspect the saved `ready` and `blockers` fields before publication.

The revision excludes reviewed `edit` and `reject` QA, retaining accepted and
unreviewed rows. It preserves the parent bank and records the exact review
provenance. It does not rewrite an answer or automatically apply a source-wide
filter. Inspect the notes for recurring defects before treating the remaining
bank as suitable for the first experiment.

The default orphan policy blocks publication if a known-source dev/test row
would lose its last supporting training passage. An explicit
`--orphan-policy exclude` mechanically removes these additional rows by source
IDs and defines a revised evaluation cohort. Use it only as a declared cohort
revision and run every comparison arm on that same bank. The plan reports
additional exclusions without displaying test questions or answers. See
[the complete revision workflow](QA_REVIEW_UI.md#7-exclude-reviewed-editreject-examples-into-a-new-bank).

When the plan is ready, repeat the same revision command without `--dry-run`,
retaining any explicit orphan policy, and save its report as
`$HOME/lecture-qa-full-revised-bank.json`. Use the resulting bank identity for
the H100 handoff below. Keep the original freeze report separately. Revised
banks still contain unreviewed examples and are not full-bank human approval.

Given the first audit's 13 edit/reject outcomes, a fresh bounded train/dev audit
is recommended before full training. Use a different seed and a new output
directory so the original ordering does not mostly reselect the accepted rows:

```bash
bash scripts/lecture_qa_runbook.sh data-review \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-revised-bank.json" \
  --seed lecture-qa-full-v1-review2 \
  --output "$HOME/web/qa-full-v2-review2"
```

A new seed does not guarantee disjoint examples. Report example/article overlap
with the first packet using [the overlap check](QA_REVIEW_UI.md#8-inspect-a-fresh-development-sample).
Use the new findings together with the original audit when deciding whether
further corrections or review are needed.

## 7. Handoff for the first H100 training experiment

After the bank and sampled review are satisfactory, copy the full experiment
directory, including `corpus/`, the selected `qa-banks/BANK_ID/`, usage/build
reports and provenance, to the H100. Keep the A10 generation jobs for audit.
Use the same repository revision there, set the full configuration's output
directory to the copied data, and bind paths on the H100. For the default
`data/lecture-qa-full-v1` layout, run from its repository checkout and replace
`BANK_ID` with the chosen identity in the A10 freeze or revision report:

```bash
export WV_QA_CONFIG="$PWD/configs/lecture-qa-full-v1.json"
export WV_QA_BANK="$PWD/data/lecture-qa-full-v1/qa-banks/BANK_ID"

bash scripts/lecture_qa_runbook.sh bind --config "$WV_QA_CONFIG" \
  --qa-bank "$WV_QA_BANK" > "$HOME/lecture-qa-full-binding.json"
cat "$HOME/lecture-qa-full-binding.json"

export WV_QA_BOUND_CONFIG="$(python3 -c \
  'import json; from pathlib import Path; print(json.loads((Path.home()/"lecture-qa-full-binding.json").read_text())["experiment_config"])')"
export WV_TRAIN_CONFIG="$(python3 -c \
  'import json; from pathlib import Path; print(json.loads((Path.home()/"lecture-qa-full-binding.json").read_text())["training_config"])')"
export WV_TRAIN_OUTPUT="$(python3 -c \
  'import json; from pathlib import Path; print(json.loads((Path.home()/"lecture-qa-full-binding.json").read_text())["training_output"])')"

bash scripts/lecture_qa_runbook.sh index --config "$WV_QA_BOUND_CONFIG"
```

Use these full-bank variables when continuing at **section 6** (environment
qualification), followed by adapter smoke, reload and training in
[LECTURE_QA_RUNBOOK.md](LECTURE_QA_RUNBOOK.md). Its earlier preparation/binding
examples use a different experiment template; the binding above replaces those
steps. Do not reuse absolute paths generated on the A10. No dataset command starts H100
training or automatically runs an architecture/retrieval grid. Use dev to choose
those settings, preserve test for the final comparison, and report the actual
dataset size and measured generation cost alongside the results.
