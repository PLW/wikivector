# Five-source QA generation smoke test

This first stage checks whether GPT-6 Pro can turn our Wikipedia material into
useful, grounded lecture questions. It sends **five passages from five distinct
articles**, requests **up to three Q&A proposals per passage**, and preserves
every result for human review. Zero examples can be the right result for an
unsuitable passage. Fifteen examples is a ceiling, not a quota.

The supplied archive is:

```text
/home/ubuntu/wikivector-data/a10/artifacts/modern-ai/modern-ai-20261101-v1/screened/a530d11c710f6eb95ccf9530dfe8fe330b84ca4b8474bc1b5ee9bd74ccdf8017/
```

It contains **regex-screened articles**. This smoke test derives cleaned excerpts
from those articles; these excerpts have not passed embedding selection. The
prepared corpus and review packet retain that distinction. This is enough to
debug QA generation, but does not measure the quality of vector-selected
passages or the effectiveness of QLoRA or BM25.

## 1. Update the A10 checkout and prepare the five sources

Run from the A10 checkout. The existing CPU image supplies the Wikipedia parser
dependencies; mounting the updated checkout makes the new experiment code
available without rebuilding the GPU image.

```bash
cd "$HOME/dev/wikivector"
git fetch origin
git switch main
git pull --ff-only origin main

export WV_QA_CONFIG="$PWD/configs/lecture-qa-smoke-v1.json"
export WV_SCREENED_BASE="$HOME/wikivector-data/a10/artifacts/modern-ai/modern-ai-20261101-v1/screened"
export WV_SCREEN_ID=a530d11c710f6eb95ccf9530dfe8fe330b84ca4b8474bc1b5ee9bd74ccdf8017

bash scripts/compose.sh a10 run --rm --no-deps -T \
  --volume "$PWD:/work" \
  --volume "$WV_SCREENED_BASE:/screened:ro" \
  --workdir /work \
  -e PYTHONPATH=/work/src:/work \
  tool python -m experiments.lecture_qa prepare-screened \
    --config /work/configs/lecture-qa-smoke-v1.json \
    --screened-root "/screened/$WV_SCREEN_ID"
```

Preparation reads the archive through the read-only `/screened` mount, follows
its shard manifests, and checks referenced objects. It samples a bounded candidate pool by a stable
hash, parses only that pool, and chooses one eligible excerpt per article.
Default excerpt bounds are **60–320 words**, preserving complete canonical
blocks within one section. Exact duplicate texts are excluded. The command
fails before generation if it cannot obtain five usable distinct sources.
The candidate limit and excerpt bounds are configurable in `screened_source`.

Outputs live on the host under:

```text
<checkout>/data/lecture-qa-smoke-v1/
    screened-input/
    corpus/corpus.jsonl
    corpus/manifest.json
```

The `/work/data/...` paths reported inside Docker refer to that same host
directory. Preparation does not run the passage encoder, require a tokenizer
cache, load a GPU model, or call a teacher. If the host already has the project
CPU dependencies installed, the equivalent host command is:

```bash
PYTHONPATH="$PWD/src:$PWD" bash scripts/lecture_qa_runbook.sh prepare-screened \
  --config "$WV_QA_CONFIG" \
  --screened-root "$WV_SCREENED_BASE/$WV_SCREEN_ID"
```

Use one preparation method. Reusing an existing corpus is allowed only when its
frozen identity matches; a changed source or policy needs a new `output_dir`.
Inspect the five titles **and the passage texts**, not title relevance alone.

## 2. Generate at most fifteen proposals

The checked-in smoke configuration uses `gpt-6-astra` with
`reasoning={"mode":"pro","effort":"high"}` through the Responses API.
It requests structured output, uses background responses, permits two requests
in flight, and caps each response at 32,768 output tokens, including reasoning.
These are initial settings, not measured cost or latency guarantees.

Keep the API key in the A10 environment using your normal credential procedure.
The following check does not display its value. Generation uses only Python's
standard library on the host; the H100 is not needed.

```bash
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY in the A10 environment first}"

bash scripts/lecture_qa_runbook.sh generate \
  --config "$WV_QA_CONFIG" \
  --max-requests 5 \
  > "$HOME/lecture-qa-smoke-generation.json"

cat "$HOME/lecture-qa-smoke-generation.json"
```

This smoke configuration pins exactly five passages and permits at most one
initial API submission per passage within its generation directory. Rerunning
the same command reuses successful responses and polls saved background IDs.
It does not advance to another five passages. Automatic HTTP retries are
disabled. If a submission has no saved acknowledgement, it is reported as
ambiguous and is not submitted again automatically. Preserve its job file while
investigating. A failed request may have incurred cost; a request cap is not a
dollar budget.

If generation reports an error or a pending response, still build the review
packet below. The report normally includes the output directory even when some
sources failed. A configuration/preflight failure may produce no report; fix
that failure before reading its `output` field.

```bash
export WV_QA_GENERATION="$(python3 -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["output"])' \
  "$HOME/lecture-qa-smoke-generation.json")"
```

Do not run `freeze`, `bind`, or training yet. The smoke configuration is separate
from `lecture-qa-experiment-v1.json`, whose larger bank advances through more
sources on repeated bounded runs.

### Recover a smoke attempt rejected for exhausted API credits

An API response can move from `queued` to `failed` with
`error.code=credit_balance_exhausted` and `error.type=insufficient_quota`.
Add credits through the API billing page identified in the provider message.
The generator reports that saved diagnostic in its error list and progress log;
the offline review page displays it too. The complete original response remains
in the job file.

Rerunning the same smoke directory replays terminal failures locally. Once the
billing issue is resolved, archive the fully credit-rejected attempt before
making a new attempt. The following command reads the generation report,
requires exactly the five expected sources to have that explicit terminal error,
checks saved response hashes, and refuses to move any attempt with cached QA.
Run it from the checkout, with no generator process running. It makes no API
requests and leaves the prepared corpus available for reuse.

```bash
python3 - <<'PY'
import json
import shutil
from pathlib import Path
from experiments.lecture_qa.common import fingerprint

report_path = Path.home() / 'lecture-qa-smoke-generation.json'
report = json.loads(report_path.read_text())
run = Path(report['output']).resolve()
config = json.loads((run / 'configuration.json').read_text())
expected = set(config['selected_passage_ids'])
jobs = [json.loads(p.read_text()) for p in (run / 'jobs').glob('*.json')]
if (len(expected) != 5 or len(jobs) != 5
        or {j['passage_id'] for j in jobs} != expected
        or list((run / 'responses').glob('*.json'))):
    raise SystemExit('Stop: this is not an entirely failed five-source attempt.')
for job in jobs:
    response = job.get('provider_response') or {}
    error = response.get('error') or {}
    if (response.get('status') != 'failed'
            or error.get('code') != 'credit_balance_exhausted'
            or job.get('provider_response_sha256') != fingerprint(response)):
        raise SystemExit('Stop: a saved job is not a verified credit-balance rejection.')
archive = run.with_name(run.name + '.credit-exhausted')
if archive.exists():
    raise SystemExit(f'Stop: archive already exists: {archive}')
if (run / 'credit-failure-report.json').exists():
    raise SystemExit('Stop: failure report already exists; inspect this attempt first.')
shutil.copy2(report_path, run / 'credit-failure-report.json')
run.rename(archive)
print(f'Archived failed attempt: {archive}')
PY
```

Test one new request first:

```bash
bash scripts/lecture_qa_runbook.sh generate \
  --config "$WV_QA_CONFIG" --max-requests 1 \
  > "$HOME/lecture-qa-smoke-generation.json"
cat "$HOME/lecture-qa-smoke-generation.json"
```

Here `completed_passages: 1` and an empty `errors` list establish that the first
request succeeded; `complete: false` is expected with four sources still to do.
Then rerun with `--max-requests 5` as above to process the remaining four. The
first success is reused. This recovery applies only to the fully credit-rejected
attempt; retain pending, ambiguous, partially successful, or differently failed
attempts for diagnosis instead of resetting them.

## 3. Build the browser review packet

```bash
bash scripts/lecture_qa_runbook.sh generation-review \
  --config configs/lecture-qa-smoke-v1.json \
  --generation-report "$HOME/lecture-qa-smoke-generation.json" \
  --output "$HOME/web/qa-smoke-v1"
```

The saved report supplies the exact generation directory, so this command works
in a new shell without restoring `WV_QA_GENERATION`. Explicit
`--generation-dir` remains supported, and an empty path is rejected clearly.

Using the existing HTTP server rooted at `$HOME/web` and your SSH tunnel, open:

```text
http://localhost:8001/qa-smoke-v1/
```

The page contains every full source passage, every observed Q&A proposal,
evidence quotations, and automatic-check results. It also includes passages
with zero output, pending requests, API errors, or malformed responses. Failed
JSON parsing has an unknown proposal count, not a successful zero count. Even
invalid and excess proposals remain available for inspection.

The packet contains:

| File | Purpose |
|---|---|
| `index.html` | Read and score the passages and proposals together |
| `packet.json` | Immutable snapshot of the five sources, outputs, statuses, and provenance |
| `rubric.json` | The rubric applied to this review |
| `sources.csv` | Human judgments for all five sources |
| `qa.csv` | Human judgments for every observed proposal |
| `manifest.json` | Checksums for immutable packet files |

The page runs locally in the browser and now includes score selectors, source
judgments, flags, dispositions, and notes. Browser drafts save automatically;
**Download review JSON** creates a portable review file on the browser's
computer. Copy that file to the A10 and use `review-import` to produce reviewed
CSVs and an assessment. For an existing older packet, add the interface with
`review-ui --packet-dir "$HOME/web/qa-smoke-v1"` and open its `review.html`.
See [the browser review runbook](QA_REVIEW_UI.md) for the complete workflow.

Manual editing of the two CSV files remains supported. Preserve all rows,
column headers, IDs, and original questions/answers. If editing a downloaded
copy, copy it back or pass its path explicitly in the assessment command.

Rebuilding an unchanged snapshot preserves CSV edits. If more background
responses finish, create a new packet directory such as `$HOME/web/qa-smoke-v2`.
The command refuses to replace a packet from a different snapshot.

## 4. Review every source and proposal

First fill `sources.csv`:

- `suitability`: `suitable`, `needs_context`, or `unusable`.
- `zero_output_judgment`: for a completed empty response, choose `appropriate`,
  `missed_opportunity`, or `uncertain`; otherwise leave blank or use
  `not_applicable`.
- `notes`: explain missing context, damaged extraction, topic mismatch, or any
  other issue relevant to generation.

Then score each proposal in `qa.csv`:

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| `correctness_0_2` | Substantive error | Important uncertainty or incompleteness | No substantive error found |
| `support_0_2` | Material unsupported or contradicted claim | Omitted context or assumptions needed | Every substantive claim follows from the supplied passage |
| `clarity_0_2` | Ambiguous or unusable without missing context | Understandable but needs editing | Clear and usable as a standalone Q&A |
| `usefulness_0_2` | Irrelevant, tautological, or unhelpful | Useful basic learning question | Worthwhile question with informative answer |

Judge support against the **actual supplied passage**, including its
qualifications. An exact quotation is useful evidence to inspect, but quote
membership does not establish that the answer follows from it. A correct fact
from elsewhere can still be unsupported in this example.

Set `source_issue`, `question_leakage`, and `semantic_duplicate` to `yes` or `no`.
Question leakage means that the question gives away the answer, not merely that
it supplies necessary assumptions. Use `duplicate_of` for the other proposal's
ID when appropriate. Finally choose `accept`, `edit`, or `reject` in
`disposition`. Explain edits and rejections in `notes`; leave an undecided
disposition blank.

Default acceptance requires correctness **2**, support **2**, clarity **2**,
usefulness **at least 1**, a suitable source, passing automatic checks, and no
hard flags or duplicate reference. These thresholds are in
`configs/lecture-qa-generation-review-v1.json`; `generation-review --rubric`
accepts another version. There is no weighted score that lets good style hide
unsupported claims. An `edit` disposition is not an accepted example: retain the
original and create and review a corrected revision before later training.

## 5. Summarize the judgments and decide what to fix

```bash
bash scripts/lecture_qa_runbook.sh generation-assess \
  --config "$WV_QA_CONFIG" \
  --packet-dir "$HOME/web/qa-smoke-v1" \
  --source-csv "$HOME/web/qa-smoke-v1/sources.csv" \
  --qa-csv "$HOME/web/qa-smoke-v1/qa.csv" \
  --output "$HOME/lecture-qa-smoke-assessment.json"
```

The report separates generation completion from review completion, retains
pending judgments, lists accepted/edit/rejected counts and their denominators,
and shows how many different sources contributed accepted examples. It also
reports token usage where saved; missing usage is unknown, not free. Nested
reasoning-token fields are components of total output tokens. Latency is
reported only if an actual measurement was persisted. Assessment makes no
teacher or judge calls and creates no training bank.

Assessment reports are immutable too. If you change judgments after saving a
report, use a new output filename such as `lecture-qa-smoke-assessment-v2.json`.

Use this first packet to decide:

1. **Source preparation:** Do the excerpts contain coherent, self-contained
   explanations? If unsuitable passages dominate, revise sampling or excerpt
   preparation before spending more on generation.
2. **Generation:** Are there unsupported additions, ambiguous questions,
   repeated trivia, or too many missed opportunities? Inspect those failures
   before revising the prompt or increasing volume.
3. **Operations:** Did all five jobs complete with valid outputs, and is actual
   usage acceptable? Resolve errors separately from content quality.
4. **Next batch:** Expand only after reviewing every source and proposal and
   resolving material failures. Preserve this packet as a development fixture.

Report concrete counts such as “9 accepted of 13 proposals; 5 sources reviewed.”
Do not interpret these as population precision, recall, model accuracy, or a
QLoRA-versus-RAG result. These five sources helped design the generation process,
so they are not an untouched final evaluation set. Larger comparisons will need
separate held-out articles and questions under the main experiment protocol.

To review the actual output together, share `packet.json` and the two scored
CSVs, plus the assessment JSON if available. API keys are not included in the
packet.
