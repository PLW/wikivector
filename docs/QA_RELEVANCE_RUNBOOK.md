# Publish the reviewed QA bank and audit topical relevance

Run these steps on the A10, where the saved corpus, review import, and screened
archive reside. They reuse existing passages and QA, make no teacher requests,
and do not launch training. Steps 1–5 are CPU-only. Step 6 explicitly loads the
existing cached E5 encoder for a semantic audit of the saved train/dev text.

## 1. Publish the manually reviewed revision

The first review contains 50 QAs: 37 accepted, one edit, and 12 rejected.
`revise-bank` excludes the edit/reject QA IDs. Removing the final training QA
for a passage can orphan a known-source dev/test question. The explicit
`--orphan-policy exclude` also removes those orphaned evaluation rows.
All experiment arms must use the same resulting bank.

```bash
cd "$HOME/dev/wikivector"
git pull --ff-only origin main

bash scripts/lecture_qa_runbook.sh revise-bank \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-bank.json" \
  --packet-dir "$HOME/web/qa-full-v1" \
  --review-import-report "$HOME/lecture-qa-full-review-import.json" \
  --orphan-policy exclude \
  > "$HOME/lecture-qa-full-revised-bank.json"

cat "$HOME/lecture-qa-full-revised-bank.json"
```

Publication validates inputs and refuses unresolved blockers. Add `--dry-run`
for an optional preview. Success reports `published: true`, `ready: true`, and
`blockers: []`. The report preserves original review counts and records orphan
removals and any test-cohort change. An identical rerun reuses the revision.

This step applies exact reviewed QA decisions. It does not remove unreviewed
QAs from the same passages or repair answers marked `edit`. The original bank,
saved teacher responses, and source corpus remain available.

## 2. Audit all development passages and QAs

```bash
bash scripts/lecture_qa_runbook.sh relevance-audit \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-revised-bank.json" \
  --policy configs/lecture-qa-relevance-v1.json \
  --screened-root "$HOME/wikivector-data/a10/artifacts/modern-ai/modern-ai-20261101-v1/screened/a530d11c710f6eb95ccf9530dfe8fe330b84ca4b8474bc1b5ee9bd74ccdf8017" \
  --max-examples 150 \
  --output "$HOME/web/qa-full-relevance-v1" \
  > "$HOME/lecture-qa-full-relevance-audit.json"

cat "$HOME/lecture-qa-full-relevance-audit.json"
```

`--screened-root` is the **host** archive path, overriding a Docker path saved
in the corpus metadata. The archive policy must match the saved provenance.
Selected candidate rows are located by byte offset and checked by SHA-256.
There is no XML rescan or full rehash of large candidate parts. Omitting this
option still audits saved texts and recorded rule IDs, with an explicit note
that original candidate matches were not verified.

The audit covers every prepared train/dev passage, including passages with no
retained train/dev QA, and every retained train/dev QA in the revised bank.
Held-out test articles and test questions are excluded from scoring and output.
Known-source test questions may concern facts in training passages, as in the
existing evaluation design.

If auditing fails, the published bank revision remains intact. Correct the
reported path/input issue and rerun the second command. Use a new output
directory when changing policy or sampling settings. The complete audit and
review packet are published atomically; conflicting files are not overwritten.

## 3. Inspect the inventory and review a fresh sample

With the existing HTTP server and SSH tunnel, open:

- Summary: `http://localhost:8001/qa-full-relevance-v1/index.html`
- Interactive judgments: `http://localhost:8001/qa-full-relevance-v1/review/review.html`

If needed, start the A10 server with:

```bash
python3 -m http.server 8001 --bind 127.0.0.1 --directory "$HOME/web"
```

| File | Purpose |
| --- | --- |
| `audit.json` | Coverage, priorities, sampling, provenance, and limitations |
| `passages.jsonl` / `passage-triage.csv` | Every development excerpt and its topical/admission evidence |
| `qas.jsonl` / `qa-triage.csv` | Every development QA and independent passage/QA topical evidence |
| `screening-rules.json` | Original rule counts and how often their QAs need closer review |
| `previous-review.json` | Immediate previous decisions joined to admission evidence, including removed QAs |
| `policy.json` | Exact topical policy used |
| `review/` | Fresh review packet, interactive UI, and judgment CSV templates |

The top-level CSVs are machine diagnostics. Import human judgments against the
packet in `review/`, using the usual browser download/import workflow.

The default sample contains **up to 150 QAs**, selected round-robin across
lexical strata and train/dev splits, with at most two QAs per article. It
excludes articles from the immediate previous review. A shortfall is reported
if too few eligible articles remain. Older review packets are not recursively
recovered. Strata cover core AI, mathematical foundations, ambiguous or
formula-heavy examples, and cases needing closer review. Their representation
is deliberate; raw rejection fractions are not population precision estimates.
Screening-rule counts overlap and should not be added as disjoint populations.

Review the interactive packet before consulting individual machine flags when
you want independent judgments. Its rubric explicitly includes modern AI and
useful mathematical/statistical foundations. A relevant article title does not
make every excerpt or QA useful. Mathematical notation can aid explanation;
formula reproduction alone may have little teaching value.

## 4. Import the new judgments

Download the browser judgments, transfer the JSON to the A10, then run:

```bash
bash scripts/lecture_qa_runbook.sh review-import \
  --packet-dir "$HOME/web/qa-full-relevance-v1/review" \
  --judgments "$HOME/relevance-review-judgments.json" \
  > "$HOME/lecture-qa-full-relevance-review-import.json"

bash scripts/lecture_qa_runbook.sh review-findings \
  --packet-dir "$HOME/web/qa-full-relevance-v1/review" \
  --review-import-report "$HOME/lecture-qa-full-relevance-review-import.json" \
  > "$HOME/lecture-qa-full-relevance-findings.json"
```

Use the full inventory and fresh judgments to choose a general filtering rule.
The audit makes **no accept/reject decisions** and does not alter the bank.
A later revision must record chosen passage/QA exclusions, recheck known-source
coverage, and bind all comparison arms to that same data. Full training follows
that quality decision.

## 5. Apply explicit unusable-passage judgments from both reviews

An imported review records human decisions; it does not change the bank.
The default `revise-bank` policy removes individual reviewed QAs. That policy
can leave other QAs derived from a source excerpt marked **Unusable**, including
training QAs whose reviewed sibling was a known-source dev question.

Use `--exclude-unusable-sources` to apply the explicit passage judgments as well.
The command verifies the current review and inherited review evidence, then
excludes QAs referencing those exact source passage IDs. It preserves other
passages from the same article. **Needs context**, lexical priorities, missing
flags, and guesses in free-text notes do not become source exclusions.
Conflicting human accept/unusable judgments block publication.

The second review packet was made from the first reviewed bank, so keep that
parent input even if you previously published a QA-only second revision. This
creates a new immutable revision containing the appropriate decisions; it does
not edit the earlier bank in place.

```bash
cd "$HOME/dev/wikivector"
git pull --ff-only origin main

revision_args=(
  --config configs/lecture-qa-full-v1.json
  --bank-report "$HOME/lecture-qa-full-revised-bank.json"
  --packet-dir "$HOME/web/qa-full-relevance-v1/review"
  --review-import-report "$HOME/lecture-qa-full-relevance-review-import.json"
  --exclude-unusable-sources
  --orphan-policy exclude
)

if bash scripts/lecture_qa_runbook.sh revise-bank "${revision_args[@]}" \
    --dry-run > "$HOME/lecture-qa-full-source-revision-plan.json"
then
  bash scripts/lecture_qa_runbook.sh revise-bank "${revision_args[@]}" \
    > "$HOME/lecture-qa-full-source-reviewed-bank.json"
  cat "$HOME/lecture-qa-full-source-reviewed-bank.json"
else
  cat "$HOME/lecture-qa-full-source-revision-plan.json"
  printf '%s\n' 'Revision blocked; inspect the diagnostics before continuing.' >&2
fi
```

The report separates exact reviewed-QA exclusions, additional QAs from unusable
passages, and any remaining known-source coverage exclusions. Split counts and
the test-cohort-change flag describe the new bank. These are consistency checks;
`ready: true` does not mean the unreviewed population has been human-approved.
Use one final bank for both fine-tuning and BM25 after the broader quality
decision below. Keep the saved corpus and all earlier banks for provenance.

## 6. Compare semantic scores with the completed human reviews

The lexical audit identifies candidates for inspection. It is not a validated
relevance filter. A low-keyword example can be useful, and a core AI term in a
company biography or course catalog does not make its actual QA useful.

`semantic-audit` scores the saved source text and QA text separately against the
forty individual topical queries. It uses the pinned E5 model and the project
query/passage prefixes. Long inputs are windowed over the complete text, with
window boundaries and coverage recorded. Article titles do not contribute to
the content score. The highest window score for each query is retained; query
vectors are never collapsed into one average vector.

This audit compares candidate thresholds with the existing human decisions.
It includes reviewed examples removed by earlier revisions, so the calibration
does not silently discard known negative examples. Keep the original parent
bank and the second review as inputs here: a review is bound to the bank it
actually inspected. The source-cleaned bank from step 5 remains separate.

Run the following in the A10 checkout. Its host Python can still be 3.10;
the explicit Compose invocation uses the existing GPU image and cached encoder.
It mounts the updated checkout so this new command does not require an image
rebuild. The service has networking disabled, uses the configured host UID/GID,
and makes no model downloads or API calls.

```bash
cd "$HOME/dev/wikivector"
mkdir -p "$HOME/web/qa-full-semantic-v1"

bash scripts/compose.sh a10 run --rm --no-deps -T \
  --workdir "$PWD" \
  --volume "$PWD:$PWD:ro" \
  --volume "$HOME/web:$HOME/web:ro" \
  --volume "$HOME/web/qa-full-semantic-v1:$HOME/web/qa-full-semantic-v1" \
  --volume "$HOME/lecture-qa-full-revised-bank.json:/inputs/bank.json:ro" \
  --volume "$HOME/lecture-qa-full-relevance-review-import.json:/inputs/review.json:ro" \
  -e "PYTHONPATH=$PWD/src:$PWD" \
  gpu python -m experiments.lecture_qa semantic-audit \
  --config "$PWD/configs/lecture-qa-full-v1.json" \
  --bank-report /inputs/bank.json \
  --packet-dir "$HOME/web/qa-full-relevance-v1/review" \
  --review-import-report /inputs/review.json \
  --lexical-audit-dir "$HOME/web/qa-full-relevance-v1" \
  --query-bank "$PWD/docs/modern-ai-query-bank-v1.csv" \
  --cache-dir /data/cache/huggingface/hub \
  --device cuda \
  --batch-size 32 \
  --output "$HOME/web/qa-full-semantic-v1/audit" \
  > "$HOME/lecture-qa-full-semantic-audit.json"

cat "$HOME/lecture-qa-full-semantic-audit.json"
```

The writable mount is the output's **parent** directory. Leave the `audit`
child unmounted so the command can publish it by atomic rename. Inputs remain
read-only. The main results are `audit/calibration.json`, `audit/qa-scores.csv`,
and `audit/passage-scores.csv`; the JSONL files retain complete per-query and
per-window evidence. Use a different output child for changed settings.

If the pinned encoder cache is missing, the command fails explicitly; do not
rebuild or regenerate the QA data. Use the project's existing explicit model
prefetch procedure to restore that cache. Outside Compose, the same command can
run through `lecture_qa_runbook.sh semantic-audit` with an encoder-capable Python
environment, `--cache-dir`, and either `--device cuda` or `--device cpu`.

Inspect which cutoffs lose human-accepted QAs and which retain human-rejected
ones, including cases where the source appears relevant but the QA drifts away
from it. Use `--thresholds` to supply a different diagnostic grid. A historical
cutoff such as 0.82 is one candidate, not an acceptance rule established by this
review. The audit never filters the bank or selects a cutoff automatically.

Human-judgment agreement on these deliberately sampled examples is calibration
evidence, not independent validation, a whole-bank precision estimate, or a
measurement of extraction recall. If the scores overlap heavily between good
and bad examples, a global cutoff has not been justified. Record that result
before choosing the remaining cleanup or narrowing the first training run.

The H100 environment setup and model download can continue during these steps.
Full training and the final data transfer follow the source cleanup and broader
relevance decision, with the same dataset revision bound to every comparison
arm. Test questions and held-out test articles are excluded from this semantic
audit; source-ID consistency removals remain an explicitly recorded cohort
change in the bank revision.

## 7. Publish the first trial at 0.76 and start H100 training

The chosen first-trial rule is **QA score >= 0.76 and source-passage score >=
0.76**. This step applies the already saved scores; it does not rerun the
encoder, generate new QA, or require another manual review.

Use the same parent bank and review packet that supplied the semantic audit.
The new revision combines explicit human QA/source exclusions with the cutoff,
then applies the chosen known-source coverage policy. An earlier source-only
revision can remain archived; this combined revision is a new immutable bank.

```bash
cd "$HOME/dev/wikivector"
git pull --ff-only origin main

trial_revision_args=(
  --config configs/lecture-qa-full-v1.json
  --bank-report "$HOME/lecture-qa-full-revised-bank.json"
  --packet-dir "$HOME/web/qa-full-relevance-v1/review"
  --review-import-report "$HOME/lecture-qa-full-relevance-review-import.json"
  --exclude-unusable-sources
  --semantic-audit-report "$HOME/lecture-qa-full-semantic-audit.json"
  --semantic-threshold 0.76
  --semantic-policy both
  --orphan-policy exclude
)

if bash scripts/lecture_qa_runbook.sh revise-bank "${trial_revision_args[@]}" \
    --dry-run > "$HOME/lecture-qa-full-threshold-076-plan.json"
then
  bash scripts/lecture_qa_runbook.sh revise-bank "${trial_revision_args[@]}" \
    > "$HOME/lecture-qa-full-threshold-076-bank.json"
  cat "$HOME/lecture-qa-full-threshold-076-bank.json"
else
  cat "$HOME/lecture-qa-full-threshold-076-plan.json"
  printf '%s\n' 'Selection blocked; inspect the reported input or split problem.' >&2
fi
```

The report gives raw threshold eligibility and final train/dev/test counts.
Those are distinct: human exclusions can remove threshold-passing rows, and
known-source dev/test questions can lose their remaining training passage.
Every exclusion is attributed to its actual cause without double-counting.

Human-accepted examples below the trial cutoff are reported explicitly. Their
review judgments are retained unchanged; exclusion from this trial does not
relabel them as bad examples. The threshold does not score test questions or
held-out test articles. Only the explicit source-ID coverage policy may remove
known-source test rows, and all comparison arms must use that same cohort.

Continue with [the first H100 trial runbook](QA_H100_FIRST_TRIAL.md). It transfers
the saved corpus and selected bank, binds local paths on the H100, loads the
configured pinned model, and runs inspect, a 20-step smoke check, independent
reload, full training, reload, and the development comparison in sequence. A
passing check advances automatically; a failed check preserves its diagnostics
and stops before the dependent stage. No additional teacher calls are made.

## Configuration and limits

`configs/lecture-qa-relevance-v1.json` is separate from historical screening
policies, so the old archive retains its original meaning. Rules cover all
forty query concepts, with context required for ambiguous names. A personal
name matching case-insensitive `RoBERTa` alone is insufficient. Physical entropy,
biological receptors, and communications networks are distinguished from AI
terminology. Competing-domain flags can coexist with useful AI evidence for
interdisciplinary applications.

Excerpt text is assessed independently of the title; question/answer text is
assessed independently of the excerpt. Missing lexical evidence is uncertainty,
not proof of irrelevance. This audit is a cheap diagnostic and sampling aid,
not an embedding classifier or semantic gold standard. Formula flags recognize
delimited LaTeX and command density, not every notation convention.

Optional experiment settings are:

```json
{
  "relevance_audit": {
    "max_examples": 150,
    "max_per_document": 2,
    "seed": "lecture-qa-relevance-review-v1",
    "exclude_previous_articles": true,
    "max_candidate_row_bytes": 67108864
  }
}
```

`--max-examples` and `--seed` override the corresponding sampling settings.
Context windows, evidence bounds, topical patterns, and formula thresholds are
configured in the policy JSON. Changed settings create a new audit identity;
saved teacher jobs are reused. Future generation should receive an explicit
topical scope, separately from auditing this already generated dataset.
