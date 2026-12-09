# Publish the reviewed QA bank and audit topical relevance

Run this CPU-only sequence on the A10, where the saved corpus, review import,
and screened archive reside. It reuses existing passages and QA. It makes no
teacher requests, loads no encoder, and does not launch training.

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
