# Review Q&A in the browser

The review page provides source passages, questions, answers, evidence quotes,
and controls for the existing human-review rubric. It runs in the browser with
no application server or external JavaScript dependencies. The existing
`python3 -m http.server` and SSH tunnel are sufficient.

Use the bounded `data-review` packet for the full training bank. It contains only
the selected train/dev examples. The interface displays that packet; it does not
read other corpus partitions or generate new Q&A.

## 1. Open an existing packet in the interactive interface

After updating the repository, run on the A10:

```bash
cd "$HOME/dev/wikivector"

bash scripts/lecture_qa_runbook.sh review-ui \
  --packet-dir "$HOME/web/qa-full-v1"
```

Open `http://localhost:8001/qa-full-v1/review.html` through the existing tunnel.
The command checks the packet's existing hashes and adds a derived `review.html`.
It preserves the packet identity, original `index.html`, CSV templates, and
frozen training bank. This lets an older packet use the interface without
regenerating its sample. Newly generated review packets already use the
interactive interface in `index.html`.

`review-ui --output /path/to/review.html` can select another HTML destination.
The command rejects destinations that would replace the packet's protected
artifacts. These packet-only commands do not require `--config`.

## 2. Score the examples

Read the supplied source and evidence, then enter judgments:

- Source suitability: `suitable`, `needs_context`, or `unusable`.
- Correctness, source support, clarity, and usefulness: `0`, `1`, or `2`.
- Source issue, answer leakage in the question, and semantic duplication:
  explicitly `yes` or `no`.
- Disposition: `accept`, `edit`, or `reject`, with notes explaining edits or
  rejections. A duplicate can point to another example in the same packet.

All fields start unreviewed. Blank is different from a score of zero. The page
shows the rubric anchors and reports incomplete or inconsistent judgments.
It does not supply perfect scores or accept examples automatically.

The current acceptance rule requires a suitable source, automatic validity,
correctness/support/clarity of 2, usefulness of at least 1, all three issue flags
explicitly `no`, and no duplicate reference. The page reads the actual minimums
from the packet's rubric. An explicit per-example action can mark the three
issue flags as reviewed with no issues; it does not change the quality scores.

Source-only and zero-output entries are supported when present in a packet.
The full-bank `data-review` sample contains retained Q&A, so it is not an audit
of the sources that produced no examples.

## 3. Save the review file on the browser's computer

Browser drafts are saved automatically in local storage under the packet's
identity. Refreshing the same page can restore the draft. This storage belongs
to the browser and origin: changing the browser, host, protocol, or tunnel port
may give a different storage area. If browser storage is unavailable, the page
shows a notice and still permits downloading the current review.

Use **Download review JSON** to save a portable file. With the current packet,
the suggested filename is:

```text
qa-review-199ae3164906.json
```

When the page is viewed on the Mac, the download goes to the Mac's download
location. It is not automatically written to the A10. The JSON contains the
packet identity, row identifiers, and editable judgments. It does not replace
the original question, answer, or source text.

Use **Load review file** to resume a downloaded review in another
browser or after clearing local storage. The page rejects another packet's
file or an invalid row set before replacing the current draft. Partial reviews
retain their unreviewed fields; save and resume as needed.

## 4. Copy the JSON to the A10 and import it into CSVs

Transfer the downloaded JSON using the same SSH host and authentication options
as the working tunnel. For example, on the Mac, replace `YOUR_A10_HOST` with that
host (or use its configured SSH alias):

```bash
scp "$HOME/Downloads/qa-review-199ae3164906.json" \
  ubuntu@YOUR_A10_HOST:/home/ubuntu/web/qa-full-v1/review-judgments.json
```

If the tunnel uses an explicit private key, use the same `-i` option for `scp`.
If the browser added a suffix to a repeated download, select that actual file.

Then run on the A10:

```bash
cd "$HOME/dev/wikivector"

bash scripts/lecture_qa_runbook.sh review-import \
  --packet-dir "$HOME/web/qa-full-v1" \
  --judgments "$HOME/web/qa-full-v1/review-judgments.json" \
  > "$HOME/lecture-qa-full-review-import.json"

cat "$HOME/lecture-qa-full-review-import.json"
```

The command verifies the packet identity and full source/proposal ID sets,
rebuilds fixed CSV columns from the verified packet, and applies the existing
assessment rules. It writes `sources.csv`, `qa.csv`, and `assessment.json` to a
new import directory and reports their paths and review counts. The original
CSV templates and any manual annotations in them remain available.

The default output is a directory under the packet's `imports/`, keyed by the
imported judgments. Importing the same file is idempotent. A changed review
gets a separate directory. `--output /path/to/import-directory` can specify an
explicit destination; a conflicting existing export is rejected.

Invalid acceptance decisions, unknown or repeated IDs, missing fields, changed
packet identity, or altered immutable packet files prevent publication. The
importer retains zero scores and pending judgments. It makes no teacher calls.

## 5. Use the assessment

The imported assessment has the same counts and decisions as
`generation-assess`: accepted, edit, rejected, pending, score distributions,
source judgments, and completeness. The CSV files can also be passed to the
existing `generation-assess --source-csv ... --qa-csv ...` command.

`review_complete` describes the human review. `generation_complete` retains the
source-generation status; it may remain false for the intentionally partial
2,999-response bank. These flags answer different questions.

Importing judgments does not modify the frozen training examples. If the audit
finds material problems, inspect the findings and publish a revised bank before
training using the steps below. The balanced
train/dev sample is a development audit, not a population accuracy estimate.

## 6. Inspect the completed review

For the current audit, 37 of 50 sampled examples were accepted, 1 needs an edit,
and 12 were rejected. Those are outcomes for this balanced train/dev sample;
they are not an accuracy estimate for the full bank. The review remains a
37-of-50 acceptance result after exclusions, not a 37-of-37 result.

Run on the A10:

```bash
cd "$HOME/dev/wikivector"

bash scripts/lecture_qa_runbook.sh review-findings \
  --packet-dir "$HOME/web/qa-full-v1" \
  --review-import-report "$HOME/lecture-qa-full-review-import.json" \
  > "$HOME/lecture-qa-full-review-findings.json"

cat "$HOME/lecture-qa-full-review-findings.json"
```

This verifies the packet and imported files, checks the assessment against the
reviewed CSVs, and reports the decisions by split. Flagged examples include
their source title, question, answer, evidence, scores, flags, and review notes.
The output contains only material already present in the train/dev review
packet. `--review-import /path/to/import-directory` can be used instead of the
saved report. Neither form needs `--config`.

Read the reasons before deciding the training dataset is ready. A recurring
grounding error may justify a broader revision to generation or filtering;
removing the sampled examples alone does not establish the quality of the
unreviewed remainder. Source suitability issues are reported for investigation;
the revision command does not silently extend one judgment to an entire article.

## 7. Exclude reviewed edit/reject examples into a new bank

Start by planning the revision against the exact bank that produced the packet:

```bash
bash scripts/lecture_qa_runbook.sh revise-bank \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-bank.json" \
  --packet-dir "$HOME/web/qa-full-v1" \
  --review-import-report "$HOME/lecture-qa-full-review-import.json" \
  --dry-run \
  > "$HOME/lecture-qa-full-revision-plan.json"

cat "$HOME/lecture-qa-full-revision-plan.json"
```

`--dry-run` reports the proposed exclusions and `ready`/`blockers` without
publishing a bank. A blocked plan still prints its JSON report and exits with
status 1; inspect the saved report separately. The review must be complete and
belong to the selected parent bank. Direct `--qa-bank BANK_DIR` and
`--review-import IMPORT_DIR` paths are also
supported. An optional `--output NEW_BANK_DIR` selects the publication directory.

The revision removes exactly the reviewed QA identifiers whose disposition is
`edit` or `reject` from train/dev, the corresponding validation subset, and the
combined bank. It retains accepted and unreviewed examples. An edit is withheld
pending a separately corrected, validated, and reviewed revision; the command
does not rewrite an answer from the review notes. It records the parent bank and
review provenance in the new bank and preserves the original bank.

### Known-source evaluation coverage

A known-source dev/test question requires a source passage that also supplies a
retained training example. Removing that passage's last training QA can break
this condition. The default `--orphan-policy error` reports the affected IDs and
blocks publication rather than silently changing the evaluation cohort.

When a revised cohort is appropriate **before the comparison**, repeat the plan
with `--orphan-policy exclude`. This explicitly removes affected known-source
dev/test rows using source-ID metadata, reports those additional exclusions,
and produces a new evaluation cohort. It does not use test answers or model
performance to choose exclusions. Use the same revised bank for every comparison
arm and report the cohort change; do not compare its scores directly as if the
old and new cohorts were identical. The original bank remains available.

Once the plan is ready and its exclusion policy matches the intended experiment,
publish with the same arguments, omitting `--dry-run`:

```bash
bash scripts/lecture_qa_runbook.sh revise-bank \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-bank.json" \
  --packet-dir "$HOME/web/qa-full-v1" \
  --review-import-report "$HOME/lecture-qa-full-review-import.json" \
  > "$HOME/lecture-qa-full-revised-bank.json"

cat "$HOME/lecture-qa-full-revised-bank.json"
```

If the reviewed plan used `--orphan-policy exclude`, include that same flag in
the publication command. Keep the parent freeze report and this new report as
separate files. The new report's `output` is the bank to transfer and bind for
the next experiment. Re-run `bind` and `index` for that bank so training and
matched-source BM25 retrieval use the same retained sources. Revision makes no
teacher calls and starts no training run. It does not label the full retained
bank as human approved.

## 8. Inspect a fresh development sample

With 13 of the first 50 examples needing edits or rejection, a fresh bounded
audit is recommended before the full training run. It can help distinguish
isolated defects from a recurring generation problem. Use its findings to
decide whether further corrections or review are needed.

After publishing the revision, use an explicit different seed and a new output
directory. Reusing the original seed would tend to select the previously
accepted examples again.

```bash
bash scripts/lecture_qa_runbook.sh data-review \
  --config configs/lecture-qa-full-v1.json \
  --bank-report "$HOME/lecture-qa-full-revised-bank.json" \
  --seed lecture-qa-full-v1-review2 \
  --output "$HOME/web/qa-full-v2-review2"
```

Open `http://localhost:8001/qa-full-v2-review2/index.html`. A different seed
changes the deterministic sample ordering; it does **not** guarantee disjoint
example or article IDs. Report overlap with the original packet:

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path.home() / "web"
first = json.loads((root / "qa-full-v1/packet.json").read_text())
second = json.loads((root / "qa-full-v2-review2/packet.json").read_text())
first_ids = {row["proposal_id"] for row in first["proposals"]}
second_ids = {row["proposal_id"] for row in second["proposals"]}
first_articles = {row["document_id"] for row in first["sources"]}
second_articles = {row["document_id"] for row in second["sources"]}
print(json.dumps({
    "first_packet_examples": len(first_ids),
    "second_packet_examples": len(second_ids),
    "overlapping_examples": len(first_ids & second_ids),
    "new_examples": len(second_ids - first_ids),
    "overlapping_articles": len(first_articles & second_articles),
}, indent=2))
PY
```

Keep the two audit results and their overlap visible when interpreting the
findings; do not count repeated examples as new independent evidence.

Browser API references: [local storage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage)
and [file/blob URLs](https://developer.mozilla.org/en-US/docs/Web/API/URL/createObjectURL_static).
