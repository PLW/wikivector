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
finds material problems, publish a revised bank before training. The balanced
train/dev sample is a development audit, not a population accuracy estimate.

Browser API references: [local storage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage)
and [file/blob URLs](https://developer.mozilla.org/en-US/docs/Web/API/URL/createObjectURL_static).
