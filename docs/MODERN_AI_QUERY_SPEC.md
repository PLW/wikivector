# Modern AI passage-selection query specification

## Decision and status

The modern-AI extraction campaign uses **40 independently encoded query texts**,
one for each line supplied by the user. The seven original headings are reporting
groups. This supersedes the earlier proposal to concatenate each group's lines
into one query and produce seven query vectors.

The versioned source of query text, stable phrase ID, group membership and row
order is [modern-ai-query-bank-v1.csv](modern-ai-query-bank-v1.csv). Its 40 texts
preserve the user's wording, capitalization and punctuation. The CSV is an
authoring and reporting sidecar accepted by `wikivector campaign prepare-query`.
It is converted to the existing `QuerySpec` shape when explicit thresholds are
supplied to campaign selection. It is not a standalone workflow-query JSON file.

This revision defines the query representation and its evaluation requirements.
Production thresholds remain uncalibrated. Query vectors have not been generated
as part of this specification update, and no extraction run has been launched.

| Reporting group | Group ID | Independent queries |
|---|---|---:|
| Core neural architectures | `core-neural-architectures` | 8 |
| Training and optimization | `training-optimization` | 5 |
| Statistical and mathematical foundations | `statistical-mathematical-foundations` | 8 |
| Generative models | `generative-models` | 4 |
| Language models and NLP | `language-models-nlp` | 7 |
| Reinforcement learning | `reinforcement-learning` | 3 |
| Efficiency: speed and storage | `efficiency-speed-storage` | 5 |
| **Total** | | **40** |

## Encoding

1. Read each CSV row's `text` as one complete query. The related terms within a
   line stay together. Preserve the CSV order when writing query-vector rows.
2. Apply the saved input policy's query renderer exactly once. With the current
   policy, the encoded input is `query: ` followed by the row's exact text.
   Phrase IDs, group labels and comment headings are metadata, outside the text
   presented to the encoder.
3. Independently encode all 40 rendered queries with the same pinned E5 model,
   tokenizer, pooling, normalization and input-space contract as the passage
   corpus. Validate each complete rendered input against the tokenizer limit.
4. Save a normalized float32 matrix of shape `(40, 768)` for the current
   `intfloat/e5-base-v2` embedding space, together with its ordered phrase IDs.
   Bind the query-bank version, exact text hashes, rendered-input hashes,
   embedding specification and vector artifact hash in the campaign manifest.
5. Reuse compatible saved passage vectors. Changing query texts does not require
   extracting, parsing or embedding the same passages again. Rewording a query
   requires encoding that query again and publishing a new versioned artifact.

Each line represents a semantic topic description, not a Boolean requirement
that every word must occur in a passage. The group labels do not produce seven
additional vectors, and the line vectors are not averaged into group vectors.

E5 pools contextual token representations into one embedding and normalizes the
result. Encoding concatenated text is not generally equal to averaging separately
encoded query vectors. The design hypothesis is that encoding one focused line
at a time will preserve narrower retrieval intents better than compressing an
entire group into one representation. Improved precision or recall remains an
empirical question. See the [E5 model card](https://huggingface.co/intfloat/e5-base-v2)
for the encoder's pooling, normalization and query/passage prefix conventions.

## Selection and reporting

For eligible passage `p`, compute the existing policy score against each query
vector `q_i`. Its membership rule is:

```text
selected(p) = any(score(p, q_i) >= threshold_i for i in 1..40)
```

Use the existing inclusive union and numerical policy documented in
[SELECTION.md](SELECTION.md). A single qualifying query is sufficient; matching
several queries adds attribution but does not create another copy of the passage.
Retain every qualifying phrase ID, score and resolved threshold, alongside all
validated source occurrences. Keep source and passage identities intact when
aggregating across shard stores.

Group membership is derived by joining qualifying phrase IDs to the CSV. A
passage can belong to multiple groups. Group counts therefore overlap and must
not be added to obtain the unique passage count. Do not use a group average score
or a required number of matching lines to decide membership.

The current strict `QueryPhrase`/`QuerySpec` contracts do not accept a `group_id`
field. Preserve the CSV as a sidecar and produce the existing runtime JSON shape
with phrase IDs, text and calibrated thresholds. The workflow query-plan contract
allows up to 256 phrases; 40 fits without a schema change. A phrase batch size of
32 processes all queries in batches of 32 and 8; it is not a cap on query count.

## Calibration and evaluation

The old five-query pilot's score distributions and thresholds do not calibrate
these 40 texts. Keep the query-bank version separate from the eventual calibrated
threshold-policy version; no placeholder cutoff is approved by this specification.

On a fixed passage corpus, encode the 40 queries once and cache all 40 scores for
each evaluated passage, including scores below candidate cutoffs. Use the existing
deterministic scoring policy so threshold experiments reproduce selection.

Evaluate:

- Each query's relevant yield, false positives, overlap with other queries and
  unique contribution to the union.
- Coverage and relevance within each of the seven reporting groups, with direct
  AI content and useful prerequisite material distinguished by the review rubric.
- Precision, recall on an independently judged reference set, and useful passage
  or token yield for the combined 40-query union.
- Selected and rejected samples, including near-boundary cases and material not
  retrieved by any query, to investigate both precision and missed content.
- If the earlier seven-vector formulation is encoded as a comparison, compare
  it on the same corpus and labels at matched passage or token budgets, as well
  as across threshold curves. The new 40-query result is not mathematically
  guaranteed to contain the result from seven different concatenated queries.

More independent queries give irrelevant passages more opportunities to qualify.
Per-query precision alone does not establish union precision. Begin calibration
with a common threshold sweep, then use group or individual thresholds when
review evidence supports them. Avoid fitting 40 unrelated cutoffs to a tiny label
set. Freeze wording and thresholds before the held-out evaluation.

The first version keeps all 40 original lines unchanged. Several lines still
combine distinct intents, such as prompting with RAG, or hallucination with
alignment and safety. Splitting or rewriting those lines is a later versioned
experiment motivated by observed failures, not part of this revision.

## Consequences for the shard campaign

The 19-shard ingestion plan retains one passage-encoding pass per shard. Query
encoding produces only 40 vectors; selection applies them to bounded releases.
The campaign coordinator applies the prepared query bank to each completed shard's
bounded releases. The lower-level dump ingestion CLI remains available separately.
See [MODERN_AI_RUNBOOK.md](MODERN_AI_RUNBOOK.md) for the executable stages, restart
procedure, explicit calibration step and final corpus export.

For the current 768-dimensional representation:

- The complete query matrix contains `40 * 768 * 4 = 122880` bytes, or **120 KiB**,
  before array headers and metadata.
- Exhaustive selection computes `40 / 7`, about **5.7 times**, as many
  passage-query comparisons as the proposed seven-query design. This is a count
  of score comparisons, not a prediction of whole-pipeline runtime.
- A full binary64 score cache contains `40 * 8 = 320` bytes per passage, or about
  **0.298 GiB per million passages**, excluding identifiers, headers and indexes.
  Store and process this cache in bounded parts; materializing the entire corpus
  or its selected metadata is a separate memory cost.

Benchmark selection throughput, selected volume and metadata growth with the
40-query bank before extrapolating production runtime or storage. The earlier
seven-score estimate of 56 bytes per passage is superseded by 320 bytes wherever
all query scores are retained.
