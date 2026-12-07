# Screen Wikipedia articles before passage embedding

The modern-AI campaign can first apply a **standalone, CPU-only article screen**
to the pinned Wikipedia archives. It matches regular expressions against an
article's title and leading paragraph, writes a reduced article corpus, and
records the screening decision. Passage extraction and embedding then operate
on that reduced corpus. The existing 40 query vectors and the explicitly chosen
cosine cutoff **0.82** remain the final passage-selection rule.

This changes source admission: passages in rejected articles never reach the
encoder. It can therefore reduce parsing, embedding and publication work for
those articles. Raising the cosine cutoff alone cannot provide that saving,
because a cosine decision requires the passage embedding first.

The recommended policy is
[`configs/modern-ai-screening-v2.json`](../configs/modern-ai-screening-v2.json).
It adds configurable article-quality minimums and requires a positive title/lead
regex match. The original v1 policy and its interpretation remain available for
reproducing the first pilot.
The operational sequence and existing-prefix recovery commands are in
[MODERN_AI_RUNBOOK.md](MODERN_AI_RUNBOOK.md). Keep the already computed archive
and its useful `select-committed` exports; screening is not a reason to discard
those results.

## Article screening and passage selection

| Decision | Input | Rule | Output |
|---|---|---|---|
| Topical candidate | Title and leading paragraph | At least one configured regex matches; uncertain-lead admission is an explicit policy option, disabled in the v2 campaign policy | A provisional candidate |
| Article quality | Leading prose and bounded article prose | Every enabled minimum is met; configured empty-lead and stub exclusions pass | The full admitted article and screening/quality evidence |
| Passage selection | Passages extracted from admitted articles | At least one of the 40 cosine scores is at least its resolved cutoff | Selected passage text, attribution, vectors and scores |

The first stage never asks that every term from a query line appear in an
article. The 40 query texts remain independent dense-retrieval descriptions;
they are not converted into 40 all-terms-required keyword clauses. Matching
several screening rules admits an article once and retains multiple reasons.
Likewise, multiple qualifying dense queries do not create multiple copies of a
selected passage.

Once an article is admitted, its **full retained source text** is available to
the ordinary passage extractor. The leading paragraph is used only for cheap
admission; it does not replace the article body as the downstream source.
Existing namespace, redirect, source-integrity and failed-page accounting still
apply. Screening is not a way to turn an unreadable source record into a
successfully processed article.

## What the first policy covers

The policy contains **45 rules**. Forty have the same IDs as the 40 phrases in
[modern-ai-query-bank-v1.csv](modern-ai-query-bank-v1.csv), allowing topic-level
reporting. Five additional rules provide broad admission for AI/ML, language and
vision applications, and explicitly named mathematical prerequisites.

| Family | Examples of positive anchors | Ambiguity handling |
|---|---|---|
| Core architectures | Neural network, perceptron, deep learning, convolutional network, self-attention, positional encoding, residual connection | CNN and recurrent-network abbreviations need nearby technical context; a bare electrical transformer is insufficient |
| Training | Backpropagation, automatic differentiation, gradient descent, empirical risk, regularization, gradient clipping | Adam and dropout require optimization or neural-learning context |
| Mathematical foundations | Information theory, cross entropy, Bayesian inference, stochastic approximation, matrix calculus, universal approximation | Explicit prerequisite titles also admit probability, calculus, tensor and vector-space articles |
| Generative models | Autoencoder, latent variable, generative adversarial network, score matching, next-token prediction | GAN and perplexity have contextual alternatives; ordinary physical diffusion is insufficient |
| Language and safety | Language model, BERT-family terms, byte-pair encoding, word embedding, prompting, RAG, foundation model, RLHF | BERT, GloVe, RAG, hallucination and alignment need relevant context when the term is ambiguous |
| Reinforcement learning | Markov decision process, Q-learning, Bellman equation, policy gradient, actor-critic, AlphaGo | Generic agent, reward and policy are not independent broad triggers |
| Efficiency | Knowledge distillation, model compression, low-rank adaptation, GPU/TPU terminology, vector databases, nearest-neighbor search | LoRa radio, ordinary adapters and garden pruning do not qualify by their bare names |

The additional umbrella rules deliberately admit articles mentioning artificial
intelligence, machine learning, pattern recognition, natural language processing,
computer vision and related application fields. This helps admit relevant
articles whose first paragraph does not name one of the narrower modern
architectures.

The mathematical prerequisite rules are deliberately broader than direct AI
content. Some retained articles will primarily concern statistics, mathematics,
signal processing or hardware. Their useful passages still face the 40-query
dense gate and the later quality review. Removing these families to reduce
volume would be a scope decision, not an automatic accuracy improvement.

There is no rule accepting every occurrence of `model`, `training`, `learning`,
`network`, `foundation`, `agent` or `policy`. Full phrases and explicit context
provide the admission evidence. For ambiguous abbreviations, the first policy
generally allows a relevant cue within 160 characters in either order. It also
recognizes whitespace and common hyphen/dash variants and uses Unicode-aware,
case-insensitive Python regex matching.

The rules are an initial recall-oriented policy, **not a learned classifier or a
validated recall guarantee**. A regex matching its corresponding query text
checks configuration coverage; it does not show that it finds all relevant
Wikipedia articles.

## Configurable article-quality minimums

The v2 campaign policy starts with **150 words of article prose**. The minimum
applies to the article body, including later paragraphs, rather than requiring
150 words in the opening paragraph. A concise introduction to a substantial
article is eligible. A matching title does not override a failed quality gate.

```json
{
  "implementation": "wikivector.article-screen.v2",
  "unknown_lead_action": "reject",
  "quality": {
    "min_article_words": 150,
    "min_article_bytes": 0,
    "min_article_sentences": 0,
    "reject_empty_lead": true,
    "reject_stub_templates": true,
    "max_scan_bytes": 262144,
    "unknown_quality_action": "reject"
  }
}
```

This is a settings excerpt; retain the `rules` and lead-extraction limits in the
complete checked-in JSON file.

| Setting | Meaning |
|---|---|
| `min_article_words` | Minimum words in the extracted article prose; `0` disables this minimum |
| `min_article_bytes` | Minimum UTF-8 bytes in that prose, not raw XML/wikitext bytes; `0` disables it |
| `min_article_sentences` | Minimum heuristic sentence count in that prose; `0` disables it |
| `reject_empty_lead` | Reject confidently empty leading prose independently of article length; an uncertain empty extraction follows the unknown-quality setting |
| `reject_stub_templates` | Reject recognized article stub templates in the inspected source |
| `quality.max_scan_bytes` | Bound the source inspected for prose quality and stub evidence |
| `unknown_quality_action` | `reject` or `keep` when the bounded inspection cannot establish that the minimums are met |
| `unknown_lead_action` | `reject` or `keep` when no regex matches and lead extraction is uncertain |

Enabled minimums are combined with **AND**. Setting the byte minimum to 1,024
and leaving the word minimum at 150 requires both. To compare a byte-only gate,
set the word minimum to zero. Sentence boundaries are a cheap heuristic, not an
NLP model; ten sentences can exclude useful concise technical explanations, so
the initial sentence minimum is disabled.

The explicit `unknown_quality_action: "keep"` option can admit an article whose
minimums could not be established; it does not override a measured failure. The
checked-in policy uses `reject`, so this exception is disabled.

The quality scan excludes template metadata, references, tables and other
nonprose where recognized. It does not count a large infobox as a long article.
The measurements are deterministic screening approximations, not a full
MediaWiki rendering. The evidence distinguishes complete measurements from
bounded/lower-bound counts. Reaching a scan bound before establishing a minimum
is reported as unknown quality, not as proof that the full article is short.
Stub detection is bounded too; it does not certify the absence of a marker
beyond the inspected prefix.

Quality inspection follows cheap title/lead screening and precedes passage
construction, model tokenization and embedding. Articles that already fail the
topical gate need no additional body inspection. Rejection reason counts thus
describe the first failed gate, not every property of every article.

These are operational starting points, not a gold standard for usefulness.
Inspect rejected samples, especially concise mathematical definitions, before
raising the floors. Change settings in a new policy file; the content hash
creates a distinct screening corpus and prevents resuming with mixed rules.

## Leading-paragraph uncertainty and the first pilot

Wikipedia leads can begin with templates, hatnotes, comments, infoboxes, links or
unusual formatting. The screener must distinguish a genuine nonmatching lead
from a lead it could not reliably extract.

Both checked-in policies limit the lead scan to **65,536 source bytes** and the
extracted lead to **4,096 characters**. Under the original v1 policy, an absent,
ambiguous or truncated lead admits the article with an `unknown_lead` reason
when no regex matches. Under the v2 campaign policy, uncertainty alone does not
admit it. Setting `unknown_lead_action` to `keep` restores that fallback, subject
to the separate quality gate. Increasing an extraction limit changes the policy
identity; it is not an invisible runtime tuning parameter.

The reported first pilot had 986 source pages, 654 eligible articles, 524
admissions and 522 unknown-only admissions. Its `admission_fraction` was
**524 / 654 = 80.12%**; just **2 / 654 = 0.31%** were actual regex admissions.
The 332 excluded source outcomes were outside the topical decision. The high
retention was therefore dominated by the fallback, not positive topical evidence.
Formatting uncertainty is not proof that an article is a stub.

Record unknown-lead counts separately from positive regex matches. A large
unknown fraction can explain why the reduced corpus remains large and can
identify a lead-extraction problem. It must not be reported as a large number of
confident topical matches. Inspect unknown examples before trying to reject
them: changing uncertainty from “keep” to “discard” can introduce a concentrated
class of false negatives.

The aggregate `unknown_leads` counter still means admissions whose decision reason is
`unknown_lead`. An article with both an uncertain lead and an actual regex match
is counted as a regex admission; its detailed decision still records the lead's
extraction status.

Screen summaries now give `regex_admitted_articles`, `regex_admission_fraction`,
`unknown_lead_admission_fraction`, `admitted_fraction_of_source_pages` and exact
primary `decision_counts`. `quality_checked_articles` identifies how many
provisional candidates received a quality check. The regex-admission count excludes articles that
matched a rule but failed quality. Each fraction names or documents its
denominator. Use `screen-diagnostics` on a partial or completed corpus to inspect
lead-reason counts and saved examples without rereading the XML or loading a
model; the runbook gives the command.

## Provenance and reproducibility

Keep the reduced corpus, source inventory, policy content/hash, implementation
identity, article decisions and downstream selection configuration together.
Rule IDs, descriptions, `query_ids` and `group_ids` explain the intended topic
coverage. These metadata fields do not change any query text or embedding.

For each retained match, preserve the matching rule IDs and whether the evidence
came from the title or lead. Keep failed source records, exclusions, confident
rejections and unknown-lead admissions distinguishable. Counts of regex matches
can overlap; their sum is not the number of admitted articles.

Keep original article/revision identity and full article source when producing
the reduced corpus. A reduced-file row number or its new file offset must not
become a substitute for the original Wikipedia identity. A downstream selected
passage should be traceable both to its source revision and to the policy that
admitted that article.

Freeze a policy version before comparing runs. Put revised rules in a new
versioned policy file and use the resulting distinct output identity. Do not
edit an accepted policy artifact in place or describe two different screening
policies as one resumed experiment. Keep the original 40-query bank unchanged
while evaluating this screen so that the measured difference can be attributed
to article admission.

## Measure savings before committing the whole experiment

The preprocessing pass must still read and decompress the source archives. Its
speed depends on bzip2 decompression, lead extraction, source checks and disk
throughput. Running independent shard screens in parallel can use several CPU
cores, but it can also contend for the same storage bandwidth. The number of
source shards limits useful shard-level concurrency. No GPU model is needed for
the screen itself.

For a bounded rollout, report source articles considered, admitted articles,
confident rejections, unknown-lead admissions, failures, reduced-file bytes and
full command wall time. Then measure candidate passages, embedded tokens,
selected passages, selected tokens and elapsed GPU-stage time on that reduced
corpus.

Use at least these comparisons:

- **Article retention:** admitted eligible articles divided by all eligible
  articles considered. Keep failures and source exclusions visible in the
  accounting.
- **Candidate passage retention:** passage candidates produced from screened
  articles divided by the candidates from the same unscreened source scope,
  when that reference is available.
- **Selected useful yield:** human-judged useful passages or tokens produced per
  full elapsed hour, including preprocessing.
- **Storage growth:** durable reduced-corpus and selected-output bytes, alongside
  temporary workspace and retained original archives.

Article retention is not passage retention: a few long admitted articles can
produce many passages. Neither ratio is topical recall. Compressed filename
ranges and archive sizes do not supply a reliable denominator for article or
passage coverage.

## Audit missed content, not just attractive matches

Once the article gate rejects an article, the dense stage cannot recover any of
its relevant passages. For a fixed relevance definition:

```text
overall recall = screen recall × dense-selection recall conditional on screen admission
```

This is the probability chain rule; it does not assume the stages are
independent. The screen's recall must be evaluated against relevant articles or
passages defined independently of its regex rules.

Use the already encoded archive prefix as a cheap comparative reference where
its source overlaps the screened input. Count how many passages that previously
qualified at 0.82 belonged to now-rejected articles, and inspect those losses.
This measures agreement with the old dense selector on that prefix. It is not
semantic recall, because the dense selector can itself miss relevant passages
or select irrelevant ones, and the prefix is not a random sample of all shards.

For a quick human audit, start with approximately **100 admitted articles and
200 confident rejections** from the frozen screen. Spread the samples across
the source shards and distinguish regex admissions from unknown-lead
admissions. Review the full article, or systematically sampled body sections,
when judging a rejection; reviewing only the title and lead would repeat the
screen's blind spot. Include mathematical prerequisites in the relevance rubric.

Draw the audit samples using a recorded random design or a predeclared hash
ordering. The built-in rejected sample uses a fixed seed and the lowest hashes;
treating it as approximately uniform assumes that hash order is unrelated to
relevance. Keep population and sample counts for each stratum so that
disproportionate sampling can be weighted correctly. A useful review set of
hand-picked failures is valuable for diagnosis but does not support an unbiased
corpus-recall estimate. Zero relevant articles in a small rejected sample does
not prove that the rejection rule is lossless, especially for rare topics.

Use this initial audit to find obvious rule or extraction mistakes. If rules
change, the inspected material becomes development data. Evaluate the revised
policy on a fresh source-article holdout or a fresh probability sample before
reporting comparative precision/recall. Keep all passages from one article on
the same side of that split.

For the later RAG/QLoRA comparison, freeze the screened corpus and record its
accepted source scope, unresolved failures, cutoff policy and audit results.
Evaluate retrieval/answer quality or training usefulness on independently held
out tasks. A smaller corpus finishing sooner is operationally useful, but its
downstream value and its lost topical coverage are separate measured outcomes.
