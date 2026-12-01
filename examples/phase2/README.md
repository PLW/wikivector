# Reviewed Phase 2 examples

These are original synthetic fixtures. The attention article contains useful AI
content, a short definition, explanatory math, lists, a labeled table, and an
unsupported template retained for audit. The harbor article supplies unrelated
content and Unicode text. Their `example.invalid` URLs are deliberate fixture
identifiers, not claims about Wikipedia revisions. The original texts use the
repository's MIT license.

## Files and independent review inputs

`attention.wiki`, `harbor.wiki`, and `reviewed_expectations.json` are hand-authored
review inputs. Regeneration never changes them. The expectation file records
exact canonical text, block kinds, section paths, selected raw-source spans,
source URLs, passage spans, metadata token counts, and actual pinned-tokenizer counts.

`source.jsonl` preserves both raw texts, source revisions, and attribution.
`source_snapshot.json` identifies that exact JSONL artifact by size and SHA-256.
The `*.source_revision.json`, `*.parsed.json`, and `*.chunked.json` files provide
individually reviewable records for each article. Policy files record the default
parser, input builder, tokenizer, and chunker; `query_input.json` demonstrates a
prepared query. `catalog.json` names and hashes every data artifact and exported
schema. The schemas live in `schemas/phase2/v1/`; the Phase 1 schemas are unchanged.

The six reviewed passage counts use the tokenizer from `intfloat/e5-base-v2` at
revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, with a 512-token complete input
limit. The full count includes the two-token `passage: ` prefix and two special
tokens. The component counts below happen to add for these examples; the builder
always measures the complete input independently because additivity is not a
general tokenizer property.

| Article / section | Canonical span | Content | Metadata | Complete input |
| --- | --- | ---: | ---: | ---: |
| Attention / lead | `[0, 48)` | 7 | 4 | 15 |
| Attention / Definition | `[62, 110)` | 20 | 7 | 31 |
| Attention / Components | `[124, 208)` | 16 | 7 | 27 |
| Attention / Components → Symbols | `[219, 322)` | 30 | 9 | 43 |
| Harbor / lead | `[0, 39)` | 7 | 4 | 15 |
| Harbor / Facilities | `[53, 176)` | 27 | 7 | 38 |

All spans use half-open Python Unicode-codepoint coordinates. Raw-source spans
index the original wikitext; canonical spans index the parsed document. They
have different coordinate systems. Structural headings remain in canonical text
with explicit exclusions, and all 12 eligible body blocks are covered.

## Offline verification

From the repository, with its pinned Python environment installed:

```bash
python scripts/phase2_examples.py
```

This is read-only. It checks artifact hashes, strict JSON round-trips, schema
parity, source reparsing, source-span reconstruction, passage coverage, neighbor
links, policy bindings, and the independent review expectations. It does not
open a tokenizer cache, load a model, or start a service.

The actual-tokenizer integration gate additionally verifies every recorded token
ID/count and reconstructs the same passages. Fetch tokenizer files explicitly
before this command; the tests fail if the pinned cache is missing:

```bash
WV_TOKENIZER_CACHE=/data/cache/huggingface/hub \
  python -m pytest tests/integration/test_passage_examples_integration.py \
  -m 'integration and model' --disable-socket
```

## Explicit regeneration

After an intentional implementation/schema change, review its effect on the
hand-authored expectations and then regenerate derived files:

```bash
python scripts/phase2_examples.py --write \
  --cache-dir /data/cache/huggingface/hub
```

This command uses the recorded local tokenizer files and never downloads weights
or tokenizer files. It writes only the generated Phase 2 records, their catalog,
and the Phase 2 schemas, then runs the offline verification gate. A change to
expected text, spans, or counts requires a separate deliberate edit to the
review file; regeneration does not approve such a change automatically.

These examples establish traceability and token accounting. They do not measure
semantic retrieval quality or the topical completeness of a Wikipedia subset.
