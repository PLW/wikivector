# Phase 2: construct traceable passages

Version 0.3.0 implements the supplied Phase 2 specification. This is the third
milestone after Phase 0 infrastructure and Phase 1 contracts. Development and
deployment use the same Linux amd64 image on Lambda A10 and H100.

## 1. Update through Git

This change was developed from the tested Phase 1 branch,
`phase/01-contracts` at `807f3c49899bb676f3c9dc9d63c5be42e1c7ccb0`.
At implementation time, `main` still contained Phase 0. The Phase 2 pull request
therefore targets Phase 1. A merge commit for Phase 1 preserves this ancestry;
after that merge, retarget the Phase 2 PR to `main`. If Phase 1 is instead
squashed or rebased during merge, replay the Phase 2-only commit onto the new
`main` before retargeting. Do not apply another complete tarball over the checkout.

On the A10, inspect the working tree before switching:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch --track origin/phase/02-traceable-passages
```

If the local Phase 2 branch already exists, use these commands instead of
creating it again:

```bash
git switch phase/02-traceable-passages
git pull --ff-only origin phase/02-traceable-passages
```

Commit or separately preserve intentional local edits before switching when
Git reports conflicts. Existing private `deploy/a10.env`, artifact roots,
tokenizer caches and database data are not replaced by this update. Existing
environment files may retain their previous image tag; `make dev-build`
rebuilds that configured tag with version 0.3.0. Image identity comes from its
actual image ID and source/lock labels, not the spelling of the tag.

## 2. Build and run the offline gate

```bash
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

`make check` runs Ruff, formatting checks, strict mypy, original fixture hashes,
Phase 1 contract examples, Phase 2 examples, unit tests with sockets disabled,
and CPU doctor. Every command uses the packaged `tool` image with
`network_mode: none` and `--no-deps`; no PostgreSQL/Qdrant startup, model weights
or GPU access is required. A cached actual tokenizer is not required by this gate.

The shared lock adds only `mwparserfromhell==0.7.2`; existing dependency versions
remain pinned. Core interfaces now type-check the real JSONL adapter and the
lightweight tokenizer protocol as well as the original source/encoder/artifact
boundaries. Registered pytest markers remain strict.

## 3. Fetch tokenizer assets explicitly

```bash
make WV_TARGET=a10 tokenizer-fetch
```

This command requests only these files from `intfloat/e5-base-v2` at immutable
revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`:

- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `vocab.txt`

The download writes a manifest with each file's length and SHA-256. It does not
request `model.safetensors` or another weight file. A previously fetched complete
model snapshot can be recorded without a network request:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  python scripts/fetch_tokenizer.py --record-cached
```

`--record-cached` establishes an integrity receipt for current local files; the
receipt is not an independently signed origin attestation. Ordinary cache checks
use `--verify-only` and never rewrite an existing receipt.

## 4. Run the actual-tokenizer gate offline

```bash
make WV_TARGET=a10 tokenizer-check
```

The script first verifies the five files and then selects the real-tokenizer
integration tests with sockets disabled. The tests fail if the cache is absent;
they never silently download, skip the gate, or use a toy tokenizer instead.
The cache directory is exposed as `WV_TOKENIZER_CACHE` in Compose.

The adapter opens `tokenizer.json` directly through the locked `tokenizers`
package. It imports no Torch, Transformers model or Hugging Face Hub client.
Saved truncation and padding are disabled, and subsequent attempts to enable
either are rejected. The finite tokenizer limit and model positional limit are
both checked; the smaller is the usable capacity, 512 for this snapshot.

The controlled boundary cases check exact token IDs, Unicode offsets, complete
512/513-token query acceptance/rejection, nonadditive token boundaries, bounded
metadata, full-input rechunking, exact overlap and golden passage examples.

## 5. Build the attributed article fixtures

```bash
make WV_TARGET=a10 passages-demo RUN_NAME=phase2-review1
```

Choose a new run name for another build. Existing output directories are never
overwritten. The demo verifies the tokenizer cache, exports the four bundled
revision-pinned articles to JSONL, and constructs their passages offline:

- Harbor, the unrelated control;
- Large language model;
- Transformer (deep learning);
- Vector space, a supporting mathematics topic.

The source export retains attribution, license, contributor-history URL,
revision permalink, timestamp, page ID and exact original wikitext. The source
bytes must match the existing fixture manifest. No Wikipedia fetch occurs.

Within the container, outputs live under
`/data/artifacts/phase2/phase2-review1/`. On the host, that path is relative to
the artifact root configured in `deploy/a10.env`.

| Output | Purpose |
|---|---|
| `source/source.jsonl` | Input revisions with exact text and attribution |
| `source/source-snapshot.json` | Pinned source artifact and snapshot identity |
| `passages/source/source.jsonl` | Verified original input retained with the run |
| `passages/source-snapshot.json` | Snapshot record for the retained source; its dump path is relative to `passages/source/` |
| `passages/documents.jsonl` | Typed parsed documents, raw source, canonical blocks, sections and audit records |
| `passages/passages.jsonl` | Passage occurrences, input token IDs/counts, block fragments and neighbors |
| `passages/run.json` | Completion receipt, policy/tokenizer bindings, counts and artifact hashes |

The build verifies all source rows before yielding any. It stages work privately,
flushes data and directories, creates the destination exclusively, and publishes
`run.json` last. A directory without `run.json` is incomplete. These local
publication steps do not replace an external archive or make Lambda instance
storage persistent across deletion; use the existing storage plan for that.

## 6. Build a custom small JSONL source

The source adapter's record is `JsonlSourceRecord` in
`src/wikivector/source/fixtures.py`. Each line contains a validated Phase 1
`SourceRevision`, its exact decoded `text`, and optional attribution. Both the
source text hash and the enclosing artifact hash/size are checked. A snapshot
contains at most one revision per document; duplicates are rejected.

`snapshot_for_jsonl(path, wiki=..., name=...)` constructs a pinned
`SourceSnapshot`. `write_jsonl_snapshot(...)` writes new fixture JSONL and
validates it through the same reader. See `examples/phase2/` for concrete
records and `schemas/phase2/v1/` for their schemas.

The adapter deliberately limits files to 64 MiB, records to 4 MiB per line, and
snapshots to 10,000 documents. It validates the entire small source before the
pipeline proceeds. The full Wikipedia XML reader and resumable distributed
ingestion remain later work.

Use the installed CLI in the tool container:

```bash
bash scripts/compose.sh a10 run --rm --no-deps tool \
  wikivector passages \
    --source-root /data/artifacts/my-source \
    --snapshot /data/artifacts/my-source/source-snapshot.json \
    --output /data/artifacts/my-passage-run \
    --json
```

Optional `--input-policy`, `--chunking-policy`, and `--parser-spec` arguments
load strict JSON records. `--cache-dir` overrides the configured tokenizer cache.
No option enables automatic downloads or content truncation.

## 7. Parsing and provenance decisions

Raw and canonical positions are **half-open Unicode codepoint offsets**, the
same coordinate system as Python string slicing. They are not byte offsets or
token offsets. `SourceSpan` slices the unmodified wikitext; `CanonicalSpan`
slices the canonical document. Each stores the exact corresponding text and is
validated against its own coordinate domain.

Canonical blocks are joined by two LF characters. NFC/LF normalization is the
default; the original raw text remains unchanged. `verbatim` normalization is
also supported and changes parser identity. Raw blocks can contain syntax that
the parser could not safely transform.

| Material | Versioned policy |
|---|---|
| Headings | Typed section hierarchy plus canonical structural blocks; headings are explicitly excluded from body passage content and retained as metadata |
| Short definitions | Retained, with no arbitrary minimum-length filter |
| Inline and display math | TeX retained; display math also has a typed `math_tex` field |
| Lists and definitions | Item boundaries and markers retained |
| Ordinary tables | Typed labeled cells and canonical rows such as `Symbol: Q | Meaning: Queries` |
| Nested/spanning/ragged tables | Exact raw fallback plus `complex-table` flag |
| Unsupported templates/arguments | Exact raw fallback and quality flag with source references |
| Unsupported media/tags | Retained raw and flagged |
| Comments, references, reference lists, category assignments | Explicit exclusions; categories also become document metadata |
| Empty/formatting-only material | Audited exclusions; no empty canonical document or passage invented |

Raw provenance spans may overlap. A transformed canonical fragment references
the source block(s) that produced it; this is not a claim that wikitext cleaning
has a one-to-one character mapping. Validation reconstructs every stored span
and requires raw provenance/exclusions to account for the entire source.

`mwparserfromhell` does not expand MediaWiki templates or reproduce all server
rendering behavior. Its documented limitations are relevant here:
https://mwparserfromhell.readthedocs.io/en/latest/limitations.html . Retained raw
templates preserve information for later handling, but the canonical text is
not a fully rendered Wikipedia article. Quality flags support that later audit.

## 8. Input construction, chunking and identity

`EmbeddingInputBuilder` is the single formatting/token-count boundary shared by
the chunker and a future encoder. For example:

```text
passage: Title: Transformer
Section: Model > Attention
Attention combines values.
```

Metadata includes its labels and trailing separator in the 96-token budget;
the role prefix is separate. Only the metadata representation may be shortened.
Full title and section path remain in every prepared input and passage record.
The complete rendered string is tokenized again with special tokens, because
component token counts need not add across boundaries.

The defaults are a 384-token content target, a 48-token overlap upper target,
96 metadata tokens and 512 complete input tokens. The chunker prefers sentence
and block boundaries, keeps sections separate, and shortens windows as needed
to satisfy both the content and full-input budgets. The simple versioned
sentence rule is a deterministic heuristic, not a linguistic sentence model.

When a long sentence or atomic block cannot fit intact, the chunker splits it
without losing canonical content and records `sentence_split`,
`split_atomic_block`, or `codepoint_boundary_fallback` as applicable. It first
tries sentence-aligned overlap; token-aligned/reduced/unavailable overlap is
explicitly flagged. Neighbor links make ordered context recovery possible.
Splitting a very long table row can leave its labels in an earlier fragment;
the typed block and neighboring passages preserve the complete row for recovery.
If normal candidates cannot advance, the chunker checks later Unicode endpoints
and marks `nonmonotone_window_fallback` when one fits. This handles genuine
WordPiece boundary effects under tight custom policies. The exceptional search
can be quadratic in remaining text length; it is local recovery, not a globally
optimal partition search. Default successful windows do not incur that search.

Every eligible canonical character must be covered by the union of passage
spans. Each passage must make forward progress, stay within one eligible section
run, reconstruct as an exact canonical slice, and link reciprocally to neighbors.
No tokenization path silently truncates content. Overlong queries raise an error
asking the caller to split phrases explicitly.

Phase 1 schema versions and historical identity rules remain readable. The new
input policy hashes all metadata/prefix/budget choices into its effective
`EmbeddingInputSpec`. The effective `ChunkingSpec` additionally binds that policy,
the sentence/window algorithm, tokenizer repository/revision and actual capacity.
Changing those choices changes derived passage IDs. An unchanged revision in
another snapshot retains its passage IDs. Source/page identity never depends
solely on a document title.

The future encoder must validate its `EmbeddingSpec` against this builder and
consume the prepared text/token IDs without adding another prefix. The
deterministic test encoder and toy tokenizers prove plumbing only; they make no
claim about topical recall or embedding quality.

## 9. Promotion and acceptance

On H100, use the same commit and lock, initialize the separate H100 roots, then
run the same sequence with `WV_TARGET=h100`. Preserve or explicitly fetch the
same pinned tokenizer assets in that environment. No H100-specific parser or
input policy is introduced.

Run the independent GPU preflight after rebuilding the application image:

```bash
make WV_TARGET=a10 gpu-doctor
make WV_TARGET=a10 image-info
```

The parser/tokenizer tests are CPU work; passing them does not establish driver
or container GPU access. `doctor --device cpu --json` can still warn that the
full model cache is absent after tokenizer-only fetch; that is expected because
weights are unnecessary for Phase 2. Request `--services` only when the optional
database services are intentionally running.

CI retains the automatic offline CPU workflow and adds a manually dispatched
`wikivector-cached-tokenizer` workflow. The latter separates network-enabled
tokenizer preparation from offline integration and the fixture passage build.
Review `docs/PHASE2_VALIDATION.md` and retain the A10 image/environment reports
before marking the deployment gate complete.
