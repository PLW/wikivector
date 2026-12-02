# Phase 1: records, identities, filters and interfaces

Version 0.2.0 implements the boundaries needed before parsing and embedding a
Wikipedia dump. It extends the working Phase 0 environment with frozen schema
version 1 records and offline validation. No database or encoder model is needed
to exercise these boundaries.

## Modules and responsibilities

| Module | Responsibility |
|---|---|
| `contracts.py` | Strict frozen records, content identities and cross-record validation |
| `config.py` | Existing runtime configuration plus strict JSON loading, full embedding compatibility and versioned threshold resolution |
| `identity.py` | Versioned canonical JSON, SHA-256 hashes and domain-separated identities |
| `filters.py` | One validated equality/inclusion language, CPU predicate and Qdrant REST translation |
| `protocols.py` | Small `Source`, `Encoder`, `ArtifactStore` protocols; source-content and encoder-output guards |

The core record/config/identity/filter modules do not import Torch, Transformers,
Hugging Face Hub or database clients. Protocol output validation uses NumPy.
`tests/fakes.py` contains the deterministic test encoder; its declared
`test-fake` space cannot be mistaken for a real semantic encoder.

## Identity rules that downstream stages must preserve

| Identity | Inputs | Intentionally excluded |
|---|---|---|
| Document | Wiki identifier and numeric MediaWiki page ID | Title, article namespace, dump snapshot |
| Revision | Document ID, numeric source revision ID, exact source-content SHA-256 | Snapshot membership |
| Canonical document | Revision ID and parser specification ID | Execution host and snapshot |
| Passage occurrence | Canonical-document ID, chunking specification ID, ordinal, Unicode span and text SHA-256 | Dump snapshot and embedding model |
| Embedding input | Input specification ID, role and exact rendered text | Passage occurrence ID |
| Embedding computation | Embedding-space ID and embedding-input ID | Host, batch size and storage root |
| Release | Snapshot IDs, full embedding spec, shard-manifest references and receipt IDs | Its own ID, wall-clock creation time and external archive root |

This distinguishes repeated text from repeated occurrences. Two passages with
identical rendered input may share an embedding computation, while their source
occurrences remain distinct. An unchanged source revision encountered in another
snapshot retains its passage IDs when parser/chunker specifications are unchanged.
Meaningful parser, chunker, rendering or encoder changes require changed specs.

Configuration hashing uses WikiVector canonical JSON v1: sorted object keys,
compact UTF-8 serialization, preserved array order, and no implicit Unicode
normalization. It is not an implementation of RFC 8785. Nonfinite values and
unsupported Python objects fail. Callers serialize records using
`model_dump(mode="json")` before hashing; credentials and machine-specific
runtime configuration do not belong in extraction/embedding specification hashes.

## Query validation and compatibility

Every query embeds a complete `EmbeddingSpec`, has a nonempty ordered phrase
list, and gives each phrase a unique ID. Each phrase must provide exactly one
finite cosine threshold in `[-1, 1]` or an explicit versioned policy reference.

`resolve_query` requires both the corpus embedding specification and the actual
encoder's advertised specification. Model/tokenizer revisions, implementation,
input formatting, pooling, dimension, normalization and numerical settings must
all agree. A matching dimension is insufficient. Device and batch size are
runtime settings; changing compute dtype is a new declared embedding space.

Policies resolve by `(policy_id, version)`, with no `latest` fallback. A policy
must belong to the same embedding space. `ResolvedQuery` stores effective
thresholds and has its own ID, so changed policy values cannot silently reuse
the same resolved identity. Policy registries themselves should be immutable;
the extra resolved identity makes accidental reuse detectable.

```python
from pathlib import Path

from wikivector.config import load_query, load_record
from wikivector.contracts import EmbeddingSpec, Release, ThresholdPolicy

examples = Path("examples/phase1")
release = load_record(examples / "release.json", Release)
encoder_spec = load_record(examples / "embedding_spec.json", EmbeddingSpec)
policy = load_record(examples / "threshold_policy.json", ThresholdPolicy)

resolved = load_query(
    examples / "query_spec.json",
    corpus_embedding=release.embedding,
    encoder_embedding=encoder_spec,
    policies=(policy,),
)
print(resolved.resolved_query_id)
```

This example validates metadata without constructing an encoder. The fixture
thresholds are illustrative values, not calibrated topical-relevance thresholds.

The current query semantics are the union of passages meeting at least one
phrase's inclusive `score >= threshold`, after the metadata filter. There is no
top-k limit in that definition. The full-corpus scan/selection engine is a later
phase. `exact` versus `ann` selection metadata is deliberately distinct: the
latter cannot claim exhaustive coverage, and neither proves semantic recall.

## Shared metadata-filter boundary

Use `Passage.filter_metadata()` for both CPU selection and Qdrant payloads.
Supported fields are document/revision/passage IDs, language, namespace, title,
section path, categories and redirect status. Conditions use equality or
inclusion and are combined with AND. An empty filter matches all passages.

Matching is exact and case-sensitive. An array satisfies a condition if one
correctly typed element matches. Absent, null and empty values fail a condition;
booleans do not act as integers. Unsupported fields, operators, null operands,
mixed inclusion types and boolean inclusion fail validation. Only boolean
equality is supported in v1. Translation produces plain Qdrant REST JSON and
does not require the Qdrant client or a running service.

## Protocol boundaries

`Source.iter_revisions(snapshot)` yields `SourceItem` records containing a
validated revision and exact source text. Snapshot membership is recorded
separately, keeping identity independent of the dump in which it was seen.

`Encoder.specification` declares the actual implementation and space;
`Encoder.encode(rendered_inputs)` returns vectors in input order. The inputs
already contain their declared query/passage formatting. The implementation
must not add prefixes twice or silently download missing weights. The boundary
guard checks shape, dtype, finite values and L2 norms; it does not evaluate
retrieval quality. Production rendering/tokenization/model execution remain
later-phase implementations governed by the frozen specifications.

`ArtifactStore.publish(source, artifact)` and `restore(artifact, destination)`
define immutable, checksum-verified transfer boundaries. The root URI belongs
to backend configuration; manifest paths remain relative. No Mac, S3 or Lambda
storage backend is implemented in Phase 1. Metadata-only validation must never
be reported as successful remote publication.

## Reviewed examples and schemas

`examples/phase1/catalog.json` names 25 complete JSON examples. They form a
connected synthetic graph with two source articles and two passages, including
an AI passage and an unrelated harbor passage. The same revision appears in two
snapshot memberships. Nine referenced payload/manifest files have checked byte
counts and SHA-256 hashes. Vector data is produced by the deterministic fake.

`schemas/v1/` contains 21 exported JSON Schemas. They describe structure and local
constraints; some invariants require Python validators, including unique phrase
IDs, threshold/policy exclusivity, derived IDs and cross-record relationships.
Use the supported loaders/constructors and graph validators at those boundaries.

The normal gate reads the committed examples; it does not regenerate expectations:

```bash
python scripts/contract_examples.py
```

The maintainer-only regeneration command is explicit:

```bash
python scripts/contract_examples.py --write
```

Review changes to examples, schemas, IDs and compatibility tests before freezing
a changed contract. A deliberate incompatible schema or canonical-identity change
requires a new version; changing the package version alone is insufficient.

JSON loading rejects duplicate keys, nonfinite numbers and files above the 2 MiB
configuration limit. Runtime YAML rejects duplicate keys and aliases; use the
existing explicit `extends` mechanism. This bounded loader is for records and
configuration, not large JSONL corpus shards.

## Upgrade an already qualified A10

The source archive excludes private `deploy/*.env` files, caches, mutable service
state and reports. Retain your existing generated environment and working data.
After updating source files in the checkout:

```bash
make WV_TARGET=a10 dev-build
make WV_TARGET=a10 check
```

`make check` runs lint, format checks, strict types including protocol conformance,
fixture verification, the contract-example graph check, all unit tests and CPU
doctor in the shared image with networking disabled. `make contracts-check` runs
the example gate alone. Model downloads and service/GPU checks remain explicit
separate commands. The dependency lock and image pins are unchanged from 0.1.1.

## Primary implementation references

- [Pydantic strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/)
- [Pydantic model configuration](https://docs.pydantic.dev/latest/api/config/)
- [Qdrant filtering](https://qdrant.tech/documentation/search/filtering/)
- [Qdrant payload types and arrays](https://qdrant.tech/documentation/concepts/payload/)
