# Phase 1 record contracts

`wikivector.contracts` defines the v1 records used between pipeline stages. It
does no I/O and imports no model, database client, or GPU runtime. Each record
declares `schema_version: 1`, rejects extra fields and scalar coercion, and is
frozen. Collection fields are immutable tuples. JSON arrays become tuples via
`model_validate_json`; Python constructors require tuples. Existing model
instances are revalidated when they cross another record boundary.

Use ordinary constructors, `model_validate`, `model_validate_json`, or the
provided content-record `create` factories for validated inputs. Pydantic's
`model_construct` and `model_copy(update=...)` deliberately bypass validation of
the object being created and are not supported record-ingestion interfaces.

## Record families

| Family | Records | Main invariant |
|---|---|---|
| Source | `SourceSnapshot`, `SourceRevision`, `SnapshotMembership` | Dump membership is separate from page and revision identity |
| Extraction | `ParserSpec`, `ChunkingSpec`, `CanonicalDocument`, `Passage` | An occurrence links exact text and codepoint offsets to a canonical document |
| Embedding | `EmbeddingInputSpec`, `EmbeddingSpec` | Full model, tokenizer, input and numerical specifications identify a vector space |
| Query | `ThresholdPolicyRef`, `ThresholdPolicy`, `QueryPhrase`, `QuerySpec`, `ResolvedThreshold`, `ResolvedQuery` | Every phrase resolves to one finite threshold in its embedding space |
| Artifacts | `ArtifactRef`, `ShardReference`, `ShardManifest`, `StageReceipt`, `Release` | Relative paths, byte counts and hashes describe an immutable release |
| Selection | `SelectionManifest` | Declared coverage and effective thresholds are explicit and tied to a release |

Source timestamps must be timezone-aware. Source URLs are absolute HTTP(S)
URLs without credentials. Raw revision content and canonical/passage text
have SHA-256 digests. Canonical and passage text digests are validated against
their stored strings; validation of a raw revision digest needs the source
adapter's actual wikitext. Text hashing uses exact UTF-8. Passage offsets are
half-open Unicode codepoint intervals, not UTF-8 byte positions or token offsets.

`validate_document_source` checks document/source linkage and inherited
metadata. `validate_passage_document` checks linkage, metadata, bounds, and the
exact canonical text slice. Validating a record alone cannot prove an unloaded
referenced object exists.

## Identity and compatibility decisions

A document is identified by wiki and numeric page ID, so a title change does
not create another page identity. A source revision adds its numeric revision
ID and raw-content hash. Snapshot IDs never enter revision or passage IDs.
Canonical document identity adds the parser specification; passage occurrence
identity adds the chunker specification, ordinal, exact span, and text hash.
The parser contract assumes deterministic output for its pinned implementation
version and options. Any meaningful parser change requires a changed spec.

Every spec exposes a plain read-only identity property: `parser_spec_id`,
`chunking_spec_id`, `input_spec_id`, or `embedding_space_id`. These properties
are excluded from JSON, avoiding self-referential hashes and duplicate fields.

Embedding compatibility requires equality of the complete embedding-space ID.
That ID covers model and tokenizer repositories and full 40-hex revisions,
encoder kind and implementation version, pooling, dimension, normalization,
compute/storage dtypes, the cosine metric/range, and the complete input spec.
The input spec covers query/passage prefixes, optional title/section context,
separator, token limit, truncation, and implementation version. Equal dimensions
alone are insufficient. Device, batch size, cache paths, and artifact locations
are execution settings and are absent from this specification.

V1 requires normalized vectors and cosine scores in `[-1, 1]`. Real encoders
declare mean, CLS, or last-token pooling. The deterministic plumbing encoder is
explicitly `encoder_kind="test-fake"` with `pooling="none"`; it cannot claim the
identity of a real semantic encoder.

## Queries and threshold policies

A `QuerySpec` embeds its full `EmbeddingSpec` and contains a nonempty ordered
tuple of phrases with unique IDs. Each phrase has exactly one explicit threshold
or a `(policy_id, version)` reference. Booleans, strings, NaNs, infinities and
out-of-range thresholds fail validation. There is no implicit `latest` policy
or default threshold. Policy resolution and corpus/encoder compatibility checks
occur in the configuration layer before execution.

Selection semantics are the union of all phrases whose cosine score is greater
than or equal to the phrase threshold, after the shared metadata filter. V1
does not add a top-k cap to that definition. `ResolvedQuery` preserves phrase
order and records the effective threshold and policy reference for every phrase.
Its content ID changes when a resolved policy value changes, even if a caller
has incorrectly reused a policy name/version.

## Manifests, receipts, and releases

`ArtifactRef.path` is a clean relative POSIX path. Absolute paths, traversal,
backslashes, URL schemes, empty components and control characters are rejected.
An archive's bucket URL or local root is configured separately, so relocation
does not change a release identity. Changing a logical relative path does.

`ShardManifest` names the payload artifact and row count. Embedding shards also
require an embedding-space ID, dimension, storage dtype and a separate reference
to the passage-ID sequence in exact vector-row order. Row-ID uniqueness and
membership require reading those artifacts; schema validation does not claim to
establish them.

`Release.canonical_shards` and `Release.embedding_shards` refer to **serialized
ShardManifest JSON files**, not directly to data payloads. Each `ShardReference`
adds a required `shard_id` to an ArtifactRef and requires an `application/json`
media type. Thus the release binds both the stored manifest bytes and its
parsed content identity, including vector-row alignment metadata. Verify the
manifest bytes against their references before parsing. Then pass those
manifests, in reference order, to `validate_release_shards`. It checks counts,
ordered identity matches, unique shard IDs, compatible kinds, at least one
passage shard, exact vector-space/dimension/dtype agreement and equality of
total passage and embedding row counts.

Stage receipts pin stage name, implementation/version, configuration hash,
input references and output references. Releases pin snapshot IDs, full
embedding spec, shard-manifest references and receipt IDs. Content-record
`create` factories validate the payload and derive the stored ID. Loading
records independently validates that ID. These content identities include
ordered members and omit wall-clock timestamps, mutable archive roots, and
their own ID field. They provide reproducibility metadata, not proof that
artifacts were durably uploaded.

## Selection completeness is a declared execution scope

A selection manifest identifies its release, original and resolved queries,
embedding space, effective thresholds, output references and counts. Counts
refer to passages eligible under the query's metadata filter. An `exact` result
must declare `exhaustive-for-release` and have `scanned_passages == total_passages`.
An `ann` result must declare `candidate-only`. In either case,
`selected_passages <= scanned_passages <= total_passages`.

These checks reject contradictory metadata; they do not prove that a worker
actually scanned those rows or that embeddings capture every semantically
useful passage. `validate_selection_context` also checks the manifest against
the supplied release and resolved query, including their space and thresholds.
