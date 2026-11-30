# Identity contract, version 1

Identities describe content and the specifications that produced it. Snapshot
membership, display titles and storage locations are separate provenance fields.
The functions in `wikivector.identity` use only the Python standard library and
do not import an encoder, service client or numerical runtime.

## Canonical configuration hashing

`canonical_json` implements **WikiVector canonical JSON v1**. This is a project
format, not an assertion of RFC 8785/JCS compatibility:

- Accepted values are the built-in JSON types: null, booleans, integers, finite
  floats, strings, lists and dictionaries with string keys.
- Dictionary keys are sorted by Unicode code-point order. Dictionary insertion
  order therefore has no effect, at any nesting depth.
- List order is significant. Callers must put unordered collections in a
  specified order before hashing; the hash function never guesses which lists
  represent sets.
- JSON separators are compact, and non-ASCII text remains UTF-8. No case,
  whitespace, or Unicode normalization is implicit. Lone surrogate code points
  are rejected.
- Python JSON v1 numeric spelling is retained: `1`, `1.0`, `0.0`, `-0.0`, and
  `true` are distinguishable. Schema validation should establish the intended
  scalar type before hashing a configuration.
- Nonfinite numbers, non-string keys, tuples, sets, bytes, custom objects,
  container cycles and nesting beyond 64 levels are rejected. Repeated shared
  substructures are allowed when they do not form a cycle.

`config_hash(value)` is the lowercase SHA-256 digest of this serialized UTF-8
text. Pydantic records must be passed explicitly as `model_dump(mode="json")`;
there is no fallback to object strings or a custom encoder that might silently
drop fields. Runtime secrets and machine-specific paths belong outside a
portable processing specification.

The project targets Python 3.12. A future change to canonical serialization
requires an identity-format version change and a migration decision. Existing
golden vectors freeze both representative serialized text and digest results.

## Identity domains and dependencies

`stable_id(kind, payload)` hashes the following canonical envelope:

```json
{
  "domain": "wikivector.identity",
  "identity_version": 1,
  "canonical_json_version": 1,
  "kind": "document",
  "payload": {"wiki": "enwiki", "page_id": 42}
}
```

It returns `kind:v1:<lowercase SHA-256>`. Including the kind in both the envelope
and readable prefix prevents identities from different domains from aliasing
merely because their payloads happen to match.

| Identity | Inputs that determine it | Deliberately separate |
|---|---|---|
| `document` | Wiki database identifier and positive MediaWiki page ID | Title, article namespace, revision and dump snapshot |
| `revision` | Document ID, positive source revision ID, exact source-content SHA-256 | Snapshot membership and where bytes were retrieved |
| `canonical-document` | Revision ID and parser specification ID | Chunking and encoder configuration |
| `passage` | Canonical document ID, chunking specification ID, occurrence ordinal, character span and exact text SHA-256 | Embedding model, snapshot membership and storage location |
| `embedding-input` | Input specification ID, query/passage role, exact rendered input text SHA-256 | Passage occurrence ID |
| `embedding` | Embedding-space ID and embedding-input ID | Which passage occurrences reuse the vector |
| `release` | The release record's explicitly selected immutable identity payload | Its own ID and any metadata intentionally kept outside that payload |

Specification IDs use the same function, with domains `parser-spec`,
`chunking-spec`, `input-spec`, and `embedding-space`. Reference validation checks
the expected domain, format version and digest spelling.

## Consequences for pipeline behavior

A Wikipedia page moved to a new title or article namespace retains its document
identity because MediaWiki page IDs are scoped by the wiki, not by display title.
The same title on two wiki pages does not make them the same document.

An unchanged source revision observed in a later snapshot retains its revision,
canonical document and passage IDs when parsing and chunking specifications are
unchanged. Snapshot membership must therefore be represented as provenance or
a separate association rather than placed in those identity payloads.

Changing the parser specification changes the canonical document and all its
passage IDs. Changing chunking changes passage IDs, including coincidentally
unchanged text spans. Passage spans are half-open `[char_start, char_end)`
intervals measured in Unicode code points in canonical text, not UTF-8 bytes or
tokenizer offsets. The ordinal and span distinguish repeated occurrences of the
same passage text.

Changing an input rendering specification changes the embedding-input ID even
when a particular example renders to the same text. Changing a model revision,
tokenizer or another declared embedding-space property changes the embedding
identity. Identical rendered inputs under the same input specification and role
can share an embedding while retaining separate passage occurrences.

Hashes identify inputs, not execution correctness. A corrupted output is caught
by its artifact checksum; nondeterministic execution under an unchanged declared
specification must not be hidden by inventing a new identity after the fact.
Release construction must supply the documented immutable payload. The helper
does not omit timestamps, sort shards or strip fields on a caller's behalf.
