# Metadata filter contract, version 1

The same validated `FilterSpec` is the input to the offline CPU predicate
`matches_filter` and the REST translator `to_qdrant_filter`. Neither imports
Qdrant, opens a connection, or downloads an encoder. The translator returns the
filter object, to be placed beneath a Qdrant request's `filter` key.

```json
{
  "schema_version": 1,
  "all": [
    {"op": "eq", "field": "language", "value": "en"},
    {"op": "eq", "field": "namespace", "value": 0},
    {"op": "in", "field": "categories", "values": ["Machine learning", "Statistics"]},
    {"op": "eq", "field": "is_redirect", "value": false}
  ]
}
```

## Supported fields and operations

| Metadata field | Query value type | Operations |
|---|---|---|
| `document_id`, `revision_id`, `passage_id` | String | `eq`, `in` |
| `language`, `title` | String | `eq`, `in` |
| `section_path`, `categories` | String | `eq`, `in` |
| `namespace` | Signed 64-bit integer | `eq`, `in` |
| `is_redirect` | Boolean | `eq` |

The registry describes exact keyword values. Ingestion should publish the same
flat field names. `section_path` and `categories` are normally arrays of strings;
other fields are normally scalars. No dotted keys or nested-object traversal are
supported. `section_path eq "Attention"` tests membership of that component,
not equality of the complete path or a subtree prefix.

## Explicit semantics

- Every condition in `all` must match. An empty `all` is match-all and translates
  to `{}`. A query's phrase list has its own independent nonempty requirement.
- `eq` matches an exact scalar value or at least one element of a stored array.
- `in` matches at least one of its nonempty, correctly typed query values against
  a scalar or at least one element of a stored array.
- Missing fields, `null`, empty arrays, and incompatible types do not satisfy a
  condition. Mixed stored arrays consider only elements of the correct type.
- Booleans and integers are distinct. `false` never matches integer `0`.
- Strings are case-sensitive. No trimming, case folding, substring matching or
  Unicode normalization occurs. Strings must be encodable as UTF-8.

These rules follow Qdrant's documented [exact match and match-any
semantics](https://qdrant.tech/documentation/search/filtering/) and [typed payload
matching](https://qdrant.tech/documentation/manage-data/payload/). Version 1 uses
only equality, match-any and conjunction, already available in the pinned
Qdrant 1.17.0 image. This module verifies the translation shape offline; it does
not claim a live-server compatibility test has run.

## Validation and immutability

Unknown fields, operators and extra keys fail validation. Float/string coercion
to integers, null query values, empty inclusion lists, boolean inclusion and
out-of-range integers fail. OR, NOT, ranges, prefixes, full-text search and
explicit null/existence tests are outside version 1.

JSON arrays round-trip into immutable Python tuples through
`FilterSpec.model_validate_json`. When constructing models directly from Python,
provide tuples; strict validation does not silently convert mutable lists.
Nested conditions are frozen as well. Filter condition order and inclusion
value order are preserved; no claim of logical-expression canonicalization is
made. Equality and inclusion compile into Qdrant `match.value` and `match.any`,
with the outer conjunction becoming `must`.

The unit tests use hand-labeled truth tables and literal expected REST objects.
They run without Qdrant, PostgreSQL or an encoder model.
