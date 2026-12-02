from __future__ import annotations

from decimal import Decimal

import pytest

from wikivector.identity import (
    IdentityError,
    canonical_document_id,
    canonical_json,
    config_hash,
    document_id,
    embedding_id,
    embedding_input_id,
    passage_id,
    release_id,
    revision_id,
    sha256_text,
    stable_id,
    validate_identifier,
)


def test_canonical_json_and_sha256_golden_vector() -> None:
    # Expected digest was independently checked with `openssl dgst -sha256`.
    payload = {"z": "x", "a": [1, 2.0, True, None, "é"]}
    assert canonical_json(payload) == '{"a":[1,2.0,true,null,"é"],"z":"x"}'
    assert (
        config_hash(payload) == "049f010116f197ad621bf5579ac0bfff0cd221d0582d138dfec164c7e6187e2b"
    )


def test_nested_dictionary_order_is_irrelevant() -> None:
    left = {"b": [{"z": 2, "a": 1}], "a": {"second": False, "first": "A"}}
    right = {"a": {"first": "A", "second": False}, "b": [{"a": 1, "z": 2}]}
    assert canonical_json(left) == canonical_json(right)
    assert config_hash(left) == config_hash(right)


def test_array_order_and_exact_scalar_values_are_significant() -> None:
    assert config_hash(["a", "b"]) != config_hash(["b", "a"])
    assert len({config_hash(value) for value in (1, 1.0, True, "1")}) == 4
    assert len({config_hash(value) for value in (0, 0.0, -0.0, False)}) == 4


def test_unicode_and_whitespace_are_not_implicitly_normalized() -> None:
    assert canonical_json({"数学": "é"}) == '{"数学":"é"}'
    assert sha256_text("é") != sha256_text("e\u0301")
    assert sha256_text("text") != sha256_text("text ")
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        {"nested": [float("nan")]},
        {1: "integer key"},
        {True: "boolean key"},
        b"bytes",
        (1, 2),
        {1, 2},
        Decimal("1.0"),
        object(),
        "\ud800",
        {"\udfff": "invalid key"},
    ],
)
def test_non_json_or_nonfinite_configuration_is_rejected(value: object) -> None:
    with pytest.raises(IdentityError):
        canonical_json(value)
    with pytest.raises(IdentityError):
        config_hash(value)


def test_cycles_are_rejected_but_shared_substructures_are_valid() -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(IdentityError, match="cycle"):
        canonical_json(cyclic)
    shared = {"language": "en"}
    assert canonical_json([shared, shared]) == '[{"language":"en"},{"language":"en"}]'


def test_excessive_nesting_is_rejected_with_a_validation_error() -> None:
    nested: object = None
    for _ in range(66):
        nested = [nested]
    with pytest.raises(IdentityError, match="nesting"):
        canonical_json(nested)


def test_document_golden_vector_freezes_domain_envelope() -> None:
    assert document_id("enwiki", 42) == (
        "document:v1:a89ae38d6eeea5f552a4bea089df21cad78cd44a03d6908a2cb9beffe2fd8db3"
    )


def test_domain_and_structured_field_boundaries_prevent_aliasing() -> None:
    assert stable_id("document", {"a": "x"}) != stable_id("revision", {"a": "x"})
    assert stable_id("input-spec", ["ab", "c"]) != stable_id("input-spec", ["a", "bc"])
    assert stable_id("input-spec", {"a": "b"}) != stable_id("input-spec", {"b": "a"})


@pytest.mark.parametrize("kind", ["", "Document", "bad:kind", "with_space", "bad-", "x" * 65])
def test_invalid_identity_domains_are_rejected(kind: str) -> None:
    with pytest.raises(IdentityError):
        stable_id(kind, {})


@pytest.mark.parametrize(
    "identifier",
    [
        "document:v2:" + "a" * 64,
        "document:v1:" + "A" * 64,
        "document:v1:" + "a" * 63,
        "document:v1:" + "a" * 64 + "\n",
        "document:" + "a" * 64,
    ],
)
def test_noncanonical_identifiers_are_rejected(identifier: str) -> None:
    with pytest.raises(IdentityError):
        validate_identifier(identifier)


def test_identifier_kind_validation_preserves_valid_identifier() -> None:
    identifier = document_id("enwiki", 123)
    assert validate_identifier(identifier, "document") == identifier
    with pytest.raises(IdentityError, match="kind revision"):
        validate_identifier(identifier, "revision")


def test_document_identity_uses_wiki_and_page_id_instead_of_title() -> None:
    before_move = {"wiki": "enwiki", "page_id": 17, "title": "Old title", "namespace": 0}
    after_move = {"wiki": "enwiki", "page_id": 17, "title": "New title", "namespace": 2}
    assert document_id(str(before_move["wiki"]), int(before_move["page_id"])) == document_id(
        str(after_move["wiki"]), int(after_move["page_id"])
    )
    # Equal titles in another language or on another page are different documents.
    assert document_id("enwiki", 17) != document_id("dewiki", 17)
    assert document_id("enwiki", 17) != document_id("enwiki", 18)


@pytest.mark.parametrize("page_id", [0, -1, True, 1.0, "1"])
def test_page_ids_must_be_positive_integers(page_id: object) -> None:
    with pytest.raises(IdentityError):
        document_id("enwiki", page_id)  # type: ignore[arg-type]


def test_revision_changes_without_changing_document_identity() -> None:
    document = document_id("enwiki", 42)
    original = revision_id(document, 101, sha256_text("original wikitext"))
    assert original != revision_id(document, 102, sha256_text("original wikitext"))
    assert original != revision_id(document, 101, sha256_text("corrected source content"))
    assert original != revision_id(document_id("enwiki", 43), 101, sha256_text("original wikitext"))


def test_snapshot_membership_does_not_change_passage_occurrence() -> None:
    # A dump contains observations; snapshot labels are deliberately not identity inputs.
    observations = [
        {"snapshot": "2026-10-01", "source_revision_id": 101},
        {"snapshot": "2026-11-01", "source_revision_id": 101},
    ]
    parser = stable_id("parser-spec", {"version": "parser-v1"})
    chunker = stable_id("chunking-spec", {"size": 128, "overlap": 32})
    passages = []
    for observation in observations:
        revision = revision_id(
            document_id("enwiki", 42), int(observation["source_revision_id"]), sha256_text("text")
        )
        canonical = canonical_document_id(revision, parser)
        passages.append(passage_id(canonical, chunker, 0, 0, 4, sha256_text("text")))
    assert passages[0] == passages[1]


def test_parser_chunking_offsets_and_occurrences_change_the_expected_ids() -> None:
    revision = revision_id(document_id("enwiki", 42), 101, sha256_text("texttext"))
    parser = stable_id("parser-spec", {"version": "parser-v1"})
    canonical = canonical_document_id(revision, parser)
    chunker = stable_id("chunking-spec", {"size": 128})
    text_digest = sha256_text("text")
    original = passage_id(canonical, chunker, 0, 0, 4, text_digest)
    assert canonical != canonical_document_id(
        revision, stable_id("parser-spec", {"version": "parser-v2"})
    )
    assert original != passage_id(
        canonical, stable_id("chunking-spec", {"size": 256}), 0, 0, 4, text_digest
    )
    assert original != passage_id(canonical, chunker, 1, 4, 8, text_digest)
    assert original != passage_id(canonical, chunker, 0, 0, 4, sha256_text("Text"))


@pytest.mark.parametrize(
    "start,end,ordinal", [(-1, 4, 0), (0, 0, 0), (4, 4, 0), (5, 4, 0), (0, 4, -1)]
)
def test_passage_span_and_ordinal_are_validated(start: int, end: int, ordinal: int) -> None:
    with pytest.raises(IdentityError):
        passage_id(
            stable_id("canonical-document", {}),
            stable_id("chunking-spec", {}),
            ordinal,
            start,
            end,
            sha256_text("text"),
        )


def test_embedding_input_and_computation_have_separate_identities() -> None:
    input_spec = stable_id("input-spec", {"template": "passage: {text}"})
    encoder = stable_id("embedding-space", {"revision": "a" * 40, "dimension": 768})
    encoded_input = embedding_input_id(input_spec, "passage", "passage: text")
    original = embedding_id(encoder, encoded_input)

    # Identical rendered inputs can be reused across distinct passage occurrences.
    assert encoded_input == embedding_input_id(input_spec, "passage", "passage: text")
    assert encoded_input != embedding_input_id(input_spec, "query", "passage: text")
    assert encoded_input != embedding_input_id(input_spec, "passage", "passage: changed")
    assert encoded_input != embedding_input_id(
        stable_id("input-spec", {"template": "passage: {text}", "version": 2}),
        "passage",
        "passage: text",
    )
    assert original != embedding_id(
        stable_id("embedding-space", {"revision": "b" * 40, "dimension": 768}), encoded_input
    )


def test_wrong_identity_domains_cannot_be_used_as_references() -> None:
    with pytest.raises(IdentityError):
        revision_id(stable_id("release", {}), 1, sha256_text("text"))
    with pytest.raises(IdentityError):
        canonical_document_id(stable_id("revision", {}), stable_id("input-spec", {}))
    with pytest.raises(IdentityError):
        embedding_id(stable_id("input-spec", {}), stable_id("embedding-input", {}))


def test_release_identity_changes_with_frozen_contents() -> None:
    original = {"schema_version": 1, "shards": ["shard-a", "shard-b"], "embedding_space": "space-a"}
    reordered_keys = {
        "embedding_space": "space-a",
        "shards": ["shard-a", "shard-b"],
        "schema_version": 1,
    }
    assert release_id(original) == release_id(reordered_keys)
    assert release_id(original) != release_id({**original, "shards": ["shard-a", "shard-c"]})
    assert release_id(original) != release_id({**original, "embedding_space": "space-b"})
