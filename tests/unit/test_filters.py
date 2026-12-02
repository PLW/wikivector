from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from wikivector.filters import EqFilter, FilterSpec, InFilter, matches_filter, to_qdrant_filter


def specification(*conditions: dict[str, object]) -> FilterSpec:
    return FilterSpec.model_validate_json(
        json.dumps({"schema_version": 1, "all": list(conditions)})
    )


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"language": "en"}, True),
        ({"language": "de"}, False),
        ({"language": "EN"}, False),
        ({"language": " en "}, False),
        ({}, False),
        ({"language": None}, False),
        ({"language": []}, False),
        ({"language": ["de", "en"]}, True),
        ({"language": ["de", "fr"]}, False),
        ({"language": ("de", "en")}, True),
        ({"language": [None, 1, "en"]}, True),
        ({"language": 1}, False),
        ({"language": {"value": "en"}}, False),
        ({"language": [["en"]]}, False),
        ({"language": "english"}, False),
    ],
)
def test_language_equality_truth_table(metadata: dict[str, object], expected: bool) -> None:
    spec = specification({"op": "eq", "field": "language", "value": "en"})
    assert matches_filter(spec, metadata) is expected


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"categories": "Machine learning"}, True),
        ({"categories": ["History", "Natural language processing"]}, True),
        ({"categories": ["History", "Geography"]}, False),
        ({"categories": ["machine learning"]}, False),
        ({"categories": []}, False),
        ({"categories": None}, False),
        ({}, False),
        ({"categories": [True, 1, "Machine learning"]}, True),
        ({"categories": [["Machine learning"]]}, False),
    ],
)
def test_category_inclusion_truth_table(metadata: dict[str, object], expected: bool) -> None:
    spec = specification(
        {
            "op": "in",
            "field": "categories",
            "values": ["Machine learning", "Natural language processing"],
        }
    )
    assert matches_filter(spec, metadata) is expected


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"namespace": 0, "is_redirect": False}, True),
        ({"namespace": 1, "is_redirect": False}, False),
        ({"namespace": 0, "is_redirect": True}, False),
        ({"namespace": "0", "is_redirect": False}, False),
        ({"namespace": 0.0, "is_redirect": False}, False),
        ({"namespace": False, "is_redirect": False}, False),
        ({"namespace": 0, "is_redirect": 0}, False),
        ({"namespace": 0}, False),
        ({"is_redirect": False}, False),
        ({"namespace": [1, 0], "is_redirect": [True, False]}, True),
        ({"namespace": [False], "is_redirect": [0]}, False),
    ],
)
def test_integer_boolean_and_conjunction_truth_table(
    metadata: dict[str, object], expected: bool
) -> None:
    spec = specification(
        {"op": "eq", "field": "namespace", "value": 0},
        {"op": "eq", "field": "is_redirect", "value": False},
    )
    assert matches_filter(spec, metadata) is expected


def test_integer_inclusion_uses_typed_values() -> None:
    spec = specification({"op": "in", "field": "namespace", "values": [0, 14]})
    for metadata, expected in [
        ({"namespace": 0}, True),
        ({"namespace": 14}, True),
        ({"namespace": 1}, False),
        ({"namespace": [1, 14]}, True),
        ({"namespace": False}, False),
        ({"namespace": "14"}, False),
    ]:
        assert matches_filter(spec, metadata) is expected


def test_section_path_equality_matches_a_component_not_the_entire_path() -> None:
    spec = specification({"op": "eq", "field": "section_path", "value": "Attention"})
    assert matches_filter(spec, {"section_path": ["Architecture", "Attention"]})
    assert not matches_filter(spec, {"section_path": ["Architecture/Attention"]})


def test_empty_conjunction_is_explicit_match_all() -> None:
    spec = FilterSpec()
    assert matches_filter(spec, {})
    assert matches_filter(spec, {"unknown": None})
    assert to_qdrant_filter(spec) == {}


def test_qdrant_translation_is_a_hand_reviewed_rest_filter() -> None:
    spec = specification(
        {"op": "eq", "field": "language", "value": "en"},
        {"op": "in", "field": "namespace", "values": [0, 14]},
        {"op": "eq", "field": "is_redirect", "value": False},
        {"op": "in", "field": "categories", "values": ["Machine learning", "Statistics"]},
    )
    assert to_qdrant_filter(spec) == {
        "must": [
            {"key": "language", "match": {"value": "en"}},
            {"key": "namespace", "match": {"any": [0, 14]}},
            {"key": "is_redirect", "match": {"value": False}},
            {"key": "categories", "match": {"any": ["Machine learning", "Statistics"]}},
        ]
    }


@pytest.mark.parametrize(
    "condition",
    [
        {"op": "eq", "field": "unknown", "value": "en"},
        {"op": "eq", "field": "metadata.language", "value": "en"},
        {"op": "eq", "field": "section_path[]", "value": "Attention"},
        {"op": "contains", "field": "title", "value": "AI"},
        {"op": "eq", "field": "language", "value": None},
        {"op": "eq", "field": "language", "value": 1},
        {"op": "eq", "field": "namespace", "value": "0"},
        {"op": "eq", "field": "namespace", "value": False},
        {"op": "eq", "field": "namespace", "value": 0.0},
        {"op": "eq", "field": "namespace", "value": 2**63},
        {"op": "eq", "field": "namespace", "value": -(2**63) - 1},
        {"op": "eq", "field": "is_redirect", "value": 0},
        {"op": "eq", "field": "is_redirect", "value": "false"},
        {"op": "eq", "field": "categories", "value": ["AI"]},
        {"op": "eq", "field": "language", "value": "en", "extra": 1},
        {"op": "eq", "field": "language"},
        {"op": "in", "field": "language", "values": []},
        {"op": "in", "field": "language", "values": ["en", 1]},
        {"op": "in", "field": "language", "values": [None]},
        {"op": "in", "field": "namespace", "values": [0, True]},
        {"op": "in", "field": "namespace", "values": [0, "14"]},
        {"op": "in", "field": "namespace", "values": [2**63]},
        {"op": "in", "field": "is_redirect", "values": [False]},
        {"op": "in", "field": "is_redirect", "values": [0]},
        {"op": "in", "field": "language", "values": "en"},
        {"field": "language", "value": "en"},
    ],
)
def test_unsupported_or_mistyped_conditions_fail(condition: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        specification(condition)


@pytest.mark.parametrize("version", [True, 1.0, "1", 0, 2, None])
def test_schema_version_is_exactly_integer_one(version: object) -> None:
    with pytest.raises(ValidationError):
        FilterSpec.model_validate_json(json.dumps({"schema_version": version, "all": []}))


@pytest.mark.parametrize("key", ["any", "not", "must", "extra"])
def test_unsupported_top_level_fields_fail(key: str) -> None:
    with pytest.raises(ValidationError):
        FilterSpec.model_validate_json(json.dumps({"schema_version": 1, "all": [], key: []}))


def test_json_roundtrip_and_frozen_nested_records() -> None:
    spec = specification(
        {"op": "eq", "field": "title", "value": "Σ-algebra"},
        {"op": "in", "field": "categories", "values": ["Mathematics", "Statistics"]},
    )
    assert FilterSpec.model_validate_json(spec.model_dump_json()) == spec
    assert isinstance(spec.all, tuple)
    assert isinstance(spec.all[1], InFilter)
    assert isinstance(spec.all[1].values, tuple)
    with pytest.raises(ValidationError, match="frozen"):
        spec.all = ()
    with pytest.raises(ValidationError, match="frozen"):
        spec.all[0].field = "language"


def test_python_construction_requires_immutable_containers() -> None:
    clause = EqFilter(op="eq", field="language", value="en")
    assert FilterSpec(all=(clause,)).all == (clause,)
    with pytest.raises(ValidationError):
        FilterSpec.model_validate({"all": [clause]})
    with pytest.raises(ValidationError):
        InFilter.model_validate({"op": "in", "field": "language", "values": ["en"]})


@pytest.mark.parametrize(
    ("clause", "updates"),
    [
        (EqFilter(op="eq", field="namespace", value=0), {"value": False}),
        (InFilter(op="in", field="language", values=("en",)), {"values": ("en", 1)}),
        (InFilter(op="in", field="language", values=("en",)), {"values": ["en"]}),
    ],
)
def test_nested_conditions_are_revalidated_after_unsafe_model_copy(
    clause: EqFilter | InFilter, updates: dict[str, object]
) -> None:
    valid = FilterSpec(all=(clause,))
    # Pydantic model_copy(update=...) deliberately bypasses field validation.
    corrupted_clause = clause.model_copy(update=updates)
    with pytest.raises(ValidationError):
        FilterSpec(all=(corrupted_clause,))
    corrupted_spec = valid.model_copy(update={"all": (corrupted_clause,)})
    with pytest.raises(ValidationError):
        FilterSpec.model_validate(corrupted_spec)


def test_unicode_is_exact_and_unpaired_surrogates_are_rejected() -> None:
    spec = specification({"op": "eq", "field": "title", "value": "Café"})
    assert matches_filter(spec, {"title": "Café"})
    assert not matches_filter(spec, {"title": "Cafe\u0301"})
    with pytest.raises(ValidationError):
        EqFilter(op="eq", field="title", value="\ud800")


def test_signed_integer_boundaries_are_supported() -> None:
    low = EqFilter(op="eq", field="namespace", value=-(2**63))
    high = EqFilter(op="eq", field="namespace", value=2**63 - 1)
    assert matches_filter(FilterSpec(all=(low,)), {"namespace": -(2**63)})
    assert matches_filter(FilterSpec(all=(high,)), {"namespace": 2**63 - 1})
