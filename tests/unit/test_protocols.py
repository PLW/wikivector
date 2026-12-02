from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.fakes import FakeEncoder
from wikivector.config import load_record
from wikivector.contracts import EmbeddingSpec, SourceRevision
from wikivector.protocols import Encoder, SourceItem, validate_encoder_output

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "phase1"


def test_fake_encoder_conforms_and_declares_a_distinct_test_space() -> None:
    encoder: Encoder = FakeEncoder()
    values = encoder.encode(["query: attention", "passage: unrelated harbor"])
    assert encoder.specification.encoder_kind == "test-fake"
    assert encoder.specification.pooling == "none"
    assert (
        validate_encoder_output(values, specification=encoder.specification, expected_rows=2)
        is values
    )
    assert not np.array_equal(values[0], values[1])


@pytest.mark.parametrize(
    "case", ["shape", "rows", "dtype", "nan", "infinity", "zero", "norm", "list"]
)
def test_bad_encoder_outputs_fail_at_boundary(case: str) -> None:
    encoder = FakeEncoder()
    values: object = encoder.encode(["input"])
    if case == "shape":
        values = np.ones((1, 9), dtype=np.float32)
    elif case == "rows":
        values = np.ones((2, 8), dtype=np.float32)
    elif case == "dtype":
        values = np.ones((1, 8), dtype=np.float64)
    elif case in {"nan", "infinity", "zero", "norm"}:
        amount = {"nan": float("nan"), "infinity": float("inf"), "zero": 0.0, "norm": 2.0}[case]
        values = np.full((1, 8), amount, dtype=np.float32)
    elif case == "list":
        values = [[1.0] + [0.0] * 7]
    with pytest.raises(ValueError):
        validate_encoder_output(values, specification=encoder.specification, expected_rows=1)


def test_empty_batch_and_float16_storage_have_explicit_shapes_and_tolerance() -> None:
    encoder = FakeEncoder()
    empty = encoder.encode([])
    assert validate_encoder_output(
        empty, specification=encoder.specification, expected_rows=0
    ).shape == (0, 8)
    specification = EmbeddingSpec.model_validate(
        {**encoder.specification.model_dump(), "vector_dtype": "float16"}
    )
    vectors = encoder.encode(["one", "two"]).astype(np.float16)
    assert validate_encoder_output(vectors, specification=specification, expected_rows=2) is vectors


def test_source_boundary_checks_exact_decoded_content() -> None:
    revision = load_record(EXAMPLES / "source_revision.json", SourceRevision)
    SourceItem(revision=revision, text="Attention computes weighted sums of value vectors.")
    with pytest.raises(ValueError, match="SHA-256"):
        SourceItem(revision=revision, text="Changed source content")
