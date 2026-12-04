"""CPU serving profiles and query plumbing, with no model or service access."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from tests.fakes import PreparedFakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from wikivector.api.encoding import (
    PROFILE_PACKAGES,
    CachedQueryEncoder,
    QueryExecutionProfile,
    RuntimePackage,
    controlled_query_profile,
    e5_query_profile,
)
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, InputTooLongError


def controlled():
    builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy())
    raw = PreparedFakeEncoder(builder, {"alpha": (1.0, 0.0, 0.0), "beta": (0.0, 1.0, 0.0)})
    profile = controlled_query_profile(raw.specification, builder.policy)
    return raw, profile


def test_profile_import_does_not_load_model_or_web_framework():
    code = """
import sys
from wikivector.api.encoding import QueryExecutionProfile
assert not {'torch', 'transformers', 'fastapi', 'huggingface_hub'} & set(sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_profile_roundtrip_and_changes_bind_actual_execution():
    raw, profile = controlled()
    assert QueryExecutionProfile.model_validate_json(profile.model_dump_json()) == profile
    for key, value in (("cpu_threads", 2), ("batch_size", 16)):
        fields = profile.model_dump(exclude={"profile_id"})
        fields[key] = value
        changed = QueryExecutionProfile.create(**fields)
        assert changed.profile_id != profile.profile_id
    fields = profile.model_dump(exclude={"profile_id"})
    fields["device"] = "cuda"
    with pytest.raises(ValidationError):
        QueryExecutionProfile.create(**fields)
    fields["device"] = "cpu"
    fields["input_policy"] = InputPolicy(include_title=False)
    with pytest.raises(ValidationError, match="input policy"):
        QueryExecutionProfile.create(**fields)
    assert raw.calls == 0


def test_real_profile_captures_sorted_pinned_packages_without_cache(monkeypatch):
    monkeypatch.setattr("wikivector.api.encoding.metadata.version", lambda name: "1.2.3")
    profile = e5_query_profile(cpu_threads=3, batch_size=7)
    assert profile.device == "cpu"
    assert profile.cpu_threads == 3 and profile.batch_size == 7
    assert tuple(item.name for item in profile.package_versions) == PROFILE_PACKAGES
    assert all(item.version == "1.2.3" for item in profile.package_versions)
    fields = profile.model_dump(exclude={"profile_id"})
    fields["package_versions"] = (
        RuntimePackage(name="torch", version="1.2.3"),
        RuntimePackage(name="numpy", version="1.2.3"),
    )
    with pytest.raises(ValidationError, match="sorted"):
        QueryExecutionProfile.create(**fields)


def test_queries_reuse_loaded_encoder_preserve_order_and_exact_prefixes():
    raw, profile = controlled()
    loads = []

    def factory():
        loads.append(1)
        return raw

    encoder = CachedQueryEncoder(profile, factory)
    try:
        assert not loads
        actual = encoder.encode(["beta", "alpha"], expected_profile=profile)
        np.testing.assert_array_equal(actual, [[0, 1, 0], [1, 0, 0]])
        encoder.encode(["alpha"], expected_profile=profile)
        report = encoder.check(profile)
        assert report["calls"] == 2
        assert loads == [1]
        assert raw.encoded_rows == 3
        assert raw.builder.render_query("alpha").text == "query: alpha"
    finally:
        encoder.close()


def test_mismatched_profile_rejected_before_loading():
    raw, profile = controlled()
    fields = profile.model_dump(exclude={"profile_id"})
    fields["cpu_threads"] = 2
    changed = QueryExecutionProfile.create(**fields)
    encoder = CachedQueryEncoder(profile, lambda: pytest.fail("must not load"))
    try:
        with pytest.raises(ValueError, match="profile differs"):
            encoder.encode(["alpha"], expected_profile=changed)
        with pytest.raises(ValueError, match="profile differs"):
            encoder.check(changed)
        assert raw.calls == 0
    finally:
        encoder.close()


@pytest.mark.parametrize("phrases", [[], "alpha", [""], ["  "], [False], ["alpha"] * 257])
def test_invalid_phrases_fail_before_loading(phrases):
    raw, profile = controlled()
    encoder = CachedQueryEncoder(profile, lambda: pytest.fail("must not load"))
    try:
        with pytest.raises(ValueError):
            encoder.encode(phrases, expected_profile=profile)
        assert raw.calls == 0
    finally:
        encoder.close()


def test_overlong_content_is_rejected_with_split_guidance():
    raw, profile = controlled()
    encoder = CachedQueryEncoder(profile, lambda: raw)
    try:
        with pytest.raises(InputTooLongError, match="[Ss]plit"):
            encoder.encode(["x" * 512], expected_profile=profile)
        assert raw.calls == 0
    finally:
        encoder.close()


def test_loaded_encoder_space_must_match_profile():
    raw, profile = controlled()
    wrong = replace(raw, dimension=4)
    encoder = CachedQueryEncoder(profile, lambda: wrong)
    try:
        with pytest.raises(ValueError, match="embedding"):
            encoder.encode(["alpha"], expected_profile=profile)
    finally:
        encoder.close()


@pytest.mark.parametrize("values", [(0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0), (2.0, 0.0, 0.0)])
def test_invalid_encoder_outputs_fail(values):
    raw, profile = controlled()
    raw.vectors_by_content["alpha"] = values
    encoder = CachedQueryEncoder(profile, lambda: raw)
    try:
        with pytest.raises(ValueError):
            encoder.encode(["alpha"], expected_profile=profile)
    finally:
        encoder.close()


def test_real_cache_constructor_rejects_controlled_profile(tmp_path):
    raw, profile = controlled()
    with pytest.raises(ValueError, match="real cache adapter"):
        CachedQueryEncoder.from_cache(tmp_path, profile)
    assert raw.calls == 0
