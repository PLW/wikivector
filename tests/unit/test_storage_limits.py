"""Resource-policy validation is independent of corpus configuration identity."""

from __future__ import annotations

from typing import Any

import pytest

from wikivector.storage import limits


def test_default_and_environment_budget_are_resolved_when_called(monkeypatch):
    monkeypatch.delenv("WV_RESOURCE_LIMITS", raising=False)
    monkeypatch.delenv(limits.CANONICAL_JSONL_LIMIT_ENV, raising=False)
    assert limits.canonical_jsonl_limit() == 256 * 1024**2
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, "4096")
    assert limits.canonical_jsonl_limit() == 4096
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, "8192")
    assert limits.canonical_jsonl_limit() == 8192
    monkeypatch.delenv(limits.CANONICAL_JSONL_LIMIT_ENV)
    assert limits.canonical_jsonl_limit() == 256 * 1024**2


@pytest.mark.parametrize(
    "value", ["", "0", "-1", "+2", " 4096", "4096 ", "1.5", "1e6", "true", "１２"]
)
def test_environment_budget_rejects_non_positive_or_non_ascii_decimal(monkeypatch, value):
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, value)
    with pytest.raises(ValueError, match=limits.CANONICAL_JSONL_LIMIT_ENV):
        limits.canonical_jsonl_limit()


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, "4096"])
def test_explicit_budget_requires_a_positive_integer(value: Any):
    with pytest.raises(ValueError, match="max_jsonl_bytes"):
        limits.canonical_jsonl_limit(value)


def test_explicit_budget_takes_precedence_over_environment(monkeypatch):
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, "invalid")
    assert limits.canonical_jsonl_limit(1) == 1
    assert limits.canonical_jsonl_limit(2 * 1024**3) == 2 * 1024**3
