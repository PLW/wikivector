from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fakes import FakeEncoder
from wikivector.config import ConfigError, load_config, load_query, load_record, resolve_query
from wikivector.contracts import (
    EmbeddingInputSpec,
    EmbeddingSpec,
    QueryPhrase,
    QuerySpec,
    ThresholdPolicy,
)


def query_with_policy() -> tuple[QuerySpec, ThresholdPolicy]:
    embedding = FakeEncoder().specification
    policy = ThresholdPolicy(
        policy_id="survey-threshold",
        version=2,
        embedding_space_id=embedding.embedding_space_id,
        threshold=0.6,
    )
    query = QuerySpec(
        query_id="ai-pilot",
        embedding=embedding,
        phrases=(
            QueryPhrase(phrase_id="attention", text="attention mechanisms", threshold=0.5),
            QueryPhrase(phrase_id="llm", text="large language models", policy=policy.ref),
        ),
    )
    return query, policy


def test_versioned_policy_resolution_preserves_phrase_order_and_values() -> None:
    query, policy = query_with_policy()
    resolved = resolve_query(
        query,
        corpus_embedding=query.embedding,
        encoder_embedding=query.embedding,
        policies=(policy,),
    )
    assert [(item.phrase_id, item.threshold) for item in resolved.resolved_thresholds] == [
        ("attention", 0.5),
        ("llm", 0.6),
    ]
    assert resolved.resolved_thresholds[1].policy == policy.ref


def test_policy_values_are_frozen_into_resolved_identity() -> None:
    query, policy = query_with_policy()
    changed = ThresholdPolicy.model_validate({**policy.model_dump(), "threshold": 0.7})
    first = resolve_query(
        query,
        corpus_embedding=query.embedding,
        encoder_embedding=query.embedding,
        policies=(policy,),
    )
    second = resolve_query(
        query,
        corpus_embedding=query.embedding,
        encoder_embedding=query.embedding,
        policies=(changed,),
    )
    assert first.query.query_spec_id == second.query.query_spec_id
    assert first.resolved_query_id != second.resolved_query_id
    assert first.resolved_thresholds[1].threshold == 0.6


def test_unused_policy_does_not_change_resolution_identity() -> None:
    query, policy = query_with_policy()
    unused = ThresholdPolicy(
        policy_id="unused",
        version=1,
        embedding_space_id=FakeEncoder(3).specification.embedding_space_id,
        threshold=0.9,
    )
    first = resolve_query(
        query,
        corpus_embedding=query.embedding,
        encoder_embedding=query.embedding,
        policies=(policy,),
    )
    second = resolve_query(
        query,
        corpus_embedding=query.embedding,
        encoder_embedding=query.embedding,
        policies=(unused, policy),
    )
    assert first == second


@pytest.mark.parametrize("case", ["missing", "wrong-version", "duplicate", "wrong-space"])
def test_policy_resolution_has_no_silent_fallback(case: str) -> None:
    query, policy = query_with_policy()
    policies = ()
    if case == "wrong-version":
        policies = (ThresholdPolicy.model_validate({**policy.model_dump(), "version": 3}),)
    elif case == "duplicate":
        policies = (policy, policy)
    elif case == "wrong-space":
        policies = (
            ThresholdPolicy.model_validate(
                {
                    **policy.model_dump(),
                    "embedding_space_id": FakeEncoder(3).specification.embedding_space_id,
                }
            ),
        )
    with pytest.raises(ConfigError):
        resolve_query(
            query,
            corpus_embedding=query.embedding,
            encoder_embedding=query.embedding,
            policies=policies,
        )


@pytest.mark.parametrize(
    "change",
    [
        {"model_revision": "a" * 40},
        {"tokenizer_revision": "b" * 40},
        {"model_repository": "other/test-model"},
        {"dimension": 16},
        {"compute_dtype": "bfloat16"},
        {"vector_dtype": "float16"},
        {"implementation_version": "changed-code-v2"},
        {"input": EmbeddingInputSpec(query_prefix="different: ")},
        {"encoder_kind": "huggingface", "pooling": "mean"},
    ],
)
@pytest.mark.parametrize("mismatched", ["encoder", "corpus"])
def test_full_embedding_compatibility_is_required(
    change: dict[str, object], mismatched: str
) -> None:
    query, policy = query_with_policy()
    other = EmbeddingSpec.model_validate({**query.embedding.model_dump(), **change})
    with pytest.raises(ConfigError, match="Incompatible"):
        resolve_query(
            query,
            corpus_embedding=other if mismatched == "corpus" else query.embedding,
            encoder_embedding=other if mismatched == "encoder" else query.embedding,
            policies=(policy,),
        )


def test_load_query_resolves_without_loading_an_encoder(tmp_path: Path) -> None:
    query, policy = query_with_policy()
    path = tmp_path / "query.json"
    path.write_text(query.model_dump_json(indent=2))
    result = load_query(
        path,
        corpus_embedding=query.embedding,
        encoder_embedding=query.embedding,
        policies=(policy,),
    )
    assert result.query == query
    assert result.resolved_thresholds[1].threshold == 0.6


@pytest.mark.parametrize(
    "content",
    [
        '{"query_id":"first","query_id":"second"}',
        '{"nested":{"value":1,"value":2}}',
        '{"threshold":NaN}',
        '{"threshold":Infinity}',
        '{"threshold":1e999}',
        '{"text":"\\ud800"}',
        "[]",
        "not json",
        " " * 2_097_153,
    ],
)
def test_json_loader_rejects_ambiguous_or_invalid_records(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(ConfigError):
        load_record(path, QuerySpec)


@pytest.mark.parametrize(
    "extra",
    [
        "schema_version: true\n",
        "schema_version: 1.0\n",
        "runtime:\n  gpu_workers: true\n",
        "runtime:\n  gpu_workers: 1.0\n",
        "hardware:\n  ssd_tib: .inf\n",
        "runtime:\n  cpu_threads: 2\n  cpu_threads: 4\n",
        "runtime: &cycle\n  child: *cycle\n",
    ],
)
def test_runtime_configuration_is_strict_at_file_boundary(tmp_path: Path, extra: str) -> None:
    configs = Path(__file__).resolve().parents[2] / "configs"
    (tmp_path / "base.yaml").write_text((configs / "base.yaml").read_text())
    (tmp_path / "a10.yaml").write_text((configs / "a10.yaml").read_text())
    (tmp_path / "bad.yaml").write_text("extends: a10.yaml\n" + extra)
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.yaml", environ={})


def test_default_configuration_record_budget_remains_two_mib(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WV_RESOURCE_LIMITS", raising=False)
    query, _ = query_with_policy()
    path = tmp_path / "query.json"
    raw = query.model_dump_json().encode("utf-8")
    padded = raw + b" " * (2 * 1024**2 - len(raw))
    path.write_bytes(padded)
    assert load_record(path, QuerySpec) == query
    path.write_bytes(padded + b" ")
    with pytest.raises(ConfigError, match="limit"):
        load_record(path, QuerySpec)


def test_explicit_json_record_budget_has_an_inclusive_byte_boundary(tmp_path: Path) -> None:
    query, _ = query_with_policy()
    path = tmp_path / "query.json"
    raw = query.model_dump_json().encode("utf-8")
    path.write_bytes(raw)
    assert load_record(path, QuerySpec, max_bytes=len(raw)) == query
    with pytest.raises(ConfigError, match="exceed|limit"):
        load_record(path, QuerySpec, max_bytes=len(raw) - 1)


@pytest.mark.parametrize("budget", [0, -1, True, False, 1.0, "4096"])
def test_json_record_budget_requires_a_positive_integer(tmp_path: Path, budget) -> None:
    query, _ = query_with_policy()
    path = tmp_path / "query.json"
    path.write_text(query.model_dump_json())
    with pytest.raises(ValueError, match="max_bytes"):
        load_record(path, QuerySpec, max_bytes=budget)


def test_json_record_default_comes_from_resource_file_and_explicit_budget_wins(
    tmp_path: Path, monkeypatch
) -> None:
    query, _ = query_with_policy()
    raw = query.model_dump_json().encode("utf-8")
    path = tmp_path / "query.json"
    path.write_bytes(raw)
    policy = tmp_path / "resources.json"
    policy.write_text(json.dumps({"configuration_json_bytes": len(raw) - 1}))
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ConfigError, match="limit"):
        load_record(path, QuerySpec)
    with pytest.raises(ConfigError, match="limit"):
        load_record(path, QuerySpec, max_bytes=None)
    assert load_record(path, QuerySpec, max_bytes=len(raw)) == query


@pytest.mark.parametrize("mutation", ["duplicate", "nan", "infinity", "overflow"])
def test_artifact_sized_json_budget_preserves_strict_decoding(
    tmp_path: Path, mutation: str
) -> None:
    query, _ = query_with_policy()
    raw = query.model_dump_json()
    if mutation == "duplicate":
        raw = raw[:-1] + ',"query_id":"ai-pilot"}'
    else:
        value = {"nan": "NaN", "infinity": "Infinity", "overflow": "1e999"}[mutation]
        raw = raw.replace('"threshold":0.5', '"threshold":' + value, 1)
    path = tmp_path / "invalid.json"
    path.write_text(raw)
    with pytest.raises(ConfigError):
        load_record(path, QuerySpec, max_bytes=16 * 1024**2)


def test_json_threshold_string_is_not_coerced(tmp_path: Path) -> None:
    query, _ = query_with_policy()
    value = query.model_dump(mode="json")
    value["phrases"][0]["threshold"] = "0.5"
    path = tmp_path / "query.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ConfigError):
        load_record(path, QuerySpec)
