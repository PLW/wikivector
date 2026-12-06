from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from wikivector.resources import ResourceLimits, load_resource_limits, runtime_limits


def test_policy_file_is_strict_and_resolves_at_use_time(tmp_path, monkeypatch):
    path = tmp_path / "limits.yaml"
    path.write_text("artifact_json_bytes: 134217728\ncanonical_jsonl_bytes: 536870912\n")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(path))
    monkeypatch.delenv("WV_MAX_CANONICAL_JSONL_BYTES", raising=False)
    first = runtime_limits()
    assert first.artifact_json_bytes == 128 * 1024**2
    assert first.canonical_jsonl_bytes == 512 * 1024**2
    assert first.configuration_json_bytes == 2 * 1024**2
    path.write_text("artifact_json_bytes: 67108864\n")
    assert runtime_limits().artifact_json_bytes == 64 * 1024**2
    assert first.artifact_json_bytes == 128 * 1024**2


@pytest.mark.parametrize(
    "body",
    [
        "artifact_json_bytes: 0\n",
        "artifact_json_bytes: true\n",
        "artifact_json_bytes: 3.5\n",
        "artifact_json_bytes: '123'\n",
        "unknown_capacity: 32\n",
        "schema_version: true\n",
        "schema_version: 2\n",
        "artifact_json_bytes: 16\nartifact_json_bytes: 32\n",
        "artifact_json_bytes: &limit 32\ncanonical_jsonl_bytes: *limit\n",
        "[]\n",
        "",
        "#" * (64 * 1024 + 1),
    ],
)
def test_bad_resource_policies_fail_closed(tmp_path, body):
    path = tmp_path / "limits.yaml"
    path.write_text(body)
    with pytest.raises(ValueError):
        load_resource_limits(path, environ={})


def test_missing_explicit_file_does_not_fall_back_to_defaults(tmp_path):
    with pytest.raises(ValueError, match="Cannot read resource policy"):
        load_resource_limits(tmp_path / "missing", environ={})


def test_legacy_override_is_explicit_and_not_captured_on_import(tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"canonical_jsonl_bytes": 512}))
    assert load_resource_limits(path, environ={}).canonical_jsonl_bytes == 512
    assert (
        load_resource_limits(
            path, environ={"WV_MAX_CANONICAL_JSONL_BYTES": "1024"}
        ).canonical_jsonl_bytes
        == 1024
    )


def test_reviewed_policy_supports_one_million_fixed_width_row_ids():
    root = Path(__file__).resolve().parents[2]
    policy = load_resource_limits(root / "configs/resource-limits.yaml", environ={})
    assert policy.artifact_json_bytes >= 78 * policy.reader_rows + 68
    assert policy.configuration_json_bytes == ResourceLimits().configuration_json_bytes


def test_source_reader_and_writer_use_configured_policy(tmp_path, monkeypatch):
    from tests.unit.test_source_fixtures import record
    from wikivector.source.fixtures import SourceFormatError, write_jsonl_snapshot

    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"source_jsonl_bytes": 1}))
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(path))
    with pytest.raises(SourceFormatError, match="adapter limit"):
        write_jsonl_snapshot(tmp_path / "source.jsonl", [record()], wiki="fixturewiki", name="x")
    assert not (tmp_path / "source.jsonl").exists()


def test_publisher_and_reader_containers_share_the_same_policy_mount():
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "deploy/compose.yaml").read_text())
    target = "/etc/wikivector/resource-limits.yaml"
    mounts = []
    for name in (
        "dev",
        "tool",
        "gpu",
        "tool-services",
        "tool-catalog",
        "tool-http",
        "api",
        "worker",
    ):
        service = compose["services"][name]
        assert service["environment"]["WV_RESOURCE_LIMITS"] == target
        mount = next(item for item in service["volumes"] if item["target"] == target)
        assert mount["read_only"] is True
        assert mount["bind"]["create_host_path"] is False
        mounts.append(mount["source"])
    assert len(set(mounts)) == 1
