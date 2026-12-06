"""Strict operational resource budgets, separate from content identities.

Compose mounts the reviewed YAML policy at WV_RESOURCE_LIMITS. Library callers
without that setting retain the historical conservative defaults. These limits
bound serialized input and admission, not Python RSS or GPU activation memory.
"""

from __future__ import annotations

import os
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

RESOURCE_LIMITS_ENV = "WV_RESOURCE_LIMITS"
CANONICAL_JSONL_LIMIT_ENV = "WV_MAX_CANONICAL_JSONL_BYTES"
# A bootstrap parsing guard, not a corpus/workload capacity. The policy cannot
# set its own admission limit before it has been read and validated.
_MAX_POLICY_BYTES = 64 * 1024


class ResourceLimits(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False, validate_default=True
    )

    schema_version: Literal[1] = 1
    configuration_json_bytes: int = Field(default=2 * 1024**2, gt=0)
    artifact_json_bytes: int = Field(default=16 * 1024**2, gt=0)
    source_jsonl_bytes: int = Field(default=64 * 1024**2, gt=0)
    source_line_bytes: int = Field(default=4 * 1024**2, gt=0)
    source_revisions: int = Field(default=10_000, gt=0)
    canonical_jsonl_bytes: int = Field(default=256 * 1024**2, gt=0)
    canonical_line_bytes: int = Field(default=16 * 1024**2, gt=0)
    reader_rows: int = Field(default=1_000_000, gt=0)
    selection_input_json_bytes: int = Field(default=256 * 1024**2, gt=0)
    selection_result_bytes: int = Field(default=256 * 1024**2, gt=0)
    selection_part_bytes: int = Field(default=256 * 1024**2, gt=0)
    query_vectors_bytes: int = Field(default=16 * 1024**2, gt=0)
    http_response_bytes: int = Field(default=32 * 1024**2, gt=0)

    @field_validator("schema_version", mode="before")
    @classmethod
    def integer_schema_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: yaml.nodes.MappingNode, deep: bool = False
    ) -> dict[Hashable, Any]:
        if not isinstance(node, yaml.nodes.MappingNode):
            raise ValueError("resource policy must contain mappings")
        result: dict[Hashable, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError("resource policy keys must be unique strings")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_resource_limits(
    path: str | Path | None = None, *, environ: Mapping[str, str] | None = None
) -> ResourceLimits:
    """Read a policy; explicit path wins and the legacy JSONL override is last.

    Invalid or missing explicitly configured files fail closed. Changes apply to
    subsequent reads; operators should edit policy files between jobs and create
    new containers rather than changing a running job's mounted policy.
    """
    environment = os.environ if environ is None else environ
    selected = path if path is not None else environment.get(RESOURCE_LIMITS_ENV)
    values: dict[str, Any] = {}
    if selected is not None:
        if not str(selected).strip():
            raise ValueError(f"{RESOURCE_LIMITS_ENV} must name a resource policy file")
        try:
            with Path(selected).open("rb") as handle:
                raw = handle.read(_MAX_POLICY_BYTES + 1)
            if len(raw) > _MAX_POLICY_BYTES:
                raise ValueError("resource policy exceeds its 64 KiB bootstrap limit")
            text = raw.decode("utf-8")
            if any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(text)):
                raise ValueError("resource policy YAML aliases are unsupported")
            parsed: object = yaml.load(text, Loader=_UniqueLoader)
            if not isinstance(parsed, dict) or any(not isinstance(key, str) for key in parsed):
                raise ValueError("resource policy must be a mapping")
            values = parsed
        except (OSError, UnicodeError, yaml.YAMLError, RecursionError) as error:
            raise ValueError(f"Cannot read resource policy ({type(error).__name__})") from error
    legacy = environment.get(CANONICAL_JSONL_LIMIT_ENV)
    if legacy is not None:
        if not legacy.isascii() or not legacy.isdecimal() or int(legacy) < 1:
            raise ValueError(f"{CANONICAL_JSONL_LIMIT_ENV} must be a positive integer in bytes")
        values["canonical_jsonl_bytes"] = int(legacy)
    try:
        return ResourceLimits.model_validate(values)
    except ValidationError as error:
        problems = error.errors(include_input=False, include_context=False, include_url=False)
        raise ValueError(f"Invalid resource policy: {problems}") from error


def runtime_limits() -> ResourceLimits:
    """Resolve the effective policy at use time; never capture environment on import."""
    return load_resource_limits()


def positive_byte_limit(value: int, *, label: str = "max_bytes") -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer in bytes")
    return value
