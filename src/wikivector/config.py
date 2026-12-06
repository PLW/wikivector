"""Validated configuration, shared by CPU tools and later application services."""

from __future__ import annotations

import json
import os
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from wikivector.contracts import (
    EmbeddingSpec,
    QuerySpec,
    ResolvedQuery,
    ResolvedThreshold,
    ThresholdPolicy,
)
from wikivector.identity import IdentityError, canonical_json
from wikivector.resources import positive_byte_limit, runtime_limits
from wikivector.validation import WorkflowValidationPolicy

MAX_CONFIG_JSON_BYTES = 2 * 1024**2


class ConfigError(ValueError):
    """A configuration cannot be loaded or validated."""


class FrozenModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        validate_default=True,
        revalidate_instances="always",
    )


class PathsConfig(FrozenModel):
    artifact_root: Path = Path("/data/artifacts")
    cache_root: Path = Path("/data/cache")
    report_root: Path = Path("/data/reports")

    @field_validator("artifact_root", "cache_root", "report_root", mode="before")
    @classmethod
    def absolute_path(cls, value: object) -> Path:
        if not isinstance(value, (str, Path)):
            raise ValueError("must be an absolute filesystem path")
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("must be an absolute filesystem path")
        return path


class HardwareBudget(FrozenModel):
    """User-supplied planning capacities, not claims about discovered hardware."""

    gpu_name: Literal["A10", "H100"]
    gpu_memory_gib: int = Field(gt=0)
    vcpus: int = Field(gt=0)
    ram_gib: int = Field(gt=0)
    ssd_tib: float = Field(gt=0)


class RuntimeConfig(FrozenModel):
    cpu_threads: int = Field(default=4, ge=1, le=256)
    cpu_workers: int = Field(default=2, ge=1, le=256)
    gpu_workers: Literal[1] = 1
    embedding_batch_size: int = Field(default=32, ge=1)
    scan_tile_rows: int = Field(default=16_384, ge=1)
    minimum_free_disk_gib: float = Field(default=2.0, ge=0)

    @field_validator("gpu_workers", mode="before")
    @classmethod
    def integer_worker_count(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("must be an integer; booleans and floats are not accepted")
        return value


class ModelConfig(FrozenModel):
    repository: str = "intfloat/e5-base-v2"
    revision: str | None = None
    cache_subdir: str = "huggingface/hub"

    @field_validator("repository")
    @classmethod
    def repository_name(cls, value: str) -> str:
        if (
            not value
            or ":" in value
            or "\\" in value
            or any(part in {"", ".", ".."} for part in value.split("/"))
        ):
            raise ValueError("must be a repository identifier without a URL or path traversal")
        return value

    @field_validator("revision")
    @classmethod
    def immutable_revision(cls, value: str | None) -> str | None:
        if value is not None and (
            len(value) != 40 or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("must be a full lowercase 40-character model commit or null")
        return value

    @field_validator("cache_subdir")
    @classmethod
    def relative_cache_path(cls, value: str) -> str:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("must be a relative directory without parent traversal")
        return value


class StorageConfig(FrozenModel):
    """POSIX archive layout and a separately bounded disposable SSD cache."""

    namespace: Literal["dev", "prod"] = "dev"
    store_subdir: str = "store"
    cache_subdir: str = "artifact-cache"
    cache_max_bytes: int = Field(default=20 * 1024**3, gt=0)
    shard_rows: int = Field(default=65_536, ge=1, le=1_000_000)

    @field_validator("store_subdir", "cache_subdir")
    @classmethod
    def clean_storage_directory(cls, value: str) -> str:
        if (
            not value.strip()
            or value.startswith("/")
            or ":" in value
            or "\\" in value
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or any(ord(character) < 32 for character in value)
        ):
            raise ValueError("must be a clean relative POSIX directory")
        return value


class ServicesConfig(FrozenModel):
    postgres_dsn: SecretStr = SecretStr("postgresql://wikivector@postgres:5432/wikivector")
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=3.0, ge=1.0, le=30.0)

    @field_validator("postgres_dsn", "qdrant_api_key", mode="before")
    @classmethod
    def secret_string(cls, value: object) -> SecretStr | None:
        if value is None or isinstance(value, SecretStr):
            return value
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return SecretStr(value)

    @field_validator("qdrant_url")
    @classmethod
    def http_endpoint(cls, value: str) -> str:
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as error:
            raise ValueError("must be an absolute HTTP or HTTPS URL") from error
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("must be an absolute HTTP or HTTPS URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("use the separate API-key field; URL credentials/query are disallowed")
        if port is not None and not 1 <= port <= 65_535:
            raise ValueError("port is outside the valid range")
        return value.rstrip("/")


class AppConfig(FrozenModel):
    schema_version: Literal[1] = 1
    target: Literal["a10", "h100"]
    paths: PathsConfig = PathsConfig()
    hardware: HardwareBudget
    runtime: RuntimeConfig = RuntimeConfig()
    model: ModelConfig = ModelConfig()
    storage: StorageConfig = StorageConfig()
    services: ServicesConfig = ServicesConfig()
    validation: WorkflowValidationPolicy = WorkflowValidationPolicy()

    @field_validator("schema_version", mode="before")
    @classmethod
    def integer_schema_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("must be an integer schema version")
        return value


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject ambiguous YAML mappings instead of silently taking the last value."""

    def construct_mapping(
        self, node: yaml.nodes.MappingNode, deep: bool = False
    ) -> dict[Hashable, Any]:
        if not isinstance(node, yaml.nodes.MappingNode):
            raise ConfigError("Configuration must contain mappings")
        result: dict[Hashable, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError("Configuration mapping keys must be strings")
            if key in result:
                raise ConfigError("Duplicate configuration mapping key")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


_ENV_OVERRIDES = {
    "WV_ARTIFACT_ROOT": ("paths", "artifact_root"),
    "WV_CACHE_ROOT": ("paths", "cache_root"),
    "WV_REPORT_ROOT": ("paths", "report_root"),
    "WV_POSTGRES_DSN": ("services", "postgres_dsn"),
    "WV_QDRANT_URL": ("services", "qdrant_url"),
    "WV_QDRANT_API_KEY": ("services", "qdrant_api_key"),
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        previous = result.get(key)
        result[key] = (
            _merge(previous, value)
            if isinstance(previous, dict) and isinstance(value, dict)
            else value
        )
    return result


def _read_tree(path: Path, parents: tuple[Path, ...] = ()) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in parents or len(parents) >= 8:
        raise ConfigError("Configuration inheritance has a cycle or exceeds eight files")
    try:
        if resolved.stat().st_size > 1_048_576:
            raise ConfigError("Configuration file exceeds the 1 MiB size limit")
        text = resolved.read_text(encoding="utf-8")
        if any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(text)):
            raise ConfigError("YAML aliases are unsupported; use explicit extends configuration")
        data: object = yaml.load(text, Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError) as error:
        raise ConfigError(f"Cannot read configuration ({type(error).__name__})") from error
    if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
        raise ConfigError("Configuration must contain a YAML mapping with string keys")
    mapping = cast(dict[str, Any], data)
    extends = mapping.pop("extends", None)
    if extends is None:
        return mapping
    if not isinstance(extends, str) or not extends:
        raise ConfigError("Configuration extends must name a relative YAML file")
    parent = Path(extends)
    if parent.is_absolute():
        raise ConfigError("Configuration extends must name a relative YAML file")
    return _merge(_read_tree(resolved.parent / parent, (*parents, resolved)), mapping)


def load_config(
    path: str | Path | None = None, *, environ: Mapping[str, str] | None = None
) -> AppConfig:
    """Load a base/target YAML configuration, then explicit environment overrides.

    This function does not create directories, connect to services, or import a model.
    Validation errors intentionally omit input values because services may contain secrets.
    """
    environment = os.environ if environ is None else environ
    selected = path or environment.get("WV_CONFIG", "configs/a10.yaml")
    data = _read_tree(Path(selected))
    for variable, (section, field) in _ENV_OVERRIDES.items():
        if variable in environment:
            existing = data.get(section, {})
            if not isinstance(existing, dict):
                raise ConfigError(f"Configuration section {section} must be a mapping")
            data[section] = {**existing, field: environment[variable]}
    try:
        return AppConfig.model_validate(data)
    except ValidationError as error:
        # Never include Pydantic's input_value, which can contain a password or API key.
        problems = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors(include_input=False, include_context=False, include_url=False)
        ]
        raise ConfigError("Invalid configuration: " + "; ".join(problems)) from error


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError("Duplicate JSON object key")
        result[key] = value
    return result


def _invalid_json_number(value: str) -> None:
    raise ConfigError("JSON configuration numbers must be finite")


def load_record[RecordT: BaseModel](
    path: str | Path, schema: type[RecordT], *, max_bytes: int | None = None
) -> RecordT:
    """Read a strict JSON record; no model, service, or artifact access occurs.

    Duplicate keys and nonstandard numeric constants are rejected before schema
    validation. JSON-mode validation allows immutable tuple fields to use JSON
    arrays without enabling scalar coercion. Configuration defaults to 2 MiB;
    artifact callers must select their separate operational metadata budget.
    """
    limit = positive_byte_limit(
        runtime_limits().configuration_json_bytes if max_bytes is None else max_bytes
    )
    try:
        with Path(path).open("rb") as handle:
            raw = handle.read(limit + 1)
        if len(raw) > limit:
            raise ConfigError(
                f"JSON record {Path(path).name!r} ({schema.__name__}) exceeds its "
                f"{limit:,}-byte read limit"
            )
        value: object = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_json_object, parse_constant=_invalid_json_number
        )
        serialized = canonical_json(value)
    except (OSError, UnicodeError, json.JSONDecodeError, IdentityError, RecursionError) as error:
        raise ConfigError(f"Cannot read JSON record ({type(error).__name__})") from error
    try:
        return schema.model_validate_json(serialized)
    except ValidationError as error:
        problems = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors(include_input=False, include_context=False, include_url=False)
        ]
        raise ConfigError("Invalid JSON record: " + "; ".join(problems)) from error


def require_embedding_compatibility(
    actual: EmbeddingSpec, expected: EmbeddingSpec, *, label: str = "encoder"
) -> None:
    """Require identical v1 embedding specifications, not only matching dimensions."""
    if actual.embedding_space_id != expected.embedding_space_id:
        actual_values = actual.model_dump(mode="json")
        expected_values = expected.model_dump(mode="json")
        differences = sorted(
            name for name in expected_values if actual_values[name] != expected_values[name]
        )
        raise ConfigError(
            f"Incompatible {label} embedding space; differing fields: {', '.join(differences)}"
        )


def resolve_query(
    query: QuerySpec,
    *,
    corpus_embedding: EmbeddingSpec,
    encoder_embedding: EmbeddingSpec,
    policies: Sequence[ThresholdPolicy] = (),
) -> ResolvedQuery:
    """Bind every phrase to a threshold after checking corpus and encoder spaces.

    Policies are resolved only by their explicit (policy_id, version) pair.
    Duplicate registry entries and missing policies fail; no 'latest' or implicit
    threshold exists. Unused policies do not enter the resolved query identity.
    """
    require_embedding_compatibility(query.embedding, corpus_embedding, label="query/corpus")
    require_embedding_compatibility(encoder_embedding, corpus_embedding, label="encoder/corpus")
    registry: dict[tuple[str, int], ThresholdPolicy] = {}
    for policy in policies:
        key = (policy.policy_id, policy.version)
        if key in registry:
            raise ConfigError("Duplicate versioned threshold policy")
        registry[key] = policy
    thresholds: list[ResolvedThreshold] = []
    for phrase in query.phrases:
        value = phrase.threshold
        if phrase.policy is not None:
            key = (phrase.policy.policy_id, phrase.policy.version)
            selected = registry.get(key)
            if selected is None:
                raise ConfigError(f"Unresolved threshold policy for phrase {phrase.phrase_id}")
            if selected.embedding_space_id != corpus_embedding.embedding_space_id:
                raise ConfigError(
                    f"Threshold policy embedding space mismatch for {phrase.phrase_id}"
                )
            value = selected.threshold
        if value is None:
            raise ConfigError(f"Missing threshold for phrase {phrase.phrase_id}")
        thresholds.append(
            ResolvedThreshold(phrase_id=phrase.phrase_id, threshold=value, policy=phrase.policy)
        )
    return ResolvedQuery(query=query, resolved_thresholds=tuple(thresholds))


def load_query(
    path: str | Path,
    *,
    corpus_embedding: EmbeddingSpec,
    encoder_embedding: EmbeddingSpec,
    policies: Sequence[ThresholdPolicy] = (),
) -> ResolvedQuery:
    """Load and fully resolve a query before any retrieval can begin."""
    return resolve_query(
        load_record(path, QuerySpec),
        corpus_embedding=corpus_embedding,
        encoder_embedding=encoder_embedding,
        policies=policies,
    )
