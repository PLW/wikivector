"""Validated configuration, shared by CPU tools and later application services."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator


class ConfigError(ValueError):
    """A configuration cannot be loaded or validated."""


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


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
    services: ServicesConfig = ServicesConfig()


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
        data: object = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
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
