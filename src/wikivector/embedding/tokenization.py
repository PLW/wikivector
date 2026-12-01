"""Lightweight tokenization boundary and an explicitly cached, pinned adapter.

The native Hugging Face ``tokenizers`` backend is imported only when a cached
tokenizer is opened. No model weights, Torch, Transformers, or network calls are
needed. Downloading and recording the five tokenizer files is a separate step.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self

from pydantic import Field, model_validator

from wikivector.config import load_record
from wikivector.contracts import PinnedRevision, Record, Repository, Sha256
from wikivector.identity import stable_id

if TYPE_CHECKING:
    # tokenizers 0.22.2 does not ship a py.typed marker; use only this narrow API.
    from tokenizers import Tokenizer as NativeTokenizer  # type: ignore[import-untyped]

E5_REPOSITORY = "intfloat/e5-base-v2"
E5_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
REQUIRED_TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)


class TokenizationError(ValueError):
    """A tokenizer violates the declared input or offset boundary."""


class TokenizerCacheError(TokenizationError):
    """A pinned tokenizer cache is missing, inconsistent, or corrupted."""


class Tokenizer(Protocol):
    """Tokenize exact Unicode text, without padding or automatic truncation."""

    @property
    def repository(self) -> str: ...

    @property
    def revision(self) -> str: ...

    @property
    def model_max_length(self) -> int: ...

    def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]: ...

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
        """Return unpadded token spans in Python Unicode-codepoint coordinates."""
        ...


class TokenizerSpec(Record):
    """Declared tokenizer identity and actual finite positional capacity."""

    repository: Repository
    revision: PinnedRevision
    model_max_length: int = Field(gt=0, le=2**31 - 1)

    @property
    def tokenizer_spec_id(self) -> str:
        return stable_id("tokenizer-spec", self.model_dump(mode="json"))


def tokenizer_specification(tokenizer: Tokenizer) -> TokenizerSpec:
    return TokenizerSpec(
        repository=tokenizer.repository,
        revision=tokenizer.revision,
        model_max_length=tokenizer.model_max_length,
    )


class TokenizerCacheFile(Record):
    path: str
    size_bytes: int = Field(gt=0)
    sha256: Sha256


class TokenizerCacheManifest(Record):
    repository: Repository
    revision: PinnedRevision
    files: tuple[TokenizerCacheFile, ...]

    @model_validator(mode="after")
    def complete_file_set(self) -> Self:
        names = [item.path for item in self.files]
        if len(names) != len(set(names)) or set(names) != set(REQUIRED_TOKENIZER_FILES):
            raise ValueError("tokenizer manifest must name each of the five required files once")
        return self


def tokenizer_manifest_path(cache_dir: Path, repository: str, revision: str) -> Path:
    # Validate before allowing identifiers to participate in a filesystem path.
    TokenizerSpec(repository=repository, revision=revision, model_max_length=1)
    return cache_dir / (
        "wikivector-tokenizer-" + repository.replace("/", "--") + "-" + revision + ".json"
    )


def tokenizer_snapshot_path(cache_dir: Path, repository: str, revision: str) -> Path:
    TokenizerSpec(repository=repository, revision=revision, model_max_length=1)
    return cache_dir / ("models--" + repository.replace("/", "--")) / "snapshots" / revision


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError(f"nonfinite JSON value: {value}")


def _read_metadata(path: Path) -> dict[str, object]:
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("tokenizer configuration metadata exceeds the 2 MiB limit")
    value: object = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_nonfinite,
    )
    if not isinstance(value, dict):
        raise ValueError("tokenizer configuration metadata must be a JSON object")
    return value


def _positive_capacity(value: object, name: str) -> int:
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"{name} must declare a finite positive integer token capacity")
    return value


def _checked_text(text: str) -> None:
    if type(text) is not str:
        raise TokenizationError("tokenizer input must be a string")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise TokenizationError("tokenizer input must not contain lone surrogates") from error


def validate_token_ids(values: Sequence[int]) -> tuple[int, ...]:
    if any(type(value) is not int or value < 0 for value in values):
        raise TokenizationError("token IDs must be nonnegative integers")
    return tuple(values)


def validate_offsets(text: str, offsets: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Check Unicode bounds without assuming tokens cover whitespace or accents."""
    previous_start = 0
    previous_end = 0
    result = []
    for start, end in offsets:
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
            or start < previous_start
            or end < previous_end
        ):
            raise TokenizationError("token offsets must be ordered nonempty Unicode spans")
        result.append((start, end))
        previous_start, previous_end = start, end
    return tuple(result)


@dataclass(frozen=True)
class PinnedTokenizer:
    """A verified local Hugging Face fast-tokenizer snapshot, never a downloader.

    The immutable revision identifies the files recorded by the explicit fetch step.
    The sidecar manifest checks their current bytes; it is an integrity receipt, not
    an independently signed assertion of origin. The initial adapter requires the
    model's explicit ``max_position_embeddings`` and tokenizer ``model_max_length``.
    """

    repository: str
    revision: str
    model_max_length: int
    snapshot_path: Path
    tokenizer_max_length: int
    model_position_capacity: int
    _backend: NativeTokenizer

    @classmethod
    def from_cache(
        cls,
        cache_dir: str | Path,
        *,
        repository: str = E5_REPOSITORY,
        revision: str = E5_REVISION,
    ) -> Self:
        root = Path(cache_dir)
        try:
            manifest_path = tokenizer_manifest_path(root, repository, revision)
            snapshot = tokenizer_snapshot_path(root, repository, revision)
            manifest = load_record(manifest_path, TokenizerCacheManifest)
            if (manifest.repository, manifest.revision) != (repository, revision):
                raise ValueError("tokenizer manifest repository/revision mismatch")
            for item in manifest.files:
                path = snapshot / item.path
                if not path.is_file() or path.stat().st_size != item.size_bytes:
                    raise ValueError(f"missing or changed tokenizer file: {item.path}")
                if hashlib.sha256(path.read_bytes()).hexdigest() != item.sha256:
                    raise ValueError(f"tokenizer file checksum mismatch: {item.path}")
            tokenizer_config = _read_metadata(snapshot / "tokenizer_config.json")
            model_config = _read_metadata(snapshot / "config.json")
            tokenizer_limit = _positive_capacity(
                tokenizer_config.get("model_max_length"), "model_max_length"
            )
            position_limit = _positive_capacity(
                model_config.get("max_position_embeddings"), "max_position_embeddings"
            )
            # Deliberately lazy: importing the boundary never loads this backend.
            from tokenizers import Tokenizer as NativeTokenizer

            try:
                backend = NativeTokenizer.from_file(str(snapshot / "tokenizer.json"))
            except Exception as error:
                # The Rust binding raises plain Exception for malformed files.
                raise ValueError(f"invalid tokenizer.json: {error}") from error
            backend.no_truncation()
            backend.no_padding()
            return cls(
                repository=repository,
                revision=revision,
                model_max_length=min(tokenizer_limit, position_limit),
                snapshot_path=snapshot,
                tokenizer_max_length=tokenizer_limit,
                model_position_capacity=position_limit,
                _backend=backend,
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise TokenizerCacheError(
                f"Pinned tokenizer cache is unavailable or invalid: {error}. "
                "Run the explicit tokenizer-fetch command; no download was attempted."
            ) from error

    def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
        _checked_text(text)
        self._check_backend_state()
        return validate_token_ids(
            self._backend.encode(text, add_special_tokens=add_special_tokens).ids
        )

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
        _checked_text(text)
        self._check_backend_state()
        encoding = self._backend.encode(text, add_special_tokens=False)
        return validate_offsets(text, encoding.offsets)

    def _check_backend_state(self) -> None:
        if self._backend.truncation is not None or self._backend.padding is not None:
            raise TokenizationError(
                "tokenizer backend state changed: truncation and padding must remain disabled"
            )
