"""Verified, pinned encoder assets; downloading remains an explicit operation.

The receipts establish integrity relative to the bytes recorded by model-fetch.
They are not signatures proving the origin of files copied into a local cache.
This module never imports Torch, Transformers, or a network client.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import model_validator

from wikivector.config import load_record
from wikivector.contracts import PinnedRevision, Record, Repository
from wikivector.embedding.tokenization import (
    E5_REPOSITORY,
    E5_REVISION,
    REQUIRED_TOKENIZER_FILES,
    PinnedTokenizer,
    TokenizerCacheFile,
    TokenizerCacheManifest,
    tokenizer_manifest_path,
    tokenizer_snapshot_path,
)

REQUIRED_MODEL_FILES = (*REQUIRED_TOKENIZER_FILES, "model.safetensors")


class ModelCacheError(ValueError):
    """The explicitly fetched model snapshot is missing or fails verification."""


class ModelCacheManifest(Record):
    repository: Repository
    revision: PinnedRevision
    files: tuple[TokenizerCacheFile, ...]

    @model_validator(mode="after")
    def complete_file_set(self) -> Self:
        names = [item.path for item in self.files]
        if len(names) != len(set(names)) or set(names) != set(REQUIRED_MODEL_FILES):
            raise ValueError("model manifest must name each of the six required files once")
        return self


@dataclass(frozen=True)
class VerifiedModelCache:
    snapshot_path: Path
    manifest: ModelCacheManifest
    tokenizer: PinnedTokenizer


def model_manifest_path(cache_dir: Path, repository: str, revision: str) -> Path:
    # Keep the established Phase 0 receipt name; its body binds the repository.
    tokenizer_snapshot_path(cache_dir, repository, revision)
    return cache_dir / ("wikivector-" + revision + ".json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_files(snapshot: Path) -> tuple[TokenizerCacheFile, ...]:
    entries = []
    for name in REQUIRED_MODEL_FILES:
        path = snapshot / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"missing or empty model cache file: {name}")
        size = path.stat().st_size
        digest = sha256_file(path)
        if path.stat().st_size != size:
            raise ValueError(f"model cache file changed while being checked: {name}")
        entries.append(TokenizerCacheFile(path=name, size_bytes=size, sha256=digest))
    return tuple(entries)


def _atomic_receipt(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".model-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def record_model_cache(
    cache_dir: str | Path,
    *,
    repository: str = E5_REPOSITORY,
    revision: str = E5_REVISION,
) -> ModelCacheManifest:
    """Explicitly record six existing files and their matching tokenizer receipt.

    Called only by the download/record operation, never by tests or the encoder.
    The model receipt is written last. Interrupted receipt writes are detectable.
    """
    root = Path(cache_dir)
    snapshot = tokenizer_snapshot_path(root, repository, revision)
    manifest = ModelCacheManifest(
        repository=repository, revision=revision, files=_inspect_files(snapshot)
    )
    tokenizer = TokenizerCacheManifest(
        repository=repository,
        revision=revision,
        files=tuple(item for item in manifest.files if item.path in REQUIRED_TOKENIZER_FILES),
    )
    _atomic_receipt(
        tokenizer_manifest_path(root, repository, revision),
        tokenizer.model_dump_json(indent=2) + "\n",
    )
    # Opening the tokenizer checks actual metadata and parsing, before model success.
    PinnedTokenizer.from_cache(root, repository=repository, revision=revision)
    _atomic_receipt(
        model_manifest_path(root, repository, revision), manifest.model_dump_json(indent=2) + "\n"
    )
    return manifest


def verify_model_cache(
    cache_dir: str | Path,
    *,
    repository: str = E5_REPOSITORY,
    revision: str = E5_REVISION,
) -> VerifiedModelCache:
    """Hash all six recorded files and require the tokenizer's matching receipt."""
    root = Path(cache_dir)
    try:
        snapshot = tokenizer_snapshot_path(root, repository, revision)
        manifest = load_record(model_manifest_path(root, repository, revision), ModelCacheManifest)
        if (manifest.repository, manifest.revision) != (repository, revision):
            raise ValueError("model manifest repository/revision mismatch")
        actual = {item.path: item for item in _inspect_files(snapshot)}
        if {item.path: item for item in manifest.files} != actual:
            raise ValueError("cached model content differs from its recorded checksum manifest")
        tokenizer_receipt = load_record(
            tokenizer_manifest_path(root, repository, revision), TokenizerCacheManifest
        )
        if (
            tokenizer_receipt.repository != repository
            or tokenizer_receipt.revision != revision
            or {item.path: item for item in tokenizer_receipt.files}
            != {name: item for name, item in actual.items() if name in REQUIRED_TOKENIZER_FILES}
        ):
            raise ValueError("model and tokenizer cache receipts disagree")
        tokenizer = PinnedTokenizer.from_cache(root, repository=repository, revision=revision)
        return VerifiedModelCache(snapshot_path=snapshot, manifest=manifest, tokenizer=tokenizer)
    except (OSError, ValueError, RuntimeError) as error:
        raise ModelCacheError(
            f"Pinned model cache is unavailable or invalid: {error}. "
            "Run the explicit model-fetch command (or --record-cached for existing assets); "
            "no download was attempted."
        ) from error
