#!/usr/bin/env python3
"""Explicitly fetch five pinned tokenizer files, without encoder weights.

--verify-only opens the recorded snapshot locally. Test execution never calls
the download path. A pre-existing model snapshot can be recorded without a
network request by passing --record-cached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from wikivector.config import ConfigError, load_config
from wikivector.embedding.tokenization import (
    REQUIRED_TOKENIZER_FILES,
    PinnedTokenizer,
    TokenizerCacheFile,
    TokenizerCacheManifest,
    tokenizer_manifest_path,
    tokenizer_snapshot_path,
)


def record_cache(cache: Path, repository: str, revision: str) -> Path:
    snapshot = tokenizer_snapshot_path(cache, repository, revision)
    entries = []
    for filename in REQUIRED_TOKENIZER_FILES:
        data = (snapshot / filename).read_bytes()
        entries.append(
            TokenizerCacheFile(
                path=filename, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
            )
        )
    manifest = TokenizerCacheManifest(
        repository=repository, revision=revision, files=tuple(entries)
    )
    target = tokenizer_manifest_path(cache, repository, revision)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=cache, prefix=".tokenizer-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(manifest.model_dump_json(indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, help="Override the configured tokenizer cache root"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument(
        "--record-cached", action="store_true", help="Record an existing cache; no network"
    )
    arguments = parser.parse_args(argv)
    try:
        config = load_config(arguments.config)
        revision = config.model.revision
        if revision is None:
            raise ValueError("Pin model.revision to an immutable commit first")
        repository = config.model.repository
        cache = arguments.cache_dir or config.paths.cache_root / config.model.cache_subdir
        expected = tokenizer_snapshot_path(cache, repository, revision)
        downloaded = False
        if not (arguments.verify_only or arguments.record_cached):
            if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}:
                raise ValueError(
                    "HF_HUB_OFFLINE is enabled; disable it for explicit tokenizer fetch"
                )
            from huggingface_hub import snapshot_download

            cache.mkdir(parents=True, exist_ok=True)
            actual = Path(
                snapshot_download(
                    repo_id=repository,
                    revision=revision,
                    cache_dir=cache,
                    allow_patterns=list(REQUIRED_TOKENIZER_FILES),
                    max_workers=2,
                    local_files_only=False,
                    token=False,
                )
            )
            if actual.resolve() != expected.resolve():
                raise ValueError("downloaded snapshot differs from the pinned revision")
            downloaded = True
        if not arguments.verify_only:
            record_cache(cache, repository, revision)
        tokenizer = PinnedTokenizer.from_cache(cache, repository=repository, revision=revision)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "snapshot": str(expected),
                    "manifest": str(tokenizer_manifest_path(cache, repository, revision)),
                    "repository": repository,
                    "revision": revision,
                    "model_max_length": tokenizer.model_max_length,
                    "files": list(REQUIRED_TOKENIZER_FILES),
                    "downloads_requested": downloaded,
                    "weights_requested": False,
                }
            )
        )
        return 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"Tokenizer cache operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
