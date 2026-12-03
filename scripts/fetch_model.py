#!/usr/bin/env python3
"""Explicitly fetch and record the pinned encoder's six required files.

--verify-only verifies both model and tokenizer receipts, entirely offline.
--record-cached records already present files, also without network access.
Inference and tests never invoke this script or silently download model assets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from wikivector.config import ConfigError, load_config
from wikivector.embedding.cache import (
    REQUIRED_MODEL_FILES,
    model_manifest_path,
    record_model_cache,
    sha256_file,
    verify_model_cache,
)
from wikivector.embedding.tokenization import tokenizer_manifest_path, tokenizer_snapshot_path

# Retain the established script constant/helper for callers of the Phase 0 tool.
REQUIRED_FILES = REQUIRED_MODEL_FILES
__all__ = ["REQUIRED_FILES", "main", "sha256_file"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="Override the configured model cache root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--record-cached", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        config = load_config(arguments.config)
        revision = config.model.revision
        if revision is None:
            raise ValueError("Pin model.revision to an immutable commit before downloading")
        repository = config.model.repository
        cache = arguments.cache_dir or config.paths.cache_root / config.model.cache_subdir
        expected = tokenizer_snapshot_path(cache, repository, revision)
        downloaded = False
        if not (arguments.verify_only or arguments.record_cached):
            if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}:
                raise ValueError(
                    "HF_HUB_OFFLINE is enabled; use --verify-only/--record-cached or disable it "
                    "for this explicit download operation"
                )
            from huggingface_hub import snapshot_download

            cache.mkdir(parents=True, exist_ok=True)
            actual = Path(
                snapshot_download(
                    repo_id=repository,
                    revision=revision,
                    cache_dir=cache,
                    allow_patterns=list(REQUIRED_FILES),
                    max_workers=2,
                    local_files_only=False,
                    token=False,
                )
            )
            if actual.resolve() != expected.resolve():
                raise ValueError("downloaded snapshot differs from the pinned revision")
            downloaded = True
        if not arguments.verify_only:
            record_model_cache(cache, repository=repository, revision=revision)
        verified = verify_model_cache(cache, repository=repository, revision=revision)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "snapshot": str(verified.snapshot_path),
                    "manifest": str(model_manifest_path(cache, repository, revision)),
                    "tokenizer_manifest": str(tokenizer_manifest_path(cache, repository, revision)),
                    "repository": repository,
                    "revision": revision,
                    "files": list(REQUIRED_FILES),
                    "downloads_requested": downloaded,
                    "weights_requested": downloaded,
                }
            )
        )
        return 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"Model cache operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
