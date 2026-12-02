#!/usr/bin/env python3
"""Explicit, optional download of the configured immutable encoder snapshot.

Ordinary tests and doctor never call this script. --verify-only inspects the
existing cache without importing Hugging Face or making network requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from wikivector.config import ConfigError, load_config

REQUIRED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args()
    try:
        config = load_config(arguments.config)
        if config.model.revision is None:
            raise ValueError("Pin model.revision to an immutable commit before downloading")
        cache = config.paths.cache_root / config.model.cache_subdir
        expected = (
            cache
            / ("models--" + config.model.repository.replace("/", "--"))
            / "snapshots"
            / config.model.revision
        )
        manifest_path = cache / ("wikivector-" + config.model.revision + ".json")
        if not arguments.verify_only:
            if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}:
                raise ValueError(
                    "HF_HUB_OFFLINE is enabled; use --verify-only or explicitly disable it"
                )
            # Import only in the deliberate network operation.
            from huggingface_hub import snapshot_download

            cache.mkdir(parents=True, exist_ok=True)
            downloaded = Path(
                snapshot_download(
                    repo_id=config.model.repository,
                    revision=config.model.revision,
                    cache_dir=cache,
                    allow_patterns=list(REQUIRED_FILES),
                    max_workers=2,
                    local_files_only=False,
                    token=False,
                )
            )
            if downloaded.resolve() != expected.resolve():
                raise ValueError("Downloaded snapshot path differs from the configured revision")
        files = []
        for filename in REQUIRED_FILES:
            path = expected / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Required model cache file is missing or empty: {filename}")
            files.append(
                {"path": filename, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
        manifest = {
            "schema_version": 1,
            "repository": config.model.repository,
            "revision": config.model.revision,
            "files": files,
        }
        if arguments.verify_only:
            if not manifest_path.is_file():
                raise ValueError("No download manifest; first run the explicit model-fetch step")
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Cached model content differs from its recorded download manifest")
        else:
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=cache, prefix=".model-", delete=False
                ) as output:
                    temporary = Path(output.name)
                    json.dump(manifest, output, indent=2)
                    output.write("\n")
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, manifest_path)
                temporary = None
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        print(
            json.dumps({"status": "ok", "snapshot": str(expected), "manifest": str(manifest_path)})
        )
        return 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"Model cache operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
