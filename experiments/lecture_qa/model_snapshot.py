"""Local-only model resolution and temporary adapter binding for pinned Unsloth."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any


def _cache_error(model: str, revision: str, detail: str) -> ValueError:
    return ValueError(
        f"Pinned model cache is missing or incomplete for {model}@{revision}: {detail}. "
        "Finish the pinned model prefetch, or rerun h100-restart, using the same "
        "HF_HOME/HF_HUB_CACHE. This loader does not download model files."
    )


def resolve_model_snapshot(config: dict[str, Any], *, require_weights: bool = True) -> Path:
    """Resolve the immutable cache snapshot and check files before GPU loading.

    Hugging Face can return a partially populated snapshot in local-only mode.
    Check the index and shard presence without reading multi-gigabyte weights.
    """
    model, revision = config["model"], config["model_revision"]
    if (
        not isinstance(model, str)
        or not isinstance(revision, str)
        or not re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        raise ValueError("The model must have a repository ID and immutable 40-character revision")
    from huggingface_hub import snapshot_download

    cache = os.environ.get("HF_HUB_CACHE")
    kwargs: dict[str, Any] = {
        "repo_id": model,
        "revision": revision,
        "local_files_only": True,
    }
    if cache:
        kwargs["cache_dir"] = str(Path(cache).expanduser().absolute())
    try:
        # Keep the actual cache pathname: Unsloth also examines the GPT-OSS model name.
        snapshot = Path(os.path.abspath(snapshot_download(**kwargs)))
    except Exception as error:
        raise _cache_error(model, revision, "the exact revision was not found locally") from error
    if (
        snapshot.name != revision
        or snapshot.parent.name != "snapshots"
        or snapshot.parent.parent.name != "models--" + model.replace("/", "--")
    ):
        raise _cache_error(model, revision, f"unexpected snapshot path {snapshot}")
    if cache and snapshot.parent.parent.parent.resolve() != Path(cache).expanduser().resolve():
        raise _cache_error(model, revision, "snapshot is outside the configured HF_HUB_CACHE")

    def require_file(name: str) -> Path:
        path = snapshot / name
        if not path.is_file() or path.stat().st_size == 0:
            raise _cache_error(model, revision, f"missing or empty {name}")
        return path

    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        require_file(name)
    if not require_weights:
        return snapshot
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        try:
            weights = json.loads(require_file(index.name).read_text(encoding="utf-8"))["weight_map"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise _cache_error(model, revision, "invalid safetensors weight index") from error
        if (
            not isinstance(weights, dict)
            or not weights
            or any(not isinstance(key, str) or not key for key in weights)
            or any(not isinstance(name, str) or not name for name in weights.values())
        ):
            raise _cache_error(model, revision, "empty or invalid safetensors weight map")
        for name in sorted(set(weights.values())):
            relative = PurePosixPath(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or "\\" in name
                or relative.suffix != ".safetensors"
            ):
                raise _cache_error(model, revision, f"unsafe shard filename {name!r}")
            # Standard HF cache files are links into ../blobs; permit those links.
            require_file(name)
    else:
        require_file("model.safetensors")
    return snapshot


@contextmanager
def local_adapter_view(adapter_path: Path, snapshot_path: Path) -> Iterator[Path]:
    """Bind a portable adapter to a local base without editing its saved bytes.

    Unsloth reads base_model_name_or_path again during native adapter reload.
    A temporary view keeps that whole loading path local while retaining its
    normal PEFT post-patching and saved tokenizer behavior.
    """
    adapter_path = adapter_path.expanduser().resolve()
    snapshot_path = snapshot_path.expanduser().absolute()
    if not snapshot_path.is_dir():
        raise ValueError(f"Local base snapshot does not exist: {snapshot_path}")
    config = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected an adapter configuration object")
    config["base_model_name_or_path"] = str(snapshot_path)
    with TemporaryDirectory(prefix="wikivector-adapter-local-") as directory:
        view = Path(directory)
        for source in adapter_path.iterdir():
            if source.name != "adapter_config.json":
                (view / source.name).symlink_to(source, target_is_directory=source.is_dir())
        (view / "adapter_config.json").write_text(
            json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        yield view
