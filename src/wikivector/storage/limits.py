"""Operational read budgets for canonical provenance, independent of identities.

These readers still materialize Python records. A JSONL byte limit bounds the
serialized input, not peak RAM. Keep the conservative default and require an
explicit override for a measured larger pilot. Raw sources, individual records,
manifests and selection exports retain their separate limits.
"""

from __future__ import annotations

from wikivector.resources import positive_byte_limit, runtime_limits

DEFAULT_CANONICAL_JSONL_BYTES = 256 * 1024**2
MAX_CANONICAL_JSONL_LINE_BYTES = 16 * 1024**2
CANONICAL_JSONL_LIMIT_ENV = "WV_MAX_CANONICAL_JSONL_BYTES"


def canonical_jsonl_limit(max_jsonl_bytes: int | None = None) -> int:
    """Resolve a positive byte budget at call time; explicit arguments win.

    No environment value is captured at module import. In particular, this
    setting never becomes part of a passage, release or workflow configuration
    identity. All processes that read a larger release need a sufficient budget.
    """
    return positive_byte_limit(
        runtime_limits().canonical_jsonl_bytes if max_jsonl_bytes is None else max_jsonl_bytes,
        label="max_jsonl_bytes",
    )


def require_canonical_jsonl_size(size_bytes: int, *, max_bytes: int, label: str) -> None:
    """Fail before materialization, with the actual size and the configured cap."""
    if size_bytes > max_bytes:
        raise ValueError(
            f"{label} is {size_bytes:,} bytes and exceeds the canonical JSONL read limit "
            f"of {max_bytes:,} bytes; adjust canonical_jsonl_bytes in the resource policy "
            "for a measured larger pilot, or use bounded ingestion batches. "
            "This file-size guard is not an out-of-memory error."
        )
