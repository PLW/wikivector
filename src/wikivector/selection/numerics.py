"""Ordered binary64 CPU arithmetic and its explicit scalar fallback.

This is intentionally a coordinate loop over vectorized passage/phrase tiles,
not a BLAS reduction. The multiply and add are separate NumPy operations for
each coordinate, in the same order as the independent scalar oracle. No
near-threshold tolerance or uncertainty band changes inclusion.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from wikivector.selection.reference import reference_score, require_scalar_binary64


def _numpy_binary64_available() -> bool:
    info = np.finfo(np.float64)
    return (info.bits, info.nmant, info.maxexp, info.minexp) == (64, 52, 1024, -1022)


def _validate_matrices(left: npt.NDArray[np.float32], right: npt.NDArray[np.float32]) -> None:
    if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
        raise ValueError("score matrices require float32 NumPy arrays")
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1] or left.shape[1] == 0:
        raise ValueError("score matrices must have matching nonempty coordinate dimensions")
    for matrix in (left, right):
        if matrix.dtype.kind != "f" or matrix.dtype.itemsize != 4:
            raise ValueError("score matrices require stored float32 coordinates")
        if not np.isfinite(matrix).all():
            raise ValueError("score matrix coordinates must be finite")


def _ordered_kernel(
    left: npt.NDArray[np.float32], right: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    left64 = left.astype(np.float64)
    right64 = right.astype(np.float64)
    scores = np.zeros((len(left), len(right)), dtype=np.float64)
    products = np.empty_like(scores)
    with np.errstate(over="raise", invalid="raise"):
        for coordinate in range(left.shape[1]):
            np.multiply(left64[:, coordinate, None], right64[None, :, coordinate], out=products)
            np.add(scores, products, out=scores)
    np.clip(scores, -1.0, 1.0, out=scores)
    scores[scores == 0.0] = 0.0
    return scores


def _scalar_matrix(
    left: npt.NDArray[np.float32], right: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    scores = np.empty((len(left), len(right)), dtype=np.float64)
    for row_index in range(len(left)):
        for phrase_index in range(len(right)):
            scores[row_index, phrase_index] = reference_score(left[row_index], right[phrase_index])
    return scores


def score_matrix(
    left: npt.NDArray[np.float32],
    right: npt.NDArray[np.float32],
    *,
    force_reference: bool = False,
) -> npt.NDArray[np.float64]:
    """Return exact policy scores; unsupported NumPy kernels use scalar arithmetic.

    SelectionInput owns normalization and embedding-space validation. This lower
    arithmetic boundary verifies the array representation and finite values. An
    unsupported scalar runtime raises rather than inventing a different policy.
    """
    require_scalar_binary64()
    _validate_matrices(left, right)
    if type(force_reference) is not bool:
        raise ValueError("force_reference must be a boolean")
    if force_reference or not _numpy_binary64_available():
        return _scalar_matrix(left, right)
    try:
        return _ordered_kernel(left, right)
    except (FloatingPointError, NotImplementedError):
        # Never accept scores from a kernel which cannot implement this policy.
        return _scalar_matrix(left, right)
