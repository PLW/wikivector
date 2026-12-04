"""Validate the live arithmetic environment without performing selection.

Input preparation and both scoring implementations share only this environment
guard. The reference's accumulation and membership remain independent.
"""

from __future__ import annotations

import sys

import numpy as np


def require_scalar_binary64() -> None:
    """Reject runtimes which cannot implement the named authoritative rule."""
    info = sys.float_info
    if (info.radix, info.mant_dig, info.max_exp, info.min_exp, info.rounds) != (
        2,
        53,
        1024,
        -1021,
        1,
    ):
        raise RuntimeError("selection requires IEEE binary64 with round-to-nearest arithmetic")
    # sys.float_info.rounds is a startup snapshot, not the current floating-point
    # environment. These operations must execute on local operands (no folded
    # constant expressions). The odd significand case also detects toward-zero.
    one = float.fromhex("0x1.0000000000000p+0")
    half_ulp = float.fromhex("0x1.0000000000000p-53")
    odd = float.fromhex("0x1.0000000000001p+0")
    even = float.fromhex("0x1.0000000000002p+0")
    if one + half_ulp != one or -one - half_ulp != -one or odd + half_ulp != even:
        raise RuntimeError("selection requires active round-to-nearest, ties-to-even arithmetic")
    # DAZ can erase a stored float32 subnormal on conversion; FTZ can erase one
    # while preparing float32 inputs. Test exact bit patterns in both directions.
    smallest = float.fromhex("0x1p-149")
    stored = np.array([1], dtype=np.uint32).view(np.float32)
    with np.errstate(under="ignore"):
        converted_bits = np.asarray([smallest], dtype=np.float32).view(np.uint32)
    if float(stored[0]) != smallest or int(converted_bits[0]) != 1:
        raise RuntimeError("selection requires preserved float32 subnormals (DAZ/FTZ disabled)")
