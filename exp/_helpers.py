"""Shared helper utilities used across SMELT-ISR experiment parts.

This module centralizes pure helper functions — numeric normalization,
JSON serialization safety — that multiple ``exp/part_*.py`` files import
via ``from ._helpers import ...``.
"""

from __future__ import annotations

import math
from typing import Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def _finite_float(value: object) -> Optional[float]:
    """Convert to a finite float; returns None if conversion fails or value is non-finite.

    Handles booleans (explicitly returns None), integers, floats, and arbitrary
    objects that can be coerced via float().  Overflow, NaN, Inf all produce None.
    """
    if isinstance(value, bool):
        return None
    # numpy bool_ is a subclass of int, not bool; reject it explicitly
    if np is not None and isinstance(value, np.bool_):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _json_safe(value):
    """Recursively convert non-finite floats (NaN/Inf) to None.

    ``json.dumps`` would otherwise emit non-standard JSON literals
    (NaN / Infinity) that other parsers reject; converting to null
    preserves the field while clearly marking it as "non-finite".
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            key: _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [
            _json_safe(item)
            for item in sorted(value, key=repr)
        ]
    return value
