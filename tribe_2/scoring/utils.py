"""Shared utilities for scoring modules."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def to_means(roi_activations: Mapping[str, np.ndarray | float]) -> dict[str, float]:
    """Collapse per-timestep arrays to scalar means, or pass through scalars."""
    out: dict[str, float] = {}
    for k, v in roi_activations.items():
        if hasattr(v, "mean"):
            out[k] = float(np.mean(v))
        else:
            out[k] = float(v)
    return out
