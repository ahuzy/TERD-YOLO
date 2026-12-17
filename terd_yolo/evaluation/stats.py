"""Seed-level statistics: mean and sample standard deviation, and Welch's t-test."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats as sps


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    """Mean and sample standard deviation (ddof=1; 0 for a single value)."""
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def welch_t_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Two-sided Welch's t-test (unequal variances) for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"diff": float(a.mean() - b.mean()), "t": float("nan"), "p": float("nan")}
    t, p = sps.ttest_ind(a, b, equal_var=False)
    return {"diff": float(a.mean() - b.mean()), "t": float(t), "p": float(p)}
