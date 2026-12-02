"""Offline ranking, selective-risk and sequence-composition metrics.

The beta/non-helical flags here are **sequence-composition proxies**
(Chou-Fasman propensities), not structural topology labels.  They are named
``beta_proxy_flags`` / ``nonhelical_proxy_flags`` everywhere so that no table
or claim can silently upgrade them to a structure annotation.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

# Chou-Fasman propensity scales (normalised, 20 standard residues).
_P_ALPHA = {
    "A": 1.42, "R": 0.98, "N": 0.67, "D": 1.01, "C": 0.70, "Q": 1.11,
    "E": 1.59, "G": 0.57, "H": 1.00, "I": 1.08, "L": 1.21, "K": 1.16,
    "M": 1.45, "F": 1.13, "P": 0.57, "S": 0.77, "T": 0.83, "W": 1.08,
    "Y": 0.69, "V": 1.06,
}
_P_BETA = {
    "A": 0.83, "R": 0.93, "N": 0.89, "D": 0.54, "C": 1.19, "Q": 1.10,
    "E": 0.37, "G": 0.75, "H": 0.87, "I": 1.60, "L": 1.30, "K": 0.74,
    "M": 1.05, "F": 1.38, "P": 0.55, "S": 0.75, "T": 1.19, "W": 1.37,
    "Y": 1.47, "V": 1.70,
}
_KE_SET = set("KRED")


def average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based average precision with average ranks for tied scores."""
    yy = np.asarray(y, dtype=np.float64)
    ss = np.asarray(scores, dtype=np.float64)
    if yy.shape != ss.shape or yy.ndim != 1 or len(yy) == 0:
        raise ValueError("y and scores must be non-empty 1D arrays of equal length.")
    if yy.sum() == 0:
        return 0.0
    order = np.argsort(-ss, kind="stable")
    yy = yy[order]
    tp = np.cumsum(yy)
    precision = tp / np.arange(1, len(yy) + 1, dtype=np.float64)
    return float(np.sum(precision * yy) / yy.sum())


def precision(y: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool)
    if m.sum() == 0:
        return 0.0
    return float(np.asarray(y, dtype=np.float64)[m].mean())


def recall(y: np.ndarray, mask: np.ndarray) -> float:
    yy = np.asarray(y, dtype=bool)
    m = np.asarray(mask, dtype=bool)
    if yy.sum() == 0:
        return 0.0
    return float((yy & m).sum() / yy.sum())


def selective_fdr(y: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of selected items with a negative label (0 for an empty set)."""
    m = np.asarray(mask, dtype=bool)
    if m.sum() == 0:
        return 0.0
    return float((~np.asarray(y, dtype=bool)[m]).mean())


def group_fdr_table(
    y: np.ndarray,
    mask: np.ndarray,
    groups: Sequence,
    alpha: float = 0.15,
    min_selected: int = 5,
) -> dict[object, dict[str, object]]:
    """Per-group selective FDR and violation flag at ``alpha``."""
    yy = np.asarray(y, dtype=bool)
    m = np.asarray(mask, dtype=bool)
    g = np.asarray(groups)
    if yy.shape != m.shape or yy.shape != g.shape:
        raise ValueError("y, mask and groups must have identical shape.")
    out: dict[object, dict[str, object]] = {}
    for name in pd.unique(g):
        sel = m & (g == name)
        n_sel = int(sel.sum())
        fdr = float((~yy[sel]).mean()) if n_sel else 0.0
        out[name] = {
            "n_selected": n_sel,
            "fdr": fdr,
            "violation": bool(n_sel >= min_selected and fdr > alpha),
        }
    return out


def ke_basic_fraction(sequences: Sequence[object]) -> np.ndarray:
    """Fraction of residues in ``{K, R, E, D}`` (composition proxy)."""
    out = np.empty(len(sequences), dtype=np.float64)
    for i, seq in enumerate(sequences):
        if not isinstance(seq, str) or not seq:
            out[i] = 0.0
            continue
        s = seq.strip().upper()
        k = sum(1 for ch in s if ch in _KE_SET)
        out[i] = k / len(s)
    return out


def _mean_propensity(seq: object, table: dict[str, float]) -> float:
    if not isinstance(seq, str) or not seq:
        return 1.0
    vals = [table[ch] for ch in seq.strip().upper() if ch in table]
    return float(np.mean(vals)) if vals else 1.0


def beta_proxy_flags(sequences: Sequence[object]) -> np.ndarray:
    """Chou-Fasman beta-sheet composition proxy (NOT a topology label)."""
    pa = np.array([_mean_propensity(s, _P_ALPHA) for s in sequences])
    pb = np.array([_mean_propensity(s, _P_BETA) for s in sequences])
    return (pb > pa + 0.05) & (pb >= 1.0)


def nonhelical_proxy_flags(sequences: Sequence[object]) -> np.ndarray:
    """Low alpha-helix propensity proxy (mean P_alpha < 1.0)."""
    pa = np.array([_mean_propensity(s, _P_ALPHA) for s in sequences])
    return pa < 1.0


def high_plddt_ke_mask(
    plddt: np.ndarray,
    sequences: Sequence[object],
    plddt_min: float = 90.0,
    ke_min: float = 0.30,
) -> np.ndarray:
    """High-confidence K+E-rich decoy proxy: pLDDT >= 90 and KE fraction >= 0.30."""
    p = np.asarray(plddt, dtype=np.float64)
    ke = ke_basic_fraction(sequences)
    return (p >= float(plddt_min)) & (ke >= float(ke_min))


def relative_gain(value: float | None, baseline: float | None) -> float | None:
    """Relative gain ``(value - baseline) / baseline``; ``None`` if undefined."""
    if value is None or baseline is None:
        return None
    if not np.isfinite(value) or not np.isfinite(baseline) or baseline <= 0.0:
        return None
    return float((value - baseline) / baseline)
