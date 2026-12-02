"""Selection rules and fixed-sequence learn-then-test wrappers.

The global equal-coverage rule (``global-eq``) and the per-topology quota rule
share one exact coverage of ``participation``.  The learn-then-test wrappers
delegate to the frozen operators and never re-estimate the cluster ICC on the
same labels used by the test.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .operators import (
    cluster_beta_binomial_fixed_seq_ltt,
    estimate_cluster_icc_upper,
    exact_binomial_fixed_seq_ltt,
    min_support_for_bb_ltt,
    min_support_for_binomial_ltt,
)


def top_k_global(scores: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the global top-``k`` scores (stable, ties do not overshoot)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError("scores must be 1D.")
    k = int(max(0, min(k, len(s))))
    mask = np.zeros(len(s), dtype=bool)
    if k:
        order = np.argsort(-s, kind="stable")
        mask[order[:k]] = True
    return mask


def select_with_quotas(
    scores: np.ndarray,
    groups: Sequence,
    quotas: Mapping[object, int],
) -> np.ndarray:
    """Boolean mask selecting the top ``quota[g]`` rows within every group."""
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.shape != g.shape:
        raise ValueError("scores and groups must have identical shape.")
    mask = np.zeros(len(s), dtype=bool)
    for name, quota in quotas.items():
        idx = np.flatnonzero(g == name)
        quota = int(quota)
        if quota < 0:
            raise ValueError("quotas must be non-negative.")
        if quota > len(idx):
            raise ValueError(f"quota {quota} exceeds group {name} size {len(idx)}.")
        if quota:
            chosen = idx[np.argsort(-s[idx], kind="stable")[:quota]]
            mask[chosen] = True
    return mask


def quotas_from_global(scores: np.ndarray, groups: Sequence, k: int) -> dict[object, int]:
    """Count how many rows of each group fall inside the global top-``k``."""
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    mask = top_k_global(s, k)
    counts = pd.Series(g[mask]).value_counts()
    return {name: int(counts.get(name, 0)) for name in pd.unique(g)}


def build_ltt_arrays(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    n_grid: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the nested threshold arrays for the fixed-sequence test.

    Returns ``(selected, false_pos, grid)`` where ``grid`` is strictly
    decreasing and ``selected[:, j] = 1{S_i > grid[j]}``.  ``M_j`` is therefore
    non-decreasing in ``j``, which is the direction the operators expect.
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    y = np.asarray(cal_y)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("cal_scores and cal_y must be 1D arrays of equal length.")
    if len(s) == 0:
        raise ValueError("Calibration arrays are empty.")
    levels = np.linspace(0.99, 0.01, n_grid)
    grid = np.unique(np.quantile(s, levels))
    grid = np.sort(grid)[::-1]
    if len(grid) == 0:
        grid = np.array([float(s[0])])
    selected = (s[:, None] > grid[None, :]).astype(np.int64)
    fp = ((~y.astype(bool))[:, None] & (selected > 0)).astype(np.int64)
    return selected, fp, grid


def ltt_threshold(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    alpha: float = 0.15,
    delta: float = 0.10,
    cluster_ids: Sequence | None = None,
    rho_icc: float | None = None,
    pre_anchor_min_support: bool = True,
    n_grid: int = 60,
) -> dict[str, object]:
    """Run the fixed-sequence LTT and return the selected threshold.

    With ``cluster_ids`` and a *fixed* ``rho_icc`` the Beta-Binomial test is
    used; otherwise the exact binomial test.  ``threshold`` is ``None`` when
    the test abstains (no rejection), and ``mode`` records which law was used.
    """
    selected, false_pos, grid = build_ltt_arrays(cal_scores, cal_y, n_grid=n_grid)
    if cluster_ids is not None:
        if rho_icc is None:
            raise ValueError("rho_icc must be supplied together with cluster_ids.")
        c = np.asarray(cluster_ids)
        if c.shape != (selected.shape[0],):
            raise ValueError("cluster_ids must have length n_cal.")
        lam = cluster_beta_binomial_fixed_seq_ltt(
            selected,
            false_pos,
            c,
            grid,
            alpha=alpha,
            delta=delta,
            rho_icc=float(rho_icc),
            pre_anchor_min_support=pre_anchor_min_support,
        )
        m_min = min_support_for_bb_ltt(alpha, delta, float(rho_icc))
        mode = "beta_binomial"
    else:
        lam = exact_binomial_fixed_seq_ltt(
            selected,
            false_pos,
            grid,
            alpha=alpha,
            delta=delta,
            pre_anchor_min_support=pre_anchor_min_support,
        )
        m_min = min_support_for_binomial_ltt(alpha, delta)
        mode = "binomial"

    if lam is None:
        coverage = 0.0
    else:
        all_selected = selected.sum(axis=0)
        j = int(np.flatnonzero(np.isclose(grid, lam))[0])
        coverage = float(all_selected[j] / len(cal_scores))
    return {
        "threshold": None if lam is None else float(lam),
        "mode": mode,
        "alpha": float(alpha),
        "delta": float(delta),
        "m_min": int(m_min),
        "max_selected": int(selected.sum(axis=0).max()),
        "coverage": coverage,
        "n_grid": int(len(grid)),
    }


def ltt_select(scores: np.ndarray, threshold: float | None) -> np.ndarray:
    """Boolean mask of scores strictly above the selected LTT threshold."""
    s = np.asarray(scores, dtype=np.float64)
    if threshold is None:
        return np.zeros(len(s), dtype=bool)
    return s > float(threshold)


def cluster_icc_upper(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    cluster_ids: Sequence,
    threshold: float | None,
    conf: float = 0.95,
    n_boot: int = 500,
) -> float:
    """One-sided upper bound of the selected false-positive ICC.

    The selected set is defined by ``threshold`` on the calibration scores.
    Callers must pass a fold disjoint from the fold on which the threshold is
    tested; the ICC is never re-estimated per threshold inside the test.
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    y = np.asarray(cal_y).astype(bool)
    c = np.asarray(cluster_ids)
    if s.shape != y.shape or s.shape != c.shape:
        raise ValueError("cal_scores, cal_y and cluster_ids must have identical shape.")
    selected = ltt_select(s, threshold)
    if selected.sum() < 2:
        return 0.0
    _, upper = estimate_cluster_icc_upper(
        c, selected, selected & (~y), conf=conf, n_boot=n_boot
    )
    return float(upper)
