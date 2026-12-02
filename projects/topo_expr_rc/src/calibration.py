"""Topology calibration, quantile matching and retention-constrained quotas.

This module implements the offline calibration pieces of Theorem 2B:

* per-group Platt maps ``p_tau(s) = sigma(a_tau + b_tau s)``;
* unlabeled equal-quantile quotas (the A2 ablation);
* the strictly concave KKT quota problem with a minimum-retention constraint
  ``q_tau >= phi_min`` (solved by bisection on the dual variable);
* loading of the small external binding anchor
  ``figures/fig6__rfdiffusion_binders_predictions.csv`` from the MGnify archive.

Nothing here re-uses labels of the group being calibrated: callers pass the
scores/labels of *other* groups.  The external anchor is small and its
sequence-identity disjointness from the evaluation tables is **not** verified
here; see docs/09 section 6.3.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ANCHOR_MEMBER = "figures/fig6__rfdiffusion_binders_predictions.csv"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def fit_platt(scores: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Fit ``P(Y=1) = sigma(a + b s)`` by ridge logistic MLE; returns ``(a, b)``."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and y must be 1D arrays of equal length.")
    if len(s) == 0:
        raise ValueError("Cannot fit Platt scaling on an empty sample.")
    if len(np.unique(y)) < 2:
        p = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
        return np.array([np.log(p / (1.0 - p)), 0.0])

    def nll(w: np.ndarray) -> float:
        eta = w[0] + w[1] * s
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + l2 * w[1] ** 2)

    res = minimize(nll, np.array([0.0, 1.0]), method="L-BFGS-B")
    if not np.isfinite(res.fun):
        raise RuntimeError(f"Platt fit failed: {res.message}")
    return np.asarray(res.x, dtype=np.float64)


def apply_platt(scores: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt map, clipped to a safe probability range."""
    params = np.asarray(params, dtype=np.float64)
    if params.shape != (2,):
        raise ValueError("params must be a length-2 array (a, b).")
    return _sigmoid(params[0] + params[1] * np.asarray(scores, dtype=np.float64))


def fit_group_platt(
    scores: np.ndarray,
    y: np.ndarray,
    groups: Sequence,
    min_rows: int = 30,
    min_pos: int = 2,
    min_neg: int = 2,
) -> tuple[dict[object, np.ndarray], np.ndarray]:
    """Fit a Platt map per group with a pooled fallback.

    Groups with fewer than ``min_rows`` rows or fewer than ``min_pos`` /
    ``min_neg`` examples receive no own map and are scored by the pooled map.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(groups)
    if s.shape != y.shape or s.shape != g.shape:
        raise ValueError("scores, y and groups must have identical 1D shape.")
    global_params = fit_platt(s, y)
    params: dict[object, np.ndarray] = {}
    for name in pd.unique(g):
        m = g == name
        yy = y[m]
        if m.sum() < min_rows or yy.sum() < min_pos or (1.0 - yy).sum() < min_neg:
            continue
        params[name] = fit_platt(s[m], yy)
    return params, global_params


def apply_group_platt(
    scores: np.ndarray,
    groups: Sequence,
    group_params: Mapping[object, np.ndarray],
    global_params: np.ndarray,
) -> np.ndarray:
    """Apply per-group Platt maps, falling back to the pooled map."""
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.shape != g.shape:
        raise ValueError("scores and groups must have identical shape.")
    out = np.empty(len(s), dtype=np.float64)
    for name in pd.unique(g):
        m = g == name
        params = group_params.get(name, global_params)
        out[m] = apply_platt(s[m], params)
    return out


def group_quantile_quotas(
    scores: np.ndarray,
    groups: Sequence,
    participation: float,
) -> dict[object, int]:
    """Largest-remainder equal-quantile allocation summing to exactly 15% of n."""
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.shape != g.shape:
        raise ValueError("scores and groups must have identical shape.")
    if not (0.0 < participation < 1.0):
        raise ValueError("participation must lie in (0, 1).")
    names = list(pd.unique(g))
    sizes = np.array([int((g == name).sum()) for name in names], dtype=np.int64)
    total = int(round(participation * len(s)))
    total = min(total, int(sizes.sum()))
    raw = participation * sizes
    quota = np.floor(raw).astype(np.int64)
    remainder = total - int(quota.sum())
    if remainder > 0:
        order = np.argsort(-(raw - quota), kind="stable")
        for i in order:
            if remainder == 0:
                break
            if quota[i] < sizes[i]:
                quota[i] += 1
                remainder -= 1
        # Numerical edge: distribute any residue to the largest groups.
        while remainder > 0:
            i = int(np.argmax(sizes - quota))
            if sizes[i] <= quota[i]:
                break
            quota[i] += 1
            remainder -= 1
    quota = np.minimum(quota, sizes)
    return {name: int(q) for name, q in zip(names, quota)}


def estimate_quantile_precision_curves(
    scores: np.ndarray,
    y: np.ndarray,
    groups: Sequence,
    n_grid: int = 101,
) -> dict[object, tuple[np.ndarray, np.ndarray]]:
    """Empirical quantile-precision curves ``psi_tau(q)`` on a fixed q grid.

    ``psi(q)`` is the fraction of positives among the top ``q`` fraction of a
    group.  Sampling noise is removed by a running minimum so the curve is
    non-increasing, as required by the KKT argument.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(groups)
    if s.shape != y.shape or s.shape != g.shape:
        raise ValueError("scores, y and groups must have identical 1D shape.")
    q_grid = np.linspace(0.0, 1.0, n_grid)
    curves: dict[object, tuple[np.ndarray, np.ndarray]] = {}
    for name in pd.unique(g):
        m = g == name
        ss = s[m]
        yy = y[m]
        order = np.argsort(-ss, kind="stable")
        yy = yy[order]
        n = len(yy)
        if n == 0:
            continue
        cum = np.cumsum(yy)
        psi = np.empty(n_grid, dtype=np.float64)
        for i, q in enumerate(q_grid):
            k = int(np.ceil(q * n))
            psi[i] = float(cum[k - 1] / k) if k > 0 else 1.0
        psi = np.minimum.accumulate(psi)
        curves[name] = (q_grid.copy(), psi)
    return curves


def solve_kkt_quotas(
    curves: Mapping[object, tuple[np.ndarray, np.ndarray]],
    priors: Mapping[object, float],
    participation: float,
    phi_min: float = 0.0,
) -> dict[object, float]:
    """Solve the strictly concave retention-constrained quota problem.

    Maximise ``sum_tau pi_tau * integral_0^{q_tau} psi_tau(u) du`` subject to
    ``sum_tau pi_tau q_tau = participation`` and ``phi_min <= q_tau <= 1``.

    Because the objective is separable and concave, the KKT conditions reduce
    to ``psi_tau(q_tau) = lambda - nu_tau`` with ``nu_tau >= 0`` only at the
    lower bound.  We bisect on the scalar ``lambda`` for the exact solution.
    """
    names = list(curves.keys())
    if not names:
        raise ValueError("curves must be non-empty.")
    total_prior = float(sum(priors[name] for name in names))
    if total_prior <= 0.0:
        raise ValueError("priors must sum to a positive value.")
    pi = np.array([float(priors[name]) / total_prior for name in names])
    if not (0.0 <= phi_min < 1.0):
        raise ValueError("phi_min must lie in [0, 1).")
    if phi_min > participation:
        raise ValueError("phi_min cannot exceed participation (infeasible).")
    if not (0.0 < participation < 1.0):
        raise ValueError("participation must lie in (0, 1).")

    q_grids = [curves[name][0] for name in names]
    psis = [curves[name][1] for name in names]

    def q_of_lambda(lam: float) -> np.ndarray:
        q = np.empty(len(names), dtype=np.float64)
        for i, (qg, psi) in enumerate(zip(q_grids, psis)):
            # psi is non-increasing; reverse it for np.interp.
            qi = float(np.interp(lam, psi[::-1], qg[::-1]))
            q[i] = np.clip(qi, phi_min, 1.0)
        return q

    lam_lo = float(min(psi[-1] for psi in psis) - 1.0)
    lam_hi = float(max(psi[0] for psi in psis) + 1.0)
    if float(pi @ q_of_lambda(lam_hi)) > participation:
        raise RuntimeError("KKT bracketing failed at the upper end.")
    if float(pi @ q_of_lambda(lam_lo)) < participation:
        raise RuntimeError("KKT bracketing failed at the lower end.")
    for _ in range(200):
        mid = 0.5 * (lam_lo + lam_hi)
        if float(pi @ q_of_lambda(mid)) > participation:
            lam_lo = mid
        else:
            lam_hi = mid
    q = q_of_lambda(0.5 * (lam_lo + lam_hi))
    q = np.clip(q, phi_min, 1.0)
    # Restore the equality constraint exactly after clipping/float error.
    scale = participation / float(pi @ q)
    q = np.clip(q * scale, phi_min, 1.0)
    for _ in range(20):
        gap = participation - float(pi @ q)
        if abs(gap) < 1e-12:
            break
        free = q < 1.0
        if gap > 0:
            q[free] = np.minimum(1.0, q[free] + gap / max(float(pi[free].sum()), 1e-12))
        else:
            free = q > phi_min
            q[free] = np.maximum(phi_min, q[free] + gap / max(float(pi[free].sum()), 1e-12))
    return {name: float(q[i]) for i, name in enumerate(names)}


def quotas_from_fractions(
    fractions: Mapping[object, float],
    groups: Sequence,
) -> dict[object, int]:
    """Convert per-group selection fractions to integer quotas (exact 15% total)."""
    g = np.asarray(groups)
    names = list(fractions.keys())
    sizes = np.array([int((g == name).sum()) for name in names], dtype=np.int64)
    raw = np.array([float(fractions[name]) * sizes[i] for i, name in enumerate(names)])
    quota = np.floor(raw).astype(np.int64)
    total = int(round(float(raw.sum())))
    remainder = total - int(quota.sum())
    order = np.argsort(-(raw - quota), kind="stable")
    for i in order:
        if remainder <= 0:
            break
        if quota[i] < sizes[i]:
            quota[i] += 1
            remainder -= 1
    return {name: int(min(quota[i], sizes[i])) for i, name in enumerate(names)}


# ---------------------------------------------------------------------------
# External binding anchor (small, structure-scored, disjointness unverified)
# ---------------------------------------------------------------------------

_TARGET_ALIASES = {
    "IL-7Ra": "IL7Ra",
    "IL7Ra": "IL7Ra",
    "PD-L1": "Pdl1",
    "PDL1": "Pdl1",
    "Pdl1": "Pdl1",
    "MDM2": "Mdm2",
    "Mdm2": "Mdm2",
    "InsulinR": "InsulinR",
    "Insulin Receptor": "InsulinR",
    "EGFR": "EGFR",
    "TrkA": "TrkA",
}


def normalise_target(name: object) -> str:
    text = str(name).strip()
    return _TARGET_ALIASES.get(text, text)


def load_external_binder_anchor(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Read the 599-row RFdiffusion binder anchor from the MGnify zip."""
    root = Path(data_dir) if data_dir is not None else Path("./data")
    zip_path = root / "raw/mgnify/figures.zip"
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Missing {zip_path}; fetch the MGnify archive with scripts/fetch_benchmarks.py."
        )
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(ANCHOR_MEMBER) as fh:
            df = pd.read_csv(fh)
    df = df.rename(
        columns={
            "predicted_AF2_pLDDT": "af2_plddt",
            "predicted_AF3_ipSAE": "af3_ipsae",
            "experiment": "experiment",
        }
    )
    df["target_norm"] = df["target"].map(normalise_target)
    df["experiment"] = df["experiment"].astype(bool)
    return df[["pdb", "target_norm", "experiment", "af2_plddt", "af3_ipsae"]].reset_index(drop=True)


def fit_anchor_group_platt(
    anchor: pd.DataFrame,
    min_rows: int = 30,
    min_pos: int = 5,
    min_neg: int = 5,
) -> dict[str, object]:
    """Fit per-target two-feature Platt maps on the external anchor.

    Returns a dict with the anchor feature standardisation and the parameter
    maps; targets with too few rows/examples fall back to ``__pooled__``.
    """
    x = anchor[["af2_plddt", "af3_ipsae"]].to_numpy(dtype=np.float64)
    mean = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd > 0.0, sd, 1.0)
    z = (x - mean) / sd
    y = anchor["experiment"].to_numpy(dtype=np.float64)

    def fit(zs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        if len(np.unique(ys)) < 2:
            p = float(np.clip(ys.mean(), 1e-6, 1.0 - 1e-6))
            return np.array([np.log(p / (1.0 - p)), 0.0, 0.0])
        Z = np.column_stack([np.ones(len(zs)), zs])

        def nll(w: np.ndarray) -> float:
            eta = Z @ w
            return float(np.mean(np.logaddexp(0.0, eta) - ys * eta) + 1e-3 * np.sum(w[1:] ** 2))

        return np.asarray(minimize(nll, np.zeros(3), method="L-BFGS-B").x, dtype=np.float64)

    pooled = fit(z, y)
    params: dict[str, np.ndarray] = {"__pooled__": pooled}
    for target in pd.unique(anchor["target_norm"]):
        m = anchor["target_norm"].to_numpy() == target
        yy = y[m]
        if m.sum() < min_rows or yy.sum() < min_pos or (1.0 - yy).sum() < min_neg:
            continue
        params[str(target)] = fit(z[m], yy)
    return {"mean": mean, "sd": sd, "params": params}


def apply_anchor_platt(df: pd.DataFrame, model: Mapping[str, object]) -> np.ndarray:
    """Score Overath rows with the external anchor calibration.

    Uses ``af2_plddt_binder`` and ``af3_ipSAE_avg`` and the anchor's
    standardisation; targets without their own map use ``__pooled__``.
    """
    x = df[["af2_plddt_binder", "af3_ipSAE_avg"]].to_numpy(dtype=np.float64)
    mean = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["sd"], dtype=np.float64)
    z = (x - mean) / sd
    params = model["params"]
    assert isinstance(params, dict)
    targets = df["target_id"].map(normalise_target).to_numpy()
    out = np.empty(len(df), dtype=np.float64)
    for target in pd.unique(targets):
        m = targets == target
        p = params.get(str(target), params["__pooled__"])
        out[m] = _sigmoid(p[0] + z[m] @ p[1:])
    return out
