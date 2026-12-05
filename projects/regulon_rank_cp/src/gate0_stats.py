"""WellSafe-Cell Gate 0 statistics, exactly as pre-registered in docs/14.

C1: variance components on balanced per-drug subpanels (A.6 moment estimator)
    plus the pre-registered sigma_mu2 plug-in.
C2: measured same-well vs well-disjoint correlation drop vs the two Theorem 1A
    closed forms; gate value = min(R2_RE, R2_ANOVA), OLS with intercept.
C3: unweighted fixed-sequence LTT and monotonized gCRC on X-Atlas cross-line
    shift; boolean = both far-bin FDPs > alpha=0.10 with >= 10 far perturbations.
C4: dual-axis KMM weights (frozen bandwidth = calibration d_cos median),
    clipped with ESS reported; weighted envelope CRC as the comparator only.

Nothing here reads labels that the design forbids, nothing tunes after seeing
results, and every convention is a module constant tied to docs/14.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .operators import (
    clip_weights_with_ess,
    envelope_weighted_crc_select,
    oracle_ceiling_corr,
    same_well_corr_centered_anova,
    same_well_corr_random_effects,
    weighted_variance_components,
)

# ---- docs/14 pre-registered constants -------------------------------------
ALPHA_FDP = 0.10          # C3 main alpha (Table 3)
FAR_COS = 0.5             # C3 far-bin cosine-distance threshold
MIN_FAR_PERT = 10         # C3: below this the boolean is False (insufficient evidence)
DEG_TOP_FRAC = 0.05       # C3 descriptive proxy truth: top 5% |delta| ...
DEG_MIN_ABS = 0.25        # ... and |delta| >= 0.25 log units
KMM_MAX_WEIGHT = 10.0     # C4
MIN_SELECTED_GENES = 5    # C4 [P0-3] guard
COS_SENSITIVITY = (0.3, 0.4, 0.5, 0.6, 0.7)  # C3.6 detail-only grid


def _gene_center(v: np.ndarray) -> np.ndarray:
    return v - v.mean()


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = _gene_center(np.asarray(a, dtype=np.float64))
    b = _gene_center(np.asarray(b, dtype=np.float64))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def sigma_mu2_plugin(
    y: np.ndarray,
    comp: dict,
) -> float:
    """docs/14 C1.4 plug-in (crossed split-plot variance of grand mean).

    y shape (M, W, G) log1p treated pseudobulk.  Main-effect energy of the
    cross-line, cross-plate mean profile minus its sampling-noise expectation:

        sigma_mu2 = max(0, ||mean_{c,w} Y - gene_mean||_G^2
                          - (sigma_gamma2/M + (sigma_u2 + sigma_e2*mean(h)/M)/W))

    Negative raw values are clipped to 0 and the caller counts them.
    """
    m, w, _ = y.shape
    grand = y.mean(axis=(0, 1))
    energy = float(np.mean(_gene_center(grand) ** 2))
    if comp["weight_identifiable"]:
        noise = comp["sigma_gamma2"] / m + (
            comp["sigma_u2"] + comp["sigma_e2"] * float(np.mean(comp["h_w"])) / m
        ) / w
    else:
        noise = comp["sigma_gamma2"] / m + comp["sigma_u2"] / w
    return max(0.0, energy - noise)


def theorem_1a_drug_record(
    y: np.ndarray,
    n_cells: np.ndarray,
) -> dict:
    """One drug's balanced subpanel -> components, correlations, drops.

    y: (M, W, G) log1p treated pseudobulk; n_cells: (M, W).
    Measured correlations follow docs/14 C2.1 (gene-mean-centered Pearson,
    Lemma A.2); same-well predictor leaves out the target line only,
    well-disjoint predictor leaves out the target line AND the target plate.
    """
    m, w, g = y.shape
    comp = weighted_variance_components(y, n_cells)
    mu2 = sigma_mu2_plugin(y, comp)
    e2 = comp["sigma_e2"] if comp["weight_identifiable"] else 0.0
    gamma2 = comp["sigma_gamma2"]
    u2 = comp["sigma_u2"]

    r_same_list, r_disj_list = [], []
    for wi in range(w):
        for ci in range(m):
            target = y[ci, wi]
            same_pred = np.delete(y[:, wi], ci, axis=0).mean(axis=0)
            other_plates = np.delete(y, wi, axis=1)          # (M, W-1, G)
            disj_pred = np.delete(other_plates, ci, axis=0).mean(axis=(0, 1))
            r_same_list.append(_pearson(target, same_pred))
            r_disj_list.append(_pearson(target, disj_pred))
    r_same = float(np.mean(r_same_list))
    r_disj = float(np.mean(r_disj_list))

    c_oracle = oracle_ceiling_corr(mu2, gamma2, u2, e2)
    rho_re = same_well_corr_random_effects(mu2, gamma2, u2, e2, m)
    rho_an = same_well_corr_centered_anova(mu2, gamma2, u2, e2, m)
    return {
        "M": m,
        "W": w,
        "G": g,
        "sigma_mu2": mu2,
        "sigma_gamma2": gamma2,
        "sigma_u2": u2,
        "sigma_e2": comp["sigma_e2"],
        "weight_identifiable": comp["weight_identifiable"],
        "r_same_measured": r_same,
        "r_disjoint_measured": r_disj,
        "drop_measured": r_same - r_disj,
        "c_oracle": c_oracle,
        "rho_re_pred": rho_re,
        "rho_an_pred": rho_an,
        "drop_pred_re": rho_re - c_oracle,
        "drop_pred_an": rho_an - c_oracle,
    }


def ols_r2(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS with intercept of y on x; R2 = 1 - SS_res/SS_tot (docs/14 C2.3)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"r2": r2, "slope": float(coef[1]), "intercept": float(coef[0]), "n": int(len(x))}


# ---- C3: unweighted calibrators -------------------------------------------

def _fixed_seq_threshold(
    cal_fdp_curves: list[tuple[np.ndarray, np.ndarray]],
    alpha: float,
    plus_one: bool,
) -> float:
    """Shared fixed-sequence scan over a DESCENDING lambda grid.

    Each calibration unit contributes (grid, fdp_curve) on the SAME descending
    grid, so index 0 is the TIGHTEST threshold (largest lambda, smallest
    selection) and the last index the loosest.  The fixed sequence walks
    tight -> loose and stops at the first rejection; the returned threshold is
    the last accepted one.

    LTT (plus_one=True): stat_j = (sum_i FDP_i(lam_j) + 1) / (n + 1); accept
        while stat <= alpha (super-uniform p-value prefix, docs/14 C3.4).
    gCRC (plus_one=False): monotonize the mean FDP curve over tighter
        thresholds, env_j = sup_{k <= j} mean FDP(lam_k) (Prinster-style
        empirical-risk monotonization; no +1, no test-point weight).
    Returns +inf when even the tightest test fails (select none), -inf when
    every grid point passes (select all).
    """
    grid = cal_fdp_curves[0][0]
    curves = np.stack([c for _, c in cal_fdp_curves])
    n = len(curves)
    if plus_one:
        stat = (curves.sum(axis=0) + 1.0) / (n + 1.0)
    else:
        stat = np.maximum.accumulate(curves.mean(axis=0))
    ok = stat <= alpha
    if not ok[0]:
        return float("inf")
    fail_idx = np.flatnonzero(~ok)
    if len(fail_idx) == 0:
        return float("-inf")
    return float(grid[fail_idx[0] - 1])


def _fdp_curve(scores: np.ndarray, is_true: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """FDP(lambda) = FP / max(1, n_sel), strict-open selection, O(G log G).

    Sort scores descending; cumulative counts give n_sel / FP just above each
    grid point via searchsorted on the negated sorted scores.
    """
    order = np.argsort(-scores, kind="stable")
    s_sorted = scores[order]
    fp_cum = np.concatenate([[0], np.cumsum(~is_true[order])])
    # n_sel(lam) = #{s > lam}; -s_sorted is ascending, side='left' excludes ties
    neg = -s_sorted
    k = np.searchsorted(neg, -grid, side="left")  # count of s > lam (strict)
    fp = fp_cum[k]
    return np.where(k > 0, fp / np.maximum(k, 1), 0.0)


N_GRID = 4096  # docs/14 C3.4 quantile grid (engineering bound, semantics unchanged)


def calibrate_unweighted(
    cal_scores: np.ndarray,
    cal_is_true: np.ndarray,
    alpha: float = ALPHA_FDP,
    n_grid: int = N_GRID,
) -> dict:
    """Per-perturbation LTT / gCRC thresholds on one shared descending grid.

    cal_scores / cal_is_true: (n_cal, G).  Grid = deduplicated equidistant
    quantiles of the calibration scores, DESCENDING (docs/14 C3.4, quantile
    grid per the Cascade build_ltt_arrays precedent); index 0 = largest
    lambda = tightest selection, and the fixed sequence walks tight -> loose.
    """
    levels = np.linspace(1.0, 0.0, n_grid)
    grid = np.unique(np.quantile(cal_scores, levels))[::-1]
    curves = [
        (grid, _fdp_curve(cal_scores[i], cal_is_true[i], grid))
        for i in range(len(cal_scores))
    ]
    return {
        "grid": grid,
        "ltt_lambda": _fixed_seq_threshold(curves, alpha, plus_one=True),
        "gcrc_lambda": _fixed_seq_threshold(curves, alpha, plus_one=False),
    }


def pooled_far_fdp(
    test_scores: np.ndarray,
    test_is_true: np.ndarray,
    far_mask: np.ndarray,
    lam: float,
) -> dict:
    """Pooled FP / selected over far-bin test perturbations (docs/14 C3.5)."""
    sel = test_scores[far_mask] > lam
    n_sel = int(sel.sum())
    fp = int(np.sum(sel & ~test_is_true[far_mask]))
    return {
        "far_n_pert": int(far_mask.sum()),
        "n_selected": n_sel,
        "n_false": fp,
        "fdp": fp / n_sel if n_sel else 0.0,
    }


# ---- C4: frozen dual-axis KMM ----------------------------------------------

KMM_SUBSAMPLE = 2048  # docs/14 C4 engineering bound: deterministic subsample for the QP


def kmm_weights(
    cal_features: np.ndarray,
    test_features: np.ndarray,
    bandwidth: float | None = None,
    b_cap: float = 10.0,
    epsilon: float = 0.01,
    n_iter: int = 2000,
    max_cal: int = KMM_SUBSAMPLE,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Quadratic-program KMM density ratio with frozen RBF bandwidth.

    Features xi = [d_cos, log1p(basal spectral mean)] (docs/14 C4).  Bandwidth
    defaults to the FULL calibration d_cos median (data moment, not fitted).
    The QP is solved on a deterministic subsample of at most ``max_cal``
    calibration points (evenly spaced indices -- no RNG, reproducible); the
    returned weight vector covers ONLY those points.  Lipschitz constant is
    bounded by the Gershgorin row-sum bound (no O(n^3) eigendecomposition).
    Returns (weights_for_subsample, bandwidth_used, ess_after_clip).
    """
    x_full = np.asarray(cal_features, dtype=np.float64)
    z = np.asarray(test_features, dtype=np.float64)
    if bandwidth is None:
        bandwidth = float(np.median(x_full[:, 0]))
    bandwidth = max(bandwidth, 1e-6)
    n_full = len(x_full)
    if n_full > max_cal:
        idx = np.unique(np.linspace(0, n_full - 1, max_cal).astype(int))
        x = x_full[idx]
    else:
        x = x_full

    def rbf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
        return np.exp(-d2 / (2.0 * bandwidth**2))

    k = rbf(x, x)
    n = len(x)
    kappa = rbf(x, z).mean(axis=1) * n
    # objective 0.5 w' K w - kappa' w; projected gradient with box + mean constraint
    lip = float(np.max(np.sum(np.abs(k), axis=1))) + 1e-9  # Gershgorin bound
    step = 1.0 / lip
    w = np.ones(n)
    for _ in range(n_iter):
        grad = k @ w - kappa
        w_new = w - step * grad
        w_new = np.clip(w_new, 0.0, b_cap)
        shift = 1.0 - w_new.mean()
        w_new = np.clip(w_new + shift, 0.0, b_cap)
        if np.max(np.abs(w_new - w)) < epsilon * step:
            w = w_new
            break
        w = w_new
    clipped, ess = clip_weights_with_ess(w, KMM_MAX_WEIGHT)
    return clipped, bandwidth, ess


def weighted_comparator(
    cal_scores: np.ndarray,
    cal_is_true: np.ndarray,
    cal_weights: np.ndarray,
    test_scores: np.ndarray,
    test_is_true: np.ndarray,
    test_weight: float,
    alpha: float = ALPHA_FDP,
) -> dict:
    """Envelope-weighted CRC (Full-row calibrator) as the C3.6 comparator."""
    lam = envelope_weighted_crc_select(
        cal_scores,
        cal_is_true,
        cal_weights,
        test_weight=float(test_weight),
        alpha=alpha,
        min_selected_genes=MIN_SELECTED_GENES,
    )
    sel = test_scores > lam
    n_sel = int(sel.sum())
    fp = int(np.sum(sel & ~test_is_true))
    return {
        "lambda": float(lam),
        "abstained": bool(np.isinf(lam) and lam > 0),
        "n_selected": n_sel,
        "fdp": fp / n_sel if n_sel else 0.0,
    }