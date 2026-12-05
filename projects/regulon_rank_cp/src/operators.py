"""Core deterministic operators for WellSafe-Cell (Theorems 1A, 1B, 1C)."""

from __future__ import annotations

import math
import numpy as np


def oracle_ceiling_corr(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2: float,
) -> float:
    """Theorem 1A: Theoretical correlation ceiling C_oracle for exact signal predictor."""
    signal = sigma_mu2 + sigma_gamma2
    total = signal + sigma_u2 + sigma_e2
    if total <= 0.0 or signal <= 0.0:
        return 0.0
    return math.sqrt(signal / total)


def same_well_corr_random_effects(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2: float,
    num_cell_lines: int,
) -> float:
    """Theorem 1A(1): Same-well M-1 mean predictor correlation (super-population regime)."""
    if num_cell_lines < 2:
        raise ValueError("num_cell_lines M must be >= 2")
    eta = 1.0 / (num_cell_lines - 1)
    total = sigma_mu2 + sigma_gamma2 + sigma_u2 + sigma_e2
    pred_var = sigma_mu2 + sigma_u2 + eta * (sigma_gamma2 + sigma_e2)
    if total <= 0.0 or pred_var <= 0.0:
        return 0.0
    return (sigma_mu2 + sigma_u2) / math.sqrt(total * pred_var)


def same_well_corr_centered_anova(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2: float,
    num_cell_lines: int,
) -> float:
    """Theorem 1A(2): Same-well M-1 mean predictor correlation (finite-panel zero-sum ANOVA)."""
    if num_cell_lines < 2:
        raise ValueError("num_cell_lines M must be >= 2")
    eta = 1.0 / (num_cell_lines - 1)
    total = sigma_mu2 + sigma_gamma2 + sigma_u2 + sigma_e2
    cov = sigma_mu2 + sigma_u2 - eta * sigma_gamma2
    pred_var = sigma_mu2 + sigma_u2 + (eta**2) * sigma_gamma2 + eta * sigma_e2
    if total <= 0.0 or pred_var <= 0.0:
        return 0.0
    return cov / math.sqrt(total * pred_var)


def is_super_ceiling_random_effects(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2: float,
    num_cell_lines: int,
) -> bool:
    """Theorem 1A(1) IFF criterion for same-well predictor strictly exceeding C_oracle."""
    if num_cell_lines < 2:
        raise ValueError("num_cell_lines M must be >= 2")
    eta = 1.0 / (num_cell_lines - 1)
    denom = sigma_mu2 + sigma_u2 + eta * (sigma_gamma2 + sigma_e2)
    if denom <= 0.0:
        return False
    lhs = ((sigma_mu2 + sigma_u2) ** 2) / denom
    rhs = sigma_mu2 + sigma_gamma2
    return lhs > rhs


def is_super_ceiling_centered_anova(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2: float,
    num_cell_lines: int,
) -> bool:
    """Theorem 1A(2) IFF criterion under finite-panel zero-sum ANOVA."""
    if num_cell_lines < 2:
        raise ValueError("num_cell_lines M must be >= 2")
    eta = 1.0 / (num_cell_lines - 1)
    z = max(0.0, sigma_mu2 + sigma_u2 - eta * sigma_gamma2)
    denom = sigma_mu2 + sigma_u2 + (eta**2) * sigma_gamma2 + eta * sigma_e2
    if denom <= 0.0:
        return False
    lhs = (z**2) / denom
    rhs = sigma_mu2 + sigma_gamma2
    return lhs > rhs


def floor_project(pred_delta: np.ndarray, basal_expr: np.ndarray) -> np.ndarray:
    """Theorem 1B: Zero-parameter physical floor projection P_{>= -b}(pred_delta)."""
    pred = np.asarray(pred_delta, dtype=np.float64)
    basal = np.asarray(basal_expr, dtype=np.float64)
    if np.any(basal < 0.0):
        raise ValueError("Basal log-expression b must be non-negative.")
    return np.maximum(pred, -basal)


def _sample_fdp_strict_open(
    scores: np.ndarray,
    is_true_deg: np.ndarray,
    lam: float,
    min_selected_genes: int = 1,
) -> float:
    if math.isinf(lam) and lam > 0:
        return 0.0
    selected = scores > lam
    n_sel = int(np.sum(selected))
    if n_sel < min_selected_genes:
        return 0.0
    false_disc = int(np.sum(selected & (~is_true_deg)))
    return false_disc / n_sel


def _well_envelope_breakpoints(
    scores: np.ndarray,
    is_true_deg: np.ndarray,
    min_selected_genes: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact unique score breakpoints v_asc (sorted ascending, length K) and
    corresponding right-continuous envelope values env_intervals (length K + 1)
    on intervals [-inf, v_1), [v_1, v_2), ..., [v_K, +inf] in O(G log G).
    When min_selected_genes > 1 ([P0-3] guard), thresholds selecting < min_selected_genes
    abstain (FDP = 0.0) so a single Top-1 false positive does not lock L_i == 1.
    """
    if min_selected_genes < 1:
        raise ValueError("min_selected_genes must be >= 1.")
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_true_deg, dtype=bool)
    if len(s) == 0:
        return np.empty(0, dtype=np.float64), np.zeros(1, dtype=np.float64)

    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    f_desc = (~y[order]).astype(np.int64)

    cum_f = np.cumsum(f_desc)
    cum_n = np.arange(1, len(s_desc) + 1, dtype=np.int64)

    change_idx = np.flatnonzero(np.diff(s_desc) != 0)
    u_desc = np.concatenate([s_desc[change_idx], s_desc[-1:]])
    fdp_all = float(cum_f[-1]) / float(cum_n[-1]) if int(cum_n[-1]) >= min_selected_genes else 0.0
    if len(change_idx) == 0:
        fdp_desc = np.array([0.0, fdp_all], dtype=np.float64)
    else:
        counts_gt = cum_n[change_idx]
        fdp_strict_gt = np.where(counts_gt >= min_selected_genes, cum_f[change_idx] / counts_gt, 0.0)
        fdp_desc = np.concatenate([np.array([0.0]), fdp_strict_gt, np.array([fdp_all])])

    fdp_asc = fdp_desc[::-1]
    env_intervals = np.maximum.accumulate(fdp_asc[::-1])[::-1]
    v_asc = u_desc[::-1]
    return v_asc, env_intervals


def right_continuous_fdp_envelope(
    scores: np.ndarray,
    is_true_deg: np.ndarray,
    lam_grid: np.ndarray,
    min_selected_genes: int = 1,
) -> np.ndarray:
    """Theorem 1C: Right-continuous non-increasing envelope L_i(lam) = sup_{lam' >= lam} FDP_i(lam')."""
    if min_selected_genes < 1:
        raise ValueError("min_selected_genes must be >= 1.")
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_true_deg, dtype=bool)
    grid = np.asarray(lam_grid, dtype=np.float64)
    if not np.all(np.diff(grid) >= 0):
        raise ValueError("lam_grid must be sorted in ascending order.")
    if len(s) == 0:
        return np.zeros_like(grid, dtype=np.float64)

    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    f_desc = (~y[order]).astype(np.int64)
    cum_f = np.cumsum(f_desc)
    cum_n = np.arange(1, len(s_desc) + 1, dtype=np.int64)
    change_idx = np.flatnonzero(np.diff(s_desc) != 0)
    u_desc = np.concatenate([s_desc[change_idx], s_desc[-1:]])
    v_asc = u_desc[::-1]

    fdp_all = float(cum_f[-1]) / float(cum_n[-1]) if int(cum_n[-1]) >= min_selected_genes else 0.0
    if len(change_idx) == 0:
        fdp_asc = np.array([fdp_all, 0.0], dtype=np.float64)
    else:
        counts_gt = cum_n[change_idx]
        fdp_strict_gt = np.where(counts_gt >= min_selected_genes, cum_f[change_idx] / counts_gt, 0.0)
        fdp_asc = np.concatenate([np.array([0.0]), fdp_strict_gt, np.array([fdp_all])])[::-1]

    idx = np.searchsorted(v_asc, grid, side="right")
    fdp_vals = fdp_asc[idx]
    return np.maximum.accumulate(fdp_vals[::-1])[::-1]


def envelope_weighted_crc_select(
    cal_scores: np.ndarray,
    cal_is_true_deg: np.ndarray,
    cal_weights: np.ndarray,
    test_weight: float,
    alpha: float,
    min_selected_genes: int = 1,
) -> float:
    """
    Theorem 1C: Exact O(n_cal * G * log(n_cal * G)) strict-open envelope-majorized
    weighted CRC on compactified [-inf, +inf], with optional Top-k_min guard ([P0-3]).
    """
    scores = np.asarray(cal_scores, dtype=np.float64)
    truth = np.asarray(cal_is_true_deg, dtype=bool)
    w_cal = np.asarray(cal_weights, dtype=np.float64)
    if scores.shape != truth.shape:
        raise ValueError("cal_scores and cal_is_true_deg must have identical shape.")
    if w_cal.shape != (scores.shape[0],) or np.any(w_cal < 0) or test_weight < 0:
        raise ValueError("Weights must be non-negative and match n_cal.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")
    if min_selected_genes < 1:
        raise ValueError("min_selected_genes must be >= 1.")

    w_total = float(np.sum(w_cal) + test_weight)
    if w_total <= 0.0:
        return float("inf")
    if test_weight / w_total > alpha:
        return float("inf")

    unique_scores = np.unique(scores)
    candidates = np.concatenate([np.array([-np.inf]), unique_scores, np.array([np.inf])])

    diff_arr = np.zeros_like(candidates, dtype=np.float64)
    for i in range(scores.shape[0]):
        wi = float(w_cal[i])
        if wi == 0.0:
            continue
        v_asc, env_intervals = _well_envelope_breakpoints(
            scores[i], truth[i], min_selected_genes=min_selected_genes
        )
        diff_arr[0] += wi * env_intervals[0]
        if len(v_asc) > 0:
            pos = np.searchsorted(candidates, v_asc, side="left")
            deltas = wi * np.diff(env_intervals)
            np.add.at(diff_arr, pos, deltas)

    weighted_env_sum = np.maximum(0.0, np.cumsum(diff_arr))
    b_term = np.where(np.isposinf(candidates), 0.0, test_weight)
    total_risk_bound = weighted_env_sum + b_term
    feasible = np.flatnonzero(total_risk_bound <= alpha * w_total + 1e-12)
    if len(feasible) == 0:
        return float("inf")
    return float(candidates[feasible[0]])


def clip_weights_with_ess(
    weights: np.ndarray,
    max_weight: float,
) -> tuple[np.ndarray, float]:
    """
    [P0-3] Clip KMM density-ratio weights at max_weight and compute Effective Sample Size (ESS).
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or len(w) == 0 or np.any(w < 0) or max_weight <= 0.0:
        raise ValueError("weights must be non-empty non-negative 1D array and max_weight > 0.")
    clipped = np.minimum(w, max_weight)
    denom = float(np.sum(clipped**2))
    ess = float((np.sum(clipped) ** 2) / denom) if denom > 0.0 else 0.0
    return clipped, ess


def fit_pooled_basal_prior(
    basal_hat: np.ndarray,
    n_cells: np.ndarray,
    sigma2_gene: np.ndarray,
    pooled_prior_var: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [P1-1] Zero-parameter Empirical Bayes prior for the basal log-expression
    b_{c,g} >= 0, estimated by method of moments after per-gene centering:

        b_{c,g} = m_g + eta_{c,g},   m_g = mean_c b_hat_{c,g}
        tau^2   = max(0, mean_{c,g}(eta^2) - mean_{c,g}(sigma_g^2 / N_{c,g}))

    With `pooled_prior_var=True` (default) a single pooled tau^2 is returned for every
    gene, which is the O(1)-hyperparameter regime.  Estimating tau^2 gene-by-gene
    without centering is a near-no-op because Var_g(b_hat) is dominated by between-gene
    mean heterogeneity (see V3.3 [P1-1] repair note); centering removes that term.

    Returns (mu_g, tau2_g, v_{c,g}) where v_{c,g} = sigma_g^2 / N_{c,g}.
    """
    b = np.asarray(basal_hat, dtype=np.float64)
    n = np.asarray(n_cells, dtype=np.float64)
    s2 = np.asarray(sigma2_gene, dtype=np.float64)
    if b.ndim < 1 or b.shape[-1] < 1:
        raise ValueError("basal_hat must have a non-empty trailing gene axis.")
    if np.any(~np.isfinite(b)):
        raise ValueError("basal_hat must be finite (estimated means may be slightly negative).")
    if np.any(~np.isfinite(s2)) or np.any(s2 < 0.0):
        raise ValueError("sigma2_gene must be finite and non-negative.")
    if n.shape == b.shape:
        n_b = n
    elif n.ndim == 1 and b.ndim >= 2 and n.shape[0] == b.shape[0]:
        n_b = n.reshape(n.shape + (1,) * (b.ndim - 1))
    else:
        try:
            n_b = np.broadcast_to(n, b.shape)
        except ValueError as exc:
            raise ValueError(
                "n_cells must be a scalar, per-leading-axis, or broadcastable to basal_hat."
            ) from exc
    n = n_b.astype(np.float64, copy=False)
    if np.any(~np.isfinite(n)) or np.any(n <= 0.0):
        raise ValueError("n_cells must be finite and strictly positive.")

    v = s2 / n  # observation-noise variance, broadcast over the leading axis
    if b.ndim == 1:
        return b.copy(), np.zeros_like(b), v

    mu = b.mean(axis=0)
    mean_noise = v.mean(axis=0)
    if b.shape[0] > 1:
        var_b = b.var(axis=0, ddof=1)
    else:
        var_b = np.zeros_like(mu)
    if pooled_prior_var:
        tau2_scalar = float(np.maximum(0.0, np.mean(var_b - mean_noise)))
        tau2 = np.full_like(mu, tau2_scalar)
    else:
        tau2 = np.maximum(0.0, var_b - mean_noise)
    return mu, tau2, v


def empirical_bayes_smooth_basal(
    basal_hat: np.ndarray,
    n_cells: np.ndarray,
    sigma2_gene: np.ndarray,
    prior_mean: np.ndarray | float | None = None,
    prior_var: np.ndarray | float | None = None,
    nonneg: bool = True,
    return_diag: bool = True,
):
    """
    [P1-1] Empirical Bayes posterior mean of the basal log-expression
    b_tilde_{c,g} = E[b_{c,g} | b_hat_{c,g}] under a Gaussian prior
    N(mu_g, tau_g^2) and observation noise N(0, sigma_g^2 / N_{c,g}).

    The posterior mean is a shrinkage estimator with kappa = tau^2 / (tau^2 + v);
    it strictly reduces the MSE of b_hat and therefore the Jensen bias of the
    hard floor projection max(x, -b_hat) on low-expression genes.  Only pooled
    hyperparameters are estimated (zero free per-gene transport scalars).
    """
    b = np.asarray(basal_hat, dtype=np.float64)
    if prior_mean is None or prior_var is None:
        mu_hat, tau2_hat, v = fit_pooled_basal_prior(b, n_cells, sigma2_gene)
        if prior_mean is None:
            prior_mean = mu_hat
        if prior_var is None:
            prior_var = tau2_hat
    else:
        _, _, v = fit_pooled_basal_prior(b, n_cells, sigma2_gene)

    pm = np.asarray(prior_mean, dtype=np.float64)
    pv = np.asarray(prior_var, dtype=np.float64)
    if np.any(~np.isfinite(pm)) or np.any(pv < 0.0) or np.any(~np.isfinite(pv)):
        raise ValueError("prior_mean must be finite and prior_var finite and non-negative.")
    try:
        pm_b = np.broadcast_to(pm, b.shape)
        pv_b = np.broadcast_to(pv, b.shape)
    except ValueError as exc:
        raise ValueError("prior_mean/prior_var must be broadcastable to basal_hat.") from exc

    denom = pv_b + v
    kappa = np.divide(pv_b, denom, out=np.zeros_like(denom), where=denom > 0.0)
    b_tilde = kappa * b + (1.0 - kappa) * pm_b
    if nonneg:
        b_tilde = np.maximum(b_tilde, 0.0)
    posterior_var = kappa * v

    if not return_diag:
        return b_tilde
    diag = {
        "posterior_var": posterior_var,
        "kappa": kappa,
        "obs_var": v,
        "prior_mean_used": pm_b,
        "prior_var_used": pv_b,
    }
    return b_tilde, diag


def weighted_variance_components(
    pseudobulk: np.ndarray,
    n_cells: np.ndarray,
    min_cells: int = 1,
) -> dict:
    """
    [P2-1] Finite-sample method-of-moments estimator for the split-plot model

        Y_{c,w} = mu + gamma_{c,p} + u_w + e_{c,w},   Var(e_{c,w}) = sigma_e^2 / N_{c,w},

    for designs in which every well contains all M cell lines (A2.5 precondition:
    M >= 2; with M = 1, sigma_u^2 is not identifiable at all).

    Estimation (pseudobulk shape (M, W, G); ||.||_G^2 = per-gene mean square):
      1. Within-well regression.  s_w = sum_c ||Y_{c,w} - Ybar_{.,w}||_G^2 / (M-1)
         satisfies E[s_w] = sigma_gamma^2 + sigma_e^2 h_w under Regime I random effects
         (and (M/(M-1)) sigma_gamma^2 + sigma_e^2 h_w under Regime II zero-sum ANOVA),
         with h_w = (1/M) sum_c 1/N_{c,w}. Least squares on (1, h_w) yields
         sigma_gamma^2 (intercept) and sigma_e^2 (slope).
      2. Between-well.  Ybar_{.,w} - Ybar cancels bar{gamma}_{.,p} identically, so
         V_well = sum_w ||Ybar_{.,w} - Ybar||_G^2 / (W-1) satisfies
         E[V_well] = sigma_u^2 + sigma_e^2 mean_w(h_w)/M, hence
         sigma_u^2 = V_well - sigma_e^2 mean_w(h_w)/M.

    This is a moment estimator, NOT REML/Henderson III; no equivalence is claimed.
    When all h_w coincide the e/gamma split is unidentified and the function returns
    sigma_e2 = NaN with `weight_identifiable = False`.  The unweighted ("naive")
    variant attributes all within-well variation to gamma and is reported only as a
    sensitivity diagnostic.  Precision of the *test* is limited by the number of cell
    lines M (Var(sigma_hat_gamma^2) = O(1/M)); a well-level bootstrap is therefore not
    valid and none is provided here.
    """
    y = np.asarray(pseudobulk, dtype=np.float64)
    n = np.asarray(n_cells, dtype=np.float64)
    if y.ndim != 3:
        raise ValueError("pseudobulk must have shape (n_lines, n_wells, n_genes).")
    if n.shape != y.shape[:2]:
        raise ValueError("n_cells must have shape (n_lines, n_wells).")
    if np.any(~np.isfinite(y)):
        raise ValueError("pseudobulk must be finite.")
    if np.any(~np.isfinite(n)) or np.any(n <= min_cells):
        raise ValueError(f"Every (line, well) cell must have n_cells > min_cells={min_cells}.")
    n_lines, n_wells, n_genes = y.shape
    if n_lines < 2:
        raise ValueError("sigma_u^2 is not identifiable with one cell line per well (A2.5 requires M >= 2).")
    if n_wells < 2:
        raise ValueError("At least two wells are required to estimate sigma_u^2.")

    inv_n = 1.0 / n
    h_w = inv_n.mean(axis=0)                    # (W,)
    ybar_w = y.mean(axis=0)                     # (W, G)
    dev = y - ybar_w[None, :, :]
    s_w = np.sum(dev**2, axis=(0, 2)) / (n_genes * (n_lines - 1))  # (W,)

    weight_identifiable = float(np.ptp(h_w)) > 1e-12
    if weight_identifiable:
        design = np.column_stack([np.ones(n_wells), h_w])
        coef, *_ = np.linalg.lstsq(design, s_w, rcond=None)
        sigma_gamma2_raw = float(coef[0])
        sigma_e2_raw = float(coef[1])
        sigma_e2 = max(0.0, sigma_e2_raw)
        sigma_gamma2 = sigma_gamma2_raw
    else:
        sigma_gamma2_raw = float(np.mean(s_w))
        sigma_e2_raw = float("nan")
        sigma_e2 = float("nan")
        sigma_gamma2 = sigma_gamma2_raw

    ybar = ybar_w.mean(axis=0)
    v_well = float(np.sum((ybar_w - ybar) ** 2) / (n_genes * (n_wells - 1)))
    mean_h = float(np.mean(h_w))
    if weight_identifiable:
        noise_term = sigma_e2 * mean_h / n_lines
    else:
        # e-variance is not separable from gamma; gamma cancels identically in V_well
        noise_term = 0.0
    sigma_u2 = v_well - noise_term

    sigma_gamma2_naive = float(np.mean(s_w))
    sigma_u2_naive = v_well

    return {
        "sigma_u2": sigma_u2,
        "sigma_gamma2": sigma_gamma2,
        "sigma_e2": sigma_e2,
        "sigma_u2_naive": sigma_u2_naive,
        "sigma_gamma2_naive": sigma_gamma2_naive,
        "sigma_e2_naive": 0.0,
        "sigma_gamma2_raw": sigma_gamma2_raw,
        "sigma_e2_raw": sigma_e2_raw,
        "v_well": v_well,
        "h_w": h_w,
        "s_w": s_w,
        "weight_identifiable": weight_identifiable,
        "n_lines": n_lines,
        "n_wells": n_wells,
        "n_genes": n_genes,
    }


def make_semi_synthetic_dmso_oracle(
    dmso_cells: np.ndarray,
    effect_size: float,
    n_true_degs: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    [P0-3] Construct a zero-wet-lab semi-synthetic oracle benchmark from real DMSO control
    cells (preserving zero-inflation and gene co-expression), injecting sparse fold-changes
    under non-negative floor truncation max(0, cell + delta).
    Returns (ctrl_pseudobulk, pert_pseudobulk, true_deg_mask, true_realized_delta).
    """
    cells = np.asarray(dmso_cells, dtype=np.float64)
    if cells.ndim != 2 or cells.shape[0] < 2 or cells.shape[1] < 1:
        raise ValueError("dmso_cells must have shape (n_cells >= 2, n_genes >= 1).")
    if np.any(cells < 0.0):
        raise ValueError("dmso_cells must be non-negative log-expression values.")
    n_cells, n_genes = cells.shape
    if not (0 <= n_true_degs <= n_genes):
        raise ValueError("n_true_degs must satisfy 0 <= n_true_degs <= n_genes.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_cells)
    half = n_cells // 2
    ctrl_cells = cells[perm[:half]]
    pert_base = cells[perm[half:]]

    true_deg_mask = np.zeros(n_genes, dtype=bool)
    raw_delta = np.zeros(n_genes, dtype=np.float64)
    if n_true_degs > 0:
        deg_idx = rng.choice(n_genes, size=n_true_degs, replace=False)
        true_deg_mask[deg_idx] = True
        signs = rng.choice([-1.0, 1.0], size=n_true_degs)
        raw_delta[deg_idx] = signs * float(effect_size)

    pert_cells = np.maximum(0.0, pert_base + raw_delta[None, :])
    ctrl_pb = np.mean(ctrl_cells, axis=0)
    pert_pb = np.mean(pert_cells, axis=0)
    true_realized_delta = np.mean(pert_cells - pert_base, axis=0)
    return ctrl_pb, pert_pb, true_deg_mask, true_realized_delta


# ---- V3.4 Repairs: Exact Disjoint-Well Drop, Stabilized Variance, LOPO Basal & Per-Query CRC ----


def disjoint_well_corr_random_effects(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2_eff: float,
    num_cell_lines: int,
    num_wells: int,
) -> float:
    """V3.4 Theorem 1A(1): Exact closed-form correlation of leave-one-line, leave-one-well predictor."""
    if num_cell_lines < 2 or num_wells < 2:
        raise ValueError("num_cell_lines M and num_wells W must both be >= 2.")
    mu2 = max(0.0, float(sigma_mu2))
    gam2 = max(0.0, float(sigma_gamma2))
    u2 = max(0.0, float(sigma_u2))
    e2 = max(0.0, float(sigma_e2_eff))
    eta = 1.0 / (num_cell_lines - 1)
    total = mu2 + gam2 + u2 + e2
    pred_var = mu2 + eta * gam2 + (u2 + eta * e2) / (num_wells - 1)
    if total <= 0.0 or pred_var <= 0.0:
        return 0.0
    return mu2 / math.sqrt(total * pred_var)


def disjoint_well_corr_centered_anova(
    sigma_mu2: float,
    sigma_gamma2: float,
    sigma_u2: float,
    sigma_e2_eff: float,
    num_cell_lines: int,
    num_wells: int,
) -> float:
    """V3.4 Theorem 1A(2): Exact finite-panel zero-sum ANOVA correlation of leave-one-line, leave-one-well predictor."""
    if num_cell_lines < 2 or num_wells < 2:
        raise ValueError("num_cell_lines M and num_wells W must both be >= 2.")
    mu2 = max(0.0, float(sigma_mu2))
    gam2 = max(0.0, float(sigma_gamma2))
    u2 = max(0.0, float(sigma_u2))
    e2 = max(0.0, float(sigma_e2_eff))
    eta = 1.0 / (num_cell_lines - 1)
    total = mu2 + gam2 + u2 + e2
    cov = mu2 - eta * gam2
    pred_var = mu2 + (eta**2) * gam2 + (u2 + eta * e2) / (num_wells - 1)
    if total <= 0.0 or pred_var <= 0.0:
        return 0.0
    return cov / math.sqrt(total * pred_var)


def stabilized_variance_components_v34(
    pseudobulk: np.ndarray,
    n_cells: np.ndarray,
    min_cells: int = 1,
    min_wells_for_ols: int = 5,
    min_h_ptp: float = 1e-3,
) -> dict:
    """
    V3.4 stabilized split-plot variance decomposition fixing two V3.3 Gate 0 defects:
      1. Guards against W=2 two-point collinear OLS blowups (which caused sigma_e2 up to 66.5
         and negative sigma_gamma2 in V3.3);
      2. Scales per-cell sigma_e2 by mean(1 / N_{c,w}) onto the pseudobulk variance scale
         (`sigma_e2_eff`) and projects variance components onto R_{>=0} so C_oracle <= 1.0.
    """
    raw = weighted_variance_components(pseudobulk, n_cells, min_cells=min_cells)
    mean_h = float(np.mean(raw["h_w"]))
    h_ptp = float(np.ptp(raw["h_w"]))
    n_wells = int(raw["n_wells"])
    n_lines = int(raw["n_lines"])

    ols_stable = (
        raw["weight_identifiable"]
        and n_wells >= min_wells_for_ols
        and h_ptp >= min_h_ptp
        and np.isfinite(raw["sigma_gamma2_raw"])
        and raw["sigma_gamma2_raw"] >= 0.0
    )
    if ols_stable:
        sigma_e2_cell = max(0.0, float(raw["sigma_e2"]))
        sigma_e2_eff = sigma_e2_cell * mean_h
        sigma_gamma2_pos = max(0.0, float(raw["sigma_gamma2"]))
    else:
        sigma_e2_cell = 0.0
        sigma_e2_eff = 0.0
        sigma_gamma2_pos = max(0.0, float(raw["sigma_gamma2_naive"]))

    v_well = float(raw["v_well"])
    sigma_u2_unclipped = v_well - sigma_e2_eff / n_lines
    sigma_u2_pos = max(0.0, sigma_u2_unclipped)

    return {
        **raw,
        "ols_stable": bool(ols_stable),
        "mean_h": mean_h,
        "sigma_gamma2_pos": sigma_gamma2_pos,
        "sigma_u2_unclipped": sigma_u2_unclipped,
        "sigma_u2_pos": sigma_u2_pos,
        "sigma_e2_cell_pos": sigma_e2_cell,
        "sigma_e2_eff": sigma_e2_eff,
    }


def leave_one_plate_out_basal_delta(
    y_treated_log1p: np.ndarray,
    ctrl_log1p: np.ndarray,
) -> np.ndarray:
    """
    V3.4 domain fix for Theorem 1A: subtract leave-one-plate-out cell-line DMSO baseline
    bar{b}_{c,-w} = mean_{w' != w} b_{c,w'} from log1p treated pseudobulk Y_{c,w}.
    Cancels static cell-line housekeeping expression b_c while strictly preserving the
    target plate/well random effect u_w (unlike same-plate control subtraction).
    """
    y = np.asarray(y_treated_log1p, dtype=np.float64)
    c = np.asarray(ctrl_log1p, dtype=np.float64)
    if y.shape != c.shape or y.ndim != 3:
        raise ValueError("y_treated_log1p and ctrl_log1p must have identical 3D shape (M, W, G).")
    _, n_wells, _ = y.shape
    if n_wells < 2:
        raise ValueError("At least W >= 2 plates/wells are required for leave-one-plate-out basal subtraction.")
    sum_c = c.sum(axis=1, keepdims=True)
    lopo_basal = (sum_c - c) / float(n_wells - 1)
    return y - lopo_basal


def per_perturbation_weighted_crc_select_and_eval(
    cal_scores: np.ndarray,
    cal_is_true_deg: np.ndarray,
    cal_features: np.ndarray,
    test_scores: np.ndarray,
    test_is_true_deg: np.ndarray,
    test_features: np.ndarray,
    alpha: float = 0.10,
    bandwidth: float | None = None,
    max_weight: float = 10.0,
    min_selected_genes: int = 5,
) -> dict:
    """
    V3.4 Theorem 1C evaluator: computes localized kernel density-ratio weights w_i(x_m)
    and strict-open envelope threshold hat{lambda}(x_m) INDIVIDUALLY for each test
    perturbation m, fixing the V3.3 C4 aggregation defect that averaged test vectors first.
    """
    s_cal = np.asarray(cal_scores, dtype=np.float64)
    t_cal = np.asarray(cal_is_true_deg, dtype=bool)
    f_cal = np.asarray(cal_features, dtype=np.float64)
    s_te = np.asarray(test_scores, dtype=np.float64)
    t_te = np.asarray(test_is_true_deg, dtype=bool)
    f_te = np.asarray(test_features, dtype=np.float64)

    if s_cal.shape != t_cal.shape or s_te.shape != t_te.shape or s_cal.shape[1] != s_te.shape[1]:
        raise ValueError("Calibration and test score/truth shapes must match along gene axis.")
    if len(f_cal) != len(s_cal) or len(f_te) != len(s_te):
        raise ValueError("Feature row counts must match calibration and test perturbation counts.")

    scale = np.maximum(np.std(f_cal, axis=0), 1e-6)
    f_cal_std = f_cal / scale[None, :]
    f_te_std = f_te / scale[None, :]
    if bandwidth is None:
        if len(f_cal_std) > 1:
            d_mat = np.sqrt(np.sum((f_cal_std[:, None, :] - f_cal_std[None, :, :]) ** 2, axis=2))
            med = float(np.median(d_mat[np.triu_indices(len(f_cal_std), k=1)]))
        else:
            med = 1.0
        bandwidth = max(med * 0.55, 0.35)
    bw = float(bandwidth)

    # Precompute calibration envelope breakpoints once in O(n_cal * G log G)
    unique_scores = np.unique(s_cal)
    candidates = np.concatenate([np.array([-np.inf]), unique_scores, np.array([np.inf])])
    cal_bps = [
        _well_envelope_breakpoints(s_cal[i], t_cal[i], min_selected_genes=min_selected_genes)
        for i in range(len(s_cal))
    ]
    cal_pos = [
        np.searchsorted(candidates, v_asc, side="left") if len(v_asc) > 0 else np.empty(0, dtype=np.int64)
        for v_asc, _ in cal_bps
    ]

    lambdas = np.empty(len(s_te), dtype=np.float64)
    fdps = np.empty(len(s_te), dtype=np.float64)
    n_sels = np.empty(len(s_te), dtype=np.int64)
    n_fps = np.empty(len(s_te), dtype=np.int64)
    esses = np.empty(len(s_te), dtype=np.float64)
    abstained = np.zeros(len(s_te), dtype=bool)

    b_term = np.where(np.isposinf(candidates), 0.0, 1.0)
    for m in range(len(s_te)):
        d2 = np.sum((f_cal_std - f_te_std[m : m + 1]) ** 2, axis=1)
        # Localized likelihood ratio: calibration points close to x_m receive weight ~1,
        # distant calibration points decay smoothly -> extreme OOD triggers abstention w_test/W_total > alpha
        w_raw = np.exp(-d2 / (2.0 * (bw**2)))
        w_cal, ess = clip_weights_with_ess(w_raw, max_weight=max_weight)
        esses[m] = ess
        w_total = float(np.sum(w_cal) + 1.0)
        if 1.0 / w_total > alpha:
            lam = float("inf")
        else:
            diff_arr = np.zeros_like(candidates, dtype=np.float64)
            for i in range(len(s_cal)):
                wi = float(w_cal[i])
                if wi <= 1e-12:
                    continue
                v_asc, env_iv = cal_bps[i]
                diff_arr[0] += wi * env_iv[0]
                if len(v_asc) > 0:
                    np.add.at(diff_arr, cal_pos[i], wi * np.diff(env_iv))
            weighted_env = np.maximum(0.0, np.cumsum(diff_arr))
            feasible = np.flatnonzero(weighted_env + b_term <= alpha * w_total + 1e-12)
            lam = float(candidates[feasible[0]]) if len(feasible) > 0 else float("inf")

        lambdas[m] = lam
        if math.isinf(lam) and lam > 0:
            abstained[m] = True
            fdps[m] = 0.0
            n_sels[m] = 0
            n_fps[m] = 0
        else:
            sel = s_te[m] > lam
            ns = int(np.sum(sel))
            if ns < min_selected_genes:
                abstained[m] = True
                fdps[m] = 0.0
                n_sels[m] = 0
                n_fps[m] = 0
            else:
                fp = int(np.sum(sel & (~t_te[m])))
                n_sels[m] = ns
                n_fps[m] = fp
                fdps[m] = fp / ns

    total_sel = int(np.sum(n_sels))
    total_fp = int(np.sum(n_fps))
    return {
        "alpha": float(alpha),
        "bandwidth": bw,
        "n_test": int(len(s_te)),
        "mean_per_perturbation_fdp": float(np.mean(fdps)) if len(fdps) else 0.0,
        "pooled_fdp": float(total_fp / total_sel) if total_sel > 0 else 0.0,
        "abstention_rate": float(np.mean(abstained)) if len(abstained) else 0.0,
        "n_abstained": int(np.sum(abstained)),
        "mean_selected_genes_active": float(np.mean(n_sels[~abstained])) if np.any(~abstained) else 0.0,
        "median_ess": float(np.median(esses)) if len(esses) else 0.0,
        "total_selected": total_sel,
        "total_false": total_fp,
    }


# ---- V3.6 Repairs: Univariate Fixed OOF Density-Ratio WCRC (Theorem 1C Aligned) ----


def fit_univariate_density_ratio_weights(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    *,
    l2_reg: float = 2.0,
    max_weight: float = 10.0,
    min_weight: float = 1e-3,
) -> dict:
    """Fit a univariate OOF logistic density-ratio estimator w_hat(x) ~ dP_tgt/dP_src(x).

    Standardizes features strictly using src_features (fit/tune) and solves L2-regularized
    binary logistic regression separating src_features (y=0) from unlabeled tgt_features (y=1).
    Calibration labels and test expression/labels are never accessed.
    """
    from scipy.optimize import minimize

    x_src = np.asarray(src_features, dtype=np.float64)
    x_tgt = np.asarray(tgt_features, dtype=np.float64)
    if x_src.ndim != 2 or x_tgt.ndim != 2 or x_src.shape[1] != x_tgt.shape[1]:
        raise ValueError("src_features and tgt_features must be 2D arrays with equal feature width.")
    if len(x_src) == 0 or len(x_tgt) == 0:
        raise ValueError("src_features and tgt_features must be non-empty.")
    if l2_reg < 0.0 or max_weight <= 0.0 or min_weight <= 0.0 or min_weight > max_weight:
        raise ValueError("Invalid l2_reg, max_weight, or min_weight.")

    mu = x_src.mean(axis=0)
    sd = np.maximum(x_src.std(axis=0), 1e-6)
    z_src = (x_src - mu[None, :]) / sd[None, :]
    z_tgt = (x_tgt - mu[None, :]) / sd[None, :]

    z_all = np.vstack([z_src, z_tgt])
    y_all = np.concatenate([np.zeros(len(z_src), dtype=np.float64), np.ones(len(z_tgt), dtype=np.float64)])
    n_tot, d = z_all.shape

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        beta = params[:d]
        beta0 = params[d]
        logits = np.clip(z_all @ beta + beta0, -30.0, 30.0)
        loss_data = float(np.mean(np.logaddexp(0.0, logits) - y_all * logits))
        reg_term = 0.5 * float(l2_reg) * float(np.dot(beta, beta)) / float(n_tot)
        prob = 1.0 / (1.0 + np.exp(-logits))
        err = (prob - y_all) / float(n_tot)
        grad_beta = z_all.T @ err + (float(l2_reg) / float(n_tot)) * beta
        grad_b0 = float(np.sum(err))
        return loss_data + reg_term, np.concatenate([grad_beta, [grad_b0]])

    init = np.zeros(d + 1, dtype=np.float64)
    init[d] = math.log(float(len(z_tgt)) / float(len(z_src)))
    res = minimize(_obj, init, method="L-BFGS-B", jac=True, options={"maxiter": 250})
    params_opt = res.x
    return {
        "mu": mu,
        "sd": sd,
        "beta": params_opt[:d],
        "beta0": float(params_opt[d]),
        "prior_ratio": float(len(z_src) / len(z_tgt)),
        "l2_reg": float(l2_reg),
        "max_weight": float(max_weight),
        "min_weight": float(min_weight),
    }


def predict_univariate_density_ratio_weights(
    model: dict,
    features: np.ndarray,
    *,
    clip: bool = True,
) -> np.ndarray:
    """Evaluate fixed univariate OOF weight w_hat(x) = clip((n_src/n_tgt) * exp(z @ beta + beta0))."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(model["mu"]):
        raise ValueError("features shape does not match fitted density-ratio model.")
    if len(x) == 0:
        return np.empty(0, dtype=np.float64)
    z = (x - model["mu"][None, :]) / model["sd"][None, :]
    logits = np.clip(z @ model["beta"] + float(model["beta0"]), -20.0, 20.0)
    w_raw = float(model["prior_ratio"]) * np.exp(logits)
    w_low = np.maximum(w_raw, float(model["min_weight"]))
    if clip:
        return np.minimum(w_low, float(model["max_weight"]))
    return w_low


def _build_envelope_grid_v36(cal_scores: np.ndarray, n_grid: int | None = 2048) -> np.ndarray:
    """Build sorted ascending threshold grid over [-inf, ..., +inf] (exact unique if n_grid is None)."""
    s = np.asarray(cal_scores, dtype=np.float64)
    if n_grid is None:
        vals = np.unique(s)
        vals = vals[np.isfinite(vals)]
        return np.concatenate([np.array([-np.inf]), vals, np.array([np.inf])])
    q_low = np.linspace(0.0, 0.85, max(16, n_grid // 4), endpoint=False)
    q_high = np.linspace(0.85, 1.0, max(32, n_grid - len(q_low)))
    q_levels = np.unique(np.concatenate([q_low, q_high]))
    vals = np.unique(np.quantile(s, q_levels))
    vals = vals[np.isfinite(vals)]
    return np.concatenate([np.array([-np.inf]), vals, np.array([np.inf])])


def _precompute_envelope_matrix_v36(
    cal_scores: np.ndarray,
    cal_is_true_deg: np.ndarray,
    grid: np.ndarray,
    min_selected_genes: int,
) -> np.ndarray:
    """Right-continuous k_min-guarded FDP envelope matrix L^(k_min)[i, j]."""
    n_cal = cal_scores.shape[0]
    env_mat = np.zeros((n_cal, len(grid)), dtype=np.float64)
    for i in range(n_cal):
        v_asc, env_intervals = _well_envelope_breakpoints(
            cal_scores[i], cal_is_true_deg[i], min_selected_genes=min_selected_genes
        )
        if len(v_asc) == 0:
            env_mat[i] = env_intervals[0]
        else:
            idx = np.searchsorted(v_asc, grid, side="right")
            env_mat[i] = env_intervals[idx]
    return env_mat


def univariate_weighted_crc_select_and_eval(
    cal_scores: np.ndarray,
    cal_is_true_deg: np.ndarray,
    cal_weights: np.ndarray,
    test_scores: np.ndarray,
    test_is_true_deg: np.ndarray,
    test_weights: np.ndarray,
    *,
    alpha: float = 0.10,
    max_weight: float = 10.0,
    min_selected_genes: int = 5,
    n_grid: int | None = 2048,
    return_masks: bool = False,
    precomputed_grid: np.ndarray | None = None,
    precomputed_env_mat: np.ndarray | None = None,
) -> dict:
    """
    Theorem 1C-exact univariate OOF weighted CRC with k_min-guarded selection sets.

    Both calibration and test weights come from a fixed measurable function w_hat(x)
    fitted strictly on disjoint fit/tune folds, preserving step-4 permutation invariance
    and making max_weight clipping actively govern ESS and abstention thresholds.
    """
    s_cal = np.asarray(cal_scores, dtype=np.float64)
    t_cal = np.asarray(cal_is_true_deg, dtype=bool)
    w_cal_in = np.asarray(cal_weights, dtype=np.float64)
    s_te = np.asarray(test_scores, dtype=np.float64)
    t_te = np.asarray(test_is_true_deg, dtype=bool)
    w_te_in = np.asarray(test_weights, dtype=np.float64)

    if s_cal.shape != t_cal.shape or s_te.shape != t_te.shape or s_cal.shape[1] != s_te.shape[1]:
        raise ValueError("Calibration and test score/truth shapes must match along gene axis.")
    if w_cal_in.shape != (len(s_cal),) or w_te_in.shape != (len(s_te),):
        raise ValueError("Weight lengths must match calibration and test perturbation counts.")
    if np.any(w_cal_in < 0.0) or np.any(w_te_in < 0.0) or max_weight <= 0.0:
        raise ValueError("Weights must be non-negative and max_weight > 0.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")
    if min_selected_genes < 1:
        raise ValueError("min_selected_genes must be >= 1.")

    w_cal, ess_cal = clip_weights_with_ess(w_cal_in, max_weight=float(max_weight))
    n_clipped_cal = int(np.sum(w_cal_in > float(max_weight) + 1e-12))

    if len(s_te) == 0:
        return {
            "alpha": float(alpha),
            "max_weight": float(max_weight),
            "min_selected_genes": int(min_selected_genes),
            "n_test": 0,
            "mean_per_perturbation_fdp": 0.0,
            "pooled_fdp": 0.0,
            "abstention_rate": 0.0,
            "n_abstained": 0,
            "mean_selected_genes_active": 0.0,
            "ess_cal": float(ess_cal),
            "median_ess": float(ess_cal),
            "cal_weight_min": float(np.min(w_cal)),
            "cal_weight_max": float(np.max(w_cal)),
            "test_weight_median": 0.0,
            "test_weight_max": 0.0,
            "n_clipped_cal": n_clipped_cal,
            "n_clipped_test": 0,
            "total_selected": 0,
            "total_false": 0,
            "per_pert_fdp": np.empty(0, dtype=np.float64),
            "per_pert_n_sel": np.empty(0, dtype=np.int64),
            "per_pert_n_fp": np.empty(0, dtype=np.int64),
            "per_pert_abstained": np.empty(0, dtype=bool),
        }

    w_te = np.minimum(w_te_in, float(max_weight))
    n_clipped_test = int(np.sum(w_te_in > float(max_weight) + 1e-12))

    grid = precomputed_grid if precomputed_grid is not None else _build_envelope_grid_v36(s_cal, n_grid=n_grid)
    env_mat = (
        precomputed_env_mat
        if precomputed_env_mat is not None
        else _precompute_envelope_matrix_v36(s_cal, t_cal, grid, min_selected_genes=min_selected_genes)
    )
    weighted_env = w_cal @ env_mat
    w_cal_sum = float(np.sum(w_cal))
    b_term = np.where(np.isposinf(grid), 0.0, 1.0)

    lambdas = np.empty(len(s_te), dtype=np.float64)
    fdps = np.empty(len(s_te), dtype=np.float64)
    n_sels = np.empty(len(s_te), dtype=np.int64)
    n_fps = np.empty(len(s_te), dtype=np.int64)
    abstained = np.zeros(len(s_te), dtype=bool)
    selected_mask = np.zeros_like(s_te, dtype=bool) if return_masks else None

    for m in range(len(s_te)):
        wm = float(w_te[m])
        w_total = w_cal_sum + wm
        if w_total <= 0.0 or wm / w_total > alpha:
            lam = float("inf")
        else:
            risk_bound = weighted_env + wm * b_term
            feasible = np.flatnonzero(risk_bound <= alpha * w_total + 1e-12)
            lam = float(grid[feasible[0]]) if len(feasible) > 0 else float("inf")

        lambdas[m] = lam
        if math.isinf(lam) and lam > 0:
            abstained[m] = True
            fdps[m] = 0.0
            n_sels[m] = 0
            n_fps[m] = 0
        else:
            sel = s_te[m] > lam
            ns = int(np.sum(sel))
            if ns < min_selected_genes:
                abstained[m] = True
                fdps[m] = 0.0
                n_sels[m] = 0
                n_fps[m] = 0
            else:
                fp = int(np.sum(sel & (~t_te[m])))
                n_sels[m] = ns
                n_fps[m] = fp
                fdps[m] = fp / ns
                if selected_mask is not None:
                    selected_mask[m] = sel

    total_sel = int(np.sum(n_sels))
    total_fp = int(np.sum(n_fps))
    out = {
        "alpha": float(alpha),
        "max_weight": float(max_weight),
        "min_selected_genes": int(min_selected_genes),
        "n_test": int(len(s_te)),
        "mean_per_perturbation_fdp": float(np.mean(fdps)),
        "pooled_fdp": float(total_fp / total_sel) if total_sel > 0 else 0.0,
        "abstention_rate": float(np.mean(abstained)),
        "n_abstained": int(np.sum(abstained)),
        "mean_selected_genes_active": float(np.mean(n_sels[~abstained])) if np.any(~abstained) else 0.0,
        "ess_cal": float(ess_cal),
        "median_ess": float(ess_cal),
        "cal_weight_min": float(np.min(w_cal)),
        "cal_weight_max": float(np.max(w_cal)),
        "test_weight_median": float(np.median(w_te)),
        "test_weight_max": float(np.max(w_te)),
        "n_clipped_cal": n_clipped_cal,
        "n_clipped_test": n_clipped_test,
        "total_selected": total_sel,
        "total_false": total_fp,
        "per_pert_fdp": fdps,
        "per_pert_n_sel": n_sels,
        "per_pert_n_fp": n_fps,
        "per_pert_abstained": abstained,
    }
    if return_masks:
        out["lambdas"] = lambdas
        out["selected_mask"] = selected_mask
    return out
