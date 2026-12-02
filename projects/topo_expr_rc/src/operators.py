"""Core deterministic operators for Cascade-CRC (Theorems 2A & 2B + V3.3 P0 closures)."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from scipy.special import expit, gammaln
from scipy.stats import betabinom, binom


def serial_log_cascade_score(stage_logits: np.ndarray) -> np.ndarray:
    """
    Theorem 2A: Unique additive order-equivalent serial log-cascade score
    S_cas(v) = sum_{m=1}^M log sigma(v_m) = -sum_m log(1 + exp(-v_m)) in (-inf, 0).

    stage_logits: array of shape (..., M)
    """
    v = np.asarray(stage_logits, dtype=np.float64)
    return -np.sum(np.logaddexp(0.0, -v), axis=-1)


def serial_log_cascade_grad(stage_logits: np.ndarray) -> np.ndarray:
    """
    Theorem 2A(3): Self-gating stage failure-rate gradient
    d S_cas / d v_k = 1 - sigma(v_k) = 1 - p_k in (0, 1).
    """
    v = np.asarray(stage_logits, dtype=np.float64)
    return 1.0 - expit(v)


def equal_coverage_global_threshold(scores: np.ndarray, participation: float) -> float:
    """Compute HG-CRC global-eq threshold keeping top `participation` fraction."""
    s = np.asarray(scores, dtype=np.float64)
    if not (0.0 < participation < 1.0):
        raise ValueError("participation must lie in (0, 1).")
    return float(np.quantile(s, 1.0 - participation))


def min_support_for_binomial_ltt(alpha: float, delta: float) -> int:
    """
    [P0-1] Minimum selected count m_min required for binomial fixed-sequence LTT
    to reject H_0 at (alpha, delta) even with zero false positives:
    (1 - alpha)^m <= delta  <=>  m >= ceil(log(delta) / log(1 - alpha)).
    """
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1).")
    return int(math.ceil(math.log(delta) / math.log(1.0 - alpha)))


def min_support_for_bb_ltt(alpha: float, delta: float, rho: float) -> int:
    """
    [P0-1 / Proposition 2B-2] Minimum selected count m_min for the cluster-level
    Beta-Binomial fixed-sequence LTT to be able to reject at (alpha, delta) with
    zero false positives:

        P(V = 0) = B(a, b + m) / B(a, b) <= delta,
        a = alpha * kappa, b = (1 - alpha) * kappa, kappa = (1 - rho) / rho.

    Zero-overdispersion (rho = 0) reduces to the exact binomial support.  For rho > 0
    the lower tail is much heavier, so m_min is far larger than the binomial value;
    callers must compare it with the observed M_j and abstain when infeasible.
    """
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1).")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must lie in [0, 1).")
    if rho <= 1e-12:
        return min_support_for_binomial_ltt(alpha, delta)

    kappa = (1.0 - rho) / rho
    a = alpha * kappa
    b = (1.0 - alpha) * kappa
    if a <= 0.0:
        raise ValueError("alpha * kappa must be strictly positive.")

    log_delta = math.log(delta)

    def log_zero_prob(m: int) -> float:
        return float(gammaln(b + m) - gammaln(b) + gammaln(a + b) - gammaln(a + b + m))

    hi = 1
    while log_zero_prob(hi) > log_delta:
        hi *= 2
        if hi > 10**15:
            raise ValueError("Beta-Binomial support exceeds 1e15; rho is too close to 1.")
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if log_zero_prob(mid) <= log_delta:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def exact_binomial_fixed_seq_ltt(
    cal_selected_by_lambda: np.ndarray,
    cal_false_pos_by_lambda: np.ndarray,
    lambda_grid: Sequence[float],
    alpha: float,
    delta: float,
    pre_anchor_min_support: bool = False,
) -> float | None:
    """
    Theorem 2B(2) Proposition 2B-1: Exact binomial fixed-sequence Learn-Then-Test
    for selective FDR (zero union-bound penalty, conditioning on selected count M_j).

    VALIDITY ASSUMPTION (A6-SU): every selected item's conditional false-positive
    probability is <= alpha at each inspected threshold (conditional
    super-uniformity).  The average selected risk R_sel > alpha alone is NOT
    sufficient: heterogeneous per-item risks produce a Poisson-binomial V whose
    left tail can exceed Bin(m, alpha) (counterexample m=2, alpha=0.8,
    r=(0.61, 1.0): P(V<=1)=0.39 > 0.36).  Audit A6-SU on calibration folds with
    a pointwise upper bound, not just the average.

    When pre_anchor_min_support=True, uses ONLY unlabeled selection counts M_j to skip
    prefix thresholds with M_j < m_min(alpha, delta) before starting the test, avoiding
    cold-start empty-set halting with zero label peeking.  The skipped prefixes are
    deterministic non-rejections, and the bound is restated with
    j_1 = min{j >= start : R_sel(tau_j) > alpha}; if the start comes from the SAME
    calibration labels' counts, A6-SU must hold (otherwise use an independent
    unlabeled screening split to choose the start).
    """
    selected = np.asarray(cal_selected_by_lambda, dtype=np.int64)
    false_pos = np.asarray(cal_false_pos_by_lambda, dtype=np.int64)
    grid = np.asarray(lambda_grid, dtype=np.float64)
    if selected.ndim != 2 or selected.shape != false_pos.shape or selected.shape[1] != len(grid):
        raise ValueError("cal_selected_by_lambda and cal_false_pos_by_lambda must have shape (n_cal, len(lambda_grid)).")
    if np.any(false_pos < 0) or np.any(selected < 0) or np.any(false_pos > selected):
        raise ValueError("False positives must satisfy 0 <= cal_false_pos <= cal_selected.")
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1).")
    if not np.all(np.diff(grid) <= 0):
        raise ValueError("lambda_grid must be ordered from strictest (largest) to loosest (smallest).")

    m_min = min_support_for_binomial_ltt(alpha, delta) if pre_anchor_min_support else 1
    started = not pre_anchor_min_support
    selected_lam: float | None = None
    for j, lam in enumerate(grid):
        m_j = int(np.sum(selected[:, j]))
        if not started:
            if m_j < m_min:
                continue
            started = True
        if m_j == 0:
            break
        v_j = int(np.sum(false_pos[:, j]))
        p_val = float(binom.cdf(v_j, m_j, alpha))
        if p_val <= delta:
            selected_lam = float(lam)
        else:
            break
    return selected_lam


def estimate_cluster_icc(
    cluster_ids: Sequence[str | int] | np.ndarray,
    selected_mask: np.ndarray,
    false_pos_mask: np.ndarray,
) -> float:
    """
    [P0-1] Estimate non-negative intra-cluster correlation (ICC) of false-positive
    indicators among selected samples across targets/teams via one-way ANOVA.

    This is a ratio estimator: it is approximately unbiased for the variance
    components but downward biased for ICC itself when the number of clusters is
    small (C < 10).  Do not feed it directly into the fixed-sequence test; use
    `estimate_cluster_icc_upper` on an independent fold instead.
    """
    sel = np.asarray(selected_mask, dtype=bool)
    fp = np.asarray(false_pos_mask, dtype=bool)
    c_arr = np.asarray(cluster_ids)
    if sel.shape != fp.shape or sel.shape != c_arr.shape:
        raise ValueError("cluster_ids, selected_mask, and false_pos_mask must have identical 1D shape.")

    sel_idx = np.flatnonzero(sel)
    if len(sel_idx) < 2:
        return 0.0

    y_sel = fp[sel_idx].astype(np.float64)
    c_sel = c_arr[sel_idx]
    _, inv = np.unique(c_sel, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    n_total = len(y_sel)
    if n_clusters < 2 or n_total <= n_clusters:
        return 0.0

    n_c = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    k_c = np.bincount(inv, weights=y_sel, minlength=n_clusters).astype(np.float64)
    mean_c = k_c / n_c
    grand_mean = float(np.sum(k_c)) / float(n_total)

    ss_between = float(np.sum(n_c * (mean_c - grand_mean) ** 2))
    ss_within = float(np.sum(k_c * (1.0 - mean_c)))
    ms_between = ss_between / float(n_clusters - 1)
    ms_within = ss_within / float(n_total - n_clusters)

    n_0 = (float(n_total) - float(np.sum(n_c**2)) / float(n_total)) / float(n_clusters - 1)
    denom = ms_between + (n_0 - 1.0) * ms_within
    if denom <= 0.0 or n_0 <= 0.0:
        return 0.0
    icc = (ms_between - ms_within) / denom
    return float(np.clip(icc, 0.0, 0.99))


def estimate_cluster_icc_upper(
    cluster_ids: Sequence[str | int] | np.ndarray,
    selected_mask: np.ndarray,
    false_pos_mask: np.ndarray,
    conf: float = 0.95,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """
    [P0-1] One-sided upper confidence bound for the false-positive ICC via a cluster
    bootstrap (whole clusters resampled).  Run this on an INDEPENDENT leave-cluster-out
    fold whose labels are not used by the fixed-sequence test, then pass the returned
    upper bound as `rho_icc` to `cluster_beta_binomial_fixed_seq_ltt`.

    The point estimate alone is downward biased for small C; the upper bound is the
    conservative quantity the validity argument requires.
    """
    if not (0.0 < conf < 1.0):
        raise ValueError("conf must lie in (0, 1).")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1.")
    sel = np.asarray(selected_mask, dtype=bool)
    fp = np.asarray(false_pos_mask, dtype=bool)
    point = estimate_cluster_icc(cluster_ids, sel, fp)
    c_arr = np.asarray(cluster_ids)
    _, inv = np.unique(c_arr, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(int(inv.max()) + 1)]
    if len(groups) < 2:
        return point, point

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        boots[b] = estimate_cluster_icc(inv[idx], sel[idx], fp[idx])
    upper = float(np.quantile(boots, conf))
    upper = float(np.clip(max(upper, point), 0.0, 0.99))
    return point, upper


def cluster_beta_binomial_fixed_seq_ltt(
    cal_selected_by_lambda: np.ndarray,
    cal_false_pos_by_lambda: np.ndarray,
    cluster_ids: Sequence[str | int] | np.ndarray,
    lambda_grid: Sequence[float],
    alpha: float,
    delta: float,
    rho_icc: float | None = None,
    pre_anchor_min_support: bool = True,
) -> float | None:
    """
    [P0-1] Proposition 2B-2: Cluster-overdispersed Beta-Binomial fixed-sequence LTT
    for leave-target-cluster-out and leave-team-out splits where rho_ICC > 0.
    Reduces smoothly to exact binomial LTT when rho_ICC -> 0.

    VALIDITY CONDITION (A6): at every lower-tail rejection point v <= q_delta, the
    true selected-false-positive law must be dominated by
    BetaBinomial(M_j, alpha*kappa, (1-alpha)*kappa).  This is an explicit
    distributional assumption, NOT a consequence of the ICC bound: an
    equicorrelated global Beta-Binomial is more dispersed than a real cluster law,
    so near the mean its left cdf can be SMALLER (m=6, alpha=0.35, rho=0.3, v=2:
    0.619 < Bin(2;6,0.35)=0.647).  For non-Beta / non-equicorrelated cluster
    random effects the lower-tail sup can approach the two-point limit 1-alpha.
    Audit A6 at q_delta on an independent leave-cluster-out fold; do not upgrade
    it to a theorem.

    `rho_icc` MUST be a fixed upper bound supplied by the caller, obtained from
    *unlabeled* cluster structure or from an independent leave-cluster-out fold via
    `estimate_cluster_icc_upper`.  Re-estimating the ICC from the same labels at every
    threshold is label-peeking and invalidates the fixed-sequence guarantee; that path
    is rejected explicitly.  The cold-start support uses the Beta-Binomial zero-count
    mass (see `min_support_for_bb_ltt`), which is far larger than the binomial m_min.
    """
    selected = np.asarray(cal_selected_by_lambda, dtype=np.int64)
    false_pos = np.asarray(cal_false_pos_by_lambda, dtype=np.int64)
    grid = np.asarray(lambda_grid, dtype=np.float64)
    c_arr = np.asarray(cluster_ids)
    if selected.ndim != 2 or selected.shape != false_pos.shape or selected.shape[1] != len(grid):
        raise ValueError("cal_selected_by_lambda and cal_false_pos_by_lambda must have shape (n_cal, len(lambda_grid)).")
    if c_arr.shape != (selected.shape[0],):
        raise ValueError("cluster_ids must have length n_cal.")
    if np.any(false_pos < 0) or np.any(selected < 0) or np.any(false_pos > selected):
        raise ValueError("False positives must satisfy 0 <= cal_false_pos <= cal_selected.")
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1).")
    if not np.all(np.diff(grid) <= 0):
        raise ValueError("lambda_grid must be ordered from strictest (largest) to loosest (smallest).")
    if rho_icc is None:
        raise ValueError(
            "A fixed rho_icc upper bound is required. Estimating the ICC from the same labels "
            "at every threshold is label-peeking and breaks fixed-sequence validity; estimate it "
            "on an independent leave-cluster-out fold via estimate_cluster_icc_upper()."
        )
    if not (0.0 <= float(rho_icc) <= 0.99):
        raise ValueError("rho_icc must lie in [0.0, 0.99].")
    rho_fixed = float(rho_icc)

    if pre_anchor_min_support:
        m_min = min_support_for_bb_ltt(alpha, delta, rho_fixed)
        if m_min > int(np.max(selected.sum(axis=0))):
            return None  # support infeasible on this grid: abstain
    else:
        m_min = 1
    started = not pre_anchor_min_support
    selected_lam: float | None = None
    for j, lam in enumerate(grid):
        m_j = int(np.sum(selected[:, j]))
        if not started:
            if m_j < m_min:
                continue
            started = True
        if m_j == 0:
            break
        v_j = int(np.sum(false_pos[:, j]))
        rho = rho_fixed
        if rho <= 1e-12:
            p_val = float(binom.cdf(v_j, m_j, alpha))
        else:
            kappa = (1.0 - rho) / rho
            p_val = float(betabinom.cdf(v_j, m_j, alpha * kappa, (1.0 - alpha) * kappa))
        if p_val <= delta:
            selected_lam = float(lam)
        else:
            break
    return selected_lam


def staged_conditional_survival_prob(conditional_probs: np.ndarray) -> np.ndarray:
    """
    [P1-2] Exact chain-rule survival probability
    P(E_M | v) = prod_{m=1}^M P(E_m | E_{<m}, v), with NO conditional-independence
    assumption across stages (the chain rule is an identity for nested events).

    conditional_probs: array of shape (..., M) with entries in [0, 1].
    """
    p = np.asarray(conditional_probs, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] < 1:
        raise ValueError("conditional_probs must have a non-empty final stage axis.")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("Conditional survival probabilities must be finite and lie in [0, 1].")
    return np.prod(p, axis=-1)


def staged_conditional_survival_loglik(
    conditional_probs: np.ndarray,
    outcome_stage: np.ndarray,
) -> np.ndarray:
    """
    [P1-2] Exact staged-censored log-likelihood implied by the chain rule.

    For a sample whose first failure is at stage k (1-based), the likelihood is
        [prod_{m<k} p_m] * (1 - p_k),
    and for a sample surviving all M stages it is prod_{m<=M} p_m.

    conditional_probs: array of shape (n_samples, n_stages), entries p_m in [0, 1].
    outcome_stage: integer array of shape (n_samples,), with k in 1..M for a first
        failure at stage k and k = M + 1 for full survival.
    """
    p = np.asarray(conditional_probs, dtype=np.float64)
    k = np.asarray(outcome_stage)
    if p.ndim != 2:
        raise ValueError("conditional_probs must have shape (n_samples, n_stages).")
    if not np.issubdtype(k.dtype, np.integer):
        raise ValueError("outcome_stage must be an integer array.")
    n, n_stages = p.shape
    if k.shape != (n,):
        raise ValueError("outcome_stage must have shape (n_samples,).")
    if np.any(k < 1) or np.any(k > n_stages + 1):
        raise ValueError("outcome_stage entries must lie in 1..n_stages+1 (n_stages+1 = survived all).")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("Conditional survival probabilities must be finite and lie in [0, 1].")

    with np.errstate(divide="ignore"):
        cum = np.cumsum(np.log(p), axis=1)  # cum[:, j] = sum_{m<=j} log p_m

    out = cum[:, -1].copy()  # survivors: sum over every stage
    fail = k <= n_stages
    rows = np.flatnonzero(fail)
    if rows.size:
        idx = k[fail] - 1  # 0-based failure stage
        prior = np.zeros(rows.size, dtype=np.float64)
        has_prior = idx > 0
        if np.any(has_prior):
            prior[has_prior] = cum[rows[has_prior], idx[has_prior] - 1]
        out[rows] = prior + np.log1p(-p[rows, idx])
    return out


def length_normalized_pairwise_win_rate(
    pos_loglik: np.ndarray,
    pos_lengths: np.ndarray,
    neg_loglik: np.ndarray,
    neg_lengths: np.ndarray,
) -> float:
    """
    [P0-2] Length-normalized per-residue conditional log-likelihood pairwise win-rate
    for offline SolubleMPNN / ESM3 policy auditing (replaces collapsing raw sequence SNIS).
    """
    p_ll = np.asarray(pos_loglik, dtype=np.float64)
    p_len = np.asarray(pos_lengths, dtype=np.float64)
    n_ll = np.asarray(neg_loglik, dtype=np.float64)
    n_len = np.asarray(neg_lengths, dtype=np.float64)
    if p_ll.shape != p_len.shape or n_ll.shape != n_len.shape or len(p_ll) == 0 or len(n_ll) == 0:
        raise ValueError("Positive and negative log-likelihood/length arrays must be non-empty and shape-matched.")
    if np.any(p_len <= 0) or np.any(n_len <= 0):
        raise ValueError("Sequence lengths must be strictly positive.")

    p_norm = p_ll / p_len
    n_norm = n_ll / n_len
    wins = (p_norm[:, None] > n_norm[None, :]).astype(np.float64) + 0.5 * (p_norm[:, None] == n_norm[None, :])
    return float(np.mean(wins))


def clipped_hajek_ipw(
    outcomes: np.ndarray,
    propensity_weights: np.ndarray,
    max_weight: float = 10.0,
) -> tuple[float, float]:
    """
    [P0-2] Clipped Hajek inverse-propensity estimator in low-dimensional verifier
    propensity space, returning (estimate, effective_sample_size).
    """
    y = np.asarray(outcomes, dtype=np.float64)
    w_raw = np.asarray(propensity_weights, dtype=np.float64)
    if y.ndim != 1 or y.shape != w_raw.shape or len(y) == 0:
        raise ValueError("outcomes and propensity_weights must be non-empty 1D arrays of equal length.")
    if np.any(w_raw < 0) or max_weight <= 0.0:
        raise ValueError("propensity_weights must be >= 0 and max_weight > 0.")

    w = np.minimum(w_raw, max_weight)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("Sum of clipped weights must be strictly positive.")
    est = float(np.sum(w * y) / w_sum)
    ess = float((w_sum**2) / np.sum(w**2))
    return est, ess
