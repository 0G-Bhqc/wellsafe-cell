"""Theorem 1D (CA-WCRC): Two-Stage Activity-Gated Kelly-Betting Conditional Active-Call WCRC.

Solves Proposition 1D's vacuous saturation (U(alpha, a) = 1 at a >= 1 - alpha) by:
  Stage 1 (Tune-Only Gate): Fit L2-regularized activity classifier pi_hat(x) on tune
      approximating P(|H_1| >= k_min | x), inducing active eligibility E_tau = {pi_hat(x) >= q_tau}.
  Stage 2 (Zero-Dilution Kelly-Betting Fixed-Sequence Test): Rank candidate (tau, lambda)
      pairs strictly on tune, fit fixed Kelly betting fractions beta_j strictly on tune, and
      run a multiplicative wealth supermartingale on single-use cal where abstained points
      contribute 1 - beta_j * 0 == 1 (zero abstention dilution), stopping at the first
      certified failure at level delta.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import beta as beta_dist

from projects.regulon_rank_cp.src.operators import (
    fit_univariate_density_ratio_weights,
    predict_univariate_density_ratio_weights,
)


def clopper_pearson_lower_bound(k: int, n: int, delta: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson (1 - delta) lower confidence bound for Binomial(n, p)."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return float(delta ** (1.0 / n))
    return float(beta_dist.ppf(float(delta), float(k), float(n - k + 1)))


def compute_weight_diagnostics(
    w: np.ndarray,
    *,
    w_min: float = 0.05,
    m_max: float = 1.5,
) -> dict[str, float]:
    """Summarize OOF density-ratio weight effective sample size (ESS), clipping, and normalization drift."""
    w_arr = np.asarray(w, dtype=np.float64)
    n = len(w_arr)
    if n == 0:
        return {"weight_ess_ratio": 1.0, "weight_clip_frac": 0.0, "weight_mean_abs_err": 0.0}
    sum_w = float(np.sum(w_arr))
    sum_w2 = float(np.sum(w_arr ** 2))
    ess_ratio = float((sum_w ** 2) / (n * sum_w2)) if sum_w2 > 1e-18 else 0.0
    if m_max <= 1.0 + 1e-12 and float(np.allclose(w_arr, 1.0)):
        clip_frac = 0.0
    else:
        clip_frac = float(np.mean((w_arr <= float(w_min) + 1e-12) | (w_arr >= float(m_max) - 1e-12)))
    mean_err = float(abs(float(np.mean(w_arr)) - 1.0))
    return {
        "weight_ess_ratio": ess_ratio,
        "weight_clip_frac": clip_frac,
        "weight_mean_abs_err": mean_err,
    }


def build_activity_features(a1_preds: np.ndarray, dcos: np.ndarray) -> np.ndarray:
    """Build 5 target-free perturbation features for Stage 1 gating and OOF weighting."""
    a1 = np.asarray(a1_preds, dtype=np.float64)
    d = np.asarray(dcos, dtype=np.float64).reshape(-1)
    if a1.ndim != 2 or len(a1) != len(d):
        raise ValueError("a1_preds must be 2D and aligned with 1D dcos.")
    abs_a1 = np.abs(a1)
    norms = np.linalg.norm(a1, axis=1)
    top_k = min(50, a1.shape[1])
    part = np.partition(abs_a1, -top_k, axis=1)[:, -top_k:]
    max_abs = np.max(abs_a1, axis=1)
    mean_top50 = np.mean(part, axis=1)
    tot_energy = np.sum(abs_a1 * abs_a1, axis=1)
    top50_energy = np.sum(part * part, axis=1)
    energy_ratio = np.divide(top50_energy, tot_energy, out=np.zeros_like(tot_energy), where=tot_energy > 1e-12)
    return np.column_stack([d, np.log1p(norms), max_abs, mean_top50, energy_ratio])


def _auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average ranks
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_r = np.bincount(inv, weights=ranks)
        ranks = (sum_r / counts)[inv]
    r_pos = float(np.sum(ranks[y]))
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_zero_activity_gate_tune(
    feat_tune: np.ndarray,
    deg_tune: np.ndarray,
    *,
    k_min: int = 5,
    l2_reg: float = 2.0,
) -> dict[str, Any]:
    """Fit L2-regularized logistic classifier pi_hat(x) ~ P(|H_1| >= k_min | x) strictly on tune."""
    x = np.asarray(feat_tune, dtype=np.float64)
    y_deg = np.asarray(deg_tune, dtype=bool)
    if x.ndim != 2 or y_deg.ndim != 2 or len(x) != len(y_deg):
        raise ValueError("feat_tune and deg_tune must align along perturbation axis.")

    n_true = np.sum(y_deg, axis=1)
    if int(np.sum(n_true >= int(k_min))) >= 10 and int(np.sum(n_true < int(k_min))) >= 10:
        k_gate = int(k_min)
    else:
        k_gate = int(max(int(k_min), round(float(np.median(n_true)))))
    y_bin = (n_true >= k_gate).astype(np.float64)
    n_pos = int(np.sum(y_bin > 0.5))
    n_neg = int(len(y_bin) - n_pos)

    if n_pos < 5 or n_neg < 5:
        return {
            "always_pass": True,
            "k_gate": int(k_gate),
            "mu": np.zeros(x.shape[1], dtype=np.float64),
            "sd": np.ones(x.shape[1], dtype=np.float64),
            "beta": np.zeros(x.shape[1], dtype=np.float64),
            "beta0": 10.0 if n_pos >= n_neg else -10.0,
            "tune_auc": 0.5,
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-6)
    z = (x - mu[None, :]) / sd[None, :]
    n, d = z.shape

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        b = params[:d]
        b0 = params[d]
        logits = np.clip(z @ b + b0, -25.0, 25.0)
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_bin * logits))
        reg = 0.5 * float(l2_reg) * float(np.dot(b, b)) / float(n)
        prob = 1.0 / (1.0 + np.exp(-logits))
        err = (prob - y_bin) / float(n)
        return loss + reg, np.concatenate([z.T @ err + (float(l2_reg) / float(n)) * b, [float(np.sum(err))]])

    init = np.zeros(d + 1, dtype=np.float64)
    init[d] = math.log(float(n_pos) / float(n_neg))
    res = minimize(_obj, init, method="L-BFGS-B", jac=True, options={"maxiter": 250})
    b_opt, b0_opt = res.x[:d], float(res.x[d])
    probs = 1.0 / (1.0 + np.exp(-np.clip(z @ b_opt + b0_opt, -25.0, 25.0)))
    return {
        "always_pass": False,
        "k_gate": int(k_gate),
        "mu": mu,
        "sd": sd,
        "beta": b_opt,
        "beta0": b0_opt,
        "tune_auc": _auc_binary(y_bin > 0.5, probs),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def predict_activity_gate_probs(gate: dict[str, Any], feat: np.ndarray) -> np.ndarray:
    """Evaluate fixed Stage 1 activity probability pi_hat(x) without refitting."""
    x = np.asarray(feat, dtype=np.float64)
    if gate.get("always_pass", False):
        return np.ones(len(x), dtype=np.float64)
    z = (x - gate["mu"][None, :]) / gate["sd"][None, :]
    logits = np.clip(z @ gate["beta"] + float(gate["beta0"]), -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-logits))


def predictable_kelly_log_wealth(
    z_cal_active: np.ndarray,
    z_tune_active: np.ndarray,
    *,
    m_max: float,
    alpha: float = 0.10,
    c_max: float = 0.85,
    var_floor: float = 0.005,
) -> tuple[float, float]:
    """Compute exact Predictable Plug-In Regularized-Kelly supermartingale log-wealth (JRSS-B 2024).

    Abstained perturbations have Z_i = 0 (multiplicative factor 1 - lam_i * 0 == 1) and contribute zero
    to the log-wealth sum or moment updates. Running moments (s1, s2, cnt) are initialized strictly
    from tune (F_0-measurable) and updated sequentially BEFORE betting on Z_i on cal (F_{i-1}-measurable),
    preserving E_{H0}[1 - lam_i * Z_i | F_{i-1}] <= 1 and factor >= 1 - c_max > 0 identically.
    """
    z_ca = np.asarray(z_cal_active, dtype=np.float64)
    z_tu = np.asarray(z_tune_active, dtype=np.float64)
    if len(z_ca) == 0 or len(z_tu) == 0 or m_max <= 0.0:
        return 0.0, 0.0
    denom = float(m_max) * (1.0 - float(alpha))
    if denom <= 1e-12:
        return 0.0, 0.0
    cap = float(c_max) / denom
    s1 = float(np.sum(z_tu))
    s2 = float(np.sum(z_tu * z_tu))
    cnt = len(z_tu)
    log_k = 0.0
    lams: list[float] = []
    for zi_val in z_ca:
        zi = float(zi_val)
        mu_hat = s1 / cnt
        var_hat = max(s2 / cnt - mu_hat * mu_hat, 0.0)
        lam_i = max(0.0, min(cap, -mu_hat / (var_hat + mu_hat * mu_hat + float(var_floor))))
        log_k += math.log(max(1.0 - lam_i * zi, 1e-12))
        lams.append(lam_i)
        s1 += zi
        s2 += zi * zi
        cnt += 1
    mean_lam = float(np.mean(lams)) if lams else 0.0
    return log_k, mean_lam


def mixture_betting_log_wealth(
    z: np.ndarray,
    *,
    m_max: float,
    alpha: float = 0.10,
    bet_grid: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.55),
) -> tuple[float, float]:
    """Compute exact Mixture-of-Bets log-wealth supermartingale (Waudby-Smith & Ramdas JRSS-B 2024).

    Each fixed bet fraction beta_b = c_b / (m_max * (1 - alpha)) satisfies 1 - beta_b * Z_i >= 1 - c_b > 0
    for all Z_i <= m_max * (1 - alpha). An equal-weight convex mixture of exact supermartingales
    is itself an exact nonnegative supermartingale with ZERO tune-fitting variance and outlier resilience.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    if len(z_arr) == 0 or m_max <= 0.0 or not bet_grid:
        return 0.0, 0.0
    denom = float(m_max) * (1.0 - float(alpha))
    if denom <= 1e-12:
        return 0.0, 0.0
    log_ks = []
    betas = []
    for c_b in bet_grid:
        beta_b = float(c_b) / denom
        factors = np.maximum(1.0 - beta_b * z_arr, 1e-12)
        log_ks.append(float(np.sum(np.log(factors))))
        betas.append(beta_b)
    log_k_arr = np.asarray(log_ks, dtype=np.float64)
    log_k_mix = float(logsumexp(log_k_arr) - math.log(len(bet_grid)))
    best_beta = float(betas[int(np.argmax(log_k_arr))])
    return log_k_mix, best_beta


def fit_kelly_betting_fraction_tune(
    z_tune: np.ndarray,
    *,
    m_max: float,
    alpha: float = 0.10,
    safety_cap: float = 0.85,
) -> float:
    """Fit constant Kelly betting fraction beta <= safety_cap/(M_max*(1-alpha)) strictly on tune."""
    z = np.asarray(z_tune, dtype=np.float64)
    if len(z) == 0 or float(np.mean(z)) >= -1e-9 or m_max <= 0.0:
        return 0.0
    upper = float(safety_cap) / (float(m_max) * (1.0 - float(alpha)))
    if upper <= 1e-8:
        return 0.0

    def _neg_mean_log_wealth(beta: float) -> float:
        factors = 1.0 - beta * z
        if np.any(factors <= 1e-9):
            return 1e9
        return -float(np.mean(np.log(factors)))

    res = minimize_scalar(_neg_mean_log_wealth, bounds=(0.0, upper), method="bounded")
    if res.fun < -1e-9:
        return float(res.x)
    return 0.0


def _score_threshold_array(
    scores: np.ndarray,
    is_deg: np.ndarray,
    eligible: np.ndarray,
    lam: float,
    k_min: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-perturbation active mask, FDP, n_selected, and n_fp at fixed (eligible, lam)."""
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(is_deg, dtype=bool)
    e = np.asarray(eligible, dtype=bool)
    sel = (s > float(lam)) & e[:, None]
    n_sel = np.sum(sel, axis=1)
    active = e & (n_sel >= int(k_min))
    n_sel_act = np.where(active, n_sel, 0)
    n_fp = np.where(active, np.sum(sel & (~d), axis=1), 0)
    fdp = np.where(active, n_fp / np.maximum(n_sel_act, 1), 0.0)
    return active, fdp, n_sel_act, n_fp


def ca_wcrc_calibrate_and_eval(
    tune_scores: np.ndarray,
    tune_deg: np.ndarray,
    tune_feat: np.ndarray,
    cal_scores: np.ndarray,
    cal_deg: np.ndarray,
    cal_feat: np.ndarray,
    test_scores: np.ndarray,
    test_deg: np.ndarray,
    test_feat: np.ndarray,
    *,
    alpha: float = 0.10,
    delta: float = 0.05,
    k_min: int = 5,
    max_weight: float = 1.5,
    use_shift_weights: bool = True,
    c_max: float = 0.85,
    var_floor: float = 0.005,
    l2_reg: float = 2.0,
    n_lambda_grid: int = 28,
) -> dict[str, Any]:
    """Run Theorem 1D Two-Stage Activity-Gated PrPl-Kelly Fixed-Sequence WCRC."""
    s_tu = np.asarray(tune_scores, dtype=np.float64)
    t_tu = np.asarray(tune_deg, dtype=bool)
    f_tu = np.asarray(tune_feat, dtype=np.float64)
    s_ca = np.asarray(cal_scores, dtype=np.float64)
    t_ca = np.asarray(cal_deg, dtype=bool)
    f_ca = np.asarray(cal_feat, dtype=np.float64)
    s_te = np.asarray(test_scores, dtype=np.float64)
    t_te = np.asarray(test_deg, dtype=bool)
    f_te = np.asarray(test_feat, dtype=np.float64)

    eff_max_weight = float(max_weight) if use_shift_weights else 1.0

    if len(s_te) == 0:
        return {
            "alpha": float(alpha),
            "delta": float(delta),
            "k_min": int(k_min),
            "k_gate": int(k_min),
            "max_weight": eff_max_weight,
            "use_shift_weights": bool(use_shift_weights),
            "n_test": 0,
            "n_active_test": 0,
            "mean_per_perturbation_fdp": 0.0,
            "cond_active_fdp": None,
            "pooled_fdp": None,
            "abstention_rate": 1.0,
            "total_selected": 0,
            "total_true_positives": 0,
            "total_false": 0,
            "active_calls_median": None,
            "active_calls_iqr": None,
            "certified_active": False,
            "selected_tau": 0.0,
            "selected_tau_quantile": 0.0,
            "selected_lambda": float("inf"),
            "selected_p_bet": 1.0,
            "selected_beta": 0.0,
            "n_cal_active_at_selected": 0,
            "gate_tune_auc": 0.5,
            "fst_steps_tested": 0,
            "fst_steps_certified": 0,
            "fst_stop_step": None,
            "ladder_length": 0,
        }

    # 1. Stage 1 zero-activity gate fitted strictly on tune (with adaptive density k_gate)
    gate = fit_zero_activity_gate_tune(f_tu, t_tu, k_min=k_min, l2_reg=l2_reg)
    pi_tu = predict_activity_gate_probs(gate, f_tu)
    pi_ca = predict_activity_gate_probs(gate, f_ca)
    pi_te = predict_activity_gate_probs(gate, f_te)

    tau_quantiles = (0.0,) if gate["always_pass"] else (0.0, 0.25, 0.50, 0.65, 0.80)
    tau_thresholds = [
        (float(q), 0.0 if q <= 0.0 else float(np.quantile(pi_tu, q)))
        for q in tau_quantiles
    ]

    # 2. Covariate-shift OOF density ratio weights (exact 1.0 under uniform i.i.d. split)
    if not use_shift_weights:
        w_tu = np.ones(len(s_tu), dtype=np.float64)
        w_ca = np.ones(len(s_ca), dtype=np.float64)
    else:
        w_mod = fit_univariate_density_ratio_weights(f_tu, f_te, l2_reg=l2_reg, max_weight=eff_max_weight, min_weight=0.05)
        w_tu_raw = predict_univariate_density_ratio_weights(w_mod, f_tu, clip=False)
        tune_mean_w = max(float(np.mean(w_tu_raw)), 1e-6)
        w_tu = np.clip(w_tu_raw / tune_mean_w, 0.05, eff_max_weight)
        w_ca = np.clip(predict_univariate_density_ratio_weights(w_mod, f_ca, clip=False) / tune_mean_w, 0.05, eff_max_weight)
    w_diag = compute_weight_diagnostics(w_ca, w_min=0.05, m_max=eff_max_weight)
    n_cal_total = int(len(s_ca))

    # 3. Descending lambda candidates derived strictly from tune geometric upper-tail score distribution
    q_grid = 1.0 - np.geomspace(5e-4, 0.15, int(n_lambda_grid))
    lam_vals = np.unique(np.quantile(s_tu, q_grid))[::-1]
    kth_tu = np.partition(s_tu, -int(k_min), axis=1)[:, -int(k_min)]
    extra_lam = np.quantile(kth_tu, np.linspace(0.95, 0.25, 10))
    all_lams = np.unique(np.concatenate([lam_vals, extra_lam]))
    all_lams = all_lams[np.isfinite(all_lams) & (all_lams >= 0.0)]
    all_lams = np.sort(all_lams)[::-1]
    if len(all_lams) > int(n_lambda_grid) + 10:
        idx_sub = np.unique(np.linspace(0, len(all_lams) - 1, int(n_lambda_grid) + 10, dtype=int))
        all_lams = all_lams[idx_sub]

    # 4. Score all (tau, lambda) candidates strictly on tune using regularized Kelly proxy
    denom = eff_max_weight * (1.0 - float(alpha))
    cap_tu = (float(c_max) / denom) if denom > 1e-12 else 0.0
    primary_floor = max(15, int(0.08 * len(s_tu)))
    tot_pos_tu = max(int(np.sum(t_tu)), 1)

    def _gather_candidates(min_act_tu: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tau_q, tau_val in tau_thresholds:
            elig_tu = pi_tu >= tau_val - 1e-12
            for lam in all_lams:
                act_tu, fdp_tu, n_sel_tu, n_fp_tu = _score_threshold_array(s_tu, t_tu, elig_tu, float(lam), k_min)
                n_act_tu = int(np.sum(act_tu))
                if n_act_tu < min_act_tu:
                    continue
                w_act_tu = w_tu[act_tu]
                w_cond_fdp_tu = float(np.sum(w_act_tu * fdp_tu[act_tu]) / np.maximum(np.sum(w_act_tu), 1e-12))
                tp_tu = int(np.sum(n_sel_tu) - np.sum(n_fp_tu))
                recall_tu = float(tp_tu / tot_pos_tu)
                z_tu_all = np.where(act_tu, w_tu * (fdp_tu - float(alpha)), 0.0)
                z_tu_act = z_tu_all[act_tu]
                mu_tu = float(np.mean(z_tu_act))
                var_tu = float(np.var(z_tu_act))
                lam_tu = max(0.0, min(cap_tu, -mu_tu / (var_tu + mu_tu * mu_tu + float(var_floor))))
                if lam_tu <= 0.0:
                    continue
                log_k_tu = float(np.sum(np.log(np.maximum(1.0 - lam_tu * z_tu_act, 1e-12))))
                if log_k_tu <= 0.0:
                    continue
                out.append(
                    {
                        "tau_q": tau_q,
                        "tau_val": tau_val,
                        "lam": float(lam),
                        "beta": lam_tu,
                        "w_cond_fdp_tu": w_cond_fdp_tu,
                        "recall_tu": recall_tu,
                        "log_k_tu": log_k_tu,
                        "z_tu_act": z_tu_act,
                    }
                )
        return out

    candidates = _gather_candidates(primary_floor)
    if not candidates and primary_floor > 8:
        candidates = _gather_candidates(8)

    certified_cand: dict[str, Any] | None = None
    best_p_bet = 1.0
    best_cal_act = 0
    fst_steps_tested = 0
    fst_steps_certified = 0
    fst_stop_step: int | None = None
    ladder_length = 0

    if candidates:
        # Build strictly tune-only Pareto-frontier Fixed-Sequence ladder (max 16 steps)
        anchor = max(candidates, key=lambda c: (c["log_k_tu"], -c["w_cond_fdp_tu"]))
        seq = [anchor]
        while len(seq) < 16:
            min_rec = seq[-1]["recall_tu"] * 1.08
            higher = [c for c in candidates if c["recall_tu"] >= max(min_rec, seq[-1]["recall_tu"] + 1e-9)]
            if not higher:
                break
            nxt = max(higher, key=lambda c: (c["log_k_tu"], -c["w_cond_fdp_tu"]))
            seq.append(nxt)
        ladder_length = len(seq)

        # 5. Single-use Fixed-Sequence Testing on calibration fold (exact FWER <= delta via PrPl-Kelly)
        for step_idx, cand in enumerate(seq, start=1):
            fst_steps_tested += 1
            elig_ca = pi_ca >= cand["tau_val"] - 1e-12
            act_ca, fdp_ca, _, _ = _score_threshold_array(s_ca, t_ca, elig_ca, cand["lam"], k_min)
            z_ca_all = np.where(act_ca, w_ca * (fdp_ca - float(alpha)), 0.0)
            log_k_ca, mean_lam_ca = predictable_kelly_log_wealth(
                z_ca_all[act_ca],
                cand["z_tu_act"],
                m_max=eff_max_weight,
                alpha=float(alpha),
                c_max=float(c_max),
                var_floor=float(var_floor),
            )
            p_bet = min(1.0, float(math.exp(-log_k_ca))) if log_k_ca > -50.0 else 1.0
            n_act_ca = int(np.sum(act_ca))
            if p_bet < best_p_bet:
                best_p_bet = p_bet
                best_cal_act = n_act_ca
            if p_bet <= float(delta) and n_act_ca >= 5:
                fst_steps_certified += 1
                certified_cand = {
                    **cand,
                    "beta": mean_lam_ca,
                    "p_bet": p_bet,
                    "n_cal_active": n_act_ca,
                }
            else:
                # Fixed-Sequence Testing stops immediately at first failure to preserve exact FWER <= delta
                fst_stop_step = step_idx
                break

    # 6. Blind evaluation on test fold
    if certified_cand is None:
        return {
            "alpha": float(alpha),
            "delta": float(delta),
            "k_min": int(k_min),
            "k_gate": int(gate.get("k_gate", k_min)),
            "max_weight": eff_max_weight,
            "use_shift_weights": bool(use_shift_weights),
            "n_test": int(len(s_te)),
            "n_active_test": 0,
            "mean_per_perturbation_fdp": 0.0,
            "cond_active_fdp": None,
            "pooled_fdp": None,
            "abstention_rate": 1.0,
            "total_selected": 0,
            "total_true_positives": 0,
            "total_false": 0,
            "active_calls_median": None,
            "active_calls_iqr": None,
            "certified_active": False,
            "selected_tau": 0.0,
            "selected_tau_quantile": 0.0,
            "selected_lambda": float("inf"),
            "selected_p_bet": float(best_p_bet),
            "selected_beta": 0.0,
            "n_cal_active_at_selected": int(best_cal_act),
            "n_cal_total": n_cal_total,
            "p_a_hat": float(best_cal_act / n_cal_total) if n_cal_total > 0 else 0.0,
            "p_a_lower_95": clopper_pearson_lower_bound(int(best_cal_act), n_cal_total, 0.05),
            "weight_ess_ratio": float(w_diag["weight_ess_ratio"]),
            "weight_clip_frac": float(w_diag["weight_clip_frac"]),
            "weight_mean_abs_err": float(w_diag["weight_mean_abs_err"]),
            "gate_tune_auc": float(gate["tune_auc"]),
            "fst_steps_tested": int(fst_steps_tested),
            "fst_steps_certified": int(fst_steps_certified),
            "fst_stop_step": fst_stop_step,
            "ladder_length": int(ladder_length),
        }

    elig_te = pi_te >= certified_cand["tau_val"] - 1e-12
    act_te, fdp_te, n_sel_te, n_fp_te = _score_threshold_array(s_te, t_te, elig_te, certified_cand["lam"], k_min)
    n_act_te = int(np.sum(act_te))
    tot_sel = int(np.sum(n_sel_te))
    tot_fp = int(np.sum(n_fp_te))
    tot_tp = int(tot_sel - tot_fp)
    if n_act_te > 0:
        act_calls = n_sel_te[act_te].astype(np.float64)
        calls_med: float | None = float(np.median(act_calls))
        calls_iqr: list[float] | None = [float(np.quantile(act_calls, 0.25)), float(np.quantile(act_calls, 0.75))]
        cond_active_fdp: float | None = float(np.mean(fdp_te[act_te]))
        pooled_fdp: float | None = float(tot_fp / tot_sel) if tot_sel > 0 else None
    else:
        calls_med = None
        calls_iqr = None
        cond_active_fdp = None
        pooled_fdp = None

    return {
        "alpha": float(alpha),
        "delta": float(delta),
        "k_min": int(k_min),
        "k_gate": int(gate.get("k_gate", k_min)),
        "max_weight": eff_max_weight,
        "use_shift_weights": bool(use_shift_weights),
        "n_test": int(len(s_te)),
        "n_active_test": n_act_te,
        "mean_per_perturbation_fdp": float(np.mean(fdp_te)),
        "cond_active_fdp": cond_active_fdp,
        "pooled_fdp": pooled_fdp,
        "abstention_rate": float(1.0 - n_act_te / len(s_te)),
        "total_selected": tot_sel,
        "total_true_positives": tot_tp,
        "total_false": tot_fp,
        "active_calls_median": calls_med,
        "active_calls_iqr": calls_iqr,
        "certified_active": True,
        "selected_tau": float(certified_cand["tau_val"]),
        "selected_tau_quantile": float(certified_cand["tau_q"]),
        "selected_lambda": float(certified_cand["lam"]),
        "selected_p_bet": float(certified_cand["p_bet"]),
        "selected_beta": float(certified_cand["beta"]),
        "n_cal_active_at_selected": int(certified_cand["n_cal_active"]),
        "n_cal_total": n_cal_total,
        "p_a_hat": float(certified_cand["n_cal_active"] / n_cal_total) if n_cal_total > 0 else 0.0,
        "p_a_lower_95": clopper_pearson_lower_bound(int(certified_cand["n_cal_active"]), n_cal_total, 0.05),
        "weight_ess_ratio": float(w_diag["weight_ess_ratio"]),
        "weight_clip_frac": float(w_diag["weight_clip_frac"]),
        "weight_mean_abs_err": float(w_diag["weight_mean_abs_err"]),
        "gate_tune_auc": float(gate["tune_auc"]),
        "fst_steps_tested": int(fst_steps_tested),
        "fst_steps_certified": int(fst_steps_certified),
        "fst_stop_step": fst_stop_step,
        "ladder_length": int(ladder_length),
    }
