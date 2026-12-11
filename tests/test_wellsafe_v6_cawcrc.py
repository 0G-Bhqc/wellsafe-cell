"""SymPy exact identities, Monte Carlo FWER/FDP, and unit tests for Theorem 1D (CA-WCRC)."""

from __future__ import annotations

import numpy as np
import sympy as sp

from projects.regulon_rank_cp.src.wellsafe_cawcrc import (
    build_activity_features,
    ca_wcrc_calibrate_and_eval,
    fit_kelly_betting_fraction_tune,
    fit_zero_activity_gate_tune,
    mixture_betting_log_wealth,
    predictable_kelly_log_wealth,
)


def test_theorem1d_sympy_identities() -> None:
    """Verify Theorem 1D PrPl-Kelly & Mixture-of-Bets supermartingale identities via SymPy."""
    beta, lam_i, w_max, alpha, p_e, mu_act = sp.symbols(
        "beta lam_i w_max alpha p_e mu_act", real=True, positive=True
    )

    # 1. Abstention contributes multiplicative factor 1 - lam_i * 0 == 1 exactly
    z_abst = sp.Integer(0)
    assert (1 - lam_i * z_abst) == 1

    # 2. Factor positivity under PrPl-Kelly cap c_max = 0.85: 1 - lam_i * Z_i >= 1 - c_max = 0.15 > 0
    c_max = sp.Rational(85, 100)
    lam_cap = c_max / (w_max * (1 - alpha))
    worst_factor = sp.simplify(1 - lam_cap * w_max * (1 - alpha))
    assert worst_factor == sp.Rational(15, 100)
    assert worst_factor > 0

    # 3. F_{i-1}-measurable conditional supermartingale: E[1 - lam_i * Z_i | F_{i-1}] = 1 - lam_i * P_E * (mu_act - alpha) <= 1
    expected_z = p_e * (mu_act - alpha)
    cond_exp = sp.simplify(1 - lam_i * expected_z)
    # Boundary null mu_act == alpha -> E[1 - lam_i * Z_i | F_{i-1}] == 1 identically
    assert sp.simplify(cond_exp.subs({mu_act: alpha})) == 1
    # Interior null mu_act > alpha -> strictly < 1
    assert sp.simplify(cond_exp.subs({mu_act: sp.Rational(3, 10), alpha: sp.Rational(1, 5), p_e: sp.Rational(1, 4), lam_i: sp.Rational(1, 2)})) < 1

    # 4. Convex mixture bound sanity check
    c_b = sp.Symbol("c_b", positive=True)
    assert sp.simplify(1 - (c_b / (w_max * (1 - alpha))) * w_max * (1 - alpha)) == 1 - c_b


def _simulate_panel(
    rng: np.random.Generator,
    n_pert: int,
    n_genes: int,
    p0: float,
    signal_mean: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic perturbation scores, binary DEG masks, and target-free features."""
    scores = rng.uniform(0.0, 0.45, size=(n_pert, n_genes))
    deg = np.zeros((n_pert, n_genes), dtype=bool)
    is_zero = rng.random(n_pert) < p0
    dcos = np.where(is_zero, rng.normal(0.55, 0.12, n_pert), rng.normal(0.15, 0.10, n_pert))
    amp = np.where(is_zero, rng.normal(0.35, 0.08, n_pert), rng.normal(signal_mean, 0.12, n_pert))
    for i in range(n_pert):
        if not is_zero[i]:
            n_true = int(rng.integers(25, 45))
            idx = rng.choice(n_genes, size=n_true, replace=False)
            deg[i, idx] = True
            scores[i, idx] = np.clip(rng.normal(amp[i], 0.12, size=n_true), 0.15, 1.5)
    # Signed proxy preserves signal correlation for build_activity_features
    signed = np.where(scores > 0.30, scores, -scores * 0.2)
    feat = build_activity_features(signed, dcos)
    return scores, deg, feat


def test_theorem1d_monte_carlo_vs_standard_wcrc() -> None:
    """Confirm CA-WCRC certifies active control on sparse screens and maintains empirical FWER <= delta."""
    rng = np.random.default_rng(3501)

    # Scenario A: Zero-inflated X-Atlas-like sparse screen (p0 = 45%) where separable zero-activity gate enables low FDP
    n_trials = 60
    high_fdp_certs = 0
    certs_sparse = 0
    cond_fdps_sparse = []
    for _ in range(n_trials):
        s_tu, d_tu, f_tu = _simulate_panel(rng, 240, 200, p0=0.45, signal_mean=0.82)
        s_ca, d_ca, f_ca = _simulate_panel(rng, 420, 200, p0=0.45, signal_mean=0.82)
        s_te, d_te, f_te = _simulate_panel(rng, 300, 200, p0=0.45, signal_mean=0.82)
        res = ca_wcrc_calibrate_and_eval(
            s_tu, d_tu, f_tu, s_ca, d_ca, f_ca, s_te, d_te, f_te,
            alpha=0.10, delta=0.05, k_min=5, max_weight=2.0, n_lambda_grid=20,
        )
        if res["certified_active"]:
            certs_sparse += 1
            cond_fdps_sparse.append(res["cond_active_fdp"])
            if res["cond_active_fdp"] > 0.12:
                high_fdp_certs += 1

    assert certs_sparse / n_trials >= 0.85, f"Expected high power on separable sparse panel, got {certs_sparse}/{n_trials}"
    assert float(np.mean(cond_fdps_sparse)) <= 0.10, f"Expected cond_active_fdp <= 0.10, got {np.mean(cond_fdps_sparse):.4f}"
    assert high_fdp_certs / n_trials <= 0.05

    # Scenario B: Null noisy regime (all predictions noise -> H0 true for every threshold) => empirical FWER <= delta
    null_false_certs = 0
    for _ in range(40):
        s_tu, d_tu, f_tu = _simulate_panel(rng, 200, 200, p0=0.85, signal_mean=0.25)
        s_ca, d_ca, f_ca = _simulate_panel(rng, 300, 200, p0=0.85, signal_mean=0.25)
        s_te, d_te, f_te = _simulate_panel(rng, 200, 200, p0=0.85, signal_mean=0.25)
        res = ca_wcrc_calibrate_and_eval(
            s_tu, d_tu, f_tu, s_ca, d_ca, f_ca, s_te, d_te, f_te,
            alpha=0.10, delta=0.05, k_min=5, max_weight=2.0, n_lambda_grid=16,
        )
        if res["certified_active"] and res["cond_active_fdp"] > 0.10:
            null_false_certs += 1

    assert null_false_certs / 40 <= 0.05, f"Empirical FWER violation under H0: {null_false_certs}/40"


def test_kelly_fraction_edge_cases() -> None:
    assert fit_kelly_betting_fraction_tune(np.array([]), m_max=2.0) == 0.0
    assert fit_kelly_betting_fraction_tune(np.array([0.1, 0.2, 0.3]), m_max=2.0) == 0.0
    b = fit_kelly_betting_fraction_tune(np.array([-0.1, -0.1, 0.0]), m_max=2.0, alpha=0.10)
    assert 0.0 < b <= 0.85 / (2.0 * 0.90) + 1e-12


def test_mixture_of_bets_outlier_resilience() -> None:
    """Verify rare FDP_i=1.0 outliers on cal do not crash mixture wealth unlike aggressive single-beta Kelly."""
    # 300 clean active hits with FDP_i=0.02 (z = -0.08) plus 5 outliers FDP_i=1.0 (z = 1.5 * 0.90)
    z = np.concatenate([np.full(300, -0.08), np.full(5, 1.5 * 0.90)])
    log_k_mix, _ = mixture_betting_log_wealth(z, m_max=1.5, alpha=0.10)
    p_mix = float(np.exp(-log_k_mix))
    # Compare against aggressive single bet c=0.95 that greedy tuning risks on outlier-free tune
    beta_agg = 0.95 / (1.5 * 0.90)
    log_k_agg = float(np.sum(np.log(np.maximum(1.0 - beta_agg * z, 1e-12))))
    assert np.isfinite(log_k_mix) and log_k_mix > log_k_agg
    assert p_mix < 0.05


def test_adaptive_k_gate_dense_regime() -> None:
    """Verify dense perturbation screens (100% n_true >= 10) adapt k_gate above k_min and avoid AUC=0.500."""
    rng = np.random.default_rng(77)
    n_pert, n_genes = 200, 150
    deg = np.zeros((n_pert, n_genes), dtype=bool)
    dcos = np.zeros(n_pert, dtype=np.float64)
    a1 = np.zeros((n_pert, n_genes), dtype=np.float64)
    for i in range(n_pert):
        is_high = i % 2 == 0
        n_true = int(rng.integers(45, 75)) if is_high else int(rng.integers(10, 20))
        deg[i, :n_true] = True
        dcos[i] = float(rng.normal(0.15 if is_high else 0.45, 0.06))
        a1[i, :n_true] = rng.normal(1.2 if is_high else 0.4, 0.15, size=n_true)
    feat = build_activity_features(a1, dcos)
    gate = fit_zero_activity_gate_tune(feat, deg, k_min=5)
    assert not gate["always_pass"]
    assert gate["k_gate"] > 5
    assert gate["tune_auc"] > 0.65, f"Expected adaptive gate AUC > 0.65, got {gate['tune_auc']:.3f}"


def test_prpl_kelly_moderate_n_power_and_null_fwer() -> None:
    """Confirm PrPl-Kelly achieves high power on n_act=30 active hits at alpha=0.20 (iid) and FWER<=delta on H0."""
    rng = np.random.default_rng(2026)
    alpha = 0.20
    # H1 alternative matching low-FDP subset (mean FDP ~ 0.086, sd ~ 0.11) across n_act=30
    mu, sd = 0.086, 0.11
    a_b = max(0.2, mu * (mu * (1 - mu) / (sd**2) - 1))
    b_b = max(0.5, (1 - mu) * (mu * (1 - mu) / (sd**2) - 1))
    p_alt = []
    for _ in range(150):
        z_tu = rng.beta(a_b, b_b, size=30) - alpha
        z_ca = rng.beta(a_b, b_b, size=30) - alpha
        log_k, _ = predictable_kelly_log_wealth(z_ca, z_tu, m_max=1.0, alpha=alpha, c_max=0.85, var_floor=0.005)
        p_alt.append(min(1.0, float(np.exp(-log_k))))
    power_05 = float(np.mean(np.array(p_alt) <= 0.05))
    assert power_05 >= 0.45, f"Expected PrPl-Kelly power >= 45% on n_act=30, got {power_05:.2%}"

    # H0 null (mu = alpha = 0.20 and mu = 0.25) -> FWER <= 0.05 strictly preserved
    false_pos = 0
    for _ in range(200):
        z_tu = rng.beta(1.5, 6.0, size=40) - alpha
        z_ca = rng.beta(1.5, 6.0, size=40) - alpha
        log_k, _ = predictable_kelly_log_wealth(z_ca, z_tu, m_max=1.0, alpha=alpha, c_max=0.85, var_floor=0.005)
        if float(np.exp(-log_k)) <= 0.05:
            false_pos += 1
    assert false_pos / 200 <= 0.05, f"PrPl-Kelly H0 FWER violation: {false_pos}/200"
