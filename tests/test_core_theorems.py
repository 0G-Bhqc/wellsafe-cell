"""Deterministic unit tests for V3.2 core theorems, hygiene guards, and gate evaluator."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from projects.regulon_rank_cp.src.hygiene import (
    assert_well_disjoint,
    filter_tahoe_samples,
    strip_cls_marker,
)
from projects.regulon_rank_cp.src.operators import (
    clip_weights_with_ess,
    empirical_bayes_smooth_basal,
    envelope_weighted_crc_select,
    fit_pooled_basal_prior,
    floor_project,
    is_super_ceiling_centered_anova,
    is_super_ceiling_random_effects,
    make_semi_synthetic_dmso_oracle,
    oracle_ceiling_corr,
    right_continuous_fdp_envelope,
    same_well_corr_centered_anova,
    same_well_corr_random_effects,
    weighted_variance_components,
)
from projects.topo_expr_rc.src.hygiene import (
    assert_group_disjoint,
    filter_garcia_pdb_unseen,
)
from projects.topo_expr_rc.src.operators import (
    clipped_hajek_ipw,
    cluster_beta_binomial_fixed_seq_ltt,
    equal_coverage_global_threshold,
    estimate_cluster_icc,
    estimate_cluster_icc_upper,
    exact_binomial_fixed_seq_ltt,
    length_normalized_pairwise_win_rate,
    min_support_for_binomial_ltt,
    min_support_for_bb_ltt,
    serial_log_cascade_grad,
    serial_log_cascade_score,
    staged_conditional_survival_loglik,
    staged_conditional_survival_prob,
)
from scripts.evaluate_gate import evaluate_gate


def test_theorem_1a_super_ceiling_and_zero_effect() -> None:
    # When sigma_u^2 > sigma_gamma^2 and M is large, same-well mean strictly exceeds C_oracle
    c_ora = oracle_ceiling_corr(sigma_mu2=1.0, sigma_gamma2=0.5, sigma_u2=1.2, sigma_e2=0.4)
    c_sw_re = same_well_corr_random_effects(1.0, 0.5, 1.2, 0.4, num_cell_lines=50)
    c_sw_an = same_well_corr_centered_anova(1.0, 0.5, 1.2, 0.4, num_cell_lines=50)
    assert c_sw_re > c_ora
    assert c_sw_an > c_ora
    assert is_super_ceiling_random_effects(1.0, 0.5, 1.2, 0.4, num_cell_lines=50)
    assert is_super_ceiling_centered_anova(1.0, 0.5, 1.2, 0.4, num_cell_lines=50)

    # When sigma_u^2 < sigma_gamma^2, same-well stays below oracle
    assert not is_super_ceiling_random_effects(1.0, 2.0, 0.3, 0.4, num_cell_lines=50)
    assert not is_super_ceiling_centered_anova(1.0, 2.0, 0.3, 0.4, num_cell_lines=50)

    # Zero true drug signal (sigma_mu2 = sigma_gamma2 = 0) still yields positive spurious correlation
    assert oracle_ceiling_corr(0.0, 0.0, 1.0, 0.5) == 0.0
    assert same_well_corr_random_effects(0.0, 0.0, 1.0, 0.5, num_cell_lines=10) > 0.5


def test_theorem_1b_floor_projection_contraction() -> None:
    rng = np.random.default_rng(42)
    basal = rng.uniform(0.0, 3.0, size=200)
    basal[:20] = 0.0  # Silent genes
    true_delta = np.maximum(-basal, rng.normal(-0.5, 1.0, size=200))
    raw_pred = true_delta + rng.normal(0.0, 0.8, size=200)
    raw_pred[:20] = -1.5  # False downregulation on silent genes

    projected = floor_project(raw_pred, basal)
    assert np.all(projected >= -basal)
    # Silent genes (b == 0) have zero false downregulation
    assert np.all(projected[:20] == 0.0)
    # Strict L2 error contraction
    err_raw = float(np.sum((raw_pred - true_delta) ** 2))
    err_proj = float(np.sum((projected - true_delta) ** 2))
    assert err_proj < err_raw


def test_theorem_1c_envelope_weighted_crc_boundaries_and_ties() -> None:
    import time
    from projects.regulon_rank_cp.src.operators import _sample_fdp_strict_open

    # 1) Far OOD test point with w(x) / W_n(x) > alpha triggers exact +inf abstention
    cal_scores = np.array([[0.9, 0.8, 0.2], [0.9, 0.7, 0.1]])
    cal_truth = np.array([[True, True, False], [True, False, False]])
    lam_ood = envelope_weighted_crc_select(
        cal_scores,
        cal_truth,
        cal_weights=np.array([1.0, 1.0]),
        test_weight=5.0,  # 5 / 7 > 0.10
        alpha=0.10,
    )
    assert np.isposinf(lam_ood)

    # 2) All-true calibration fold allows -inf selection when alpha allows test B(-inf)=1
    all_true = np.ones((20, 4), dtype=bool)
    scores_same = np.array([[0.9, 0.8, 0.7, 0.6]] * 20)
    lam_all = envelope_weighted_crc_select(
        scores_same,
        all_true,
        cal_weights=np.ones(20),
        test_weight=1.0,
        alpha=0.10,  # 1 / 21 <= 0.10
    )
    assert np.isneginf(lam_all)

    # 3) Right-continuous envelope monotonically non-increasing in lambda
    grid = np.array([-np.inf, 0.1, 0.7, 0.8, 0.9, np.inf])
    env = right_continuous_fdp_envelope(cal_scores[1], cal_truth[1], grid)
    assert np.all(np.diff(env) <= 1e-12)
    assert env[-1] == 0.0

    # 4) Exact equivalence with brute-force on tie-heavy multi-well scores
    rng = np.random.default_rng(123)
    tie_scores = rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], size=(12, 25))
    tie_truth = rng.uniform(size=(12, 25)) < (tie_scores * 0.85)
    weights = rng.uniform(0.5, 2.0, size=12)
    lam_vec = envelope_weighted_crc_select(tie_scores, tie_truth, weights, test_weight=1.0, alpha=0.25)

    # Brute-force reference
    cands = np.concatenate([np.array([-np.inf]), np.unique(tie_scores), np.array([np.inf])])
    w_tot = float(np.sum(weights) + 1.0)
    brute_risk = np.zeros_like(cands)
    for i in range(tie_scores.shape[0]):
        fdps = np.array([_sample_fdp_strict_open(tie_scores[i], tie_truth[i], float(c)) for c in cands])
        env_i = np.maximum.accumulate(fdps[::-1])[::-1]
        brute_risk += weights[i] * env_i
    brute_risk += np.where(np.isposinf(cands), 0.0, 1.0)
    lam_brute = float(cands[np.flatnonzero(brute_risk <= 0.25 * w_tot + 1e-12)[0]])
    assert lam_vec == lam_brute

    # 5) Speed check on larger calibration fold (n=100, G=1000) < 1.0s
    big_scores = rng.normal(size=(100, 1000))
    big_truth = big_scores > 1.0
    t0 = time.perf_counter()
    _ = envelope_weighted_crc_select(big_scores, big_truth, np.ones(100), test_weight=1.0, alpha=0.10)
    assert (time.perf_counter() - t0) < 1.0


def test_wellsafe_hygiene_guards() -> None:
    g, e = strip_cls_marker([0, 101, 102], [-2.0, 3.1, 0.0])
    assert list(g) == [101, 102]
    assert list(e) == [3.1, 0.0]

    with pytest.raises(ValueError):
        strip_cls_marker([101, 102], [3.1, 0.0])  # Missing CLS marker

    meta = pd.DataFrame({"sample": ["smp_1", "smp_2"], "plate": ["plate1", "plate13"]})
    cleaned = filter_tahoe_samples(meta)
    assert list(cleaned["sample"]) == ["smp_1"]

    with pytest.raises(AssertionError):
        assert_well_disjoint(["smp_1"], ["smp_2"], ["smp_1"])


def test_theorem_2a_serial_log_cascade_vs_linear() -> None:
    balanced_hit = np.array([1.5, 1.5])
    heavy_tail_decoy = np.array([10.0, -5.0])  # High pLDDT but failed solubility/monomer

    # Linear sum gives decoy 5.0 > hit 3.0 (wrong!)
    assert np.sum(heavy_tail_decoy) > np.sum(balanced_hit)
    # Serial log-cascade strictly ranks balanced_hit above decoy
    assert serial_log_cascade_score(balanced_hit) > serial_log_cascade_score(heavy_tail_decoy)

    # Self-gating failure-rate gradient: near 0 on saturated stage, near 1 on failing stage
    grad = serial_log_cascade_grad(heavy_tail_decoy)
    assert grad[0] < 1e-4
    assert grad[1] > 0.99


def test_theorem_2b_exact_binomial_fixed_seq_ltt_and_hygiene() -> None:
    rng = np.random.default_rng(7)
    n_cal = 250
    grid = np.array([0.9, 0.8, 0.7, 0.6, 0.5])  # Strictest to loosest
    # Construct explicit selection masks (M_j varies by threshold) and conditional false-pos
    cal_sel = np.zeros((n_cal, len(grid)), dtype=int)
    cal_fp = np.zeros((n_cal, len(grid)), dtype=int)
    # Safe at 0.9, 0.8, 0.7 (conditional FDR = 0.02); unsafe at 0.6, 0.5 (conditional FDR = 0.35)
    sel_probs = np.array([0.30, 0.45, 0.60, 0.75, 0.90])
    cond_fdr = np.array([0.02, 0.02, 0.02, 0.35, 0.45])
    for j in range(len(grid)):
        sel = rng.uniform(size=n_cal) < sel_probs[j]
        fp = sel & (rng.uniform(size=n_cal) < cond_fdr[j])
        cal_sel[:, j] = sel.astype(int)
        cal_fp[:, j] = fp.astype(int)

    chosen = exact_binomial_fixed_seq_ltt(cal_sel, cal_fp, grid, alpha=0.10, delta=0.05)
    assert chosen is not None
    assert chosen >= 0.7  # Must stop before unsafe 0.6 threshold

    # Regression test for selective-FDR denominator bug:
    # 15% participation (150/1000 selected) with 50% selective FDR (75/150 false positives).
    # Marginal FPR is 0.075 < alpha=0.10, but selective FDR is 0.50 >> 0.10 -> MUST BE REJECTED!
    reg_sel = np.zeros((1000, 1), dtype=int)
    reg_fp = np.zeros((1000, 1), dtype=int)
    reg_sel[:150, 0] = 1
    reg_fp[:75, 0] = 1
    assert exact_binomial_fixed_seq_ltt(reg_sel, reg_fp, np.array([0.85]), alpha=0.10, delta=0.05) is None

    # Zero selected samples (M_j == 0) -> p_j = 1.0 -> cannot reject H_0
    zero_sel = np.zeros((50, 1), dtype=int)
    zero_fp = np.zeros((50, 1), dtype=int)
    assert exact_binomial_fixed_seq_ltt(zero_sel, zero_fp, np.array([0.99]), alpha=0.10, delta=0.05) is None

    # Equal-coverage threshold helper
    thr = equal_coverage_global_threshold(np.linspace(0.0, 1.0, 101), participation=0.15)
    assert abs(thr - 0.85) < 1e-9

    # Garcia 570 PDB-unseen hygiene guard
    df = pd.DataFrame({"id": range(614), "in_pdb_nmr": [True] * 44 + [False] * 570})
    clean = filter_garcia_pdb_unseen(df)
    assert len(clean) == 570

    with pytest.raises(AssertionError):
        assert_group_disjoint(["study_a"], ["study_b"], ["study_b"])


def test_evaluate_gate_go_fix_pivot() -> None:
    ws_pass = evaluate_gate(
        "wellsafe_cell",
        "gate_1",
        {
            "gpu_hours_used": 40.0,
            "a1_naive_floor_clip_must_be_explicit_baseline": True,
            "upregulated_deg_residual_slope_gain_over_a1_min_relative": 0.31,
            "downregulated_silent_gene_false_deg_reduction_min_relative": 0.95,
            "far_perturbation_empirical_fdp_max_at_alpha_0_10": 0.09,
            "cell_eval2_jaccard_relative_gain_over_se_st_min": 0.42,
        },
    )
    assert ws_pass["decision"] == "GO"

    ws_fix = evaluate_gate(
        "wellsafe_cell",
        "gate_1",
        {
            "gpu_hours_used": 40.0,
            "a1_naive_floor_clip_must_be_explicit_baseline": True,
            "upregulated_deg_residual_slope_gain_over_a1_min_relative": 0.18,  # Single miss -> FIX
            "downregulated_silent_gene_false_deg_reduction_min_relative": 0.95,
            "far_perturbation_empirical_fdp_max_at_alpha_0_10": 0.09,
            "cell_eval2_jaccard_relative_gain_over_se_st_min": 0.42,
        },
    )
    assert ws_fix["decision"] == "FIX"

    cc_pass = evaluate_gate(
        "cascade_crc",
        "gate_0",
        {
            "gpu_hours_used": 2.0,
            "garcia_clean_rows": 570,
            "delta_cal_p_value": 0.001,
            "unlabeled_quantile_match_degrades": True,
        },
    )
    assert cc_pass["decision"] == "GO"


def test_v33_p0_cascade_closures() -> None:
    # [P0-1] Minimal binomial support m_min(0.10, 0.05) == 29
    assert min_support_for_binomial_ltt(0.10, 0.05) == 29

    # Cold-start trap: M_1 = 5 < 29 -> unanchored returns None, pre-anchored recovers 0.70!
    n_cal = 100
    grid = np.array([0.90, 0.80, 0.70, 0.60])
    cal_sel = np.zeros((n_cal, len(grid)), dtype=int)
    cal_fp = np.zeros((n_cal, len(grid)), dtype=int)
    cal_sel[:5, 0] = 1        # M_1 = 5 (< 29), 0 false positives
    cal_sel[:20, 1] = 1       # M_2 = 20 (< 29), 0 false positives
    cal_sel[:40, 2] = 1       # M_3 = 40 (>= 29), 0 false positives -> valid!
    cal_sel[:80, 3] = 1       # M_4 = 80, 30 false positives -> unsafe!
    cal_fp[:30, 3] = 1

    assert exact_binomial_fixed_seq_ltt(cal_sel, cal_fp, grid, alpha=0.10, delta=0.05, pre_anchor_min_support=False) is None
    assert exact_binomial_fixed_seq_ltt(cal_sel, cal_fp, grid, alpha=0.10, delta=0.05, pre_anchor_min_support=True) == 0.70

    # Cluster Beta-Binomial LTT: rho_icc=0.0 matches exact binomial; rho_icc=0.25 is stricter
    clusters = np.repeat(np.arange(10), 10)
    lam_rho0 = cluster_beta_binomial_fixed_seq_ltt(
        cal_sel, cal_fp, clusters, grid, alpha=0.10, delta=0.05, rho_icc=0.0
    )
    assert lam_rho0 == 0.70

    # With 1 false positive out of 40 at delta=0.10 (m_min=22 -> M_1=5, M_2=20 skipped),
    # binomial rejects at 0.70 (p=0.0805 <= 0.10), while rho=0.25 overdispersion blocks it!
    fp_border = cal_fp.copy()
    fp_border[:1, 2] = 1
    assert cluster_beta_binomial_fixed_seq_ltt(cal_sel, fp_border, clusters, grid, alpha=0.10, delta=0.10, rho_icc=0.0) == 0.70
    assert cluster_beta_binomial_fixed_seq_ltt(cal_sel, fp_border, clusters, grid, alpha=0.10, delta=0.10, rho_icc=0.25) is None

    # Beta-Binomial cold-start support grows explosively with rho (cluster abstention)
    assert min_support_for_bb_ltt(0.10, 0.05, 0.0) == 29
    assert min_support_for_bb_ltt(0.10, 0.05, 0.05) == 68
    assert min_support_for_bb_ltt(0.10, 0.05, 0.25) > min_support_for_bb_ltt(0.10, 0.05, 0.05)
    assert min_support_for_bb_ltt(0.10, 0.05, 0.25) > 10_000
    with pytest.raises(ValueError):
        min_support_for_bb_ltt(0.10, 0.05, 1.0)
    # Clean calibration, M_4 = 80: feasible at rho = 0.05 (m_min = 68), abstains at rho = 0.25
    cal_clean = cal_sel.copy()
    cal_clean[:, 3] = 0
    cal_clean[:80, 3] = 1
    fp_clean = np.zeros_like(cal_fp)
    assert cluster_beta_binomial_fixed_seq_ltt(cal_clean, fp_clean, clusters, grid, alpha=0.10, delta=0.05, rho_icc=0.05) == 0.60
    assert cluster_beta_binomial_fixed_seq_ltt(cal_clean, fp_clean, clusters, grid, alpha=0.10, delta=0.05, rho_icc=0.25) is None

    # Label-peeking path (rho_icc=None) is rejected
    with pytest.raises(ValueError):
        cluster_beta_binomial_fixed_seq_ltt(cal_sel, cal_fp, clusters, grid, alpha=0.10, delta=0.05, rho_icc=None)

    # ICC estimator detects positive intra-cluster correlation; upper bound is conservative
    sel_icc = np.ones(40, dtype=bool)
    cl_icc = np.repeat(["team_a", "team_b", "team_c", "team_d"], 10)
    fp_icc = np.array([1] * 10 + [1] * 10 + [0] * 10 + [0] * 10, dtype=bool)
    icc_point = estimate_cluster_icc(cl_icc, sel_icc, fp_icc)
    assert icc_point > 0.8
    icc_pt2, icc_upper = estimate_cluster_icc_upper(cl_icc, sel_icc, fp_icc, n_boot=200, seed=7)
    assert icc_pt2 == pytest.approx(icc_point)
    assert icc_point <= icc_upper <= 0.99

    # [P0-2] Length-normalized pairwise win-rate & clipped Hajek IPW ESS recovery
    win_rate = length_normalized_pairwise_win_rate(
        pos_loglik=np.array([-80.0, -70.0]),
        pos_lengths=np.array([100.0, 100.0]),
        neg_loglik=np.array([-90.0, -60.0]),
        neg_lengths=np.array([80.0, 50.0]),  # -1.125 and -1.20 per residue (< -0.80, -0.70)
    )
    assert win_rate == 1.0

    est, ess = clipped_hajek_ipw(
        outcomes=np.array([1.0, 0.0, 0.0, 0.0]),
        propensity_weights=np.array([1000.0, 1.0, 1.0, 1.0]),
        max_weight=5.0,
    )
    assert abs(est - 5.0 / 8.0) < 1e-9
    assert ess > 2.2  # Unclipped ESS would be ~1.006


def test_v33_p0_wellsafe_closures() -> None:
    from projects.regulon_rank_cp.src.operators import _sample_fdp_strict_open

    # [P0-3] Top-k_min guard unlocks a Top-1 false-positive envelope lock-in
    # Well has top score 0.99 as a false positive, followed by 5 true DEGs (0.95..0.91)
    scores = np.array([[0.99, 0.95, 0.94, 0.93, 0.92, 0.91, 0.10, 0.05]])
    truth = np.array([[False, True, True, True, True, True, False, False]])
    # Without guard (min_selected_genes=1), L_1(lam) == 1.0 for all lam < 0.99 -> collapses to empty selection (lam=0.99)
    lam_unguarded = envelope_weighted_crc_select(
        scores, truth, cal_weights=np.array([1.0]), test_weight=0.05, alpha=0.25, min_selected_genes=1
    )
    assert abs(lam_unguarded - 0.99) < 1e-9
    assert int(np.sum(scores[0] > lam_unguarded)) == 0

    # With min_selected_genes=5, thresholds selecting <5 genes abstain, so L_1 drops to 1/5=0.20 <= 0.25!
    lam_guarded = envelope_weighted_crc_select(
        scores, truth, cal_weights=np.array([1.0]), test_weight=0.05, alpha=0.25, min_selected_genes=5
    )
    assert abs(lam_guarded - 0.10) < 1e-9  # Selects {0.99..0.91}: 6 genes, 1 FP -> FDP = 1/6 = 0.1667
    assert int(np.sum(scores[0] > lam_guarded)) == 6

    # Guarded envelope matches brute-force guarded FDP
    grid = np.array([-np.inf, 0.05, 0.10, 0.91, 0.95, 0.99, np.inf])
    env_vec = right_continuous_fdp_envelope(scores[0], truth[0], grid, min_selected_genes=5)
    brute = np.array([_sample_fdp_strict_open(scores[0], truth[0], float(c), min_selected_genes=5) for c in grid])
    env_brute = np.maximum.accumulate(brute[::-1])[::-1]
    assert np.allclose(env_vec, env_brute)

    # Weight clipping + ESS
    clipped, ess = clip_weights_with_ess(np.array([100.0, 1.0, 1.0, 1.0]), max_weight=4.0)
    assert np.max(clipped) == 4.0
    assert ess > 2.5

    # Semi-synthetic DMSO oracle preserves non-negativity & floor truncation
    rng = np.random.default_rng(11)
    dmso = rng.uniform(0.0, 2.0, size=(40, 20))
    dmso[:, :4] = 0.0  # Silent genes
    ctrl_pb, pert_pb, mask, realized = make_semi_synthetic_dmso_oracle(dmso, effect_size=1.5, n_true_degs=6, seed=42)
    assert ctrl_pb.shape == (20,)
    assert pert_pb.shape == (20,)
    assert int(np.sum(mask)) == 6
    assert np.all(pert_pb >= 0.0)
    assert np.all(realized[~mask] == 0.0)


def test_v33_p1_2_staged_censored_loglik() -> None:
    from scipy.special import expit

    v = np.array([[1.5, 1.5], [10.0, -5.0], [0.0, 2.0], [-3.0, 0.5]])
    p = expit(v)

    # Chain-rule survival probability equals exp(serial log-cascade score), no independence needed
    assert np.allclose(staged_conditional_survival_prob(p), np.exp(serial_log_cascade_score(v)))

    # Survivors (outcome_stage == M + 1) recover the plain log-cascade score exactly
    surv = staged_conditional_survival_loglik(p, np.full(len(v), 3))
    assert np.allclose(surv, serial_log_cascade_score(v))

    # First-failure censoring: k = 1 -> log(1 - p_1); k = 2 -> log p_1 + log(1 - p_2)
    ll = staged_conditional_survival_loglik(p, np.array([2, 1, 3, 2]))
    assert np.isclose(ll[0], np.log(p[0, 0]) + np.log1p(-p[0, 1]))
    assert np.isclose(ll[1], np.log1p(-p[1, 0]))
    assert np.isclose(ll[2], np.log(p[2, 0]) + np.log(p[2, 1]))
    assert np.isclose(ll[3], np.log(p[3, 0]) + np.log1p(-p[3, 1]))
    assert np.all(ll <= 0.0)

    with pytest.raises(ValueError):
        staged_conditional_survival_loglik(p, np.array([0, 1, 3, 2]))
    with pytest.raises(ValueError):
        staged_conditional_survival_loglik(p, np.array([2, 1, 3, 4]))


def test_v33_p1_1_empirical_bayes_basal_smoothing() -> None:
    rng = np.random.default_rng(3)
    n_lines, n_genes = 80, 6
    b_true = np.maximum(rng.normal(np.linspace(0.5, 2.0, n_genes), 0.5, size=(n_lines, n_genes)), 0.0)
    n_cells = np.geomspace(5.0, 640.0, n_lines)
    sigma2 = np.full(n_genes, 0.8)
    b_hat = b_true + rng.normal(0.0, np.sqrt(sigma2[None, :] / n_cells[:, None]))

    mu_hat, tau2_hat, obs_var = fit_pooled_basal_prior(b_hat, n_cells, sigma2)
    assert mu_hat.shape == (n_genes,)
    assert np.all(tau2_hat >= 0.0)
    assert np.allclose(tau2_hat, tau2_hat[0])  # pooled tau^2 (O(1) hyperparameters)
    assert np.allclose(obs_var, sigma2[None, :] / n_cells[:, None])
    _, tau2_gene, _ = fit_pooled_basal_prior(b_hat, n_cells, sigma2, pooled_prior_var=False)
    assert tau2_gene.shape == (n_genes,)

    b_post, diag = empirical_bayes_smooth_basal(b_hat, n_cells, sigma2)
    assert np.all(b_post >= 0.0)
    assert np.all((diag["kappa"] >= 0.0) & (diag["kappa"] <= 1.0))
    # Shrinkage strictly reduces total MSE against the truth
    assert float(np.mean((b_post - b_true) ** 2)) < float(np.mean((b_hat - b_true) ** 2))

    # Zero prior variance -> pure prior mean; zero observation noise -> identity (nonneg disabled)
    b_prior_only, _ = empirical_bayes_smooth_basal(b_hat, n_cells, sigma2, prior_mean=1.0, prior_var=0.0)
    assert np.allclose(b_prior_only, 1.0)
    b_identity, _ = empirical_bayes_smooth_basal(
        b_hat, n_cells, np.zeros(n_genes), prior_mean=1.0, prior_var=2.0, nonneg=False
    )
    assert np.allclose(b_identity, b_hat)


def test_v33_p2_1_weighted_variance_components() -> None:
    rng = np.random.default_rng(5)
    n_lines, n_wells, n_genes = 8, 60, 200
    s_u2, s_g2, s_e2 = 1.0, 0.5, 1.2
    est: list[list[float]] = []
    for _ in range(10):
        n = np.round(rng.integers(20, 600, size=(n_lines, n_wells)), -1).astype(float)
        u = rng.normal(0.0, math.sqrt(s_u2), size=(1, n_wells, n_genes))
        g = rng.normal(0.0, math.sqrt(s_g2), size=(n_lines, 1, n_genes))
        e = rng.normal(0.0, 1.0, size=(n_lines, n_wells, n_genes)) * np.sqrt(s_e2 / n)[:, :, None]
        out = weighted_variance_components(u + g + e, n)
        est.append([out["sigma_u2"], out["sigma_gamma2"], out["sigma_e2"]])
    mean_est = np.mean(est, axis=0)
    assert abs(mean_est[0] - s_u2) < 0.15
    assert abs(mean_est[1] - s_g2) < 0.08
    assert abs(mean_est[2] - s_e2) < 0.12

    # A2.5: one cell line per well leaves sigma_u^2 unidentifiable
    with pytest.raises(ValueError):
        weighted_variance_components(np.zeros((1, 4, 3)), np.ones((1, 4)))

    # Constant N: the e/gamma split is unidentified and flagged, not silently fabricated
    const_n = np.full((6, 10), 50.0)
    y = rng.normal(size=(6, 10, 30))
    out_const = weighted_variance_components(y, const_n)
    assert out_const["weight_identifiable"] is False
    assert np.isnan(out_const["sigma_e2"])


def test_ingest_stage_encoding_without_data_files() -> None:
    from projects.topo_expr_rc.src.ingest import (
        bits_to_binders_stage_outcome,
        garcia_stage_outcome,
    )

    garcia = pd.DataFrame(
        {
            "Expressed": [True, True, True, True, False, True, True, np.nan],
            "Soluble": [True, True, True, False, np.nan, True, np.nan, np.nan],
            "Monomeric": [True, True, False, np.nan, np.nan, np.nan, np.nan, np.nan],
            "CD": [True, False, np.nan, np.nan, np.nan, False, True, np.nan],
        }
    )
    # 5=full survival; 4=fail at CD; 3=fail at Monomeric; 2=fail at Soluble;
    # 1=fail at Expressed; -1=missing/ambiguous prefix.
    assert garcia_stage_outcome(garcia).tolist() == [5, 4, 3, 2, 1, -1, -1, -1]

    b2b = pd.DataFrame(
        {
            "leah_12k_twist_dna_detected": [True, True, True, False, False],
            "leah_12k_detected": [True, True, False, False, False],
            "fourclass": ["Up", "Down", "Not Sig", "Not Recovered", "Not Recovered"],
        }
    )
    # 3=enriched Up; 2=recovered but not Up; 1=not recovered (including designs
    # that were DNA-detected but never recovered).  The recovery boundary is
    # leah_12k_detected, not the upstream twist DNA-detection flag.
    assert bits_to_binders_stage_outcome(b2b).tolist() == [3, 2, 1, 1, 1]


def test_mgnify_main_discovery_uses_glob(tmp_path) -> None:
    from projects.topo_expr_rc.src.ingest import mgnify_main_path

    mgnify = tmp_path / "raw" / "mgnify"
    mgnify.mkdir(parents=True)
    (mgnify / "mgnify_training_index.csv").write_text("name,split\nx,train\n", encoding="utf-8")
    main = mgnify / "megascale_stability_v1.csv"
    main.write_text("aa_seq,deltaG\nMKV,1.0\n", encoding="utf-8")
    assert mgnify_main_path(tmp_path) == main

    (mgnify / "another_main.csv").write_text("aa_seq,deltaG\nMKV,1.0\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        mgnify_main_path(tmp_path)
