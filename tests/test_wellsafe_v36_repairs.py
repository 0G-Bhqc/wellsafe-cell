"""Deterministic verification suite for WellSafe-Cell V3.6 repairs (PRM + Reviewer #2 [P0-1..P0-5])."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from projects.regulon_rank_cp.src.gate0_stats import sigma_mu2_plugin
from projects.regulon_rank_cp.src.operators import (
    disjoint_well_corr_random_effects,
    envelope_weighted_crc_select,
    fit_univariate_density_ratio_weights,
    oracle_ceiling_corr,
    predict_univariate_density_ratio_weights,
    stabilized_variance_components_v34,
    univariate_weighted_crc_select_and_eval,
    weighted_variance_components,
)
from projects.regulon_rank_cp.src.wellsafe_v36_pipeline import (
    _split_train_to_fit_tune_by_cluster,
    run_v36_ablation_single_panel,
)

ROOT = Path(__file__).resolve().parent.parent


def test_theorem_1a_prm_counterexample_and_tight_upper_bound() -> None:
    """Verify PRM Bug #1 fix: rho_disjoint^RE <= sqrt(sigma_mu2/sigma_Y2) <= C_oracle."""
    smu2, sgam2, su2, se2 = 1.0, 0.0, 1.0, 1.0
    m, w = 2, 3
    rho_dis = disjoint_well_corr_random_effects(smu2, sgam2, su2, se2, m, w)
    c_ora = oracle_ceiling_corr(smu2, sgam2, su2, se2)
    sigma_y2 = smu2 + sgam2 + su2 + se2
    # V3.5 erroneous chain claimed <= sigma_mu2 / sigma_Y2 == C_oracle^2 == 1/3
    assert rho_dis == pytest.approx(1.0 / math.sqrt(6.0), rel=1e-12)
    assert rho_dis > c_ora**2
    assert rho_dis <= math.sqrt(smu2 / sigma_y2) <= c_ora

    rng = np.random.default_rng(2026)
    for _ in range(1000):
        mu2 = float(rng.uniform(0.0, 3.0))
        gam2 = float(rng.uniform(0.0, 3.0))
        u2 = float(rng.uniform(0.0, 3.0))
        e2 = float(rng.uniform(0.05, 3.0))
        ml = int(rng.integers(2, 20))
        wl = int(rng.integers(2, 20))
        r_d = disjoint_well_corr_random_effects(mu2, gam2, u2, e2, ml, wl)
        c_o = oracle_ceiling_corr(mu2, gam2, u2, e2)
        sy2 = mu2 + gam2 + u2 + e2
        assert r_d <= math.sqrt(mu2 / sy2) + 1e-12
        assert math.sqrt(mu2 / sy2) <= c_o + 1e-12


def test_proposition_s2_crossed_splitplot_unbiasedness() -> None:
    """Verify PRM Bug #2 fix: E[V_well] = sigma_u2 + sigma_e2 * mean(h)/M (no sigma_gamma2/M)."""
    rng = np.random.default_rng(42)
    m, w, g = 3, 40, 150
    s_u2, s_g2, s_e2 = 0.8, 2.0, 1.0
    est_u, est_u_stab, est_mu2 = [], [], []
    for _ in range(200):
        n = rng.integers(20, 400, size=(m, w)).astype(np.float64)
        g_eff = rng.normal(0.0, math.sqrt(s_g2), size=(m, 1, g))
        u_eff = rng.normal(0.0, math.sqrt(s_u2), size=(1, w, g))
        e_eff = rng.normal(0.0, 1.0, size=(m, w, g)) * np.sqrt(s_e2 / n)[:, :, None]
        y = g_eff + u_eff + e_eff
        comp = weighted_variance_components(y, n)
        stab = stabilized_variance_components_v34(y, n, min_wells_for_ols=5)
        est_u.append(comp["sigma_u2"])
        est_u_stab.append(stab["sigma_u2_pos"])
        est_mu2.append(sigma_mu2_plugin(y, comp))

    # Old buggy formula had a -sigma_gamma2 / M = -0.667 downward bias on sigma_u2!
    assert abs(float(np.mean(est_u)) - s_u2) < 0.06
    assert abs(float(np.mean(est_u_stab)) - s_u2) < 0.06
    # Old sigma_mu2_plugin under-subtracted (M=3, W=40, sigma_gamma2=2.0 -> 0.65 spurious energy)
    assert float(np.mean(est_mu2)) < 0.12


def test_strict_4way_split_and_zero_cal_leakage() -> None:
    """Verify cluster-disjoint 4-way split and exact invariance of modeling/tuning to cal permutation."""
    t2c = {f"T{i}": i // 3 for i in range(45)}  # 15 clusters of 3
    tr_t = [f"T{i}" for i in range(27)]  # clusters 0..8
    ca_t = [f"T{i}" for i in range(27, 36)]  # clusters 9..11
    te_t = [f"T{i}" for i in range(36, 45)]  # clusters 12..14
    fit_t, tune_t = _split_train_to_fit_tune_by_cluster(tr_t, t2c, ca_t, te_t)
    assert set(fit_t) & set(tune_t) == set()
    assert {t2c[t] for t in fit_t} & {t2c[t] for t in tune_t} == set()

    rng = np.random.default_rng(101)
    n_fit, n_tune, n_cal, n_te, d, g = 80, 35, 30, 30, 12, 100
    b_tgt = np.concatenate([np.zeros(30), rng.uniform(0.5, 3.0, size=g - 30)])
    w_true = rng.normal(0.0, 0.25, size=(d, g))

    def _sim(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 1.0, size=(n, d))
        raw = x @ w_true
        y = np.maximum(-b_tgt[None, :], raw) + rng.normal(0.0, 0.02, size=raw.shape)
        deg = np.abs(raw) > np.quantile(np.abs(raw), 0.90, axis=1, keepdims=True)
        return x, y, deg

    xf, yf, _ = _sim(n_fit)
    xtu, ytu, dtu = _sim(n_tune)
    xc, yc, dc = _sim(n_cal)
    xt, yt, dt = _sim(n_te)

    common = dict(
        panel_name="syn",
        backbone_name="pca_hvg",
        x_fit=xf, y_fit=yf,
        x_tune=xtu, y_tune=ytu, deg_tune=dtu,
        x_te=xt, y_te=yt, deg_te=dt,
        b_tgt=b_tgt,
        tidx_fit=rng.integers(0, g, size=n_fit),
        tidx_tune=rng.integers(0, g, size=n_tune),
        tidx_cal=rng.integers(0, g, size=n_cal),
        tidx_te=rng.integers(0, g, size=n_te),
        dcos_tune=rng.uniform(0.1, 0.5, size=n_tune),
        dcos_cal=rng.uniform(0.1, 0.6, size=n_cal),
        dcos_te=rng.uniform(0.55, 0.9, size=n_te),
        far_mask_te=np.ones(n_te, dtype=bool),
        cluster_ids_te=np.repeat(np.arange(10), 3),
        deg_truth_type="synthetic",
        seed=99,
    )
    res1 = run_v36_ablation_single_panel(x_cal=xc, y_cal=yc, deg_cal=dc, **common)
    # Scramble cal completely
    res2 = run_v36_ablation_single_panel(
        x_cal=rng.normal(10.0, 5.0, size=xc.shape),
        y_cal=rng.normal(-5.0, 3.0, size=yc.shape),
        deg_cal=~dc,
        **common,
    )

    for key in ("b0_ridge_lambda", "a3_pathway_reg"):
        assert res1["hyperparams"][key] == res2["hyperparams"][key]
    assert res1["hyperparams"]["wcrc_cv"] == res2["hyperparams"]["wcrc_cv"]
    for row in ("Mean_Delta", "B0", "A1", "A2", "A3"):
        assert res1["rows"][row]["prediction"]["pooled_pearson"] == pytest.approx(
            res2["rows"][row]["prediction"]["pooled_pearson"], abs=1e-12
        )
        assert res1["rows"][row]["far_shift_eval"]["k"] == res2["rows"][row]["far_shift_eval"]["k"]

    # Check Mean_Delta, cluster CIs, and honest A1 audit fields
    assert "Mean_Delta" in res1["rows"]
    ci_p = res1["rows"]["A1"]["prediction"]["pooled_pearson_ci95"]
    assert len(ci_p) == 2 and ci_p[0] <= res1["rows"]["A1"]["prediction"]["pooled_pearson"] <= ci_p[1]
    assert "B0_minus_Mean_Delta_pooled_pearson_ci95" in res1["paired_ci95"]
    assert "topk_false_deg_reduction_a1_over_b0" in res1["silent_gene_audit"]
    assert "false_down_lt_neg005_b0" in res1["silent_gene_audit"]


def test_univariate_oof_wcrc_exactness_clipping_and_abstention() -> None:
    """Verify Theorem 1C univariate OOF WCRC matches scalar selector, clips >1 weights, and abstains."""
    rng = np.random.default_rng(7)
    n_cal, n_te, g = 40, 15, 60
    s_cal = np.abs(rng.normal(0.0, 1.0, size=(n_cal, g)))
    t_cal = s_cal > 1.8
    s_te = np.abs(rng.normal(0.0, 1.0, size=(n_te, g)))
    t_te = s_te > 1.8

    f_src = np.column_stack([rng.normal(0.0, 0.5, n_cal), rng.normal(0.0, 0.5, n_cal)])
    f_tgt = np.column_stack([rng.normal(1.8, 0.5, n_te), rng.normal(1.2, 0.5, n_te)])
    mod = fit_univariate_density_ratio_weights(f_src, f_tgt, l2_reg=0.5, max_weight=25.0)
    w_cal_raw = predict_univariate_density_ratio_weights(mod, f_src, clip=False)
    w_te_raw = predict_univariate_density_ratio_weights(mod, f_tgt, clip=False)
    assert float(np.max(w_te_raw)) > 2.0

    # Exact n_grid=None parity against envelope_weighted_crc_select
    res_exact = univariate_weighted_crc_select_and_eval(
        s_cal, t_cal, w_cal_raw, s_te, t_te, w_te_raw,
        alpha=0.10, max_weight=5.0, min_selected_genes=3, n_grid=None, return_masks=True,
    )
    assert res_exact["n_clipped_cal"] + res_exact["n_clipped_test"] > 0

    w_cal_clip = np.minimum(w_cal_raw, 5.0)
    w_te_clip = np.minimum(w_te_raw, 5.0)
    for m in range(n_te):
        lam_m = envelope_weighted_crc_select(
            s_cal, t_cal, w_cal_clip, float(w_te_clip[m]), alpha=0.10, min_selected_genes=3
        )
        assert res_exact["lambdas"][m] == pytest.approx(lam_m, abs=1e-12) or (
            math.isinf(lam_m) and math.isinf(res_exact["lambdas"][m])
        )

    # Forced +inf abstention when w_test / (sum(w_cal) + w_test) > alpha
    w_cal_ones = np.ones(10, dtype=np.float64)
    res_abs = univariate_weighted_crc_select_and_eval(
        s_cal[:10], t_cal[:10], w_cal_ones,
        s_te[:2], t_te[:2], np.array([5.0, 5.0]),
        alpha=0.10, max_weight=10.0, min_selected_genes=1, n_grid=None,
    )
    assert res_abs["abstention_rate"] == 1.0
    assert res_abs["total_selected"] == 0


def test_v36_artifacts_integrity_when_present() -> None:
    """Verify V3.6 JSON, CSV tables, vector figures, and compiled PDFs are complete and finite."""
    g1_path = ROOT / ".cache_local" / "wellsafe_gate1_confirmation_v3_6.json"
    if not g1_path.is_file():
        pytest.skip("V3.6 confirmation JSON absent")

    def _assert_finite(obj) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                _assert_finite(v)
        elif isinstance(obj, list):
            for v in obj:
                _assert_finite(v)

    _assert_finite(json.loads(g1_path.read_text(encoding="utf-8")))

    tdir = ROOT / "manuscripts" / "v3_6_wellsafe_tables"
    with (tdir / "table2_gate1_8row_ablation_all_panels.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 120
    with (tdir / "table4_arc_vcc_cell_eval2.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 24

    for fig_stem in (
        "fig1_wellsafe_v3_6_transfer_and_floor",
        "fig2_wellsafe_v3_6_ablation_and_phase_transition",
        "fig3_wellsafe_v3_6_arc_cell_eval2",
    ):
        assert (ROOT / "outputs" / "figures" / f"{fig_stem}.pdf").stat().st_size > 10_000
        assert (ROOT / "outputs" / "figures" / f"{fig_stem}.svg").stat().st_size > 10_000

    assert (ROOT / "manuscripts" / "wellsafe_cell_v3_6.pdf").stat().st_size > 100_000
    assert (ROOT / "manuscripts" / "supplementary_wellsafe_v3_6.pdf").stat().st_size > 100_000
