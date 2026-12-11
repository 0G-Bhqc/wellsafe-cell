"""Unit tests for V3.4 Theorem 1A/1C operator repairs, dual-track protocols, and WP1-3 smoke pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from projects.regulon_rank_cp.scripts.run_gate1_pca_hvg import (
    MAX_SCALAR_PARAMS,
    apply_shared_pathway_gate,
    fit_shared_pathway_gate,
)
from projects.regulon_rank_cp.src.operators import (
    disjoint_well_corr_centered_anova,
    disjoint_well_corr_random_effects,
    leave_one_plate_out_basal_delta,
    oracle_ceiling_corr,
    per_perturbation_weighted_crc_select_and_eval,
    same_well_corr_centered_anova,
    same_well_corr_random_effects,
    stabilized_variance_components_v34,
)
from scripts.check_env import check_decoupling, check_json_configs
from scripts.evaluate_gate import evaluate_gate

ROOT = Path(__file__).resolve().parent.parent
_MISSING_CASCADE_V34_G1A = not (ROOT / "outputs" / "cascade_gate1a_v3_4.json").is_file()
_MISSING_V34_BOOTSTRAP_FIGS = not all(
    (ROOT / "outputs" / "figures" / fname).is_file()
    for fname in (
        "fig1_wellsafe_theorem1a_and_mosaic_boundary.pdf",
        "fig1_wellsafe_theorem1a_and_mosaic_boundary.svg",
        "fig2_wellsafe_crc_and_4quadrant_ablation.pdf",
        "fig2_wellsafe_crc_and_4quadrant_ablation.svg",
        "fig3_cascade_pareto_frontier_and_cross_cluster.pdf",
        "fig3_cascade_pareto_frontier_and_cross_cluster.svg",
        "fig4_cascade_ltt_certificates_and_a4_infeasibility.pdf",
        "fig4_cascade_ltt_certificates_and_a4_infeasibility.svg",
    )
)
_MISSING_CASCADE_V34_LORA = not (ROOT / "outputs" / "cascade_gate1b_lora_smoke.json").is_file()
_MISSING_V34_EXTENDED_FIGS = not all(
    (ROOT / "outputs" / "figures" / fname).is_file()
    for fname in (
        "figS1_wellsafe_tahoe_reconciliation_and_gcrc_counterexample.pdf",
        "figS1_wellsafe_tahoe_reconciliation_and_gcrc_counterexample.svg",
        "figS2_cascade_overath_loco_and_assignment_null.pdf",
        "figS2_cascade_overath_loco_and_assignment_null.svg",
    )
)


def test_disjoint_well_corr_bounds_and_algebraic_relation() -> None:
    """Verify 0 <= rho_disjoint <= rho_same <= 1 and exact identity at sigma_u2 == 0, W == 2."""
    smu2, sgam2, su2, se2 = 0.25, 0.10, 0.40, 0.15
    m_lines, w_wells = 8, 4
    rho_same_re = same_well_corr_random_effects(smu2, sgam2, su2, se2, m_lines)
    rho_dis_re = disjoint_well_corr_random_effects(smu2, sgam2, su2, se2, m_lines, w_wells)
    c_oracle = oracle_ceiling_corr(smu2, sgam2, su2, se2)

    assert 0.0 <= rho_dis_re <= rho_same_re <= 1.0
    assert 0.0 <= c_oracle <= 1.0
    assert (rho_same_re - rho_dis_re) > 0.20

    # At W == 2 and sigma_u2 == 0, single-disjoint-well predictor has identical variance to same-well predictor
    rho_same_zero_u = same_well_corr_random_effects(smu2, sgam2, 0.0, se2, m_lines)
    rho_dis_zero_u = disjoint_well_corr_random_effects(smu2, sgam2, 0.0, se2, m_lines, 2)
    assert abs(rho_same_zero_u - rho_dis_zero_u) < 1e-12

    rho_same_an = same_well_corr_centered_anova(smu2, sgam2, su2, se2, m_lines)
    rho_dis_an = disjoint_well_corr_centered_anova(smu2, sgam2, su2, se2, m_lines, w_wells)
    assert 0.0 <= rho_dis_an <= rho_same_an <= 1.0


def test_stabilized_variance_components_v34_unit_interval_and_w2_guard() -> None:
    """Verify Fix 2: W=2 two-point OLS guard and 1/N scaling prevent C_oracle > 1 blowups."""
    rng = np.random.default_rng(123)
    pseudobulk = rng.normal(0.0, 0.25, size=(6, 2, 120))
    n_cells = np.tile(np.array([[150.0, 18.0]]), (6, 1))

    diag = stabilized_variance_components_v34(pseudobulk, n_cells, min_wells_for_ols=5)
    assert diag["ols_stable"] is False
    assert diag["sigma_gamma2_pos"] >= 0.0
    assert diag["sigma_u2_pos"] >= 0.0
    assert diag["sigma_e2_eff"] >= 0.0
    sigma_mu2 = float(np.var(pseudobulk.mean(axis=(0, 1)), ddof=1))
    c_ora = oracle_ceiling_corr(
        sigma_mu2,
        diag["sigma_gamma2_pos"],
        diag["sigma_u2_pos"],
        diag["sigma_e2_eff"],
    )
    assert 0.0 <= c_ora <= 1.0


def test_leave_one_plate_out_basal_delta_eliminates_shared_control_leakage() -> None:
    """Verify Fix 3: leave-one-plate-out basal subtraction avoids shared same-plate control noise."""
    treated = np.array(
        [
            [[1.5, 2.0], [1.6, 2.1], [1.4, 1.9]],
            [[2.5, 3.0], [2.6, 3.1], [2.4, 2.9]],
        ]
    )
    dmso = np.array(
        [
            [[1.0, 1.0], [10.0, 10.0], [1.0, 1.0]],
            [[2.0, 2.0], [20.0, 20.0], [2.0, 2.0]],
        ]
    )
    lopo = leave_one_plate_out_basal_delta(treated, dmso)
    assert np.allclose(lopo[0, 1], np.array([0.6, 1.1]))
    assert np.allclose(lopo[1, 1], np.array([0.6, 1.1]))


def test_per_perturbation_weighted_crc_controls_shift_fdp() -> None:
    """Verify Fix 4: per-perturbation localized envelope-CRC controls FDP under covariate shift."""
    rng = np.random.default_rng(7)
    n_cal, n_te, n_genes = 100, 40, 200
    dcos_cal = rng.uniform(0.05, 0.75, size=n_cal)
    dcos_te = rng.uniform(0.55, 0.85, size=n_te)

    def _gen(dcos: np.ndarray):
        n = len(dcos)
        is_true = rng.uniform(size=(n, n_genes)) < 0.12
        scores = np.where(
            is_true,
            rng.normal(2.2, 0.4, size=(n, n_genes)),
            np.abs(rng.normal(0.0, 0.35 + 0.85 * dcos[:, None], size=(n, n_genes))),
        )
        feats = np.column_stack([dcos, rng.normal(0.0, 0.2, size=n)])
        return scores, is_true, feats

    s_cal, y_cal, x_cal = _gen(dcos_cal)
    s_te, y_te, x_te = _gen(dcos_te)
    res = per_perturbation_weighted_crc_select_and_eval(
        s_cal, y_cal, x_cal, s_te, y_te, x_te, alpha=0.10, min_selected_genes=3
    )
    assert res["mean_per_perturbation_fdp"] <= 0.15
    assert 0.0 <= res["abstention_rate"] <= 1.0
    assert res["median_ess"] > 1.0


def test_shared_pathway_gate_parameter_cap_and_gain() -> None:
    """Verify WP1-3 shared pathway gate enforces <= 30 scalars and recovers positive context scaling."""
    rng = np.random.default_rng(99)
    n_pert, n_genes, k_path = 80, 120, 8
    q, _ = np.linalg.qr(rng.normal(size=(n_genes, k_path)))
    basal = rng.uniform(0.0, 2.0, size=(1, n_genes))
    z = rng.normal(0.0, 1.0, size=(n_pert, k_path))
    pred_a2 = z @ q.T
    true_delta = pred_a2 * (1.0 + 0.75 * np.tanh(basal))

    theta, n_params = fit_shared_pathway_gate(pred_a2, true_delta, basal, q)
    assert 2 + n_params <= MAX_SCALAR_PARAMS
    pred_a3 = apply_shared_pathway_gate(pred_a2, basal, q, theta)
    mse_a2 = float(np.mean((pred_a2 - true_delta) ** 2))
    mse_a3 = float(np.mean((pred_a3 - true_delta) ** 2))
    assert mse_a3 < 0.2 * mse_a2

    q_too_big, _ = np.linalg.qr(rng.normal(size=(n_genes, 15)))
    with pytest.raises(ValueError, match="30-scalar cap"):
        fit_shared_pathway_gate(pred_a2, true_delta, basal, q_too_big)


@pytest.mark.skipif(
    _MISSING_CASCADE_V34_G1A,
    reason="legacy Paper-2 V3.4 artifact outputs/cascade_gate1a_v3_4.json is absent in Paper-1 worktree",
)
def test_evaluate_gate_v34_protocols_and_check_env() -> None:
    """Verify V3.4 protocol files, decoupling scan (including docs/), and automated GO/PIVOT verdicts."""
    assert check_json_configs() == []
    assert check_decoupling() == []

    root = Path(__file__).resolve().parent.parent
    ws_metrics = json.loads((root / "outputs" / "wellsafe_gate0_v3_4.json").read_text(encoding="utf-8"))
    ws_rep = evaluate_gate("wellsafe_cell", "gate_0_v3_4", ws_metrics, protocol_version="3.4")
    assert ws_rep["decision"] == "GO"
    assert ws_rep["passed_count"] == 6

    cas_metrics = json.loads((root / "outputs" / "cascade_gate1a_v3_4.json").read_text(encoding="utf-8"))
    cas_rep = evaluate_gate("cascade_crc", "gate_1a_v3_4", cas_metrics, protocol_version="3.4")
    assert cas_rep["decision"] == "GO"
    assert cas_rep["passed_count"] == 6

    smoke_fail = evaluate_gate(
        "cascade_crc",
        "gate_1b_v3_4_gpu_smoke",
        {"gpu_hours_used": 3.5, "solublempnn_lora_decoy_winrate_gain_min": 0.03},
        protocol_version="3.4",
    )
    assert smoke_fail["decision"] in {"FIX", "PIVOT"}
    smoke_pass = evaluate_gate(
        "cascade_crc",
        "gate_1b_v3_4_gpu_smoke",
        {"gpu_hours_used": 3.5, "solublempnn_lora_decoy_winrate_gain_min": 0.11},
        protocol_version="3.4",
    )
    assert smoke_pass["decision"] == "GO"


@pytest.mark.skipif(
    _MISSING_V34_BOOTSTRAP_FIGS,
    reason="legacy V3.4 bootstrap figures are absent in Paper-1 V6.0 worktree",
)
def test_wp24_bootstrap_and_figures_artifacts_valid() -> None:
    """Verify Work Order 6 (WP1-4/WP2-4) 500x bootstrap JSON and all 8 vector PDF/SVG figure artifacts."""
    root = Path(__file__).resolve().parent.parent
    boot = json.loads((root / "outputs" / "bootstrap_ci_v3_4.json").read_text(encoding="utf-8"))
    assert boot["n_bootstrap"] == 500
    assert boot["wellsafe_cell"]["theorem_1a_splitplot_r2"]["ci_low"] >= 0.99
    phi20 = boot["cascade_crc"]["garcia_pareto_frontier_500x"]["phi_0.20"]
    assert phi20["observed_beta_recall"] == pytest.approx(5.0 / 23.0, rel=1e-6)
    assert len(boot["rendered_figures"]) == 8
    for rel_fig in boot["rendered_figures"]:
        fp = root / rel_fig
        assert fp.is_file() and fp.stat().st_size > 5_000


@pytest.mark.skipif(
    _MISSING_CASCADE_V34_LORA,
    reason="legacy Paper-2 V3.4 artifact outputs/cascade_gate1b_lora_smoke.json is absent in Paper-1 worktree",
)
def test_turnkey_scnet_python_runners_schema_and_gate_eval() -> None:
    """Verify WP1-3 full-schema Gate 1 JSON (GO 5/5) and WP2-3 rank-8 LoRA smoke JSON schema."""
    root = Path(__file__).resolve().parent.parent
    ws_g1 = json.loads((root / "outputs" / "wellsafe_gate1_smoke_full_schema.json").read_text(encoding="utf-8"))
    assert ws_g1["learnable_scalar_params"] <= MAX_SCALAR_PARAMS
    rep_g1 = evaluate_gate("wellsafe_cell", "gate_1", ws_g1, protocol_version="3.4")
    assert rep_g1["decision"] == "GO"
    assert rep_g1["passed_count"] == 5

    lora_sm = json.loads((root / "outputs" / "cascade_gate1b_lora_smoke.json").read_text(encoding="utf-8"))
    assert lora_sm["lora_rank"] == 8
    assert lora_sm["protocol_object_measured"] is False
    assert lora_sm["aligned_lora_pairwise_winrate"] > lora_sm["base_mpnn_pairwise_winrate"]
    assert lora_sm["clipped_hajek_ipw_ess"] > 5.0


@pytest.mark.skipif(
    _MISSING_V34_EXTENDED_FIGS,
    reason="legacy V3.4 extended figures figS1/figS2 are absent in Paper-1 V6.0 worktree",
)
def test_manuscripts_and_extended_figures_complete_and_decoupled() -> None:
    """Verify both target journal manuscripts, unified SI proofs, and Extended Data figures exist and stay platform-agnostic."""
    root = Path(__file__).resolve().parent.parent
    for stem in ("wellsafe_cell_nmi_v3_4", "cascade_crc_ncs_v3_4", "supplementary_proofs_v3_4"):
        for ext, min_bytes in ((".tex", 10_000), (".pdf", 100_000), (".md", 2_000)):
            fp = root / "manuscripts" / f"{stem}{ext}"
            assert fp.is_file(), f"Missing manuscript artifact: {fp}"
            assert fp.stat().st_size >= min_bytes, f"Unexpectedly small manuscript artifact: {fp}"

    for ext_fig in (
        "figS1_wellsafe_tahoe_reconciliation_and_gcrc_counterexample.pdf",
        "figS1_wellsafe_tahoe_reconciliation_and_gcrc_counterexample.svg",
        "figS2_cascade_overath_loco_and_assignment_null.pdf",
        "figS2_cascade_overath_loco_and_assignment_null.svg",
    ):
        fp = root / "outputs" / "figures" / ext_fig
        assert fp.is_file() and fp.stat().st_size > 10_000

    assert (root / "docs" / "19_V3.4_双论文红队审稿防御与投稿就绪核验_20261130.md").is_file()
    assert check_decoupling() == []
