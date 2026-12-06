"""Deterministic unit tests for WellSafe-Cell Stage 2 multi-architecture evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from projects.regulon_rank_cp.src.wellsafe_stage2_eval import evaluate_model_predictions_v36


def _make_synthetic_panel(seed: int = 123, inject_negative_violations: bool = False):
    rng = np.random.default_rng(seed)
    n_fit, n_tune, n_cal, n_te, g = 60, 24, 28, 24, 120
    b_tgt = np.concatenate([np.zeros(40), rng.uniform(0.5, 3.0, size=g - 40)])
    mu_true = rng.normal(0.0, 0.05, size=(1, g))

    def _draw_y(n: int) -> tuple[np.ndarray, np.ndarray]:
        raw = mu_true + rng.normal(0.0, 0.15, size=(n, g))
        y = np.maximum(-b_tgt[None, :], raw)
        deg = np.abs(y) > np.quantile(np.abs(y), 0.90, axis=1, keepdims=True)
        return y, deg

    y_fit, _ = _draw_y(n_fit)
    y_tune, deg_tune = _draw_y(n_tune)
    y_cal, deg_cal = _draw_y(n_cal)
    y_te, deg_te = _draw_y(n_te)

    pred_tune = 0.6 * y_tune + rng.normal(0.0, 0.03, size=y_tune.shape)
    pred_cal = 0.6 * y_cal + rng.normal(0.0, 0.03, size=y_cal.shape)
    pred_te = 0.6 * y_te + rng.normal(0.0, 0.03, size=y_te.shape)

    if inject_negative_violations:
        # Force severe unphysical negative predictions (< -0.05) on silent genes (b_tgt == 0)
        pred_tune[:, :15] = -0.35
        pred_cal[:, :15] = -0.35
        pred_te[:, :15] = -0.35

    return {
        "y_fit": y_fit,
        "y_tune": y_tune,
        "deg_tune": deg_tune,
        "y_cal": y_cal,
        "deg_cal": deg_cal,
        "y_te": y_te,
        "deg_te": deg_te,
        "pred_tune": pred_tune,
        "pred_cal": pred_cal,
        "pred_te": pred_te,
        "b_tgt": b_tgt,
        "dcos_tune": rng.uniform(0.1, 0.5, size=n_tune),
        "dcos_cal": rng.uniform(0.1, 0.6, size=n_cal),
        "dcos_te": rng.uniform(0.55, 0.9, size=n_te),
        "far_mask_te": np.ones(n_te, dtype=bool),
        "cluster_ids_te": np.repeat(np.arange(8), 3),
    }


def test_stage2_zero_cal_leakage_invariance() -> None:
    d = _make_synthetic_panel(seed=77)
    common = dict(
        panel_name="syn_panel",
        model_name="syn_model",
        arch_family="synthetic",
        y_fit=d["y_fit"],
        y_tune=d["y_tune"],
        deg_tune=d["deg_tune"],
        y_te=d["y_te"],
        deg_te=d["deg_te"],
        pred_tune=d["pred_tune"],
        pred_te=d["pred_te"],
        b_tgt=d["b_tgt"],
        dcos_tune=d["dcos_tune"],
        dcos_cal=d["dcos_cal"],
        dcos_te=d["dcos_te"],
        far_mask_te=d["far_mask_te"],
        cluster_ids_te=d["cluster_ids_te"],
        deg_truth_type="synthetic",
        seed=3501,
        n_boot=200,
    )
    res1 = evaluate_model_predictions_v36(
        y_cal=d["y_cal"], deg_cal=d["deg_cal"], pred_cal=d["pred_cal"], **common
    )

    rng = np.random.default_rng(999)
    res2 = evaluate_model_predictions_v36(
        y_cal=rng.normal(-5.0, 2.0, size=d["y_cal"].shape),
        deg_cal=~d["deg_cal"],
        pred_cal=rng.normal(3.0, 4.0, size=d["pred_cal"].shape),
        **common,
    )

    assert res1["wcrc_cv"] == res2["wcrc_cv"]
    for row in ("Mean_Delta", "Raw", "A1_Floor"):
        assert res1["rows"][row]["prediction"]["pooled_pearson"] == pytest.approx(
            res2["rows"][row]["prediction"]["pooled_pearson"], abs=1e-12
        )
        assert res1["rows"][row]["far_shift_eval"]["k"] == res2["rows"][row]["far_shift_eval"]["k"]


def test_stage2_theorem_1b_physical_support_and_l2_contraction() -> None:
    d = _make_synthetic_panel(seed=88, inject_negative_violations=True)
    res = evaluate_model_predictions_v36(
        panel_name="syn_neg",
        model_name="unconstrained_mlp",
        arch_family="mlp",
        **d,
        deg_truth_type="synthetic",
        seed=3501,
        n_boot=200,
    )
    audit = res["silent_gene_audit"]
    assert audit["false_down_raw"] > 0
    assert audit["false_down_lt_neg005_raw"] > 0
    assert audit["false_down_a1"] == 0
    assert audit["false_down_lt_neg005_a1"] == 0
    assert audit["all_support_violations_a1"] == 0
    assert audit["reduction_a1_over_raw"] == pytest.approx(1.0, abs=1e-12)
    assert audit["l2_squared_contraction_mean"] > 0.0
    assert res["rows"]["A1_Floor"]["prediction"]["rmse"] < res["rows"]["Raw"]["prediction"]["rmse"]
    assert 0.0 <= res["rows"]["Full_WCRC"]["far_shift_eval"]["abstention_rate"] <= 1.0
    assert len(res["paired_ci95"]["A1_Floor_minus_Raw_rmse_ci95"]) == 2
