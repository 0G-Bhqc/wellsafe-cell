"""Phase D unit tests for Paper 1 (WellSafe-Cell V3.5 confirmation pipeline)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from projects.regulon_rank_cp.src.operators import per_perturbation_weighted_crc_select_and_eval
from projects.regulon_rank_cp.src.wellsafe_v35_pipeline import (
    MAX_SCALAR_PARAMS,
    _build_de_pred_frame,
    _evaluate_cell_eval2_row,
    _silent_gene_false_down_stats,
    per_perturbation_weighted_crc_grid_eval,
    run_7row_ablation_single_panel,
    verify_and_load_provenance,
)

ROOT = Path(__file__).resolve().parent.parent


def test_grid_wcrc_matches_exact_operators_wcrc() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_te, g = 30, 12, 80
    s_cal = np.abs(rng.normal(0.0, 1.0, size=(n_cal, g)))
    t_cal = s_cal > 1.7
    f_cal = rng.uniform(0.0, 1.0, size=(n_cal, 2))
    s_te = np.abs(rng.normal(0.0, 1.0, size=(n_te, g)))
    t_te = s_te > 1.7
    f_te = rng.uniform(0.4, 1.2, size=(n_te, 2))

    exact = per_perturbation_weighted_crc_select_and_eval(
        s_cal, t_cal, f_cal, s_te, t_te, f_te, alpha=0.10, max_weight=10.0, min_selected_genes=3
    )
    fast = per_perturbation_weighted_crc_grid_eval(
        s_cal, t_cal, f_cal, s_te, t_te, f_te, alpha=0.10, bandwidth_mult=0.55, max_weight=10.0, min_selected_genes=3, n_grid=1024
    )
    assert abs(fast["mean_per_perturbation_fdp"] - exact["mean_per_perturbation_fdp"]) <= 0.02
    assert abs(fast["pooled_fdp"] - exact["pooled_fdp"]) <= 0.02
    assert fast["abstention_rate"] == pytest.approx(exact["abstention_rate"], abs=0.1)


def test_7row_ablation_scalar_budget_and_silent_gene_reduction() -> None:
    rng = np.random.default_rng(7)
    n_fit, n_cal, n_te, d, g = 90, 40, 30, 16, 120
    b_tgt = np.concatenate([np.zeros(40), rng.uniform(0.5, 3.0, size=g - 40)])
    z_fit = rng.normal(0.0, 1.0, size=(n_fit, d))
    z_cal = rng.normal(0.0, 1.0, size=(n_cal, d))
    z_te = rng.normal(0.0, 1.0, size=(n_te, d))
    w_true = rng.normal(0.0, 0.25, size=(d, g))

    def _sim_y(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = z @ w_true
        y = np.maximum(-b_tgt[None, :], raw) + rng.normal(0.0, 0.02, size=raw.shape)
        deg = np.abs(raw) > np.quantile(np.abs(raw), 0.90, axis=1, keepdims=True)
        return y, deg

    y_fit, _ = _sim_y(z_fit)
    y_cal, deg_cal = _sim_y(z_cal)
    y_te, deg_te = _sim_y(z_te)

    tidx_fit = rng.integers(0, g, size=n_fit)
    tidx_cal = rng.integers(0, g, size=n_cal)
    tidx_te = rng.integers(0, g, size=n_te)

    res = run_7row_ablation_single_panel(
        panel_name="unit_synthetic",
        backbone_name="pca_hvg",
        x_fit=z_fit,
        y_fit=y_fit,
        x_cal=z_cal,
        y_cal=y_cal,
        deg_cal=deg_cal,
        x_te=z_te,
        y_te=y_te,
        deg_te=deg_te,
        b_tgt=b_tgt,
        tidx_fit=tidx_fit,
        tidx_cal=tidx_cal,
        tidx_te=tidx_te,
        dcos_cal=rng.uniform(0.1, 0.6, size=n_cal),
        dcos_te=rng.uniform(0.55, 0.9, size=n_te),
        far_mask_te=np.ones(n_te, dtype=bool),
        deg_truth_type="synthetic_unit_test",
        seed=7,
    )
    assert res["learnable_scalar_params"] <= MAX_SCALAR_PARAMS
    assert list(res["rows"].keys()) == [
        "B0",
        "A1",
        "A2",
        "A3",
        "A4_unweighted_ltt",
        "A5_gcrc",
        "Full_WellSafe_Cell",
    ]
    assert res["silent_gene_audit"]["false_down_b0"] > 0
    assert res["silent_gene_audit"]["false_down_a1"] == 0
    assert res["silent_gene_audit"]["false_down_a3"] == 0
    assert res["silent_gene_audit"]["reduction_a3_over_b0"] == 1.0


def test_silent_gene_audit_returns_none_when_b0_has_zero_violations() -> None:
    b_tgt = np.array([0.01, 0.02, 1.5], dtype=np.float64)
    zeros = np.zeros((3, 3), dtype=np.float64)
    no_viol = _silent_gene_false_down_stats(zeros, zeros, zeros, zeros, b_tgt)
    assert no_viol["false_down_b0"] == 0
    assert no_viol["reduction_a1_over_b0"] is None
    assert no_viol["reduction_a3_over_b0"] is None

    pred_b0 = np.array([[-0.02, 0.0, 0.0], [0.0, -0.03, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    with_viol = _silent_gene_false_down_stats(pred_b0, zeros, zeros, zeros, b_tgt)
    assert with_viol["false_down_b0"] == 2
    assert with_viol["false_down_a3"] == 0
    assert with_viol["reduction_a1_over_b0"] == 1.0
    assert with_viol["reduction_a3_over_b0"] == 1.0


def test_cell_eval2_de_pred_builder_and_real_val_parquet() -> None:
    val_pq = ROOT / "data/raw/arc_vcc/de/competition_val.parquet"
    ce_src = ROOT / ".cache_local/wellsafe_official/cell-eval2/src"
    if not val_pq.is_file() or not ce_src.is_dir():
        pytest.skip("Arc VCC competition_val.parquet or cell-eval2 absent locally")

    de_real = pl.read_parquet(val_pq)
    targets = sorted(de_real["target"].unique().to_list())
    genes = sorted(de_real["feature"].unique().to_list())[:500]
    b_ctrl = np.full(len(genes), 0.5, dtype=np.float64)
    rng = np.random.default_rng(11)
    pred_delta = rng.normal(0.0, 0.1, size=(len(targets), len(genes)))
    sel_mask = np.abs(pred_delta) > 0.18
    de_pred = _build_de_pred_frame(pred_delta, sel_mask, b_ctrl, targets, genes)

    assert de_pred.height == len(targets) * len(genes)
    assert int((de_pred["p_adj"] < 0.05).sum()) == int(sel_mask.sum())
    assert np.isfinite(de_pred["log2_fold_change"].to_numpy()).all()

    metrics = _evaluate_cell_eval2_row(de_pred, de_real, ce_src)
    assert metrics["n_perturbations"] == 44
    assert metrics["targets_resolved"] == 44
    assert 0.0 <= metrics["de_wilcoxon_sig_jaccard"] <= 1.0


def test_provenance_rejects_local_slurm_job_in_npz(tmp_path: Path) -> None:
    emb_dir = ROOT / ".cache_local/wellsafe_v35_embeddings"
    manifest_path = ROOT / "data_manifests/wellsafe_v35_split_manifest.json"
    official_root = ROOT / ".cache_local/wellsafe_official"
    if not emb_dir.is_dir() or not manifest_path.is_file():
        pytest.skip("Phase C2 embeddings absent")

    bad_dir = tmp_path / "bad_emb"
    bad_dir.mkdir()
    for p in emb_dir.glob("*.json"):
        shutil.copy2(p, bad_dir / p.name)
    for p in emb_dir.glob("*.npz"):
        if p.name == "scgpt_arc_vcc.npz":
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata_json"].item()))
                meta["slurm_job_id"] = "local"
                np.savez(
                    bad_dir / p.name,
                    embedding=z["embedding"],
                    rows=z["rows"],
                    metadata_json=np.asarray(json.dumps(meta), dtype=str),
                )
        else:
            shutil.copy2(p, bad_dir / p.name)

    with pytest.raises(ValueError, match="non-cluster slurm_job_id"):
        verify_and_load_provenance(ROOT, bad_dir, manifest_path, official_root)
