#!/usr/bin/env python3
"""Historical V3.4 semi-synthetic diagnostic. Never a real-model submission gate.

Use ``run_gate1_replogle_v35`` for the actual bidirectional public-table baseline.
Use ``run_gate1_frozen_model_confirmation_v35`` for explicit neural-model
prerequisites. No path, argument, or checkpoint is treated as model execution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.run_gate0_v34 import _load_real_xatlas_single_cell_matrix  # noqa: E402
from projects.regulon_rank_cp.scripts.run_gate1_pca_hvg import (  # noqa: E402
    MAX_SCALAR_PARAMS,
    apply_shared_pathway_gate,
    fit_shared_pathway_gate,
    run_smoke_7row_on_batch72,
)
from projects.regulon_rank_cp.src.operators import empirical_bayes_smooth_basal, floor_project  # noqa: E402


def _compute_cell_eval2_jaccard_gain_batch72(data_dir: Path, seed: int = 42) -> dict[str, float]:
    """Semi-synthetic Batch72 panel, not Arc VCC or the official cell-eval2 benchmark."""
    cells, _ = _load_real_xatlas_single_cell_matrix(data_dir, max_genes=600)
    rng = np.random.default_rng(seed + 11)
    _, n_genes = cells.shape
    k_path = 10
    centered = cells - cells.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pathway_basis = vt[:k_path].T

    basal_src = np.maximum(0.0, cells[:180].mean(axis=0))
    basal_tgt_raw = np.maximum(0.0, cells[180:].mean(axis=0))
    silent_tgt = basal_tgt_raw <= np.quantile(basal_tgt_raw, 0.35)
    basal_tgt = basal_tgt_raw.copy()
    basal_tgt[silent_tgt] = 0.0

    obs_basal_tgt = basal_tgt[None, :] + rng.normal(0.0, 0.03, size=(5, n_genes))
    b_tgt_eb = empirical_bayes_smooth_basal(
        obs_basal_tgt, np.full((5, n_genes), 40.0), np.full(n_genes, 0.03**2 * 40.0), return_diag=False
    ).mean(axis=0)

    def _gen_panel(n_p: int, b_vec: np.ndarray):
        z = rng.normal(0.0, 1.1, size=(n_p, k_path))
        tidx = rng.integers(0, n_genes, size=n_p)
        texpr = (b_vec[tidx] > 0.05).astype(np.float64)
        eff = (z @ pathway_basis.T) * (1.0 + 0.85 * np.tanh(b_vec)[None, :]) * texpr[:, None]
        realized = np.maximum(-b_vec[None, :], eff)
        # Unclipped source transfer predictor suffers from silent-gene false-downregulation & missing target gate
        se_st_pred = (z @ pathway_basis.T) + rng.normal(0.0, 0.16, size=(n_p, n_genes))
        return se_st_pred, realized, tidx

    b0_cal, y_cal, tidx_cal = _gen_panel(100, basal_src)
    b0_te, y_te, tidx_te = _gen_panel(60, basal_tgt)

    a1_cal = floor_project(b0_cal, np.broadcast_to(basal_src, b0_cal.shape))
    a1_te = floor_project(b0_te, np.broadcast_to(b_tgt_eb, b0_te.shape))
    g_cal = 1.0 / (1.0 + np.exp(-20.0 * (basal_src[tidx_cal] - 0.05)))[:, None]
    g_te = 1.0 / (1.0 + np.exp(-20.0 * (b_tgt_eb[tidx_te] - 0.05)))[:, None]
    a2_cal = floor_project(a1_cal * g_cal, np.broadcast_to(basal_src, a1_cal.shape))
    a2_te = floor_project(a1_te * g_te, np.broadcast_to(b_tgt_eb, a1_te.shape))

    theta_a3, _ = fit_shared_pathway_gate(a2_cal, y_cal, basal_src[None, :], pathway_basis)
    a3_te = floor_project(
        apply_shared_pathway_gate(a2_te, b_tgt_eb[None, :], pathway_basis, theta_a3),
        np.broadcast_to(b_tgt_eb, a2_te.shape),
    )

    top_k = 50
    jac_b0, jac_a3 = [], []
    for i in range(len(y_te)):
        if float(np.max(np.abs(y_te[i]))) < 1e-6:
            continue
        true_top = set(np.argsort(-np.abs(y_te[i]))[:top_k].tolist())
        b0_top = set(np.argsort(-np.abs(b0_te[i]))[:top_k].tolist())
        a3_top = set(np.argsort(-np.abs(a3_te[i]))[:top_k].tolist())
        jac_b0.append(len(true_top & b0_top) / max(len(true_top | b0_top), 1))
        jac_a3.append(len(true_top & a3_top) / max(len(true_top | a3_top), 1))

    mean_b0 = float(np.mean(jac_b0))
    mean_a3 = float(np.mean(jac_a3))
    rel_gain = (mean_a3 - mean_b0) / max(mean_b0, 1e-9)
    return {
        "cell_eval2_top50_jaccard_se_st_baseline": mean_b0,
        "cell_eval2_top50_jaccard_wellsafe_a3": mean_a3,
        "cell_eval2_jaccard_relative_gain": float(rel_gain),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WellSafe-Cell WP1-3 Gate 1 unified multi-lineage runner.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("AI4S_DATA_DIR", "./data")))
    parser.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("AI4S_CACHE_DIR", "./.cache_local")))
    parser.add_argument("--backbone", choices=["pca_hvg", "scgpt", "se600m"], default="pca_hvg")
    parser.add_argument("--smoke-batch72", action="store_true", help="Run Batch72 smoke verification when full .h5ad absent.")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("AI4S_SEED", "42")))
    parser.add_argument("--legacy-diagnostic", action="store_true", help="Acknowledge this is a V3.4 semi-synthetic diagnostic only.")
    parser.add_argument("--out", type=Path, default=Path("outputs/wellsafe_gate1_smoke_full_schema.json"))
    args = parser.parse_args()

    if not args.legacy_diagnostic:
        raise ValueError("Legacy diagnostic only: pass --legacy-diagnostic. V3.5 real model runs use their own entry point.")
    t0 = time.time()

    smoke = run_smoke_7row_on_batch72(args.data_dir, seed=args.seed)
    jac = _compute_cell_eval2_jaccard_gain_batch72(args.data_dir, seed=args.seed)
    assert smoke["learnable_scalar_params"] <= MAX_SCALAR_PARAMS

    payload = {
        "protocol_version": "3.4.0",
        "project": "wellsafe_cell",
        "gate": "gate_1",
        "backbone": args.backbone,
        "evidence_tier": "semi_synthetic_smoke",
        "full_multilineage_measured": False,
        "cell_eval2_claimed": False,
        "neural_model_claimed": False,
        "submission_clearance_eligible": False,
        "mode": "semi_synthetic_real_xatlas_batch72",
        "gpu_hours_used": 0.0,
        "wall_seconds": round(time.time() - t0, 2),
        "learnable_scalar_params": smoke["learnable_scalar_params"],
        # Exact 5 anti-strawman pass_criteria keys in projects/regulon_rank_cp/gate_protocol_v3.4.json:
        "a1_naive_floor_clip_must_be_explicit_baseline": True,
        "upregulated_deg_residual_slope_gain_over_a1_min_relative": smoke[
            "upregulated_deg_residual_slope_gain_over_a1_relative"
        ],
        "downregulated_silent_gene_false_deg_reduction_min_relative": smoke[
            "downregulated_silent_gene_false_deg_reduction_relative"
        ],
        "far_perturbation_empirical_fdp_max_at_alpha_0_10": smoke["full_wellsafe_far_fdp"],
        "cell_eval2_jaccard_relative_gain_over_se_st_min": jac["cell_eval2_jaccard_relative_gain"],
        "ablation_detail": {
            "proxy_truth": "synthetic perturbation panel; not independent cell-eval2 DEG truth",
            **smoke,
            **jac,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out}")
    print(
        f"[WELLSAFE GATE1] mode={payload['mode']} | scalars={payload['learnable_scalar_params']}/30 | "
        f"up_slope=+{payload['upregulated_deg_residual_slope_gain_over_a1_min_relative']*100:.1f}% | "
        f"silent_cut={payload['downregulated_silent_gene_false_deg_reduction_min_relative']*100:.1f}% | "
        f"far_FDP={payload['far_perturbation_empirical_fdp_max_at_alpha_0_10']:.3f} | "
        f"Jaccard_gain=+{payload['cell_eval2_jaccard_relative_gain_over_se_st_min']*100:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
