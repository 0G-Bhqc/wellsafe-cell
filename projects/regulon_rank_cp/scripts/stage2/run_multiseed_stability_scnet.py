#!/usr/bin/env python3
"""V5 Multi-Seed Stability (seeds 3502, 3503 on fixed split_seed=3501) + Arc V3.6 baseline NPZ export."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.stage2.common_stage2 import (
    fit_predict_b0_tune,
    load_all_panels_stage2,
)
from projects.regulon_rank_cp.scripts.stage2.run_cpa_and_state_pb_scnet import (
    fit_predict_cpa_esm2_tune,
    fit_predict_state_pb_tune,
)
from projects.regulon_rank_cp.scripts.stage2.run_nonlinear_heads_scnet import (
    fit_predict_residual_mlp_tune,
)
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import evaluate_model_predictions_v36


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compact_record(res: dict[str, Any], hp: dict[str, Any]) -> dict[str, Any]:
    raw_pred = res["rows"]["Raw"]["prediction"]
    a1_pred = res["rows"]["A1_Floor"]["prediction"]
    sil = res["silent_gene_audit"]
    wcrc_far = res["rows"]["Full_WCRC"]["far_shift_eval"]
    return {
        "raw_pooled_pearson": float(raw_pred["pooled_pearson"]),
        "raw_pooled_pearson_ci95": [float(x) for x in raw_pred["pooled_pearson_ci95"]],
        "a1_pooled_pearson": float(a1_pred["pooled_pearson"]),
        "raw_rmse": float(raw_pred["rmse"]),
        "all_support_violations_raw": int(sil["all_support_violations_raw"]),
        "all_support_violations_a1": int(sil["all_support_violations_a1"]),
        "false_down_raw": int(sil["false_down_raw"]),
        "false_down_a1": int(sil["false_down_a1"]),
        "l2_squared_contraction_mean": float(sil["l2_squared_contraction_mean"]),
        "wcrc_far_mean_fdp": float(wcrc_far["mean_per_perturbation_fdp"]),
        "wcrc_far_pooled_fdp": float(wcrc_far["pooled_fdp"]),
        "wcrc_far_abstention_rate": float(wcrc_far["abstention_rate"]),
        "hyperparams": hp,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--embeddings-dir", type=Path, required=True)
    p.add_argument("--official-root", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--arc-raw-dir", type=Path, required=True)
    p.add_argument("--aux-meta", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--split-seed", type=int, default=3501)
    p.add_argument("--model-seeds", type=int, nargs="+", default=[3502, 3503])
    args = p.parse_args()

    t0 = time.monotonic()
    _set_seed(args.split_seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[V5-MultiSeed] device={device} split_seed={args.split_seed} model_seeds={args.model_seeds}",
        flush=True,
    )

    # Load panels ONCE using frozen split_seed=3501 so 4-way splits stay identical across seeds.
    panels = load_all_panels_stage2(
        inputs_dir=args.inputs_dir,
        embeddings_dir=args.embeddings_dir,
        official_root=args.official_root,
        split_manifest_path=args.split_manifest,
        arc_raw_dir=args.arc_raw_dir,
        aux_meta_path=args.aux_meta,
        seed=args.split_seed,
    )

    # 1. Export Arc VCC H1 deterministic baseline predictions (Mean-Delta & Linear B0 heads)
    arc_pan = panels["arc_vcc_h1_val"]
    mu_arc = arc_pan["y_fit"].mean(axis=0, keepdims=True)
    arc_base_preds: dict[str, np.ndarray] = {
        "mean_delta__tune": np.broadcast_to(mu_arc, arc_pan["y_tune"].shape).astype(np.float32),
        "mean_delta__cal": np.broadcast_to(mu_arc, arc_pan["y_cal"].shape).astype(np.float32),
        "mean_delta__val": np.broadcast_to(mu_arc, arc_pan["y_te"].shape).astype(np.float32),
    }
    b0_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for p_name, pan in panels.items():
        for bb_name in ("pca_hvg", "scgpt", "se600m"):
            xf, xtu, xca, xte = pan["backbones"][bb_name]
            b0 = fit_predict_b0_tune(
                xf, pan["y_fit"], xtu, pan["y_tune"], xca, xte, seed=args.split_seed
            )
            if bb_name in ("scgpt", "se600m"):
                b0_cache[(p_name, bb_name)] = b0
            if p_name == "arc_vcc_h1_val":
                m_key = f"linear_{bb_name}"
                arc_base_preds[f"{m_key}__tune"] = b0["tune"].astype(np.float32)
                arc_base_preds[f"{m_key}__cal"] = b0["cal"].astype(np.float32)
                arc_base_preds[f"{m_key}__val"] = b0["test"].astype(np.float32)

    base_npz = args.out_dir / "arc_val_preds_v5_baselines.npz"
    np.savez_compressed(base_npz, **arc_base_preds)
    print(f"[V5-MultiSeed] Saved Arc baseline predictions: {base_npz}", flush=True)

    # 2. Multi-seed neural stability across all 5 panels for residual MLPs, CPA+ESM2, State-PB
    model_keys = ("residual_mlp_scgpt", "residual_mlp_se600m", "cpa_esm2", "state_pseudobulk")
    results: dict[str, dict[str, dict[str, Any]]] = {
        p_name: {m_key: {} for m_key in model_keys} for p_name in panels
    }
    arc_ms_preds: dict[str, np.ndarray] = {}

    for m_seed in args.model_seeds:
        print(f"[V5-MultiSeed] === Running model_seed={m_seed} ===", flush=True)
        for p_name, pan in panels.items():
            # A. Residual MLPs atop frozen linear B0
            for bb_name in ("scgpt", "se600m"):
                m_key = f"residual_mlp_{bb_name}"
                xf, xtu, xca, xte = pan["backbones"][bb_name]
                b0 = b0_cache[(p_name, bb_name)]
                mlp = fit_predict_residual_mlp_tune(
                    xf,
                    pan["y_fit"],
                    xtu,
                    pan["y_tune"],
                    xca,
                    xte,
                    base_fit=b0["oof_fit"],
                    base_tune=b0["tune"],
                    base_cal=b0["cal"],
                    base_te=b0["test"],
                    device=device,
                    seed=m_seed,
                )
                res_mlp = evaluate_model_predictions_v36(
                    panel_name=p_name,
                    model_name=m_key,
                    arch_family="residual_mlp",
                    y_fit=pan["y_fit"],
                    y_tune=pan["y_tune"],
                    deg_tune=pan["deg_tune"],
                    y_cal=pan["y_cal"],
                    deg_cal=pan["deg_cal"],
                    y_te=pan["y_te"],
                    deg_te=pan["deg_te"],
                    pred_tune=mlp["tune"],
                    pred_cal=mlp["cal"],
                    pred_te=mlp["test"],
                    b_tgt=pan["b_tgt"],
                    dcos_tune=pan["dcos_tune"],
                    dcos_cal=pan["dcos_cal"],
                    dcos_te=pan["dcos_te"],
                    far_mask_te=pan["far_mask_te"],
                    cluster_ids_te=pan["cluster_ids_te"],
                    deg_truth_type=pan["deg_truth_type"],
                    se600m_b0_te=pan["se600m_b0_te"],
                    seed=args.split_seed,
                )
                rec = _compact_record(res_mlp, mlp["hp"])
                results[p_name][m_key][str(m_seed)] = rec
                if p_name == "arc_vcc_h1_val":
                    arc_ms_preds[f"{m_key}__seed{m_seed}__tune"] = mlp["tune"].astype(np.float16)
                    arc_ms_preds[f"{m_key}__seed{m_seed}__cal"] = mlp["cal"].astype(np.float16)
                    arc_ms_preds[f"{m_key}__seed{m_seed}__val"] = mlp["test"].astype(np.float16)
                print(
                    f"  [seed={m_seed}] {p_name} | {m_key}: raw_r={rec['raw_pooled_pearson']:.4f} "
                    f"viol={rec['false_down_raw']} wcrc_abs={rec['wcrc_far_abstention_rate']:.3f}",
                    flush=True,
                )

            # B. CPA+ESM2
            cpa = fit_predict_cpa_esm2_tune(pan, device=device, seed=m_seed)
            res_cpa = evaluate_model_predictions_v36(
                panel_name=p_name,
                model_name="cpa_esm2",
                arch_family="cpa_adversarial_ae",
                y_fit=pan["y_fit"],
                y_tune=pan["y_tune"],
                deg_tune=pan["deg_tune"],
                y_cal=pan["y_cal"],
                deg_cal=pan["deg_cal"],
                y_te=pan["y_te"],
                deg_te=pan["deg_te"],
                pred_tune=cpa["tune"],
                pred_cal=cpa["cal"],
                pred_te=cpa["test"],
                b_tgt=pan["b_tgt"],
                dcos_tune=pan["dcos_tune"],
                dcos_cal=pan["dcos_cal"],
                dcos_te=pan["dcos_te"],
                far_mask_te=pan["far_mask_te"],
                cluster_ids_te=pan["cluster_ids_te"],
                deg_truth_type=pan["deg_truth_type"],
                se600m_b0_te=pan["se600m_b0_te"],
                seed=args.split_seed,
            )
            rec_cpa = _compact_record(res_cpa, cpa["hp"])
            results[p_name]["cpa_esm2"][str(m_seed)] = rec_cpa
            if p_name == "arc_vcc_h1_val":
                arc_ms_preds[f"cpa_esm2__seed{m_seed}__tune"] = cpa["tune"].astype(np.float16)
                arc_ms_preds[f"cpa_esm2__seed{m_seed}__cal"] = cpa["cal"].astype(np.float16)
                arc_ms_preds[f"cpa_esm2__seed{m_seed}__val"] = cpa["test"].astype(np.float16)

            # C. State-PB
            spb = fit_predict_state_pb_tune(pan, device=device, seed=m_seed)
            res_spb = evaluate_model_predictions_v36(
                panel_name=p_name,
                model_name="state_pseudobulk",
                arch_family="state_set_transformer",
                y_fit=pan["y_fit"],
                y_tune=pan["y_tune"],
                deg_tune=pan["deg_tune"],
                y_cal=pan["y_cal"],
                deg_cal=pan["deg_cal"],
                y_te=pan["y_te"],
                deg_te=pan["deg_te"],
                pred_tune=spb["tune"],
                pred_cal=spb["cal"],
                pred_te=spb["test"],
                b_tgt=pan["b_tgt"],
                dcos_tune=pan["dcos_tune"],
                dcos_cal=pan["dcos_cal"],
                dcos_te=pan["dcos_te"],
                far_mask_te=pan["far_mask_te"],
                cluster_ids_te=pan["cluster_ids_te"],
                deg_truth_type=pan["deg_truth_type"],
                se600m_b0_te=pan["se600m_b0_te"],
                seed=args.split_seed,
            )
            rec_spb = _compact_record(res_spb, spb["hp"])
            results[p_name]["state_pseudobulk"][str(m_seed)] = rec_spb
            if p_name == "arc_vcc_h1_val":
                arc_ms_preds[f"state_pseudobulk__seed{m_seed}__tune"] = spb["tune"].astype(np.float16)
                arc_ms_preds[f"state_pseudobulk__seed{m_seed}__cal"] = spb["cal"].astype(np.float16)
                arc_ms_preds[f"state_pseudobulk__seed{m_seed}__val"] = spb["test"].astype(np.float16)

            print(
                f"  [seed={m_seed}] {p_name} | cpa r={rec_cpa['raw_pooled_pearson']:.4f} "
                f"(viol={rec_cpa['false_down_raw']}) | state_pb r={rec_spb['raw_pooled_pearson']:.4f} "
                f"(viol={rec_spb['false_down_raw']})",
                flush=True,
            )

    ms_npz = args.out_dir / "arc_val_preds_v5_multiseed.npz"
    np.savez_compressed(ms_npz, **arc_ms_preds)
    wall = round(time.monotonic() - t0, 3)
    payload = {
        "stage": "stage2_v5_multiseed_stability",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "device": str(device),
        "split_seed": args.split_seed,
        "model_seeds": [int(s) for s in args.model_seeds],
        "wall_seconds": wall,
        "gpu_hours_used": round(wall / 3600.0, 6) if device.type == "cuda" else 0.0,
        "panels": results,
    }
    out_json = args.out_dir / "stage2_multiseed_stability.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PASS] Wrote {out_json} and {ms_npz} in {wall}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
