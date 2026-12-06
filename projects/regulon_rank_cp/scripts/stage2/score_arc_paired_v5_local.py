#!/usr/bin/env python3
"""V5 local scoring: exact paired cell-eval2 bootstrap CIs + Wilcoxon p/BH-q + 3-seed stability aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.regulon_rank_cp.scripts.stage2.score_arc_stage2_local import _load_arc_eval_metadata
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import select_best_topk
from projects.regulon_rank_cp.src.wellsafe_v36_pipeline import (
    _build_de_pred_frame,
    _evaluate_cell_eval2_row_with_per_target,
)


TRACK_A_12_MODELS = (
    "mean_delta",
    "linear_pca_hvg",
    "linear_scgpt",
    "linear_se600m",
    "rbf_kernel_pca_hvg",
    "rbf_kernel_scgpt",
    "rbf_kernel_se600m",
    "residual_mlp_scgpt",
    "residual_mlp_se600m",
    "cpa_esm2",
    "state_pseudobulk",
    "scgpt_ft",
)

MULTISEED_MODELS = (
    "residual_mlp_scgpt",
    "residual_mlp_se600m",
    "cpa_esm2",
    "state_pseudobulk",
)


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = int(order[rank_idx])
        rank = rank_idx + 1
        val = min(prev, float(pvals[i]) * m / rank)
        qvals[i] = val
        prev = val
    return [float(min(1.0, max(0.0, x))) for x in qvals]


def _ci95(arr: np.ndarray) -> list[float]:
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return [0.0, 0.0]
    return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]


def _extract_seed3501_compact(res: dict[str, Any]) -> dict[str, Any]:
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
    }


def _score_per_target_raw(
    pred_tune: np.ndarray,
    pred_val: np.ndarray,
    meta: dict[str, Any],
    de_real: Any,
    cell_eval2_src: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    p_tu = np.asarray(pred_tune, dtype=np.float64)
    p_va = np.asarray(pred_val, dtype=np.float64)
    k_raw = select_best_topk(np.abs(p_tu), meta["deg_tune"])
    ord_i = np.argsort(-np.abs(p_va), axis=1, kind="stable")
    sel_mask = np.zeros_like(p_va, dtype=bool)
    sel_mask[np.arange(len(p_va))[:, None], ord_i[:, :k_raw]] = True
    de_pred = _build_de_pred_frame(p_va, sel_mask, meta["b_ctrl"], meta["va_all"], meta["genes"])
    return _evaluate_cell_eval2_row_with_per_target(de_pred, de_real, cell_eval2_src, meta["va_all"])


def _paired_stats(
    vec_m: np.ndarray,
    vec_ref: np.ndarray,
    draws: np.ndarray,
) -> dict[str, Any]:
    diff = vec_m - vec_ref
    boot_diff = np.nanmean(diff[draws], axis=1)
    valid = np.isfinite(diff) & (np.abs(diff) > 1e-12)
    if np.sum(valid) >= 3:
        stat, pval = wilcoxon(diff[np.isfinite(diff)], zero_method="wilcox", alternative="two-sided")
        stat_f, p_f = float(stat), float(pval)
    else:
        stat_f, p_f = 0.0, 1.0
    return {
        "mean_delta": float(np.nanmean(diff)),
        "ci95": _ci95(boot_diff),
        "wilcoxon_stat": stat_f,
        "wilcoxon_p": p_f,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--arc-raw-dir", type=Path, required=True)
    ap.add_argument("--official-root", type=Path, required=True)
    ap.add_argument("--stage2-out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=3501)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    import polars as pl

    meta = _load_arc_eval_metadata(args.arc_raw_dir, args.official_root, args.seed)
    de_real = pl.read_parquet(args.arc_raw_dir / "de/competition_val.parquet")
    cell_eval2_src = args.official_root / "cell-eval2/src"

    npz_files = (
        "arc_val_preds_v5_baselines.npz",
        "arc_val_preds_nonlinear.npz",
        "arc_val_preds_cpa_state_pb.npz",
        "arc_val_preds_scgpt_ft.npz",
        "arc_val_preds_v5_multiseed.npz",
    )
    arrays: dict[str, np.ndarray] = {}
    for fn in npz_files:
        path = args.preds_dir / fn
        obj = np.load(path, allow_pickle=False)
        for k in obj.files:
            arrays[k] = np.asarray(obj[k], dtype=np.float64)

    # 1. Score all 12 Track A models (seed=3501) at per-target resolution
    summaries_12: dict[str, dict[str, Any]] = {}
    per_target_12: dict[str, dict[str, np.ndarray]] = {}
    for m_key in TRACK_A_12_MODELS:
        print(f"[paired] scoring {m_key} ...", flush=True)
        summ, pt = _score_per_target_raw(
            arrays[f"{m_key}__tune"],
            arrays[f"{m_key}__val"],
            meta,
            de_real,
            cell_eval2_src,
        )
        summaries_12[m_key] = summ
        per_target_12[m_key] = pt

    # Verify numerical consistency against V4.0 stored stage2_arc_cell_eval2.json on the 8 Stage 2 models
    v4_ce = json.loads((args.stage2_out_dir / "stage2_arc_cell_eval2.json").read_text(encoding="utf-8"))
    consistency_diffs: dict[str, float] = {}
    for m_key, m_obj in v4_ce["models"].items():
        if m_key in summaries_12:
            old_j = float(m_obj["cell_eval2"]["Raw"]["de_wilcoxon_sig_jaccard"])
            new_j = float(summaries_12[m_key]["de_wilcoxon_sig_jaccard"])
            diff_j = abs(new_j - old_j)
            consistency_diffs[m_key] = diff_j
            if diff_j > 1e-4:
                raise RuntimeError(f"Jaccard mismatch on {m_key}: old={old_j:.6f} new={new_j:.6f}")

    n_targets = len(meta["va_all"])
    rng = np.random.default_rng(args.seed + 202)
    draws = rng.integers(0, n_targets, size=(args.n_boot, n_targets))

    paired_vs_md: dict[str, dict[str, Any]] = {}
    paired_vs_se: dict[str, dict[str, Any]] = {}
    md_j = per_target_12["mean_delta"]["de_wilcoxon_sig_jaccard"]
    se_j = per_target_12["linear_se600m"]["de_wilcoxon_sig_jaccard"]

    non_md = [m for m in TRACK_A_12_MODELS if m != "mean_delta"]
    non_se = [m for m in TRACK_A_12_MODELS if m != "linear_se600m"]

    p_md_list = []
    for m in TRACK_A_12_MODELS:
        j_vec = per_target_12[m]["de_wilcoxon_sig_jaccard"]
        t50_vec = per_target_12[m]["de_wilcoxon_overlap_top50"]
        dp_vec = per_target_12[m]["de_direction_precision"]
        nmae_vec = per_target_12[m]["de_wilcoxon_lfc_nmae"]

        res_md = _paired_stats(j_vec, md_j, draws)
        res_se = _paired_stats(j_vec, se_j, draws)
        base_entry = {
            "jaccard_mean": float(summaries_12[m]["de_wilcoxon_sig_jaccard"]),
            "jaccard_ci95": _ci95(np.nanmean(j_vec[draws], axis=1)),
            "top50_overlap": float(summaries_12[m]["de_wilcoxon_overlap_top50"]),
            "direction_precision": float(summaries_12[m]["de_direction_precision"]),
            "lfc_nmae": float(summaries_12[m]["de_wilcoxon_lfc_nmae"]),
            **res_md,
        }
        paired_vs_md[m] = base_entry
        paired_vs_se[m] = {
            "jaccard_mean": float(summaries_12[m]["de_wilcoxon_sig_jaccard"]),
            **res_se,
        }
        if m != "mean_delta":
            p_md_list.append(res_md["wilcoxon_p"])

    q_md_list = _bh_fdr(p_md_list)
    for m, q in zip(non_md, q_md_list):
        paired_vs_md[m]["wilcoxon_q_bh"] = float(q)
    paired_vs_md["mean_delta"]["wilcoxon_q_bh"] = 1.0

    p_se_list = [paired_vs_se[m]["wilcoxon_p"] for m in non_se]
    q_se_list = _bh_fdr(p_se_list)
    for m, q in zip(non_se, q_se_list):
        paired_vs_se[m]["wilcoxon_q_bh"] = float(q)
    paired_vs_se["linear_se600m"]["wilcoxon_q_bh"] = 1.0

    # 2. Score Arc cell-eval2 for seeds 3502 and 3503 and aggregate 3-seed stability across all 5 panels
    a1_json = json.loads((args.stage2_out_dir / "stage2_nonlinear_heads_metrics.json").read_text(encoding="utf-8"))
    a2_json = json.loads((args.stage2_out_dir / "stage2_cpa_state_pb_metrics.json").read_text(encoding="utf-8"))
    ms_json = json.loads((args.stage2_out_dir / "stage2_multiseed_stability.json").read_text(encoding="utf-8"))

    arc_ms_ce: dict[str, dict[str, dict[str, float]]] = {m: {} for m in MULTISEED_MODELS}
    for m in MULTISEED_MODELS:
        arc_ms_ce[m]["3501"] = {
            "de_wilcoxon_sig_jaccard": float(summaries_12[m]["de_wilcoxon_sig_jaccard"]),
            "de_wilcoxon_overlap_top50": float(summaries_12[m]["de_wilcoxon_overlap_top50"]),
            "de_direction_precision": float(summaries_12[m]["de_direction_precision"]),
            "de_wilcoxon_lfc_nmae": float(summaries_12[m]["de_wilcoxon_lfc_nmae"]),
        }
        for s in ms_json["model_seeds"]:
            sk = str(s)
            summ_s, _ = _score_per_target_raw(
                arrays[f"{m}__seed{sk}__tune"],
                arrays[f"{m}__seed{sk}__val"],
                meta,
                de_real,
                cell_eval2_src,
            )
            arc_ms_ce[m][sk] = {
                "de_wilcoxon_sig_jaccard": float(summ_s["de_wilcoxon_sig_jaccard"]),
                "de_wilcoxon_overlap_top50": float(summ_s["de_wilcoxon_overlap_top50"]),
                "de_direction_precision": float(summ_s["de_direction_precision"]),
                "de_wilcoxon_lfc_nmae": float(summ_s["de_wilcoxon_lfc_nmae"]),
            }

    all_seeds = ["3501"] + [str(s) for s in ms_json["model_seeds"]]
    multiseed_agg: dict[str, dict[str, Any]] = {}
    metric_fields = (
        "raw_pooled_pearson",
        "a1_pooled_pearson",
        "raw_rmse",
        "false_down_raw",
        "false_down_a1",
        "all_support_violations_raw",
        "wcrc_far_mean_fdp",
        "wcrc_far_pooled_fdp",
        "wcrc_far_abstention_rate",
    )
    for p_name in ms_json["panels"]:
        multiseed_agg[p_name] = {}
        for m in MULTISEED_MODELS:
            src3501 = a1_json["panels"][p_name][m] if m.startswith("residual_mlp") else a2_json["panels"][p_name][m]
            per_seed: dict[str, dict[str, Any]] = {"3501": _extract_seed3501_compact(src3501)}
            for s in ms_json["model_seeds"]:
                per_seed[str(s)] = ms_json["panels"][p_name][m][str(s)]
            stats_blk: dict[str, Any] = {"seeds": per_seed}
            for mf in metric_fields:
                vals = np.array([float(per_seed[sk][mf]) for sk in all_seeds], dtype=np.float64)
                stats_blk[mf] = {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            if p_name == "arc_vcc_h1_val":
                j_vals = np.array([arc_ms_ce[m][sk]["de_wilcoxon_sig_jaccard"] for sk in all_seeds], dtype=np.float64)
                stats_blk["arc_cell_eval2_jaccard"] = {
                    "mean": float(np.mean(j_vals)),
                    "sd": float(np.std(j_vals, ddof=1)) if len(j_vals) > 1 else 0.0,
                    "per_seed": {sk: arc_ms_ce[m][sk]["de_wilcoxon_sig_jaccard"] for sk in all_seeds},
                }
            multiseed_agg[p_name][m] = stats_blk

    payload = {
        "stage": "stage2_v5_paired_and_multiseed",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "n_arc_val_targets": n_targets,
        "consistency_max_abs_jaccard_diff": float(max(consistency_diffs.values())) if consistency_diffs else 0.0,
        "consistency_diffs": consistency_diffs,
        "paired_vs_mean_delta": paired_vs_md,
        "paired_vs_linear_se600m": paired_vs_se,
        "arc_multiseed_cell_eval2": arc_ms_ce,
        "multiseed_summary_5panels": multiseed_agg,
        "multiseed_compute": {
            "slurm_job_id": ms_json.get("slurm_job_id"),
            "wall_seconds": ms_json.get("wall_seconds"),
            "gpu_hours_used": ms_json.get("gpu_hours_used"),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PASS] Wrote {args.out_json} (max consistency diff={payload['consistency_max_abs_jaccard_diff']:.2e})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
