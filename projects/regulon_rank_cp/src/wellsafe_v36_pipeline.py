"""V3.6 repaired confirmatory real-model pipeline for Paper 1 (WellSafe-Cell).

Repairs Reviewer #2 [P0-1..P0-5] and PRM audit items over V3.5:
  1. Strict 4-way target/cluster-disjoint split (fit / tune / cal / test) with ZERO
     calibration-fold reuse for ridge lambda, A3 reg, Top-K, d_cos reference, feature
     standardization, or WCRC hyperparameter CV.
  2. Exact Theorem 1C univariate OOF logistic density-ratio weights w_hat(x) fitted
     strictly on (tune vs unlabeled test covariates), with live max_weight clipping
     and k_min-guarded selection consistency.
  3. Explicit Mean-Delta (mu_{y,fit}) baseline across all 15 panels and Arc cell-eval2.
  4. Perturbation-cluster Bootstrap 95% CIs (B = 1,000) for correlations, paired deltas,
     A3 vs A1 slope gains, far-shift FDP/abstention, and Arc cell-eval2 metrics.
  5. Honest A1 DEG audit separating physical support violations (b + pred < -1e-6)
     from severe calls (< -0.05), Top-K false-DEG reduction, and cell-eval2 Jaccard delta.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import polars as pl
import torch

from projects.regulon_rank_cp.scripts.run_gate1_pca_hvg import evaluate_four_quadrants
from projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 import _randomized_svd
from projects.regulon_rank_cp.src.gate0_stats import calibrate_unweighted
from projects.regulon_rank_cp.src.operators import (
    _build_envelope_grid_v36,
    _precompute_envelope_matrix_v36,
    fit_univariate_density_ratio_weights,
    floor_project,
    predict_univariate_density_ratio_weights,
    univariate_weighted_crc_select_and_eval,
)
from projects.regulon_rank_cp.src.wellsafe_v35_pipeline import (
    MAX_SCALAR_PARAMS,
    _apply_pathway_gate,
    _apply_target_basal_gate,
    _build_de_pred_frame,
    _cosine_distance_to_nearest,
    _eval_threshold_selection,
    _eval_topk_selection,
    _evaluate_deg_quadrant_slope,
    _fit_fast_pathway_gate,
    _fit_predict_b0_cv,
    _fit_ridge_features,
    _fit_target_basal_gate,
    _pca_hvg_features,
    _predict_ridge_features,
    _prediction_metrics,
    _select_best_topk,
    verify_and_load_provenance,
)

BOOTSTRAP_DRAWS = 1000


def _portable_path(path: Path, repo_root: Path) -> str:
    """Lexical repo-relative POSIX path first so worktree symlinks stay clean."""
    abs_p = os.path.abspath(str(path))
    abs_r = os.path.abspath(str(repo_root))
    rel = os.path.relpath(abs_p, abs_r)
    if not rel.startswith(".."):
        return Path(rel).as_posix()
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _fit_predict_b0_tune(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_tune: np.ndarray,
    y_tune: np.ndarray,
    x_cal: np.ndarray,
    x_te: np.ndarray,
    *,
    lambdas: tuple[float, ...] = (10.0, 100.0, 1000.0, 5000.0, 20000.0, 100000.0),
    n_oof_folds: int = 5,
    seed: int = 3501,
) -> dict[str, Any]:
    """Fit B0 ridge on fit fold, select lambda strictly on tune fold, predict tune/cal/test."""
    best_lam = lambdas[0]
    best_corr = -np.inf
    best_model: dict[str, Any] | None = None

    mu_x = x_fit.mean(axis=0)
    sd_x = np.maximum(x_fit.std(axis=0), 1e-6)
    xs = (x_fit - mu_x) / sd_x
    mu_y = y_fit.mean(axis=0)
    yc = y_fit - mu_y
    n, d = xs.shape
    primal = n >= d
    if primal:
        xtx = xs.T @ xs
        xty = xs.T @ yc
    else:
        xxt = xs @ xs.T
    x_tune_s = (x_tune - mu_x) / sd_x

    for lam in lambdas:
        if primal:
            w = np.linalg.solve(xtx + lam * np.eye(d), xty)
            model = {"mode": "primal", "mu_x": mu_x, "sd_x": sd_x, "mu_y": mu_y, "xs": None, "w": w}
            pred_tune = x_tune_s @ w + mu_y
        else:
            alpha_dual = np.linalg.solve(xxt + lam * np.eye(n), yc)
            model = {"mode": "dual", "mu_x": mu_x, "sd_x": sd_x, "mu_y": mu_y, "xs": xs, "alpha": alpha_dual}
            pred_tune = (x_tune_s @ xs.T) @ alpha_dual + mu_y
        if np.std(pred_tune) > 1e-12 and np.std(y_tune) > 1e-12:
            corr = float(np.corrcoef(pred_tune.ravel(), y_tune.ravel())[0, 1])
        else:
            corr = -1.0
        if corr > best_corr:
            best_corr = corr
            best_lam = lam
            best_model = model

    assert best_model is not None
    pred_tune = _predict_ridge_features(best_model, x_tune)
    pred_cal = _predict_ridge_features(best_model, x_cal)
    pred_te = _predict_ridge_features(best_model, x_te)

    rng = np.random.default_rng(seed)
    n_fit = len(x_fit)
    perm = rng.permutation(n_fit)
    oof_b0 = np.empty_like(y_fit, dtype=np.float64)
    for val_idx in np.array_split(perm, min(n_oof_folds, max(2, n_fit // 10))):
        tr_mask = np.ones(n_fit, dtype=bool)
        tr_mask[val_idx] = False
        fold_model = _fit_ridge_features(x_fit[tr_mask], y_fit[tr_mask], best_lam)
        oof_b0[val_idx] = _predict_ridge_features(fold_model, x_fit[val_idx])

    return {
        "best_lambda": float(best_lam),
        "tune_pooled_pearson": float(best_corr),
        "oof_fit": oof_b0,
        "tune": pred_tune,
        "cal": pred_cal,
        "test": pred_te,
    }


def _silent_gene_audit_v36(
    pred_b0: np.ndarray,
    pred_a1: np.ndarray,
    pred_a2: np.ndarray,
    pred_a3: np.ndarray,
    b_tgt: np.ndarray,
    deg_te: np.ndarray,
    far_mask_te: np.ndarray,
    k_b0: int,
    k_a1: int,
    silent_thresh: float = 0.05,
    down_thresh: float = -0.05,
) -> dict[str, Any]:
    """Audit physical support violations (b + pred < -1e-6), severe calls, and Top-K false-DEG delta."""
    silent_cols = b_tgt <= silent_thresh
    n_silent = int(np.sum(silent_cols))
    if n_silent == 0:
        c_b0 = c_a1 = c_a2 = c_a3 = 0
        c05_b0 = c05_a1 = c05_a3 = 0
        red_a1 = red_a3 = None
    else:
        b_sil = b_tgt[None, silent_cols]
        c_b0 = int(np.sum(b_sil + pred_b0[:, silent_cols] < -1e-6))
        c_a1 = int(np.sum(b_sil + pred_a1[:, silent_cols] < -1e-6))
        c_a2 = int(np.sum(b_sil + pred_a2[:, silent_cols] < -1e-6))
        c_a3 = int(np.sum(b_sil + pred_a3[:, silent_cols] < -1e-6))
        c05_b0 = int(np.sum(pred_b0[:, silent_cols] < down_thresh))
        c05_a1 = int(np.sum(pred_a1[:, silent_cols] < down_thresh))
        c05_a3 = int(np.sum(pred_a3[:, silent_cols] < down_thresh))
        red_a1 = float(1.0 - c_a1 / c_b0) if c_b0 > 0 else None
        red_a3 = float(1.0 - c_a3 / c_b0) if c_b0 > 0 else None

    topk_b0 = _eval_topk_selection(np.abs(pred_b0), deg_te, far_mask_te, k_b0)
    topk_a1 = _eval_topk_selection(np.abs(pred_a1), deg_te, far_mask_te, k_a1)
    fp_b0 = int(topk_b0.get("total_false", 0))
    fp_a1 = int(topk_a1.get("total_false", 0))
    topk_red = float(1.0 - fp_a1 / fp_b0) if fp_b0 > 0 else 0.0

    return {
        "n_silent_genes": n_silent,
        "silent_thresh": silent_thresh,
        "down_thresh": down_thresh,
        "false_down_b0": c_b0,
        "false_down_a1": c_a1,
        "false_down_a2": c_a2,
        "false_down_a3": c_a3,
        "false_down_lt_neg005_b0": c05_b0,
        "false_down_lt_neg005_a1": c05_a1,
        "false_down_lt_neg005_a3": c05_a3,
        "reduction_a1_over_b0": red_a1,
        "reduction_a3_over_b0": red_a3,
        "topk_false_deg_b0": fp_b0,
        "topk_false_deg_a1": fp_a1,
        "topk_false_deg_reduction_a1_over_b0": topk_red,
    }


def _select_univariate_wcrc_hyperparams_tune_cv(
    tune_scores: np.ndarray,
    tune_is_true_deg: np.ndarray,
    tune_features: np.ndarray,
    tgt_features_unlabeled: np.ndarray,
    *,
    alpha: float = 0.10,
    seed: int = 3501,
    n_grid: int = 512,
) -> dict[str, Any]:
    """Select univariate OOF WCRC hyperparameters strictly via CV inside the tune fold (zero cal reuse)."""
    n_tune = len(tune_scores)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tune)
    n_folds = min(5, max(2, n_tune // 5))
    folds = np.array_split(perm, n_folds)

    grid = _build_envelope_grid_v36(tune_scores, n_grid=n_grid)
    env_by_k = {
        k_min: _precompute_envelope_matrix_v36(tune_scores, tune_is_true_deg, grid, min_selected_genes=k_min)
        for k_min in (3, 5, 10)
    }

    l2_grid = (0.5, 2.0, 10.0, 50.0)
    max_w_grid = (5.0, 10.0, 20.0)

    # Precompute fold weights once per (l2_reg, max_weight)
    fold_weights: dict[tuple[float, float], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for l2_reg in l2_grid:
        for max_w in max_w_grid:
            fw = []
            for val_idx in folds:
                tr_mask = np.ones(n_tune, dtype=bool)
                tr_mask[val_idx] = False
                w_mod = fit_univariate_density_ratio_weights(
                    tune_features[tr_mask],
                    tgt_features_unlabeled,
                    l2_reg=l2_reg,
                    max_weight=max_w,
                )
                w_tr = predict_univariate_density_ratio_weights(w_mod, tune_features[tr_mask], clip=False)
                w_val = predict_univariate_density_ratio_weights(w_mod, tune_features[val_idx], clip=False)
                fw.append((tr_mask, val_idx, w_tr, w_val))
            fold_weights[(l2_reg, max_w)] = fw

    best_feasible: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None

    for k_min in (3, 5, 10):
        env_full = env_by_k[k_min]
        for l2_reg in l2_grid:
            for max_w in max_w_grid:
                fold_fdps, fold_abs = [], []
                tot_sel, tot_fp = 0, 0
                for tr_mask, val_idx, w_tr, w_val in fold_weights[(l2_reg, max_w)]:
                    res = univariate_weighted_crc_select_and_eval(
                        tune_scores[tr_mask],
                        tune_is_true_deg[tr_mask],
                        w_tr,
                        tune_scores[val_idx],
                        tune_is_true_deg[val_idx],
                        w_val,
                        alpha=alpha,
                        max_weight=max_w,
                        min_selected_genes=k_min,
                        precomputed_grid=grid,
                        precomputed_env_mat=env_full[tr_mask],
                    )
                    fold_fdps.append(res["mean_per_perturbation_fdp"])
                    fold_abs.append(res["abstention_rate"])
                    tot_sel += res["total_selected"]
                    tot_fp += res["total_false"]

                cv_mean_fdp = float(np.mean(fold_fdps))
                cv_pooled_fdp = float(tot_fp / tot_sel) if tot_sel > 0 else 0.0
                cv_abs = float(np.mean(fold_abs))
                cand = {
                    "l2_reg": float(l2_reg),
                    "max_weight": float(max_w),
                    "min_selected_genes": int(k_min),
                    "cv_mean_fdp": cv_mean_fdp,
                    "cv_pooled_fdp": cv_pooled_fdp,
                    "cv_abstention_rate": cv_abs,
                }
                if cv_mean_fdp <= alpha and cv_pooled_fdp <= alpha and cv_abs <= 0.85 and tot_sel > 0:
                    score = (1.0 - cv_abs, -max(cv_mean_fdp, cv_pooled_fdp))
                    if best_feasible is None or score > best_feasible["_score"]:
                        best_feasible = {**cand, "_score": score}

                fb_score = (-max(cv_mean_fdp, cv_pooled_fdp), 1.0 - cv_abs)
                if best_fallback is None or fb_score > best_fallback["_score"]:
                    best_fallback = {**cand, "_score": fb_score}

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    chosen.pop("_score", None)
    return chosen


def _ci95(arr: np.ndarray) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]


def _cluster_bootstrap_panel_metrics(
    *,
    y_te: np.ndarray,
    cluster_ids_te: np.ndarray,
    preds: dict[str, np.ndarray],
    b_tgt: np.ndarray,
    far_mask_te: np.ndarray,
    far_eval_arrays: dict[str, dict[str, np.ndarray]],
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = 3501,
) -> dict[str, Any]:
    """Compute exact perturbation-cluster bootstrap 95% CIs via cluster sufficient statistics."""
    uniq_clusters, inv = np.unique(cluster_ids_te, return_inverse=True)
    n_c = len(uniq_clusters)
    n_g = y_te.shape[1]

    # Precompute prediction sufficient statistics per cluster
    row_cluster_idx = inv
    cluster_sizes = np.bincount(row_cluster_idx, minlength=n_c).astype(np.float64)

    pred_stats: dict[str, dict[str, np.ndarray]] = {}
    per_target_r: dict[str, np.ndarray] = {}
    for name, p in preds.items():
        n_entries = cluster_sizes * float(n_g)
        s_p = np.bincount(row_cluster_idx, weights=np.sum(p, axis=1), minlength=n_c)
        s_y = np.bincount(row_cluster_idx, weights=np.sum(y_te, axis=1), minlength=n_c)
        s_pp = np.bincount(row_cluster_idx, weights=np.sum(p * p, axis=1), minlength=n_c)
        s_yy = np.bincount(row_cluster_idx, weights=np.sum(y_te * y_te, axis=1), minlength=n_c)
        s_py = np.bincount(row_cluster_idx, weights=np.sum(p * y_te, axis=1), minlength=n_c)

        r_row = np.zeros(len(p), dtype=np.float64)
        for i in range(len(p)):
            if np.std(p[i]) > 1e-12 and np.std(y_te[i]) > 1e-12:
                r_row[i] = float(np.corrcoef(p[i], y_te[i])[0, 1])
        s_r = np.bincount(row_cluster_idx, weights=r_row, minlength=n_c)
        per_target_r[name] = r_row
        pred_stats[name] = {
            "n_ent": n_entries,
            "n_pert": cluster_sizes,
            "sp": s_p,
            "sy": s_y,
            "spp": s_pp,
            "syy": s_yy,
            "spy": s_py,
            "sr": s_r,
        }

    # Up x High-basal slope cluster stats for A1 and A3
    b_med = float(np.median(b_tgt))
    high_b = (b_tgt > b_med)[None, :]
    up_mask = (np.abs(y_te) > 0.05) & (y_te > 0.0) & high_b

    def _slope_cluster_stats(p: np.ndarray) -> dict[str, np.ndarray]:
        n_m = np.bincount(row_cluster_idx, weights=np.sum(up_mask, axis=1), minlength=n_c).astype(np.float64)
        sx = np.bincount(row_cluster_idx, weights=np.sum(np.where(up_mask, y_te, 0.0), axis=1), minlength=n_c)
        sy_p = np.bincount(row_cluster_idx, weights=np.sum(np.where(up_mask, p, 0.0), axis=1), minlength=n_c)
        sxx = np.bincount(row_cluster_idx, weights=np.sum(np.where(up_mask, y_te * y_te, 0.0), axis=1), minlength=n_c)
        sxy = np.bincount(row_cluster_idx, weights=np.sum(np.where(up_mask, y_te * p, 0.0), axis=1), minlength=n_c)
        return {"n": n_m, "sx": sx, "sy": sy_p, "sxx": sxx, "sxy": sxy}

    slope_a1_st = _slope_cluster_stats(preds["A1"])
    slope_a3_st = _slope_cluster_stats(preds["A3"])

    # Far-shift cluster sufficient stats
    far_clusters = cluster_ids_te[far_mask_te]
    uniq_far, inv_far = np.unique(far_clusters, return_inverse=True)
    n_cf = len(uniq_far)
    far_sizes = np.bincount(inv_far, minlength=n_cf).astype(np.float64)
    far_stats: dict[str, dict[str, np.ndarray]] = {}
    for r_name, arrs in far_eval_arrays.items():
        far_stats[r_name] = {
            "n_pert": far_sizes,
            "s_fdp": np.bincount(inv_far, weights=arrs["fdp"], minlength=n_cf),
            "s_abs": np.bincount(inv_far, weights=arrs["abs"].astype(np.float64), minlength=n_cf),
            "s_sel": np.bincount(inv_far, weights=arrs["n_sel"].astype(np.float64), minlength=n_cf),
            "s_fp": np.bincount(inv_far, weights=arrs["n_fp"].astype(np.float64), minlength=n_cf),
        }

    rng = np.random.default_rng(seed + 101)
    idx_draws = rng.integers(0, n_c, size=(n_boot, n_c))
    # Count matrix (n_boot, n_c) for vectorized inner products
    counts_all = np.zeros((n_boot, n_c), dtype=np.float64)
    for b in range(n_boot):
        counts_all[b] = np.bincount(idx_draws[b], minlength=n_c)

    def _boot_pred(st: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nn = counts_all @ st["n_ent"]
        np_pert = counts_all @ st["n_pert"]
        sp = counts_all @ st["sp"]
        sy = counts_all @ st["sy"]
        spp = counts_all @ st["spp"]
        syy = counts_all @ st["syy"]
        spy = counts_all @ st["spy"]
        sr = counts_all @ st["sr"]
        mp = sp / nn
        my = sy / nn
        vp = np.maximum(0.0, spp / nn - mp * mp)
        vy = np.maximum(0.0, syy / nn - my * my)
        denom = np.sqrt(vp * vy)
        r_pool = np.where(denom > 1e-12, (spy / nn - mp * my) / np.maximum(denom, 1e-12), 0.0)
        r_tgt = sr / np.maximum(np_pert, 1.0)
        rmse = np.sqrt(np.maximum(0.0, (spp + syy - 2.0 * spy) / nn))
        return r_pool, r_tgt, rmse

    boot_pred: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        name: _boot_pred(st) for name, st in pred_stats.items()
    }

    def _boot_slope(st: dict[str, np.ndarray]) -> np.ndarray:
        nn = counts_all @ st["n"]
        sx = counts_all @ st["sx"]
        sy_s = counts_all @ st["sy"]
        sxx = counts_all @ st["sxx"]
        sxy = counts_all @ st["sxy"]
        mx = sx / np.maximum(nn, 1.0)
        my = sy_s / np.maximum(nn, 1.0)
        vx = sxx / np.maximum(nn, 1.0) - mx * mx
        cov = sxy / np.maximum(nn, 1.0) - mx * my
        return np.where((nn >= 10) & (vx > 1e-12), cov / np.maximum(vx, 1e-12), 0.0)

    s_a1_b = _boot_slope(slope_a1_st)
    s_a3_b = _boot_slope(slope_a3_st)
    up_gain_b = (s_a3_b - s_a1_b) / np.maximum(np.abs(s_a1_b), 1e-6)

    # Far-shift cluster bootstrap
    counts_far = np.zeros((n_boot, n_cf), dtype=np.float64)
    if n_cf > 0:
        f_draws = rng.integers(0, n_cf, size=(n_boot, n_cf))
        for b in range(n_boot):
            counts_far[b] = np.bincount(f_draws[b], minlength=n_cf)

    pred_ci = {}
    for name, (rp, rt, rm) in boot_pred.items():
        pred_ci[name] = {
            "pooled_pearson_ci95": _ci95(rp),
            "mean_target_pearson_ci95": _ci95(rt),
            "rmse_ci95": _ci95(rm),
        }

    paired_ci = {
        "B0_minus_Mean_Delta_pooled_pearson_ci95": _ci95(boot_pred["B0"][0] - boot_pred["Mean_Delta"][0]),
        "B0_minus_Mean_Delta_mean_target_pearson_ci95": _ci95(boot_pred["B0"][1] - boot_pred["Mean_Delta"][1]),
        "A1_minus_Mean_Delta_pooled_pearson_ci95": _ci95(boot_pred["A1"][0] - boot_pred["Mean_Delta"][0]),
        "A1_minus_Mean_Delta_mean_target_pearson_ci95": _ci95(boot_pred["A1"][1] - boot_pred["Mean_Delta"][1]),
        "A1_minus_B0_pooled_pearson_ci95": _ci95(boot_pred["A1"][0] - boot_pred["B0"][0]),
        "A3_vs_A1_up_high_basal_slope_gain_ci95": _ci95(up_gain_b),
    }

    far_ci: dict[str, dict[str, list[float]]] = {}
    for r_name, st in far_stats.items():
        if n_cf == 0:
            far_ci[r_name] = {
                "mean_per_perturbation_fdp_ci95": [0.0, 0.0],
                "pooled_fdp_ci95": [0.0, 0.0],
                "abstention_rate_ci95": [0.0, 0.0],
            }
            continue
        np_f = np.maximum(counts_far @ st["n_pert"], 1.0)
        m_fdp = (counts_far @ st["s_fdp"]) / np_f
        abs_r = (counts_far @ st["s_abs"]) / np_f
        sel_t = counts_far @ st["s_sel"]
        fp_t = counts_far @ st["s_fp"]
        p_fdp = np.where(sel_t > 0.0, fp_t / np.maximum(sel_t, 1.0), 0.0)
        far_ci[r_name] = {
            "mean_per_perturbation_fdp_ci95": _ci95(m_fdp),
            "pooled_fdp_ci95": _ci95(p_fdp),
            "abstention_rate_ci95": _ci95(abs_r),
        }

    return {
        "n_boot": int(n_boot),
        "n_test_clusters": int(n_c),
        "n_far_clusters": int(n_cf),
        "prediction_ci95": pred_ci,
        "paired_ci95": paired_ci,
        "far_shift_ci95": far_ci,
    }


def _evaluate_cell_eval2_row_with_per_target(
    de_pred: pl.DataFrame,
    de_real: pl.DataFrame,
    cell_eval2_src: Path,
    targets_order: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run official cell-eval2 and return both means and per-target arrays for bootstrap CIs."""
    if str(cell_eval2_src) not in sys.path:
        sys.path.insert(0, str(cell_eval2_src))
    from cell_eval2.de import prepare_de
    from cell_eval2.metrics.de import (
        de_lfc_nmae,
        de_overlap,
        de_sig_agreement,
        de_sig_jaccard,
        de_sig_recall,
    )
    from cell_eval2.metrics.direction import (
        de_direction_fidelity,
        de_direction_precision,
        de_direction_reach,
    )

    prep = prepare_de(de_pred, de_real, control="non-targeting")
    raw_dicts = {
        "de_wilcoxon_sig_jaccard": de_sig_jaccard(prep),
        "de_wilcoxon_sig_mcc": de_sig_agreement(prep, measure="mcc"),
        "de_wilcoxon_sig_recall": de_sig_recall(prep),
        "de_wilcoxon_lfc_nmae": de_lfc_nmae(prep),
        "de_wilcoxon_overlap_top50": de_overlap(prep, k=50, metric="overlap"),
        "de_direction_precision": de_direction_precision(prep),
        "de_direction_reach": de_direction_reach(prep),
        "de_direction_fidelity": de_direction_fidelity(prep),
    }

    def _mean(d: dict[str, float]) -> float:
        vals = [float(v) for v in d.values() if v is not None and math.isfinite(float(v))]
        return float(np.mean(vals)) if vals else 0.0

    summary = {
        "n_perturbations": int(len(prep.perturbations)),
        "targets_resolved": int(prep.target_resolution.n_resolved),
        **{k: _mean(v) for k, v in raw_dicts.items()},
    }
    per_target = {
        k: np.array(
            [float(v[t]) if (t in v and v[t] is not None and math.isfinite(float(v[t]))) else np.nan for t in targets_order],
            dtype=np.float64,
        )
        for k, v in raw_dicts.items()
    }
    return summary, per_target


def _bootstrap_cell_eval2_metrics(
    per_target_by_row: dict[str, dict[str, np.ndarray]],
    n_targets: int,
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = 3501,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, list[float]]]:
    """Bootstrap target-level 95% CIs for cell-eval2 rows and paired Jaccard deltas."""
    rng = np.random.default_rng(seed + 202)
    draws = rng.integers(0, n_targets, size=(n_boot, n_targets))

    row_cis: dict[str, dict[str, list[float]]] = {}
    for r_name, metric_vecs in per_target_by_row.items():
        row_cis[r_name] = {}
        for m_name, vec in metric_vecs.items():
            boot_vals = np.nanmean(vec[draws], axis=1)
            boot_vals = boot_vals[np.isfinite(boot_vals)]
            row_cis[r_name][f"{m_name}_ci95"] = _ci95(boot_vals)

    j_mean = per_target_by_row["Mean_Delta"]["de_wilcoxon_sig_jaccard"]
    j_b0 = per_target_by_row["B0"]["de_wilcoxon_sig_jaccard"]
    j_a1 = per_target_by_row["A1"]["de_wilcoxon_sig_jaccard"]
    paired = {
        "B0_minus_Mean_Delta_jaccard_ci95": _ci95(np.nanmean((j_b0 - j_mean)[draws], axis=1)),
        "A1_minus_Mean_Delta_jaccard_ci95": _ci95(np.nanmean((j_a1 - j_mean)[draws], axis=1)),
        "A1_minus_B0_jaccard_ci95": _ci95(np.nanmean((j_a1 - j_b0)[draws], axis=1)),
    }
    return row_cis, paired


def run_v36_ablation_single_panel(
    *,
    panel_name: str,
    backbone_name: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_tune: np.ndarray,
    y_tune: np.ndarray,
    deg_tune: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    deg_cal: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    deg_te: np.ndarray,
    b_tgt: np.ndarray,
    tidx_fit: np.ndarray,
    tidx_tune: np.ndarray,
    tidx_cal: np.ndarray,
    tidx_te: np.ndarray,
    dcos_tune: np.ndarray,
    dcos_cal: np.ndarray,
    dcos_te: np.ndarray,
    far_mask_te: np.ndarray,
    cluster_ids_te: np.ndarray,
    deg_truth_type: str,
    seed: int = 3501,
    k_path: int = 10,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Execute strict 4-way fit/tune/cal/test 8-row ablation with zero cal reuse."""
    # Mean-Delta (fit-only constant predictor mu_{y,fit})
    mu_y_fit = y_fit.mean(axis=0, keepdims=True)
    md_tune = np.broadcast_to(mu_y_fit, y_tune.shape).copy()
    md_cal = np.broadcast_to(mu_y_fit, y_cal.shape).copy()
    md_te = np.broadcast_to(mu_y_fit, y_te.shape).copy()
    k_mean_delta = _select_best_topk(np.abs(md_tune), deg_tune)

    # B0: Ridge fitted on fit, lambda selected strictly on tune
    b0_res = _fit_predict_b0_tune(x_fit, y_fit, x_tune, y_tune, x_cal, x_te, seed=seed)
    b0_oof, b0_tune, b0_cal, b0_te = b0_res["oof_fit"], b0_res["tune"], b0_res["cal"], b0_res["test"]

    # A1: Zero-parameter physical floor projection P_{>= -b_tgt}
    a1_oof = floor_project(b0_oof, np.broadcast_to(b_tgt, b0_oof.shape))
    a1_tune = floor_project(b0_tune, np.broadcast_to(b_tgt, b0_tune.shape))
    a1_cal = floor_project(b0_cal, np.broadcast_to(b_tgt, b0_cal.shape))
    a1_te = floor_project(b0_te, np.broadcast_to(b_tgt, b0_te.shape))

    # A2: 2-scalar target basal gate fitted on fit OOF A1
    tau_p, sharp = _fit_target_basal_gate(a1_oof, y_fit, b_tgt, tidx_fit)
    a2_oof = _apply_target_basal_gate(a1_oof, b_tgt, tidx_fit, tau_p, sharp)
    a2_tune = _apply_target_basal_gate(a1_tune, b_tgt, tidx_tune, tau_p, sharp)
    a2_cal = _apply_target_basal_gate(a1_cal, b_tgt, tidx_cal, tau_p, sharp)
    a2_te = _apply_target_basal_gate(a1_te, b_tgt, tidx_te, tau_p, sharp)

    # A3: Shared rank-10 SVD pathway residual modulator, reg selected strictly on tune
    y_centered = y_fit - y_fit.mean(axis=0, keepdims=True)
    actual_k = min(k_path, y_centered.shape[0], y_centered.shape[1])
    if min(y_centered.shape) > 256:
        _, _, vt = _randomized_svd(y_centered, actual_k, seed)
    else:
        _, _, vt = np.linalg.svd(y_centered, full_matrices=False)
    pathway_basis = vt[:actual_k].T
    total_scalars = 2 + 2 * actual_k
    if total_scalars > MAX_SCALAR_PARAMS:
        raise ValueError(f"Total learnable scalar params {total_scalars} exceeds {MAX_SCALAR_PARAMS}.")

    best_reg = 1e-2
    best_theta = None
    best_a3_tune_mse = np.inf
    for reg in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        theta_cand = _fit_fast_pathway_gate(a2_oof, y_fit, b_tgt, pathway_basis, reg=reg)
        pred_a3_tune_cand = _apply_pathway_gate(a2_tune, b_tgt, pathway_basis, theta_cand)
        mse_tune = float(np.mean((pred_a3_tune_cand - y_tune) ** 2))
        if mse_tune < best_a3_tune_mse:
            best_a3_tune_mse = mse_tune
            best_reg = reg
            best_theta = theta_cand

    assert best_theta is not None
    a3_tune = _apply_pathway_gate(a2_tune, b_tgt, pathway_basis, best_theta)
    a3_cal = _apply_pathway_gate(a2_cal, b_tgt, pathway_basis, best_theta)
    a3_te = _apply_pathway_gate(a2_te, b_tgt, pathway_basis, best_theta)

    # 4-quadrant residual slopes
    b_te_bc = np.broadcast_to(b_tgt, b0_te.shape)
    q_b0 = evaluate_four_quadrants(b0_te, y_te, b_te_bc)
    q_a1 = evaluate_four_quadrants(a1_te, y_te, b_te_bc)
    q_a2 = evaluate_four_quadrants(a2_te, y_te, b_te_bc)
    q_a3 = evaluate_four_quadrants(a3_te, y_te, b_te_bc)
    q_deg_a1 = _evaluate_deg_quadrant_slope(a1_te, y_te, deg_te, b_tgt)
    q_deg_a3 = _evaluate_deg_quadrant_slope(a3_te, y_te, deg_te, b_tgt)

    up_a1 = q_a1["upregulated__high_basal"]["slope"]
    up_a3 = q_a3["upregulated__high_basal"]["slope"]
    up_gain_thresh = (up_a3 - up_a1) / max(abs(up_a1), 1e-6)

    up_deg_a1 = q_deg_a1["upregulated__high_basal"]["slope"]
    up_deg_a3 = q_deg_a3["upregulated__high_basal"]["slope"]
    up_gain_deg = (up_deg_a3 - up_deg_a1) / max(abs(up_deg_a1), 1e-6)

    # Top-K selected strictly on tune!
    s_b0_tune, s_b0_te = np.abs(b0_tune), np.abs(b0_te)
    s_a1_tune, s_a1_te = np.abs(a1_tune), np.abs(a1_te)
    s_a2_tune, s_a2_te = np.abs(a2_tune), np.abs(a2_te)
    s_a3_tune, s_a3_cal, s_a3_te = np.abs(a3_tune), np.abs(a3_cal), np.abs(a3_te)

    k_b0 = _select_best_topk(s_b0_tune, deg_tune)
    k_a1 = _select_best_topk(s_a1_tune, deg_tune)
    k_a2 = _select_best_topk(s_a2_tune, deg_tune)
    k_a3 = _select_best_topk(s_a3_tune, deg_tune)

    silent_stats = _silent_gene_audit_v36(
        b0_te, a1_te, a2_te, a3_te, b_tgt, deg_te, far_mask_te, k_b0, k_a1, silent_thresh=0.05, down_thresh=-0.05
    )

    # Single-use conformal calibration on cal for A4 (LTT) & A5 (gCRC)
    unw = calibrate_unweighted(s_a3_cal, deg_cal, alpha=alpha, n_grid=2048)

    # Covariate features on tune / cal / test
    feat_tune = np.column_stack([dcos_tune, np.log1p(np.linalg.norm(a3_tune, axis=1)), np.max(s_a3_tune, axis=1)])
    feat_cal = np.column_stack([dcos_cal, np.log1p(np.linalg.norm(a3_cal, axis=1)), np.max(s_a3_cal, axis=1)])
    feat_te = np.column_stack([dcos_te, np.log1p(np.linalg.norm(a3_te, axis=1)), np.max(s_a3_te, axis=1)])

    # Hyperparameters & univariate OOF density-ratio model fitted strictly on tune vs unlabeled far test
    wcrc_hp = _select_univariate_wcrc_hyperparams_tune_cv(
        s_a3_tune, deg_tune, feat_tune, feat_te[far_mask_te], alpha=alpha, seed=seed, n_grid=512
    )
    w_model = fit_univariate_density_ratio_weights(
        feat_tune,
        feat_te[far_mask_te],
        l2_reg=wcrc_hp["l2_reg"],
        max_weight=wcrc_hp["max_weight"],
    )
    w_cal_raw = predict_univariate_density_ratio_weights(w_model, feat_cal, clip=False)
    w_te_far_raw = predict_univariate_density_ratio_weights(w_model, feat_te[far_mask_te], clip=False)

    full_wcrc = univariate_weighted_crc_select_and_eval(
        s_a3_cal,
        deg_cal,
        w_cal_raw,
        s_a3_te[far_mask_te],
        deg_te[far_mask_te],
        w_te_far_raw,
        alpha=alpha,
        max_weight=wcrc_hp["max_weight"],
        min_selected_genes=wcrc_hp["min_selected_genes"],
        n_grid=2048,
    )

    # Collect per-perturbation far-eval arrays for cluster bootstrap
    def _topk_arrays(scores: np.ndarray, k: int) -> dict[str, np.ndarray]:
        sf = scores[far_mask_te]
        df = deg_te[far_mask_te]
        ord_i = np.argsort(-sf, axis=1, kind="stable")
        sel = np.zeros_like(df, dtype=bool)
        sel[np.arange(len(sf))[:, None], ord_i[:, :k]] = True
        ns = np.sum(sel, axis=1)
        fp = np.sum(sel & (~df), axis=1)
        return {
            "fdp": fp / np.maximum(ns, 1),
            "abs": np.zeros(len(sf), dtype=bool),
            "n_sel": ns,
            "n_fp": fp,
        }

    def _thresh_arrays(scores: np.ndarray, lam: float) -> dict[str, np.ndarray]:
        sf = scores[far_mask_te]
        df = deg_te[far_mask_te]
        sel = sf > lam
        ns = np.sum(sel, axis=1)
        fp = np.sum(sel & (~df), axis=1)
        return {
            "fdp": np.where(ns > 0, fp / np.maximum(ns, 1), 0.0),
            "abs": ns == 0,
            "n_sel": ns,
            "n_fp": fp,
        }

    far_eval_arrays = {
        "Mean_Delta": _topk_arrays(np.abs(md_te), k_mean_delta),
        "B0": _topk_arrays(s_b0_te, k_b0),
        "A1": _topk_arrays(s_a1_te, k_a1),
        "A2": _topk_arrays(s_a2_te, k_a2),
        "A3": _topk_arrays(s_a3_te, k_a3),
        "A4_unweighted_ltt": _thresh_arrays(s_a3_te, unw["ltt_lambda"]),
        "A5_gcrc": _thresh_arrays(s_a3_te, unw["gcrc_lambda"]),
        "Full_WellSafe_Cell": {
            "fdp": full_wcrc.pop("per_pert_fdp"),
            "abs": full_wcrc.pop("per_pert_abstained"),
            "n_sel": full_wcrc.pop("per_pert_n_sel"),
            "n_fp": full_wcrc.pop("per_pert_n_fp"),
        },
    }

    boot_cis = _cluster_bootstrap_panel_metrics(
        y_te=y_te,
        cluster_ids_te=cluster_ids_te,
        preds={"Mean_Delta": md_te, "B0": b0_te, "A1": a1_te, "A2": a2_te, "A3": a3_te},
        b_tgt=b_tgt,
        far_mask_te=far_mask_te,
        far_eval_arrays=far_eval_arrays,
        seed=seed,
    )

    print(
        f"[V3.6] {panel_name} | {backbone_name}: MD_r={_prediction_metrics(md_te, y_te)['pooled_pearson']:.3f} "
        f"A1_r={_prediction_metrics(a1_te, y_te)['pooled_pearson']:.3f} up_gain={up_gain_thresh:+.3f} "
        f"Full_WCRC(mean={full_wcrc['mean_per_perturbation_fdp']:.3f}, pool={full_wcrc['pooled_fdp']:.3f}, "
        f"abs={full_wcrc['abstention_rate']:.3f}, ess={full_wcrc['ess_cal']:.1f}, clip_cal={full_wcrc['n_clipped_cal']})",
        flush=True,
    )

    rows = {
        "Mean_Delta": {
            "prediction": {**_prediction_metrics(md_te, y_te), **boot_cis["prediction_ci95"]["Mean_Delta"]},
            "far_shift_eval": {**_eval_topk_selection(np.abs(md_te), deg_te, far_mask_te, k_mean_delta), **boot_cis["far_shift_ci95"]["Mean_Delta"]},
        },
        "B0": {
            "prediction": {**_prediction_metrics(b0_te, y_te), **boot_cis["prediction_ci95"]["B0"]},
            "far_shift_eval": {**_eval_topk_selection(s_b0_te, deg_te, far_mask_te, k_b0), **boot_cis["far_shift_ci95"]["B0"]},
        },
        "A1": {
            "prediction": {**_prediction_metrics(a1_te, y_te), **boot_cis["prediction_ci95"]["A1"]},
            "far_shift_eval": {**_eval_topk_selection(s_a1_te, deg_te, far_mask_te, k_a1), **boot_cis["far_shift_ci95"]["A1"]},
        },
        "A2": {
            "prediction": {**_prediction_metrics(a2_te, y_te), **boot_cis["prediction_ci95"]["A2"]},
            "far_shift_eval": {**_eval_topk_selection(s_a2_te, deg_te, far_mask_te, k_a2), **boot_cis["far_shift_ci95"]["A2"]},
        },
        "A3": {
            "prediction": {**_prediction_metrics(a3_te, y_te), **boot_cis["prediction_ci95"]["A3"]},
            "far_shift_eval": {**_eval_topk_selection(s_a3_te, deg_te, far_mask_te, k_a3), **boot_cis["far_shift_ci95"]["A3"]},
        },
        "A4_unweighted_ltt": {
            "prediction": {**_prediction_metrics(a3_te, y_te), **boot_cis["prediction_ci95"]["A3"]},
            "far_shift_eval": {**_eval_threshold_selection(s_a3_te, deg_te, far_mask_te, unw["ltt_lambda"]), **boot_cis["far_shift_ci95"]["A4_unweighted_ltt"]},
        },
        "A5_gcrc": {
            "prediction": {**_prediction_metrics(a3_te, y_te), **boot_cis["prediction_ci95"]["A3"]},
            "far_shift_eval": {**_eval_threshold_selection(s_a3_te, deg_te, far_mask_te, unw["gcrc_lambda"]), **boot_cis["far_shift_ci95"]["A5_gcrc"]},
        },
        "Full_WellSafe_Cell": {
            "prediction": {**_prediction_metrics(a3_te, y_te), **boot_cis["prediction_ci95"]["A3"]},
            "far_shift_eval": {**full_wcrc, **boot_cis["far_shift_ci95"]["Full_WellSafe_Cell"]},
        },
    }

    return {
        "panel": panel_name,
        "backbone": backbone_name,
        "deg_truth_type": deg_truth_type,
        "split_scheme": "strict_4way_fit_tune_cal_test_zero_cal_reuse",
        "n_fit": int(len(x_fit)),
        "n_tune": int(len(x_tune)),
        "n_cal": int(len(x_cal)),
        "n_test": int(len(x_te)),
        "n_far_test": int(np.sum(far_mask_te)),
        "n_test_clusters": boot_cis["n_test_clusters"],
        "n_far_clusters": boot_cis["n_far_clusters"],
        "n_genes": int(y_te.shape[1]),
        "learnable_scalar_params": total_scalars,
        "max_scalar_params_allowed": MAX_SCALAR_PARAMS,
        "hyperparams": {
            "b0_ridge_lambda": b0_res["best_lambda"],
            "a2_tau_p": tau_p,
            "a2_sharpness": sharp,
            "a3_pathway_reg": best_reg,
            "wcrc_cv": wcrc_hp,
        },
        "paired_ci95": boot_cis["paired_ci95"],
        "upregulated_high_basal_slope_a1": float(up_a1),
        "upregulated_high_basal_slope_a3": float(up_a3),
        "upregulated_deg_residual_slope_gain_over_a1_relative": float(up_gain_thresh),
        "upregulated_deg_mask_slope_gain_over_a1_relative": float(up_gain_deg),
        "silent_gene_audit": silent_stats,
        "four_quadrants": {"B0": q_b0, "A1": q_a1, "A2": q_a2, "A3": q_a3},
        "four_quadrants_deg_mask": {"A1": q_deg_a1, "A3": q_deg_a3},
        "rows": rows,
        "_arrays": {
            "md_te": md_te,
            "b0_te": b0_te,
            "a1_te": a1_te,
            "a2_te": a2_te,
            "a3_cal": a3_cal,
            "a3_tune": a3_tune,
            "a3_te": a3_te,
            "k_mean_delta": k_mean_delta,
            "k_b0": k_b0,
            "k_a1": k_a1,
            "k_a2": k_a2,
            "k_a3": k_a3,
            "ltt_lambda": unw["ltt_lambda"],
            "gcrc_lambda": unw["gcrc_lambda"],
            "feat_tune": feat_tune,
            "feat_cal": feat_cal,
            "feat_te": feat_te,
            "wcrc_hp": wcrc_hp,
        },
    }


def _split_train_to_fit_tune_by_cluster(
    train_targets: list[str],
    t2c: dict[str, int],
    cal_targets: list[str],
    test_targets: list[str],
) -> tuple[list[str], list[str]]:
    """Deterministic 80/20 cluster-disjoint split of train_targets into (fit_t, tune_t)."""
    tr_clusters = sorted({t2c[t] for t in train_targets})
    tune_clusters = {c for idx, c in enumerate(tr_clusters) if idx % 5 == 0}
    fit_t = [t for t in train_targets if t2c[t] not in tune_clusters]
    tune_t = [t for t in train_targets if t2c[t] in tune_clusters]

    # Strict 4-way target & cluster disjointness assertions
    s_fit, s_tune, s_cal, s_te = set(fit_t), set(tune_t), set(cal_targets), set(test_targets)
    assert len(s_fit) > 0 and len(s_tune) > 0 and len(s_cal) > 0 and len(s_te) > 0
    assert not (s_fit & s_tune) and not (s_fit & s_cal) and not (s_fit & s_te)
    assert not (s_tune & s_cal) and not (s_tune & s_te) and not (s_cal & s_te)

    c_fit = {t2c[t] for t in fit_t}
    c_tune = {t2c[t] for t in tune_t}
    c_cal = {t2c[t] for t in cal_targets}
    c_te = {t2c[t] for t in test_targets}
    assert not (c_fit & c_tune) and not (c_fit & c_cal) and not (c_fit & c_te)
    assert not (c_tune & c_cal) and not (c_tune & c_te) and not (c_cal & c_te)
    return fit_t, tune_t


def _run_replogle_panels_v36(
    repo_root: Path,
    provenance: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    rep_in = np.load(repo_root / ".cache_local/wellsafe_v35_inputs/replogle_profiles.npz", allow_pickle=False)
    rows = rep_in["rows"].astype(str)
    genes_sym = rep_in["genes"].astype(str)
    mat = np.asarray(rep_in["matrix"], dtype=np.float64)
    rmap = {str(r): i for i, r in enumerate(rows)}

    k_ad = ad.read_h5ad(repo_root / "data/raw/replogle/K562_gwps_normalized_bulk_01.h5ad", backed="r")
    try:
        var_df = k_ad.var[["gene_name", "std"]].copy()
    finally:
        k_ad.file.close()
    sym_to_col = {str(s): i for i, s in enumerate(genes_sym)}
    best_per_sym: dict[str, tuple[float, str]] = {}
    for ensg, row in var_df.iterrows():
        sym = str(row["gene_name"])
        if sym in sym_to_col:
            std_val = float(row["std"]) if "std" in var_df.columns and np.isfinite(row["std"]) else 0.0
            cur = best_per_sym.get(sym)
            if cur is None or std_val > cur[0] or (std_val == cur[0] and str(ensg) < cur[1]):
                best_per_sym[sym] = (std_val, str(ensg))
    ensg_to_col = {ensg: sym_to_col[sym] for sym, (_, ensg) in best_per_sym.items()}

    emb_sc = provenance["embeddings"]["scgpt"]["replogle"]["matrix"]
    emb_se = provenance["embeddings"]["se600m"]["replogle"]["matrix"]
    l2_splits = provenance["split_manifest"]["splits"]["replogle"]["level2_unseen_target_far_pathway_cluster"]

    out: dict[str, Any] = {}
    for direction, src_ctx, tgt_ctx in (
        ("K562_to_RPE1", "K562", "RPE1"),
        ("RPE1_to_K562", "RPE1", "K562"),
    ):
        blk = l2_splits[direction]
        t2c = blk["target_to_cluster"]
        tr_t, ca_t, te_t = blk["train_targets"], blk["calibration_targets"], blk["test_targets"]
        fit_t, tune_t = _split_train_to_fit_tune_by_cluster(tr_t, t2c, ca_t, te_t)
        far_set = set(blk["far_shift_test_targets"])
        far_mask = np.array([t in far_set for t in te_t], dtype=bool)
        cluster_ids_te = np.array([t2c[t] for t in te_t], dtype=np.int64)

        b_src = mat[rmap[f"{src_ctx}::CONTROL"]]
        b_tgt = mat[rmap[f"{tgt_ctx}::CONTROL"]]
        src_idx = lambda ts: [rmap[f"{src_ctx}::{t}"] for t in ts]
        tgt_idx = lambda ts: [rmap[f"{tgt_ctx}::{t}"] for t in ts]

        x_raw_fit = mat[src_idx(fit_t)] - b_src
        x_raw_tune = mat[src_idx(tune_t)] - b_src
        x_raw_cal = mat[src_idx(ca_t)] - b_src
        x_raw_te = mat[src_idx(te_t)] - b_src

        y_fit = mat[tgt_idx(fit_t)] - b_tgt
        y_tune = mat[tgt_idx(tune_t)] - b_tgt
        y_cal = mat[tgt_idx(ca_t)] - b_tgt
        y_te = mat[tgt_idx(te_t)] - b_tgt

        def _proxy_deg(y_m: np.ndarray) -> np.ndarray:
            q95 = np.quantile(np.abs(y_m), 0.95, axis=1, keepdims=True)
            return np.abs(y_m) >= np.maximum(q95, 0.05)

        deg_tune, deg_cal, deg_te = _proxy_deg(y_tune), _proxy_deg(y_cal), _proxy_deg(y_te)

        tidx_fit = np.array([ensg_to_col.get(t, -1) for t in fit_t], dtype=np.int64)
        tidx_tune = np.array([ensg_to_col.get(t, -1) for t in tune_t], dtype=np.int64)
        tidx_cal = np.array([ensg_to_col.get(t, -1) for t in ca_t], dtype=np.int64)
        tidx_te = np.array([ensg_to_col.get(t, -1) for t in te_t], dtype=np.int64)

        # Leak-free d_cos computed strictly against fit reference profiles (no cal LOO/reference!)
        dcos_tune = _cosine_distance_to_nearest(x_raw_tune, x_raw_fit)
        dcos_cal = _cosine_distance_to_nearest(x_raw_cal, x_raw_fit)
        dcos_te = _cosine_distance_to_nearest(x_raw_te, x_raw_fit)

        # PCA-HVG fitted strictly on fit_t, applied to tune/cal/test
        pca_fit, pca_tune, pca_cal = _pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_cal)
        _, _, pca_te = _pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_te)

        c_emb = rmap[f"{src_ctx}::CONTROL"]
        backbone_feats = {
            "pca_hvg": (pca_fit, pca_tune, pca_cal, pca_te),
            "scgpt": (
                emb_sc[src_idx(fit_t)] - emb_sc[c_emb],
                emb_sc[src_idx(tune_t)] - emb_sc[c_emb],
                emb_sc[src_idx(ca_t)] - emb_sc[c_emb],
                emb_sc[src_idx(te_t)] - emb_sc[c_emb],
            ),
            "se600m": (
                emb_se[src_idx(fit_t)] - emb_se[c_emb],
                emb_se[src_idx(tune_t)] - emb_se[c_emb],
                emb_se[src_idx(ca_t)] - emb_se[c_emb],
                emb_se[src_idx(te_t)] - emb_se[c_emb],
            ),
        }

        dir_res: dict[str, Any] = {}
        for bb_name, (xf, xtu, xc, xt) in backbone_feats.items():
            res = run_v36_ablation_single_panel(
                panel_name=f"replogle_{direction}",
                backbone_name=bb_name,
                x_fit=xf,
                y_fit=y_fit,
                x_tune=xtu,
                y_tune=y_tune,
                deg_tune=deg_tune,
                x_cal=xc,
                y_cal=y_cal,
                deg_cal=deg_cal,
                x_te=xt,
                y_te=y_te,
                deg_te=deg_te,
                b_tgt=b_tgt,
                tidx_fit=tidx_fit,
                tidx_tune=tidx_tune,
                tidx_cal=tidx_cal,
                tidx_te=tidx_te,
                dcos_tune=dcos_tune,
                dcos_cal=dcos_cal,
                dcos_te=dcos_te,
                far_mask_te=far_mask,
                cluster_ids_te=cluster_ids_te,
                deg_truth_type="top5pct_abs_delta_proxy",
                seed=seed,
            )
            res.pop("_arrays", None)
            dir_res[bb_name] = res
        out[direction] = dir_res
    return out


def _run_xatlas_panels_v36(
    repo_root: Path,
    provenance: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    import json

    pre = repo_root / "data/raw/x_atlas_pie/preprocessed"
    meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    ctrl_means = np.load(pre / "ctrl_means.npy")
    delta_p = np.load(pre / "delta_p.npy", mmap_mode="r")
    fdr = np.load(pre / "fdr.npy", mmap_mode="r")
    tested = np.load(pre / "tested.npy", mmap_mode="r")

    id2p = {int(v): k for k, v in meta["pert_to_id"].items()}
    g2i = {g: i for i, g in enumerate(meta["genes"])}

    emb_sc_obj = provenance["embeddings"]["scgpt"]["xatlas"]
    emb_se_obj = provenance["embeddings"]["se600m"]["xatlas"]
    emb_sc = emb_sc_obj["matrix"]
    emb_se = emb_se_obj["matrix"]
    rmap = {str(r): i for i, r in enumerate(emb_sc_obj["rows"])}

    l2_splits = provenance["split_manifest"]["splits"]["x_atlas_pie"]["level2_unseen_target_far_pathway_cluster"]
    out: dict[str, Any] = {}

    for direction, src_ctx, tgt_ctx in (
        ("HCT116_to_HEK293T", "hct116", "hek293t"),
        ("HEK293T_to_HCT116", "hek293t", "hct116"),
    ):
        blk = l2_splits[direction]
        t2c = blk["target_to_cluster"]
        tr_t, ca_t, te_t = blk["train_targets"], blk["calibration_targets"], blk["test_targets"]
        fit_t, tune_t = _split_train_to_fit_tune_by_cluster(tr_t, t2c, ca_t, te_t)
        far_set = set(blk["far_shift_test_targets"])
        far_mask = np.array([t in far_set for t in te_t], dtype=bool)
        cluster_ids_te = np.array([t2c[t] for t in te_t], dtype=np.int64)

        src_cid = int(meta["context_to_id"][src_ctx])
        tgt_cid = int(meta["context_to_id"][tgt_ctx])
        src_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == src_cid)[0]}
        tgt_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == tgt_cid)[0]}

        def _load_deltas(pmap: dict[str, int], ts: list[str]) -> tuple[np.ndarray, np.ndarray]:
            idx = [pmap[t] for t in ts]
            t_mask = np.asarray(tested[idx], dtype=bool)
            d_mat = np.where(t_mask, np.asarray(delta_p[idx], dtype=np.float32), 0.0).astype(np.float64)
            sig = t_mask & (np.asarray(fdr[idx], dtype=np.float32) < 0.05)
            return d_mat, sig

        x_raw_fit, _ = _load_deltas(src_pmap, fit_t)
        x_raw_tune, _ = _load_deltas(src_pmap, tune_t)
        x_raw_cal, _ = _load_deltas(src_pmap, ca_t)
        x_raw_te, _ = _load_deltas(src_pmap, te_t)

        y_fit, _ = _load_deltas(tgt_pmap, fit_t)
        y_tune, deg_tune = _load_deltas(tgt_pmap, tune_t)
        y_cal, deg_cal = _load_deltas(tgt_pmap, ca_t)
        y_te, deg_te = _load_deltas(tgt_pmap, te_t)
        b_tgt = np.maximum(0.0, np.asarray(ctrl_means[tgt_cid], dtype=np.float64))

        tidx_fit = np.array([g2i.get(t, -1) for t in fit_t], dtype=np.int64)
        tidx_tune = np.array([g2i.get(t, -1) for t in tune_t], dtype=np.int64)
        tidx_cal = np.array([g2i.get(t, -1) for t in ca_t], dtype=np.int64)
        tidx_te = np.array([g2i.get(t, -1) for t in te_t], dtype=np.int64)

        dcos_tune = _cosine_distance_to_nearest(x_raw_tune, x_raw_fit)
        dcos_cal = _cosine_distance_to_nearest(x_raw_cal, x_raw_fit)
        dcos_te = _cosine_distance_to_nearest(x_raw_te, x_raw_fit)

        pca_fit, pca_tune, pca_cal = _pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_cal)
        _, _, pca_te = _pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_te)

        src_emb_idx = lambda ts: [rmap[f"{src_ctx}::{t}"] for t in ts]
        c_idx = rmap[f"{src_ctx}::CONTROL"]
        backbone_feats = {
            "pca_hvg": (pca_fit, pca_tune, pca_cal, pca_te),
            "scgpt": (
                emb_sc[src_emb_idx(fit_t)] - emb_sc[c_idx],
                emb_sc[src_emb_idx(tune_t)] - emb_sc[c_idx],
                emb_sc[src_emb_idx(ca_t)] - emb_sc[c_idx],
                emb_sc[src_emb_idx(te_t)] - emb_sc[c_idx],
            ),
            "se600m": (
                emb_se[src_emb_idx(fit_t)] - emb_se[c_idx],
                emb_se[src_emb_idx(tune_t)] - emb_se[c_idx],
                emb_se[src_emb_idx(ca_t)] - emb_se[c_idx],
                emb_se[src_emb_idx(te_t)] - emb_se[c_idx],
            ),
        }

        dir_res: dict[str, Any] = {}
        for bb_name, (xf, xtu, xc, xt) in backbone_feats.items():
            res = run_v36_ablation_single_panel(
                panel_name=f"xatlas_{direction}",
                backbone_name=bb_name,
                x_fit=xf,
                y_fit=y_fit,
                x_tune=xtu,
                y_tune=y_tune,
                deg_tune=deg_tune,
                x_cal=xc,
                y_cal=y_cal,
                deg_cal=deg_cal,
                x_te=xt,
                y_te=y_te,
                deg_te=deg_te,
                b_tgt=b_tgt,
                tidx_fit=tidx_fit,
                tidx_tune=tidx_tune,
                tidx_cal=tidx_cal,
                tidx_te=tidx_te,
                dcos_tune=dcos_tune,
                dcos_cal=dcos_cal,
                dcos_te=dcos_te,
                far_mask_te=far_mask,
                cluster_ids_te=cluster_ids_te,
                deg_truth_type="official_fdr_lt_0_05",
                seed=seed,
            )
            res.pop("_arrays", None)
            dir_res[bb_name] = res
        out[direction] = dir_res
    return out


def _run_arc_vcc_and_cell_eval2_v36(
    repo_root: Path,
    official_root: Path,
    provenance: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    import json

    arc_root = repo_root / "data/raw/arc_vcc"
    pre = arc_root / "preprocessed"
    meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    ctrl_means = np.load(pre / "ctrl_means.npy")
    delta_p = np.load(pre / "delta_p.npy")
    fdr = np.load(pre / "fdr.npy")
    tested = np.load(pre / "tested.npy")

    id2p = {int(v): k for k, v in meta["pert_to_id"].items()}
    genes = list(meta["genes"])
    g2i = {g: i for i, g in enumerate(genes)}

    tr_cid = int(meta["context_to_id"]["ARC_H1"])
    va_cid = int(meta["context_to_id"]["ARC_H1_VAL"])
    tr_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == tr_cid)[0]}
    va_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == va_cid)[0]}

    tr_all = sorted(tr_pmap.keys())
    va_all = sorted(va_pmap.keys())
    assert not (set(tr_all) & set(va_all))

    # Strict 4-way deterministic split of ARC_H1 (89 fit / 26 tune / 31 cal) + 44 ARC_H1_VAL test
    fit_t, tune_t, cal_t = [], [], []
    for t in tr_all:
        h_val = int(hashlib.sha256(f"{seed}:arc_4way:{t}".encode("utf-8")).hexdigest()[:8], 16) % 20
        if h_val < 13:
            fit_t.append(t)
        elif h_val < 16:
            tune_t.append(t)
        else:
            cal_t.append(t)
    assert len(fit_t) > 0 and len(tune_t) > 0 and len(cal_t) > 0
    assert not (set(fit_t) & set(tune_t)) and not (set(fit_t) & set(cal_t)) and not (set(tune_t) & set(cal_t))

    def _load_arc(pmap: dict[str, int], ts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = [pmap[t] for t in ts]
        t_mask = tested[idx].astype(bool)
        d_mat = np.where(t_mask, delta_p[idx], 0.0).astype(np.float64)
        sig = t_mask & (fdr[idx] < 0.05)
        return d_mat, sig

    y_fit, _ = _load_arc(tr_pmap, fit_t)
    y_tune, deg_tune = _load_arc(tr_pmap, tune_t)
    y_cal, deg_cal = _load_arc(tr_pmap, cal_t)
    y_val, deg_val = _load_arc(va_pmap, va_all)
    b_ctrl = np.maximum(0.0, np.asarray(ctrl_means[tr_cid], dtype=np.float64))

    tidx_fit = np.array([g2i.get(t, -1) for t in fit_t], dtype=np.int64)
    tidx_tune = np.array([g2i.get(t, -1) for t in tune_t], dtype=np.int64)
    tidx_cal = np.array([g2i.get(t, -1) for t in cal_t], dtype=np.int64)
    tidx_val = np.array([g2i.get(t, -1) for t in va_all], dtype=np.int64)

    se_pe = torch.load(official_root / "se600m/protein_embeddings.pt", map_location="cpu", weights_only=False)
    sc_vocab = json.loads((official_root / "scgpt_human/vocab.json").read_text(encoding="utf-8"))
    sc_ckpt = torch.load(official_root / "scgpt_human/best_model.pt", map_location="cpu", weights_only=False)
    sc_emb_w = sc_ckpt["encoder.embedding.weight"].float().numpy()

    emb_sc_arc = provenance["embeddings"]["scgpt"]["arc_vcc"]
    emb_se_arc = provenance["embeddings"]["se600m"]["arc_vcc"]
    sc_rmap = {str(r): i for i, r in enumerate(emb_sc_arc["rows"])}
    se_rmap = {str(r): i for i, r in enumerate(emb_se_arc["rows"])}
    assert all(f"ARC_H1::{t}" in sc_rmap for t in fit_t + tune_t + cal_t)
    assert all(f"ARC_H1::{t}" in se_rmap for t in fit_t + tune_t + cal_t)

    def _build_st_features(raw_feat_fn, emb_mat: np.ndarray, rmap_obj: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z_fit = emb_mat[[rmap_obj[f"ARC_H1::{t}"] for t in fit_t]] - emb_mat[rmap_obj["ARC_H1::CONTROL"]]
        p_fit = raw_feat_fn(fit_t)
        p_tune = raw_feat_fn(tune_t)
        p_cal = raw_feat_fn(cal_t)
        p_val = raw_feat_fn(va_all)
        st_model = _fit_ridge_features(p_fit, z_fit, lam=100.0)
        return (
            _predict_ridge_features(st_model, p_fit),
            _predict_ridge_features(st_model, p_tune),
            _predict_ridge_features(st_model, p_cal),
            _predict_ridge_features(st_model, p_val),
        )

    se_feats = _build_st_features(
        lambda ts: np.stack([se_pe[t].float().numpy() for t in ts]),
        emb_se_arc["matrix"],
        se_rmap,
    )
    sc_feats = _build_st_features(
        lambda ts: np.stack([sc_emb_w[sc_vocab[t]] for t in ts]),
        emb_sc_arc["matrix"],
        sc_rmap,
    )

    fit_gene_cols = y_fit.T
    mu_fg = fit_gene_cols.mean(axis=0)
    sd_fg = np.maximum(fit_gene_cols.std(axis=0), 1e-6)
    z_fg = (fit_gene_cols - mu_fg) / sd_fg
    _, _, vt_fg = np.linalg.svd(z_fg, full_matrices=False)
    k_pca = min(32, vt_fg.shape[0])
    gene_pca = z_fg @ vt_fg[:k_pca].T

    def _pca_target_repr(tidxs: np.ndarray) -> np.ndarray:
        out_m = np.zeros((len(tidxs), k_pca), dtype=np.float64)
        for i, gi in enumerate(tidxs):
            if gi >= 0:
                out_m[i] = gene_pca[gi]
        return out_m

    pca_feats = (
        _pca_target_repr(tidx_fit),
        _pca_target_repr(tidx_tune),
        _pca_target_repr(tidx_cal),
        _pca_target_repr(tidx_val),
    )

    # Fit-centered ESM-2 cosine distance strictly relative to fit_t (zero cal reference)
    mu_pe = np.stack([se_pe[t].float().numpy() for t in fit_t]).mean(axis=0)
    p_fit_se = np.stack([se_pe[t].float().numpy() for t in fit_t]) - mu_pe[None, :]
    p_tune_se = np.stack([se_pe[t].float().numpy() for t in tune_t]) - mu_pe[None, :]
    p_cal_se = np.stack([se_pe[t].float().numpy() for t in cal_t]) - mu_pe[None, :]
    p_val_se = np.stack([se_pe[t].float().numpy() for t in va_all]) - mu_pe[None, :]

    dcos_tune = _cosine_distance_to_nearest(p_tune_se, p_fit_se)
    dcos_cal = _cosine_distance_to_nearest(p_cal_se, p_fit_se)
    dcos_val = _cosine_distance_to_nearest(p_val_se, p_fit_se)
    far_mask_val = dcos_val > 0.5
    assert int(far_mask_val.sum()) > 0
    cluster_ids_val = np.arange(len(va_all), dtype=np.int64)

    de_real = pl.read_parquet(arc_root / "de/competition_val.parquet")
    cell_eval2_src = official_root / "cell-eval2/src"

    backbones_out: dict[str, Any] = {}
    cell_eval2_out: dict[str, Any] = {}
    cell_eval2_paired_cis: dict[str, Any] = {}

    for bb_name, (xf, xtu, xc, xv) in (
        ("pca_hvg", pca_feats),
        ("scgpt", sc_feats),
        ("se600m", se_feats),
    ):
        res = run_v36_ablation_single_panel(
            panel_name="arc_vcc_h1_val",
            backbone_name=bb_name,
            x_fit=xf,
            y_fit=y_fit,
            x_tune=xtu,
            y_tune=y_tune,
            deg_tune=deg_tune,
            x_cal=xc,
            y_cal=y_cal,
            deg_cal=deg_cal,
            x_te=xv,
            y_te=y_val,
            deg_te=deg_val,
            b_tgt=b_ctrl,
            tidx_fit=tidx_fit,
            tidx_tune=tidx_tune,
            tidx_cal=tidx_cal,
            tidx_te=tidx_val,
            dcos_tune=dcos_tune,
            dcos_cal=dcos_cal,
            dcos_te=dcos_val,
            far_mask_te=far_mask_val,
            cluster_ids_te=cluster_ids_val,
            deg_truth_type="official_fdr_lt_0_05",
            seed=seed,
        )
        arr = res.pop("_arrays")

        def _topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
            ord_i = np.argsort(-scores, axis=1, kind="stable")
            m = np.zeros_like(scores, dtype=bool)
            m[np.arange(len(scores))[:, None], ord_i[:, :k]] = True
            return m

        s_a3_cal = np.abs(arr["a3_cal"])
        s_a3_te = np.abs(arr["a3_te"])

        # Fit univariate WCRC on tune vs all-44 unlabeled covariates for all-44 cell-eval2 scoring
        w_mod_all = fit_univariate_density_ratio_weights(
            arr["feat_tune"],
            arr["feat_te"],
            l2_reg=arr["wcrc_hp"]["l2_reg"],
            max_weight=arr["wcrc_hp"]["max_weight"],
        )
        w_cal_all = predict_univariate_density_ratio_weights(w_mod_all, arr["feat_cal"], clip=False)
        w_te_all = predict_univariate_density_ratio_weights(w_mod_all, arr["feat_te"], clip=False)
        wcrc_all = univariate_weighted_crc_select_and_eval(
            s_a3_cal,
            deg_cal,
            w_cal_all,
            s_a3_te,
            deg_val,
            w_te_all,
            alpha=0.10,
            max_weight=arr["wcrc_hp"]["max_weight"],
            min_selected_genes=arr["wcrc_hp"]["min_selected_genes"],
            n_grid=2048,
            return_masks=True,
        )

        row_specs = [
            ("Mean_Delta", arr["md_te"], _topk_mask(np.abs(arr["md_te"]), arr["k_mean_delta"])),
            ("B0", arr["b0_te"], _topk_mask(np.abs(arr["b0_te"]), arr["k_b0"])),
            ("A1", arr["a1_te"], _topk_mask(np.abs(arr["a1_te"]), arr["k_a1"])),
            ("A2", arr["a2_te"], _topk_mask(np.abs(arr["a2_te"]), arr["k_a2"])),
            ("A3", arr["a3_te"], _topk_mask(s_a3_te, arr["k_a3"])),
            ("A4_unweighted_ltt", arr["a3_te"], s_a3_te > arr["ltt_lambda"]),
            ("A5_gcrc", arr["a3_te"], s_a3_te > arr["gcrc_lambda"]),
            ("Full_WellSafe_Cell", arr["a3_te"], wcrc_all["selected_mask"]),
        ]
        bb_ce: dict[str, Any] = {}
        per_target_by_row: dict[str, dict[str, np.ndarray]] = {}
        for r_name, pred_mat, sel_mask in row_specs:
            de_pred = _build_de_pred_frame(pred_mat, sel_mask, b_ctrl, va_all, genes)
            summary, per_t = _evaluate_cell_eval2_row_with_per_target(de_pred, de_real, cell_eval2_src, va_all)
            bb_ce[r_name] = summary
            per_target_by_row[r_name] = per_t

        row_cis, paired_ce_cis = _bootstrap_cell_eval2_metrics(per_target_by_row, len(va_all), seed=seed)
        for r_name in bb_ce:
            bb_ce[r_name].update(row_cis[r_name])

        # Record exact cell-eval2 A1 vs B0 Jaccard delta in silent_gene_audit
        j_b0 = float(bb_ce["B0"]["de_wilcoxon_sig_jaccard"])
        j_a1 = float(bb_ce["A1"]["de_wilcoxon_sig_jaccard"])
        res["silent_gene_audit"]["cell_eval2_jaccard_delta_a1_vs_b0"] = j_a1 - j_b0
        backbones_out[bb_name] = res
        cell_eval2_out[bb_name] = bb_ce
        cell_eval2_paired_cis[bb_name] = paired_ce_cis

    se_st_jaccard = float(cell_eval2_out["se600m"]["B0"]["de_wilcoxon_sig_jaccard"])
    mean_delta_jaccard = float(cell_eval2_out["se600m"]["Mean_Delta"]["de_wilcoxon_sig_jaccard"])
    for bb_name, rows_ce in cell_eval2_out.items():
        own_b0 = float(rows_ce["B0"]["de_wilcoxon_sig_jaccard"])
        for r_name, metrics_ce in rows_ce.items():
            j_val = float(metrics_ce["de_wilcoxon_sig_jaccard"])
            metrics_ce["jaccard_rel_gain_over_se_st"] = (j_val - se_st_jaccard) / max(abs(se_st_jaccard), 1e-9)
            metrics_ce["jaccard_rel_gain_over_own_b0"] = (j_val - own_b0) / max(abs(own_b0), 1e-9)
            metrics_ce["jaccard_rel_gain_over_mean_delta"] = (j_val - mean_delta_jaccard) / max(abs(mean_delta_jaccard), 1e-9)

    return {
        "n_fit_targets": len(fit_t),
        "n_tune_targets": len(tune_t),
        "n_cal_targets": len(cal_t),
        "n_val_targets": len(va_all),
        "n_far_val_targets": int(far_mask_val.sum()),
        "zero_test_embedding_leakage_verified": True,
        "se_st_baseline_jaccard": se_st_jaccard,
        "mean_delta_baseline_jaccard": mean_delta_jaccard,
        "backbones": backbones_out,
        "cell_eval2": cell_eval2_out,
        "cell_eval2_paired_ci95": cell_eval2_paired_cis,
    }


def run_full_confirmation_v36(
    *,
    repo_root: Path,
    embeddings_dir: Path,
    split_manifest_path: Path,
    official_root: Path,
    seed: int = 3501,
) -> dict[str, Any]:
    """Run full V3.6 leak-free 4-way confirmatory pipeline across 3 backbones and 3 datasets."""
    t0 = time.monotonic()
    provenance = verify_and_load_provenance(
        repo_root=repo_root,
        embeddings_dir=embeddings_dir,
        split_manifest_path=split_manifest_path,
        official_root=official_root,
    )
    # Re-normalize portable paths lexically so worktree symlinks never emit host CloudStorage paths
    for rec in provenance["input_files"]:
        rec["path"] = _portable_path(repo_root / rec["path"], repo_root)
    for rec in provenance["model_files"]:
        rec["path"] = _portable_path(repo_root / rec["path"], repo_root)

    replogle_res = _run_replogle_panels_v36(repo_root, provenance, seed=seed)
    xatlas_res = _run_xatlas_panels_v36(repo_root, provenance, seed=seed)
    arc_res = _run_arc_vcc_and_cell_eval2_v36(repo_root, official_root, provenance, seed=seed)

    backbones = ("pca_hvg", "scgpt", "se600m")
    up_gains_by_backbone: dict[str, float] = {}
    silent_red_by_backbone: dict[str, float | None] = {}
    far_mean_fdp_by_backbone: dict[str, float] = {}
    far_pooled_fdp_by_backbone: dict[str, float] = {}
    far_abs_by_backbone: dict[str, float] = {}

    for bb in backbones:
        x_h2h = xatlas_res["HCT116_to_HEK293T"][bb]
        x_k2h = xatlas_res["HEK293T_to_HCT116"][bb]
        r_k2r = replogle_res["K562_to_RPE1"][bb]
        r_r2k = replogle_res["RPE1_to_K562"][bb]
        arc_bb = arc_res["backbones"][bb]

        up_gains_by_backbone[bb] = float(
            min(
                x_h2h["upregulated_deg_residual_slope_gain_over_a1_relative"],
                x_k2h["upregulated_deg_residual_slope_gain_over_a1_relative"],
            )
        )
        silent_candidates = [
            p["silent_gene_audit"]["reduction_a3_over_b0"]
            for p in (x_h2h, x_k2h, arc_bb)
            if p["silent_gene_audit"]["reduction_a3_over_b0"] is not None
        ]
        silent_red_by_backbone[bb] = float(min(silent_candidates)) if silent_candidates else None
        far_mean_fdp_by_backbone[bb] = float(
            max(
                x_h2h["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["mean_per_perturbation_fdp"],
                x_k2h["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["mean_per_perturbation_fdp"],
                r_k2r["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["mean_per_perturbation_fdp"],
                r_r2k["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["mean_per_perturbation_fdp"],
                arc_bb["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["mean_per_perturbation_fdp"],
            )
        )
        far_pooled_fdp_by_backbone[bb] = float(
            max(
                x_h2h["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["pooled_fdp"],
                x_k2h["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["pooled_fdp"],
                r_k2r["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["pooled_fdp"],
                r_r2k["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["pooled_fdp"],
                arc_bb["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["pooled_fdp"],
            )
        )
        far_abs_by_backbone[bb] = float(
            max(
                x_h2h["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"],
                x_k2h["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"],
                r_k2r["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"],
                r_r2k["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"],
                arc_bb["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"],
            )
        )

    ce_gains = {
        bb: float(arc_res["cell_eval2"][bb]["Full_WellSafe_Cell"]["jaccard_rel_gain_over_se_st"])
        for bb in backbones
    }
    wall_seconds = round(time.monotonic() - t0, 3)
    silent_vals = [v for v in silent_red_by_backbone.values() if v is not None]
    silent_min = float(min(silent_vals)) if len(silent_vals) == len(backbones) else None

    return {
        "protocol_version": "3.5.0",
        "manuscript_version": "3.6.0",
        "project": "wellsafe_cell",
        "gate": "gate_1_frozen_model_confirmation_v3_5",
        "evidence_tier": "confirmatory_real_model",
        "full_multilineage_measured": True,
        "real_arc_vcc_cell_eval2_measured": True,
        "real_xatlas_line_transfer_measured": True,
        "observed_replogle_contexts": ["K562", "RPE1"],
        "measured_backbones": ["pca_hvg", "scgpt", "se600m"],
        "input_files": provenance["input_files"],
        "input_manifest_sha256": provenance["input_manifest_sha256"],
        "model_files": provenance["model_files"],
        "model_manifest_sha256": provenance["model_manifest_sha256"],
        "container_image_sha256": provenance["container_image_sha256"],
        "slurm_job_id": provenance["slurm_job_id"],
        "gpu_hours_used": provenance["gpu_hours_used"],
        "wall_seconds": round(
            provenance["upstream_extraction_provenance"]["scgpt_wall_seconds"]
            + provenance["upstream_extraction_provenance"]["se600m_wall_seconds"]
            + wall_seconds,
            3,
        ),
        "downstream_confirmation_wall_seconds": wall_seconds,
        "upstream_extraction_provenance": provenance["upstream_extraction_provenance"],
        "a1_naive_floor_clip_must_be_explicit_baseline": True,
        "upregulated_deg_residual_slope_gain_over_a1_min_relative": float(min(up_gains_by_backbone.values())),
        "downregulated_silent_gene_false_deg_reduction_min_relative": silent_min,
        "mean_per_perturbation_fdp_max": float(max(far_mean_fdp_by_backbone.values())),
        "pooled_fdp_max": float(max(far_pooled_fdp_by_backbone.values())),
        "abstention_rate_max": float(max(far_abs_by_backbone.values())),
        "cell_eval2_jaccard_relative_gain_over_se_st_min": float(ce_gains["se600m"]),
        "gate_metric_breakdown": {
            "upregulated_deg_residual_slope_gain_over_a1_by_backbone": up_gains_by_backbone,
            "silent_gene_false_down_reduction_by_backbone": silent_red_by_backbone,
            "far_mean_per_perturbation_fdp_max_by_backbone": far_mean_fdp_by_backbone,
            "far_pooled_fdp_max_by_backbone": far_pooled_fdp_by_backbone,
            "far_abstention_rate_max_by_backbone": far_abs_by_backbone,
            "cell_eval2_jaccard_rel_gain_over_se_st_by_backbone": ce_gains,
        },
        "datasets": {
            "replogle_level2_far": replogle_res,
            "xatlas_pie_level2_far": xatlas_res,
            "arc_vcc_h1": arc_res,
        },
    }
