"""Unified leak-free 4-way evaluator for Paper 1 (WellSafe-Cell) Stage 2 multi-architecture models.

Evaluates any perturbation model family's predictions (tune / cal / test) under the exact
V3.6 strict 4-way (fit / tune / cal / test, zero cal reuse) statistical hygiene protocol:
  1. Mean_Delta (fit-only constant predictor mu_{y,fit})
  2. Raw (unclipped model output, Top-K selected strictly on tune)
  3. A1_Floor (zero-parameter Theorem 1B physical support projection P_{>= -b_tgt})
  4. A4_LTT / A5_gCRC (single-use cal unweighted calibration on |A1_Floor|)
  5. Full_WCRC (Theorem 1C exact univariate OOF logistic density-ratio WCRC at alpha=0.10)

Also computes B=1,000 perturbation-cluster Bootstrap 95% CIs, paired deltas against
Mean_Delta / Raw / optional SE600M_B0 reference, Theorem 1B silent-gene & MSE contraction
audits, and official Arc VCC cell-eval2 scoring (both unified Top-K/WCRC and optional native
single-cell Wilcoxon DE tables).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from projects.regulon_rank_cp.src.gate0_stats import calibrate_unweighted
from projects.regulon_rank_cp.src.operators import (
    _build_envelope_grid_v36,
    _precompute_envelope_matrix_v36,
    fit_univariate_density_ratio_weights,
    floor_project,
    predict_univariate_density_ratio_weights,
    univariate_weighted_crc_select_and_eval,
)

BOOTSTRAP_DRAWS = 1000


def _ci95(arr: np.ndarray) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]


def prediction_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compute pooled Pearson r, mean per-target Pearson r, and RMSE."""
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    pooled_r = (
        float(np.corrcoef(p.ravel(), y.ravel())[0, 1])
        if np.std(p) > 1e-12 and np.std(y) > 1e-12
        else 0.0
    )
    per_r = []
    for i in range(len(p)):
        if np.std(p[i]) > 1e-12 and np.std(y[i]) > 1e-12:
            per_r.append(float(np.corrcoef(p[i], y[i])[0, 1]))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    return {
        "pooled_pearson": pooled_r,
        "mean_target_pearson": float(np.mean(per_r)) if per_r else 0.0,
        "rmse": rmse,
    }


def evaluate_four_quadrants(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    basal: np.ndarray,
    effect_thresh: float = 0.05,
) -> dict[str, dict[str, float | int]]:
    """Compute V3.3-V3.6 4-quadrant slope Cov(true, pred)/Var(true) on |true| > effect_thresh."""
    pred = np.asarray(pred_delta, dtype=np.float64)
    truth = np.asarray(true_delta, dtype=np.float64)
    b = np.asarray(basal, dtype=np.float64)
    if b.ndim == 1:
        b = np.broadcast_to(b, truth.shape)
    b_med = float(np.median(b[0]))
    high_b = b > b_med
    out: dict[str, dict[str, float | int]] = {}
    for d_name, d_mask in (
        ("upregulated", (np.abs(truth) > effect_thresh) & (truth > 0.0)),
        ("downregulated", (np.abs(truth) > effect_thresh) & (truth < 0.0)),
    ):
        for b_name, b_mask in (("high_basal", high_b), ("low_basal", ~high_b)):
            m = d_mask & b_mask
            n_m = int(np.sum(m))
            if n_m < 10:
                out[f"{d_name}__{b_name}"] = {"n": n_m, "slope": 0.0}
                continue
            x = truth[m]
            y = pred[m]
            vx = float(np.var(x))
            slope = float(np.cov(x, y, ddof=0)[0, 1] / vx) if vx > 1e-12 else 0.0
            out[f"{d_name}__{b_name}"] = {"n": n_m, "slope": slope}
    return out


def evaluate_deg_quadrant_slope(
    pred: np.ndarray,
    truth: np.ndarray,
    is_deg: np.ndarray,
    basal: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute residual slope Cov(truth, pred)/Var(truth) restricted to significant DEG entries."""
    b_med = float(np.median(basal))
    high_b = basal > b_med
    out: dict[str, dict[str, float | int]] = {}
    for d_name, d_mask in (("upregulated", is_deg & (truth > 0.0)), ("downregulated", is_deg & (truth < 0.0))):
        for b_name, b_mask in (("high_basal", high_b), ("low_basal", ~high_b)):
            m = d_mask & b_mask[None, :]
            n_m = int(np.sum(m))
            if n_m < 10:
                out[f"{d_name}__{b_name}"] = {"n": n_m, "slope": 0.0}
                continue
            x = truth[m]
            y = pred[m]
            vx = float(np.var(x))
            slope = float(np.cov(x, y, ddof=0)[0, 1] / vx) if vx > 1e-12 else 0.0
            out[f"{d_name}__{b_name}"] = {"n": n_m, "slope": slope}
    return out


def select_best_topk(tune_scores: np.ndarray, tune_deg: np.ndarray) -> int:
    """Select fixed Top-K maximizing mean Jaccard strictly on tune fold."""
    best_k = 50
    best_j = -1.0
    n_tune, g = tune_scores.shape
    order = np.argsort(-tune_scores, axis=1, kind="stable")
    for k in (10, 25, 50, 100, 250, 500, 1000, 2000):
        if k > g:
            continue
        sel = np.zeros_like(tune_deg, dtype=bool)
        sel[np.arange(n_tune)[:, None], order[:, :k]] = True
        tp = np.sum(sel & tune_deg, axis=1)
        un = np.sum(sel | tune_deg, axis=1)
        j = float(np.mean(np.where(un == 0, 1.0, tp / np.maximum(un, 1))))
        if j > best_j:
            best_j = j
            best_k = k
    return best_k


def eval_topk_selection(
    scores: np.ndarray,
    is_deg: np.ndarray,
    far_mask: np.ndarray,
    k: int,
) -> dict[str, Any]:
    s_far = scores[far_mask]
    d_far = is_deg[far_mask]
    if len(s_far) == 0:
        return {"k": int(k), "n_test": 0, "mean_per_perturbation_fdp": 0.0, "pooled_fdp": 0.0, "abstention_rate": 0.0}
    order = np.argsort(-s_far, axis=1, kind="stable")
    sel = np.zeros_like(d_far, dtype=bool)
    sel[np.arange(len(s_far))[:, None], order[:, :k]] = True
    n_sel = np.sum(sel, axis=1)
    n_fp = np.sum(sel & (~d_far), axis=1)
    fdps = n_fp / np.maximum(n_sel, 1)
    tot_sel = int(np.sum(n_sel))
    tot_fp = int(np.sum(n_fp))
    return {
        "k": int(k),
        "n_test": int(len(s_far)),
        "mean_per_perturbation_fdp": float(np.mean(fdps)),
        "pooled_fdp": float(tot_fp / tot_sel) if tot_sel > 0 else 0.0,
        "abstention_rate": 0.0,
        "total_selected": tot_sel,
        "total_false": tot_fp,
    }


def eval_threshold_selection(
    scores: np.ndarray,
    is_deg: np.ndarray,
    far_mask: np.ndarray,
    lam: float,
) -> dict[str, Any]:
    s_far = scores[far_mask]
    d_far = is_deg[far_mask]
    if len(s_far) == 0:
        return {"lambda": float(lam), "n_test": 0, "mean_per_perturbation_fdp": 0.0, "pooled_fdp": 0.0, "abstention_rate": 0.0}
    sel = s_far > lam
    n_sel = np.sum(sel, axis=1)
    n_fp = np.sum(sel & (~d_far), axis=1)
    fdps = np.where(n_sel > 0, n_fp / np.maximum(n_sel, 1), 0.0)
    tot_sel = int(np.sum(n_sel))
    tot_fp = int(np.sum(n_fp))
    return {
        "lambda": float(lam),
        "n_test": int(len(s_far)),
        "mean_per_perturbation_fdp": float(np.mean(fdps)),
        "pooled_fdp": float(tot_fp / tot_sel) if tot_sel > 0 else 0.0,
        "abstention_rate": float(np.mean(n_sel == 0)),
        "total_selected": tot_sel,
        "total_false": tot_fp,
    }


def silent_gene_audit_stage2(
    pred_raw: np.ndarray,
    pred_a1: np.ndarray,
    y_te: np.ndarray,
    b_tgt: np.ndarray,
    deg_te: np.ndarray,
    far_mask_te: np.ndarray,
    k_raw: int,
    k_a1: int,
    silent_thresh: float = 0.05,
    down_thresh: float = -0.05,
) -> dict[str, Any]:
    """Audit Theorem 1B physical support violations, severe negative calls, Top-K delta, and L2 contraction."""
    silent_cols = b_tgt <= silent_thresh
    n_silent = int(np.sum(silent_cols))
    if n_silent == 0:
        c_raw = c_a1 = c05_raw = c05_a1 = 0
        red_a1 = None
    else:
        b_sil = b_tgt[None, silent_cols]
        c_raw = int(np.sum(b_sil + pred_raw[:, silent_cols] < -1e-6))
        c_a1 = int(np.sum(b_sil + pred_a1[:, silent_cols] < -1e-6))
        c05_raw = int(np.sum(pred_raw[:, silent_cols] < down_thresh))
        c05_a1 = int(np.sum(pred_a1[:, silent_cols] < down_thresh))
        red_a1 = float(1.0 - c_a1 / c_raw) if c_raw > 0 else None

    topk_raw = eval_topk_selection(np.abs(pred_raw), deg_te, far_mask_te, k_raw)
    topk_a1 = eval_topk_selection(np.abs(pred_a1), deg_te, far_mask_te, k_a1)
    fp_raw = int(topk_raw.get("total_false", 0))
    fp_a1 = int(topk_a1.get("total_false", 0))
    topk_red = float(1.0 - fp_a1 / fp_raw) if fp_raw > 0 else 0.0

    # Theorem 1B L2 contraction on test entries
    err_raw = np.sum((pred_raw - y_te) ** 2, axis=1)
    err_a1 = np.sum((pred_a1 - y_te) ** 2, axis=1)
    l2_contraction = float(np.mean(err_raw - err_a1))
    all_support_violations_raw = int(np.sum(b_tgt[None, :] + pred_raw < -1e-6))
    all_support_violations_a1 = int(np.sum(b_tgt[None, :] + pred_a1 < -1e-6))

    return {
        "n_silent_genes": n_silent,
        "silent_thresh": silent_thresh,
        "down_thresh": down_thresh,
        "all_support_violations_raw": all_support_violations_raw,
        "all_support_violations_a1": all_support_violations_a1,
        "false_down_raw": c_raw,
        "false_down_a1": c_a1,
        "false_down_lt_neg005_raw": c05_raw,
        "false_down_lt_neg005_a1": c05_a1,
        "reduction_a1_over_raw": red_a1,
        "topk_false_deg_raw": fp_raw,
        "topk_false_deg_a1": fp_a1,
        "topk_false_deg_reduction_a1_over_raw": topk_red,
        "l2_squared_contraction_mean": l2_contraction,
    }


def select_univariate_wcrc_hyperparams_tune_cv(
    tune_scores: np.ndarray,
    tune_is_true_deg: np.ndarray,
    tune_features: np.ndarray,
    tgt_features_unlabeled: np.ndarray,
    *,
    alpha: float = 0.10,
    seed: int = 3501,
    n_grid: int = 512,
) -> dict[str, Any]:
    """Select univariate OOF WCRC hyperparameters strictly via CV inside tune fold (zero cal reuse)."""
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


def cluster_bootstrap_stage2(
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
    """Compute exact B=1,000 perturbation-cluster bootstrap 95% CIs via sufficient statistics."""
    uniq_clusters, inv = np.unique(cluster_ids_te, return_inverse=True)
    n_c = len(uniq_clusters)
    n_g = y_te.shape[1]
    cluster_sizes = np.bincount(inv, minlength=n_c).astype(np.float64)

    pred_stats: dict[str, dict[str, np.ndarray]] = {}
    for name, p in preds.items():
        n_entries = cluster_sizes * float(n_g)
        s_p = np.bincount(inv, weights=np.sum(p, axis=1), minlength=n_c)
        s_y = np.bincount(inv, weights=np.sum(y_te, axis=1), minlength=n_c)
        s_pp = np.bincount(inv, weights=np.sum(p * p, axis=1), minlength=n_c)
        s_yy = np.bincount(inv, weights=np.sum(y_te * y_te, axis=1), minlength=n_c)
        s_py = np.bincount(inv, weights=np.sum(p * y_te, axis=1), minlength=n_c)
        r_row = np.zeros(len(p), dtype=np.float64)
        for i in range(len(p)):
            if np.std(p[i]) > 1e-12 and np.std(y_te[i]) > 1e-12:
                r_row[i] = float(np.corrcoef(p[i], y_te[i])[0, 1])
        s_r = np.bincount(inv, weights=r_row, minlength=n_c)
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

    b_med = float(np.median(b_tgt))
    high_b = (b_tgt > b_med)[None, :]
    up_mask = (np.abs(y_te) > 0.05) & (y_te > 0.0) & high_b

    def _slope_cluster_stats(p: np.ndarray) -> dict[str, np.ndarray]:
        n_m = np.bincount(inv, weights=np.sum(up_mask, axis=1), minlength=n_c).astype(np.float64)
        sx = np.bincount(inv, weights=np.sum(np.where(up_mask, y_te, 0.0), axis=1), minlength=n_c)
        sy_p = np.bincount(inv, weights=np.sum(np.where(up_mask, p, 0.0), axis=1), minlength=n_c)
        sxx = np.bincount(inv, weights=np.sum(np.where(up_mask, y_te * y_te, 0.0), axis=1), minlength=n_c)
        sxy = np.bincount(inv, weights=np.sum(np.where(up_mask, y_te * p, 0.0), axis=1), minlength=n_c)
        return {"n": n_m, "sx": sx, "sy": sy_p, "sxx": sxx, "sxy": sxy}

    slope_raw_st = _slope_cluster_stats(preds["Raw"])
    slope_a1_st = _slope_cluster_stats(preds["A1_Floor"])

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

    boot_pred = {name: _boot_pred(st) for name, st in pred_stats.items()}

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

    s_raw_b = _boot_slope(slope_raw_st)
    s_a1_b = _boot_slope(slope_a1_st)

    pred_ci = {}
    for name, (rp, rt, rm) in boot_pred.items():
        pred_ci[name] = {
            "pooled_pearson_ci95": _ci95(rp),
            "mean_target_pearson_ci95": _ci95(rt),
            "rmse_ci95": _ci95(rm),
        }
    pred_ci["Raw"]["up_high_basal_slope_ci95"] = _ci95(s_raw_b)
    pred_ci["A1_Floor"]["up_high_basal_slope_ci95"] = _ci95(s_a1_b)

    paired_ci = {
        "Raw_minus_Mean_Delta_pooled_pearson_ci95": _ci95(boot_pred["Raw"][0] - boot_pred["Mean_Delta"][0]),
        "Raw_minus_Mean_Delta_mean_target_pearson_ci95": _ci95(boot_pred["Raw"][1] - boot_pred["Mean_Delta"][1]),
        "A1_Floor_minus_Mean_Delta_pooled_pearson_ci95": _ci95(boot_pred["A1_Floor"][0] - boot_pred["Mean_Delta"][0]),
        "A1_Floor_minus_Mean_Delta_mean_target_pearson_ci95": _ci95(boot_pred["A1_Floor"][1] - boot_pred["Mean_Delta"][1]),
        "A1_Floor_minus_Raw_pooled_pearson_ci95": _ci95(boot_pred["A1_Floor"][0] - boot_pred["Raw"][0]),
        "A1_Floor_minus_Raw_rmse_ci95": _ci95(boot_pred["A1_Floor"][2] - boot_pred["Raw"][2]),
    }
    if "SE600M_B0" in boot_pred:
        paired_ci["A1_Floor_minus_SE600M_B0_pooled_pearson_ci95"] = _ci95(
            boot_pred["A1_Floor"][0] - boot_pred["SE600M_B0"][0]
        )
        paired_ci["A1_Floor_minus_SE600M_B0_mean_target_pearson_ci95"] = _ci95(
            boot_pred["A1_Floor"][1] - boot_pred["SE600M_B0"][1]
        )

    counts_far = np.zeros((n_boot, n_cf), dtype=np.float64)
    if n_cf > 0:
        f_draws = rng.integers(0, n_cf, size=(n_boot, n_cf))
        for b in range(n_boot):
            counts_far[b] = np.bincount(f_draws[b], minlength=n_cf)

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


def evaluate_model_predictions_v36(
    *,
    panel_name: str,
    model_name: str,
    arch_family: str,
    y_fit: np.ndarray,
    y_tune: np.ndarray,
    deg_tune: np.ndarray,
    y_cal: np.ndarray,
    deg_cal: np.ndarray,
    y_te: np.ndarray,
    deg_te: np.ndarray,
    pred_tune: np.ndarray,
    pred_cal: np.ndarray,
    pred_te: np.ndarray,
    b_tgt: np.ndarray,
    dcos_tune: np.ndarray,
    dcos_cal: np.ndarray,
    dcos_te: np.ndarray,
    far_mask_te: np.ndarray,
    cluster_ids_te: np.ndarray,
    deg_truth_type: str,
    se600m_b0_te: np.ndarray | None = None,
    seed: int = 3501,
    alpha: float = 0.10,
    n_boot: int = BOOTSTRAP_DRAWS,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Evaluate a Stage 2 model family under V3.6 4-way zero-cal-reuse audit + cluster CIs."""
    p_tune = np.asarray(pred_tune, dtype=np.float64)
    p_cal = np.asarray(pred_cal, dtype=np.float64)
    p_te = np.asarray(pred_te, dtype=np.float64)
    b = np.maximum(0.0, np.asarray(b_tgt, dtype=np.float64))

    mu_y_fit = y_fit.mean(axis=0, keepdims=True)
    md_tune = np.broadcast_to(mu_y_fit, y_tune.shape).copy()
    md_te = np.broadcast_to(mu_y_fit, y_te.shape).copy()
    k_mean_delta = select_best_topk(np.abs(md_tune), deg_tune)

    a1_tune = floor_project(p_tune, np.broadcast_to(b, p_tune.shape))
    a1_cal = floor_project(p_cal, np.broadcast_to(b, p_cal.shape))
    a1_te = floor_project(p_te, np.broadcast_to(b, p_te.shape))

    s_raw_tune, s_raw_te = np.abs(p_tune), np.abs(p_te)
    s_a1_tune, s_a1_cal, s_a1_te = np.abs(a1_tune), np.abs(a1_cal), np.abs(a1_te)
    k_raw = select_best_topk(s_raw_tune, deg_tune)
    k_a1 = select_best_topk(s_a1_tune, deg_tune)

    silent_stats = silent_gene_audit_stage2(
        p_te, a1_te, y_te, b, deg_te, far_mask_te, k_raw, k_a1, silent_thresh=0.05, down_thresh=-0.05
    )

    b_te_bc = np.broadcast_to(b, p_te.shape)
    q_raw = evaluate_four_quadrants(p_te, y_te, b_te_bc)
    q_a1 = evaluate_four_quadrants(a1_te, y_te, b_te_bc)
    q_deg_a1 = evaluate_deg_quadrant_slope(a1_te, y_te, deg_te, b)

    unw = calibrate_unweighted(s_a1_cal, deg_cal, alpha=alpha, n_grid=2048)

    feat_tune = np.column_stack([dcos_tune, np.log1p(np.linalg.norm(a1_tune, axis=1)), np.max(s_a1_tune, axis=1)])
    feat_cal = np.column_stack([dcos_cal, np.log1p(np.linalg.norm(a1_cal, axis=1)), np.max(s_a1_cal, axis=1)])
    feat_te = np.column_stack([dcos_te, np.log1p(np.linalg.norm(a1_te, axis=1)), np.max(s_a1_te, axis=1)])

    wcrc_hp = select_univariate_wcrc_hyperparams_tune_cv(
        s_a1_tune, deg_tune, feat_tune, feat_te[far_mask_te], alpha=alpha, seed=seed, n_grid=512
    )
    w_model = fit_univariate_density_ratio_weights(
        feat_tune, feat_te[far_mask_te], l2_reg=wcrc_hp["l2_reg"], max_weight=wcrc_hp["max_weight"]
    )
    w_cal_raw = predict_univariate_density_ratio_weights(w_model, feat_cal, clip=False)
    w_te_far_raw = predict_univariate_density_ratio_weights(w_model, feat_te[far_mask_te], clip=False)

    full_wcrc = univariate_weighted_crc_select_and_eval(
        s_a1_cal,
        deg_cal,
        w_cal_raw,
        s_a1_te[far_mask_te],
        deg_te[far_mask_te],
        w_te_far_raw,
        alpha=alpha,
        max_weight=wcrc_hp["max_weight"],
        min_selected_genes=wcrc_hp["min_selected_genes"],
        n_grid=2048,
    )

    def _topk_arrays(scores: np.ndarray, k: int) -> dict[str, np.ndarray]:
        sf = scores[far_mask_te]
        df = deg_te[far_mask_te]
        ord_i = np.argsort(-sf, axis=1, kind="stable")
        sel = np.zeros_like(df, dtype=bool)
        sel[np.arange(len(sf))[:, None], ord_i[:, :k]] = True
        ns = np.sum(sel, axis=1)
        fp = np.sum(sel & (~df), axis=1)
        return {"fdp": fp / np.maximum(ns, 1), "abs": np.zeros(len(sf), dtype=bool), "n_sel": ns, "n_fp": fp}

    def _thresh_arrays(scores: np.ndarray, lam: float) -> dict[str, np.ndarray]:
        sf = scores[far_mask_te]
        df = deg_te[far_mask_te]
        sel = sf > lam
        ns = np.sum(sel, axis=1)
        fp = np.sum(sel & (~df), axis=1)
        return {"fdp": np.where(ns > 0, fp / np.maximum(ns, 1), 0.0), "abs": ns == 0, "n_sel": ns, "n_fp": fp}

    far_eval_arrays = {
        "Mean_Delta": _topk_arrays(np.abs(md_te), k_mean_delta),
        "Raw": _topk_arrays(s_raw_te, k_raw),
        "A1_Floor": _topk_arrays(s_a1_te, k_a1),
        "A4_LTT": _thresh_arrays(s_a1_te, unw["ltt_lambda"]),
        "A5_gCRC": _thresh_arrays(s_a1_te, unw["gcrc_lambda"]),
        "Full_WCRC": {
            "fdp": full_wcrc.pop("per_pert_fdp"),
            "abs": full_wcrc.pop("per_pert_abstained"),
            "n_sel": full_wcrc.pop("per_pert_n_sel"),
            "n_fp": full_wcrc.pop("per_pert_n_fp"),
        },
    }

    preds_boot: dict[str, np.ndarray] = {"Mean_Delta": md_te, "Raw": p_te, "A1_Floor": a1_te}
    if se600m_b0_te is not None:
        preds_boot["SE600M_B0"] = np.asarray(se600m_b0_te, dtype=np.float64)

    boot_cis = cluster_bootstrap_stage2(
        y_te=y_te,
        cluster_ids_te=cluster_ids_te,
        preds=preds_boot,
        b_tgt=b,
        far_mask_te=far_mask_te,
        far_eval_arrays=far_eval_arrays,
        n_boot=n_boot,
        seed=seed,
    )

    rows = {
        "Mean_Delta": {
            "prediction": {**prediction_metrics(md_te, y_te), **boot_cis["prediction_ci95"]["Mean_Delta"]},
            "far_shift_eval": {**eval_topk_selection(np.abs(md_te), deg_te, far_mask_te, k_mean_delta), **boot_cis["far_shift_ci95"]["Mean_Delta"]},
        },
        "Raw": {
            "prediction": {**prediction_metrics(p_te, y_te), **boot_cis["prediction_ci95"]["Raw"]},
            "far_shift_eval": {**eval_topk_selection(s_raw_te, deg_te, far_mask_te, k_raw), **boot_cis["far_shift_ci95"]["Raw"]},
        },
        "A1_Floor": {
            "prediction": {**prediction_metrics(a1_te, y_te), **boot_cis["prediction_ci95"]["A1_Floor"]},
            "far_shift_eval": {**eval_topk_selection(s_a1_te, deg_te, far_mask_te, k_a1), **boot_cis["far_shift_ci95"]["A1_Floor"]},
        },
        "A4_LTT": {
            "prediction": {**prediction_metrics(a1_te, y_te), **boot_cis["prediction_ci95"]["A1_Floor"]},
            "far_shift_eval": {**eval_threshold_selection(s_a1_te, deg_te, far_mask_te, unw["ltt_lambda"]), **boot_cis["far_shift_ci95"]["A4_LTT"]},
        },
        "A5_gCRC": {
            "prediction": {**prediction_metrics(a1_te, y_te), **boot_cis["prediction_ci95"]["A1_Floor"]},
            "far_shift_eval": {**eval_threshold_selection(s_a1_te, deg_te, far_mask_te, unw["gcrc_lambda"]), **boot_cis["far_shift_ci95"]["A5_gCRC"]},
        },
        "Full_WCRC": {
            "prediction": {**prediction_metrics(a1_te, y_te), **boot_cis["prediction_ci95"]["A1_Floor"]},
            "far_shift_eval": {**full_wcrc, **boot_cis["far_shift_ci95"]["Full_WCRC"]},
        },
    }

    out: dict[str, Any] = {
        "panel": panel_name,
        "model": model_name,
        "arch_family": arch_family,
        "deg_truth_type": deg_truth_type,
        "split_scheme": "strict_4way_fit_tune_cal_test_zero_cal_reuse",
        "n_fit": int(len(y_fit)),
        "n_tune": int(len(y_tune)),
        "n_cal": int(len(y_cal)),
        "n_test": int(len(y_te)),
        "n_far_test": int(np.sum(far_mask_te)),
        "n_test_clusters": boot_cis["n_test_clusters"],
        "n_far_clusters": boot_cis["n_far_clusters"],
        "n_genes": int(y_te.shape[1]),
        "wcrc_cv": wcrc_hp,
        "paired_ci95": boot_cis["paired_ci95"],
        "up_high_basal_slope_raw": float(q_raw["upregulated__high_basal"]["slope"]),
        "up_high_basal_slope_a1": float(q_a1["upregulated__high_basal"]["slope"]),
        "up_high_basal_deg_slope_a1": float(q_deg_a1["upregulated__high_basal"]["slope"]),
        "four_quadrants": {"Raw": q_raw, "A1_Floor": q_a1},
        "silent_gene_audit": silent_stats,
        "rows": rows,
    }
    if return_arrays:
        out["_arrays"] = {
            "md_te": md_te,
            "raw_te": p_te,
            "a1_tune": a1_tune,
            "a1_cal": a1_cal,
            "a1_te": a1_te,
            "k_mean_delta": k_mean_delta,
            "k_raw": k_raw,
            "k_a1": k_a1,
            "ltt_lambda": unw["ltt_lambda"],
            "gcrc_lambda": unw["gcrc_lambda"],
            "feat_tune": feat_tune,
            "feat_cal": feat_cal,
            "feat_te": feat_te,
            "wcrc_hp": wcrc_hp,
        }
    return out


def score_arc_predictions_cell_eval2(
    *,
    model_name: str,
    b_ctrl: np.ndarray,
    va_all: list[str],
    genes: list[str],
    deg_cal: np.ndarray,
    deg_val: np.ndarray,
    pred_tune: np.ndarray,
    pred_cal: np.ndarray,
    pred_val: np.ndarray,
    dcos_tune: np.ndarray,
    dcos_cal: np.ndarray,
    dcos_val: np.ndarray,
    deg_tune: np.ndarray,
    de_real_parquet: Path,
    cell_eval2_src: Path,
    native_val_de_frame: Any | None = None,
    mean_delta_ref_jaccard: float | None = None,
    se_st_ref_jaccard: float | None = None,
    seed: int = 3501,
    n_boot: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Score Stage 2 Arc VCC H1 predictions on official cell-eval2 (v0.22.0) with B=1,000 CIs."""
    import polars as pl
    from projects.regulon_rank_cp.src.wellsafe_v36_pipeline import (
        _bootstrap_cell_eval2_metrics,
        _build_de_pred_frame,
        _evaluate_cell_eval2_row_with_per_target,
    )

    b = np.maximum(0.0, np.asarray(b_ctrl, dtype=np.float64))
    p_tune = np.asarray(pred_tune, dtype=np.float64)
    p_cal = np.asarray(pred_cal, dtype=np.float64)
    p_val = np.asarray(pred_val, dtype=np.float64)

    a1_tune = floor_project(p_tune, np.broadcast_to(b, p_tune.shape))
    a1_cal = floor_project(p_cal, np.broadcast_to(b, p_cal.shape))
    a1_val = floor_project(p_val, np.broadcast_to(b, p_val.shape))

    k_raw = select_best_topk(np.abs(p_tune), deg_tune)
    k_a1 = select_best_topk(np.abs(a1_tune), deg_tune)
    s_a1_cal, s_a1_val = np.abs(a1_cal), np.abs(a1_val)
    s_a1_tune = np.abs(a1_tune)

    unw = calibrate_unweighted(s_a1_cal, deg_cal, alpha=0.10, n_grid=2048)

    feat_tune = np.column_stack([dcos_tune, np.log1p(np.linalg.norm(a1_tune, axis=1)), np.max(s_a1_tune, axis=1)])
    feat_cal = np.column_stack([dcos_cal, np.log1p(np.linalg.norm(a1_cal, axis=1)), np.max(s_a1_cal, axis=1)])
    feat_val = np.column_stack([dcos_val, np.log1p(np.linalg.norm(a1_val, axis=1)), np.max(s_a1_val, axis=1)])

    wcrc_hp = select_univariate_wcrc_hyperparams_tune_cv(
        s_a1_tune, deg_tune, feat_tune, feat_val, alpha=0.10, seed=seed, n_grid=512
    )
    w_mod_all = fit_univariate_density_ratio_weights(
        feat_tune, feat_val, l2_reg=wcrc_hp["l2_reg"], max_weight=wcrc_hp["max_weight"]
    )
    w_cal_all = predict_univariate_density_ratio_weights(w_mod_all, feat_cal, clip=False)
    w_val_all = predict_univariate_density_ratio_weights(w_mod_all, feat_val, clip=False)
    wcrc_all = univariate_weighted_crc_select_and_eval(
        s_a1_cal,
        deg_cal,
        w_cal_all,
        s_a1_val,
        deg_val,
        w_val_all,
        alpha=0.10,
        max_weight=wcrc_hp["max_weight"],
        min_selected_genes=wcrc_hp["min_selected_genes"],
        n_grid=2048,
        return_masks=True,
    )

    def _topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
        ord_i = np.argsort(-scores, axis=1, kind="stable")
        m = np.zeros_like(scores, dtype=bool)
        m[np.arange(len(scores))[:, None], ord_i[:, :k]] = True
        return m

    de_real = pl.read_parquet(de_real_parquet)
    row_specs = [
        ("Raw", p_val, _topk_mask(np.abs(p_val), k_raw)),
        ("A1_Floor", a1_val, _topk_mask(s_a1_val, k_a1)),
        ("A4_LTT", a1_val, s_a1_val > unw["ltt_lambda"]),
        ("A5_gCRC", a1_val, s_a1_val > unw["gcrc_lambda"]),
        ("Full_WCRC", a1_val, wcrc_all["selected_mask"]),
    ]

    ce_rows: dict[str, Any] = {}
    per_target_by_row: dict[str, dict[str, np.ndarray]] = {}
    for r_name, pred_mat, sel_mask in row_specs:
        de_pred = _build_de_pred_frame(pred_mat, sel_mask, b, va_all, genes)
        summary, per_t = _evaluate_cell_eval2_row_with_per_target(de_pred, de_real, cell_eval2_src, va_all)
        ce_rows[r_name] = summary
        per_target_by_row[r_name] = per_t

    if native_val_de_frame is not None:
        summary_nat, per_t_nat = _evaluate_cell_eval2_row_with_per_target(
            native_val_de_frame, de_real, cell_eval2_src, va_all
        )
        ce_rows["Native_SC_Wilcoxon"] = summary_nat
        per_target_by_row["Native_SC_Wilcoxon"] = per_t_nat

    # Reuse _bootstrap_cell_eval2_metrics by aliasing Mean_Delta / B0 / A1 keys cleanly
    alias = {
        "Mean_Delta": per_target_by_row["Raw"],
        "B0": per_target_by_row["Raw"],
        "A1": per_target_by_row["A1_Floor"],
        **per_target_by_row,
    }
    row_cis, paired_raw_vs_a1 = _bootstrap_cell_eval2_metrics(alias, len(va_all), seed=seed, n_boot=n_boot)
    for r_name in ce_rows:
        ce_rows[r_name].update(row_cis[r_name])
        j_val = float(ce_rows[r_name]["de_wilcoxon_sig_jaccard"])
        if mean_delta_ref_jaccard is not None:
            ce_rows[r_name]["jaccard_rel_gain_over_mean_delta"] = (j_val - mean_delta_ref_jaccard) / max(
                abs(mean_delta_ref_jaccard), 1e-9
            )
        if se_st_ref_jaccard is not None:
            ce_rows[r_name]["jaccard_rel_gain_over_se_st"] = (j_val - se_st_ref_jaccard) / max(
                abs(se_st_ref_jaccard), 1e-9
            )

    return {
        "model": model_name,
        "n_val_targets": len(va_all),
        "wcrc_all44_abstention_rate": float(wcrc_all["abstention_rate"]),
        "wcrc_all44_pooled_fdp": float(wcrc_all["pooled_fdp"]),
        "wcrc_all44_mean_fdp": float(wcrc_all["mean_per_perturbation_fdp"]),
        "cell_eval2": ce_rows,
        "a1_minus_raw_jaccard_ci95": paired_raw_vs_a1["A1_minus_B0_jaccard_ci95"],
    }
