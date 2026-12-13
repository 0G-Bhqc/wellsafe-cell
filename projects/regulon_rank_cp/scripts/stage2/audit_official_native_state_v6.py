#!/usr/bin/env python3
"""V6.0 Direct Audit of Arc Institute Official Native Single-Cell State Replogle Checkpoints.

Streams zeroshot/{cell}/eval_final.ckpt/{cell}_{pred,real}_de.csv from HuggingFace Hub
for arcinstitute/ST-SE-Replogle and arcinstitute/ST-HVG-Replogle across K562, RPE1,
HepG2, and Jurkat (5,759 perturbations x 2 checkpoints = 11,518 native single-cell
evaluations), runs zero-leakage 4-way cluster-hash splits, paired Mean-Delta & Wilcoxon
tests, Theorem 1B physical support checks, and Raw pred_fdr vs. Full_WCRC vs. Theorem 1D
CA-WCRC calibration, deleting every temporary CSV immediately after each pair.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.src.operators import (
    fit_univariate_density_ratio_weights,
    predict_univariate_density_ratio_weights,
    univariate_weighted_crc_select_and_eval,
)
from projects.regulon_rank_cp.src.wellsafe_cawcrc import (
    build_activity_features,
    ca_wcrc_calibrate_and_eval,
)
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import (
    eval_topk_selection,
    prediction_metrics,
    select_best_topk,
    select_univariate_wcrc_hyperparams_tune_cv,
)


REPOS = ("arcinstitute/ST-SE-Replogle", "arcinstitute/ST-HVG-Replogle")
HF_PINNED_REVISIONS: dict[str, str] = {
    "arcinstitute/ST-SE-Replogle": "0fa8874b6e3bdf909b09c53c97ad5dc58b18a08f",
    "arcinstitute/ST-HVG-Replogle": "60c3810286eb3ac36387b6eeb0b5b921cc3576e0",
}
CELLS = ("k562", "rpe1", "hepg2", "jurkat")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig = int(order[rank_idx])
        val = min(prev, pvals[orig] * m / float(rank_idx + 1))
        q[orig] = min(1.0, val)
        prev = q[orig]
    return [float(x) for x in q]


def _hash_4way_split(targets: list[str], seed: int = 3501) -> dict[str, np.ndarray]:
    """Deterministic 40/15/20/25 target-hash 4-way split (identical across ST-SE and ST-HVG)."""
    u = np.array(
        [
            int.from_bytes(hashlib.sha256(f"{seed}::{t}".encode("utf-8")).digest()[:8], "big") / float(2**64)
            for t in targets
        ],
        dtype=np.float64,
    )
    m_fit = u < 0.40
    m_tune = (u >= 0.40) & (u < 0.55)
    m_cal = (u >= 0.55) & (u < 0.75)
    m_te = u >= 0.75
    return {"fit": m_fit, "tune": m_tune, "cal": m_cal, "test": m_te}


def _load_aligned_matrices(
    pred_csv: Path,
    real_csv: Path,
) -> dict[str, Any]:
    """Load pred_de & real_de CSVs cleanly into aligned (n_targets, n_genes) matrices."""
    cols = ["target", "feature", "target_mean", "reference_mean", "p_value", "fdr"]
    df_p = pl.read_csv(pred_csv, columns=cols).sort(["target", "feature"])
    df_r = pl.read_csv(real_csv, columns=cols).sort(["target", "feature"])

    # Fast check for exact target x feature alignment
    if df_p.height != df_r.height:
        joined = df_p.join(df_r, on=["target", "feature"], how="inner", suffix="_real").sort(["target", "feature"])
    else:
        same_tf = bool((df_p["target"] == df_r["target"]).all() and (df_p["feature"] == df_r["feature"]).all())
        if same_tf:
            joined = df_p.with_columns(
                [
                    df_r["target_mean"].alias("target_mean_real"),
                    df_r["reference_mean"].alias("reference_mean_real"),
                    df_r["p_value"].alias("p_value_real"),
                    df_r["fdr"].alias("fdr_real"),
                ]
            )
        else:
            joined = df_p.join(df_r, on=["target", "feature"], how="inner", suffix="_real").sort(["target", "feature"])

    targets_all = joined["target"].to_list()
    uniq_targets, counts = np.unique(targets_all, return_counts=True)
    # Keep complete gene-grid targets (all genes present)
    n_genes_mode = int(np.bincount(counts).argmax())
    if np.any(counts != n_genes_mode):
        valid_tgts = set(uniq_targets[counts == n_genes_mode].tolist())
        joined = joined.filter(pl.col("target").is_in(valid_tgts)).sort(["target", "feature"])
        targets_all = joined["target"].to_list()
        uniq_targets = np.unique(targets_all)

    n_t = len(uniq_targets)
    n_g = n_genes_mode
    assert joined.height == n_t * n_g, f"Irregular DE grid: rows={joined.height}, n_t={n_t}, n_g={n_g}"

    # Extract ordered target list matching sort order
    targets = [targets_all[i * n_g] for i in range(n_t)]

    def _mat(col: str) -> np.ndarray:
        return joined[col].to_numpy().astype(np.float64, copy=False).reshape(n_t, n_g)

    tgt_pred = _mat("target_mean")
    ref_pred = _mat("reference_mean")
    pval_pred = _mat("p_value")
    fdr_pred = _mat("fdr")
    tgt_real = _mat("target_mean_real")
    ref_real = _mat("reference_mean_real")
    fdr_real = _mat("fdr_real")

    return {
        "targets": targets,
        "tgt_pred": tgt_pred,
        "ref_pred": ref_pred,
        "delta_pred": tgt_pred - ref_pred,
        "pval_pred": pval_pred,
        "fdr_pred": fdr_pred,
        "tgt_real": tgt_real,
        "ref_real": ref_real,
        "delta_real": tgt_real - ref_real,
        "fdr_real": fdr_real,
    }


def _bootstrap_paired_pearson_ci(
    per_r_model: np.ndarray,
    per_r_md: np.ndarray,
    n_boot: int = 1000,
    seed: int = 3501,
) -> tuple[list[float], list[float], list[float]]:
    rng = np.random.default_rng(seed)
    n = len(per_r_model)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_m = per_r_model[idx].mean(axis=1)
    b_md = per_r_md[idx].mean(axis=1)
    b_diff = b_m - b_md
    return (
        [float(np.quantile(b_m, 0.025)), float(np.quantile(b_m, 0.975))],
        [float(np.quantile(b_md, 0.025)), float(np.quantile(b_md, 0.975))],
        [float(np.quantile(b_diff, 0.025)), float(np.quantile(b_diff, 0.975))],
    )


def _audit_loaded_pair(
    repo: str,
    cell: str,
    hf_rev: str,
    pred_csv_sha256: str,
    real_csv_sha256: str,
    mat: dict[str, Any],
    *,
    alpha: float = 0.10,
    delta: float = 0.05,
    seed: int = 3501,
    elapsed: float = 0.0,
) -> dict[str, Any]:
    """Run one 4-way target-hash split audit on a loaded (repo, cell) matrix."""
    targets = mat["targets"]
    splits = _hash_4way_split(targets, seed=seed)
    m_fit, m_tu, m_ca, m_te = splits["fit"], splits["tune"], splits["cal"], splits["test"]

    delta_pred = mat["delta_pred"]
    delta_real = mat["delta_real"]
    fdr_pred = mat["fdr_pred"]
    fdr_real = mat["fdr_real"]
    pval_pred = mat["pval_pred"]
    tgt_pred = mat["tgt_pred"]
    ref_real = mat["ref_real"]

    is_deg = fdr_real < 0.05
    n_true_deg_per_tgt = np.sum(is_deg, axis=1)

    # Mean-Delta fit-only baseline on delta_real[fit]
    mu_fit = delta_real[m_fit].mean(axis=0, keepdims=True)
    md_te = np.broadcast_to(mu_fit, delta_real[m_te].shape).copy()

    st_pred_metrics = prediction_metrics(delta_pred[m_te], delta_real[m_te])
    md_pred_metrics = prediction_metrics(md_te, delta_real[m_te])

    # Target-level Pearson r array for paired Wilcoxon & Bootstrap CI
    def _per_target_r(p: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.zeros(len(p), dtype=np.float64)
        for i in range(len(p)):
            if np.std(p[i]) > 1e-12 and np.std(y[i]) > 1e-12:
                out[i] = float(np.corrcoef(p[i], y[i])[0, 1])
        return out

    r_st_vec = _per_target_r(delta_pred[m_te], delta_real[m_te])
    r_md_vec = _per_target_r(md_te, delta_real[m_te])
    ci_st, ci_md, ci_diff = _bootstrap_paired_pearson_ci(r_st_vec, r_md_vec, n_boot=1000, seed=seed)
    w_stat, p_wilcox = wilcoxon(r_st_vec, r_md_vec, zero_method="wilcox", alternative="two-sided")

    # Native DE Jaccard (predicted fdr < 0.05 vs true fdr < 0.05) and Top-K comparison
    pred_sig = fdr_pred[m_te] < 0.05
    real_sig = is_deg[m_te]
    tp_nat = np.sum(pred_sig & real_sig, axis=1)
    un_nat = np.sum(pred_sig | real_sig, axis=1)
    jacc_nat = float(np.mean(np.where(un_nat == 0, 1.0, tp_nat / np.maximum(un_nat, 1))))

    # Uncalibrated native pred_fdr < 0.05 false discovery rate
    ns_nat = np.sum(pred_sig, axis=1)
    fp_nat = np.sum(pred_sig & (~real_sig), axis=1)
    nat_active = ns_nat > 0
    mean_fdp_nat = float(np.mean(np.where(nat_active, fp_nat / np.maximum(ns_nat, 1), 0.0)))
    cond_fdp_nat = float(np.mean(fp_nat[nat_active] / ns_nat[nat_active])) if np.any(nat_active) else None
    pooled_fdp_nat = float(np.sum(fp_nat) / np.sum(ns_nat)) if int(np.sum(ns_nat)) > 0 else None
    abs_nat = float(np.mean(~nat_active))

    # Theorem 1B Physical support violations: blind test-fold AND all streamed targets separated
    neg_tgt_test = int(np.sum(tgt_pred[m_te] < -1e-6))
    neg_tgt_all = int(np.sum(tgt_pred < -1e-6))
    b_ref_med_fit = np.median(ref_real[m_fit], axis=0)
    b_ref_med = np.median(ref_real, axis=0)
    silent_cols_test = b_ref_med_fit <= 0.05
    silent_cols = b_ref_med <= 0.05
    n_silent_test = int(np.sum(silent_cols_test))
    n_silent = int(np.sum(silent_cols))
    neg_silent_test = int(np.sum(tgt_pred[m_te][:, silent_cols_test] < -1e-6)) if n_silent_test > 0 else 0
    zero_call_sil_test = int(np.sum(delta_pred[m_te][:, silent_cols_test] < -b_ref_med_fit[None, silent_cols_test] - 1e-6)) if n_silent_test > 0 else 0
    neg_silent = int(np.sum(tgt_pred[:, silent_cols] < -1e-6)) if n_silent > 0 else 0
    zero_call_sil = int(np.sum(delta_pred[:, silent_cols] < -b_ref_med[None, silent_cols] - 1e-6)) if n_silent > 0 else 0

    # Score matrices for WCRC & CA-WCRC (-log10 pred p_value with continuous |delta_pred| tie-break for p_value==0 ties)
    scores_all = -np.log10(np.maximum(pval_pred, 1e-300)) + 1e-2 * np.abs(delta_pred)
    # Cosine distance to fit Mean-Delta
    norm_d = np.maximum(np.linalg.norm(delta_pred, axis=1, keepdims=True), 1e-12)
    mu_u = mu_fit / max(float(np.linalg.norm(mu_fit)), 1e-12)
    dcos_all = 1.0 - (delta_pred / norm_d) @ mu_u.T
    dcos_all = dcos_all.reshape(-1)

    feat_all = build_activity_features(delta_pred, dcos_all)
    # 3D OOF WCRC features matching Stage 2 contract
    wcrc_feat_all = feat_all[:, :3]

    # Far-shift subset of test (top 50% OOD by d_cos relative to fit)
    dcos_te = dcos_all[m_te]
    far_mask_te = dcos_te >= float(np.median(dcos_te))

    k_raw = select_best_topk(scores_all[m_tu], is_deg[m_tu])
    raw_topk_all = eval_topk_selection(scores_all[m_te], is_deg[m_te], np.ones(int(np.sum(m_te)), dtype=bool), k_raw)
    raw_topk_far = eval_topk_selection(scores_all[m_te], is_deg[m_te], far_mask_te, k_raw)

    # Uncalibrated native pred_fdr < 0.05 on far-shift subset
    ns_nat_f = ns_nat[far_mask_te]
    fp_nat_f = fp_nat[far_mask_te]
    raw_fdr_far_pooled = float(np.sum(fp_nat_f) / np.sum(ns_nat_f)) if int(np.sum(ns_nat_f)) > 0 else None
    raw_fdr_far_mean = float(np.mean(np.where(ns_nat_f > 0, fp_nat_f / np.maximum(ns_nat_f, 1), 0.0)))

    def _run_wcrc_pair(alpha_val: float) -> tuple[dict[str, Any], dict[str, Any]]:
        hp = select_univariate_wcrc_hyperparams_tune_cv(
            scores_all[m_tu], is_deg[m_tu], wcrc_feat_all[m_tu], wcrc_feat_all[m_te], alpha=alpha_val, seed=seed, n_grid=256
        )
        w_m = fit_univariate_density_ratio_weights(
            wcrc_feat_all[m_tu], wcrc_feat_all[m_te], l2_reg=hp["l2_reg"], max_weight=hp["max_weight"]
        )
        w_c = predict_univariate_density_ratio_weights(w_m, wcrc_feat_all[m_ca], clip=False)
        w_t = predict_univariate_density_ratio_weights(w_m, wcrc_feat_all[m_te], clip=False)
        res_all = univariate_weighted_crc_select_and_eval(
            scores_all[m_ca], is_deg[m_ca], w_c,
            scores_all[m_te], is_deg[m_te], w_t,
            alpha=alpha_val, max_weight=hp["max_weight"], min_selected_genes=hp["min_selected_genes"], n_grid=1024
        )
        w_mf = fit_univariate_density_ratio_weights(
            wcrc_feat_all[m_tu], wcrc_feat_all[m_te][far_mask_te], l2_reg=hp["l2_reg"], max_weight=hp["max_weight"]
        )
        w_cf = predict_univariate_density_ratio_weights(w_mf, wcrc_feat_all[m_ca], clip=False)
        w_tf = predict_univariate_density_ratio_weights(w_mf, wcrc_feat_all[m_te][far_mask_te], clip=False)
        res_far = univariate_weighted_crc_select_and_eval(
            scores_all[m_ca], is_deg[m_ca], w_cf,
            scores_all[m_te][far_mask_te], is_deg[m_te][far_mask_te], w_tf,
            alpha=alpha_val, max_weight=hp["max_weight"], min_selected_genes=hp["min_selected_genes"], n_grid=1024
        )
        for r_obj in (res_all, res_far):
            abst = np.asarray(r_obj.pop("per_pert_abstained"), dtype=bool)
            p_fdp = np.asarray(r_obj.pop("per_pert_fdp"), dtype=np.float64)
            p_nsel = np.asarray(r_obj.pop("per_pert_n_sel"), dtype=np.int64)
            r_obj.pop("per_pert_n_fp", None)
            act_m = ~abst
            n_act = int(np.sum(act_m))
            r_obj["n_active_test"] = n_act
            tot_sel = int(r_obj.get("total_selected", 0))
            tot_fp = int(r_obj.get("total_false", 0))
            r_obj["total_true_positives"] = int(tot_sel - tot_fp)
            if n_act > 0 and tot_sel > 0:
                r_obj["cond_active_fdp"] = float(np.mean(p_fdp[act_m]))
                r_obj["pooled_fdp"] = float(tot_fp / tot_sel)
                act_calls = p_nsel[act_m].astype(np.float64)
                r_obj["active_calls_median"] = float(np.median(act_calls))
                r_obj["active_calls_iqr"] = [float(np.quantile(act_calls, 0.25)), float(np.quantile(act_calls, 0.75))]
            else:
                r_obj["cond_active_fdp"] = None
                r_obj["pooled_fdp"] = None
                r_obj["active_calls_median"] = None
                r_obj["active_calls_iqr"] = None
        return res_all, res_far

    # Theorem 1C Full_WCRC at matched alpha=0.10 and alpha=0.20 on All-Test and Far-Shift Test
    wcrc_all_a10, wcrc_far_a10 = _run_wcrc_pair(alpha)
    wcrc_all_a20, wcrc_far_a20 = _run_wcrc_pair(0.20)

    # Theorem 1D CA-WCRC (PrPl-Kelly) on All-Test (exact iid, use_shift_weights=False) and Far-Shift Test (OOF shift weights)
    cawcrc_all = ca_wcrc_calibrate_and_eval(
        scores_all[m_tu], is_deg[m_tu], feat_all[m_tu],
        scores_all[m_ca], is_deg[m_ca], feat_all[m_ca],
        scores_all[m_te], is_deg[m_te], feat_all[m_te],
        alpha=alpha, delta=delta, k_min=5, max_weight=1.0, use_shift_weights=False,
    )
    cawcrc_far = ca_wcrc_calibrate_and_eval(
        scores_all[m_tu], is_deg[m_tu], feat_all[m_tu],
        scores_all[m_ca], is_deg[m_ca], feat_all[m_ca],
        scores_all[m_te][far_mask_te], is_deg[m_te][far_mask_te], feat_all[m_te][far_mask_te],
        alpha=alpha, delta=delta, k_min=5, max_weight=1.5, use_shift_weights=True,
    )
    cawcrc_all_a20 = ca_wcrc_calibrate_and_eval(
        scores_all[m_tu], is_deg[m_tu], feat_all[m_tu],
        scores_all[m_ca], is_deg[m_ca], feat_all[m_ca],
        scores_all[m_te], is_deg[m_te], feat_all[m_te],
        alpha=0.20, delta=delta, k_min=5, max_weight=1.0, use_shift_weights=False,
    )
    cawcrc_far_a20 = ca_wcrc_calibrate_and_eval(
        scores_all[m_tu], is_deg[m_tu], feat_all[m_tu],
        scores_all[m_ca], is_deg[m_ca], feat_all[m_ca],
        scores_all[m_te][far_mask_te], is_deg[m_te][far_mask_te], feat_all[m_te][far_mask_te],
        alpha=0.20, delta=delta, k_min=5, max_weight=1.5, use_shift_weights=True,
    )

    return {
        "repo": repo,
        "hf_revision": hf_rev,
        "input_csv_sha256": {
            "pred_de_csv": pred_csv_sha256,
            "real_de_csv": real_csv_sha256,
        },
        "model_label": "ST-SE (Official SC)" if "ST-SE" in repo else "ST-HVG (Official SC)",
        "cell_line": cell,
        "n_targets": len(targets),
        "n_genes": int(delta_pred.shape[1]),
        "splits": {"fit": int(m_fit.sum()), "tune": int(m_tu.sum()), "cal": int(m_ca.sum()), "test": int(m_te.sum())},
        "zero_deg_pct_test": float(np.mean(n_true_deg_per_tgt[m_te] == 0) * 100.0),
        "median_true_deg_test": float(np.median(n_true_deg_per_tgt[m_te])),
        "native_st_pooled_pearson": float(st_pred_metrics["pooled_pearson"]),
        "meandelta_pooled_pearson": float(md_pred_metrics["pooled_pearson"]),
        "native_st_mean_target_pearson": float(np.mean(r_st_vec)),
        "native_st_mean_target_pearson_ci95": ci_st,
        "meandelta_mean_target_pearson": float(np.mean(r_md_vec)),
        "meandelta_mean_target_pearson_ci95": ci_md,
        "paired_delta_pearson_vs_md": float(np.mean(r_st_vec - r_md_vec)),
        "paired_delta_pearson_ci95": ci_diff,
        "wilcoxon_p_vs_md": float(p_wilcox),
        "native_de_jaccard": jacc_nat,
        "native_de_mean_fdp": mean_fdp_nat,
        "native_de_cond_active_fdp": cond_fdp_nat,
        "native_de_pooled_fdp": pooled_fdp_nat,
        "native_de_abstention": abs_nat,
        "raw_fdr_far_mean_fdp": raw_fdr_far_mean,
        "raw_fdr_far_pooled_fdp": raw_fdr_far_pooled,
        "physical_support": {
            "neg_target_mean_test": neg_tgt_test,
            "n_silent_genes_test": n_silent_test,
            "neg_target_mean_silent_test": neg_silent_test,
            "delta_floor_violations_silent_test": zero_call_sil_test,
            "neg_target_mean_all": neg_tgt_all,
            "n_silent_genes": n_silent,
            "neg_target_mean_silent": neg_silent,
            "delta_floor_violations_silent": zero_call_sil,
        },
        "k_raw_tune": int(k_raw),
        "raw_topk_all": raw_topk_all,
        "raw_topk_far": raw_topk_far,
        "full_wcrc_all": wcrc_all_a10,
        "full_wcrc_far": wcrc_far_a10,
        "full_wcrc_all_a20": wcrc_all_a20,
        "full_wcrc_far_a20": wcrc_far_a20,
        "ca_wcrc_all": cawcrc_all,
        "ca_wcrc_far": cawcrc_far,
        "ca_wcrc_all_a20": cawcrc_all_a20,
        "ca_wcrc_far_a20": cawcrc_far_a20,
        "split_seed": int(seed),
        "elapsed_seconds": round(elapsed, 2),
    }


def _fmt_opt(val: float | None) -> str:
    return "NA" if val is None else f"{val:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "outputs/stage2/stage2_v6_official_native_state_audit.json",
    )
    ap.add_argument(
        "--split-seeds",
        type=int,
        nargs="+",
        default=[3501, 3502, 3503],
        help="Deterministic 4-way target-hash split seeds to evaluate (3501 is primary).",
    )
    args = ap.parse_args()

    split_seeds = [int(s) for s in args.split_seeds]
    if 3501 not in split_seeds:
        split_seeds = [3501] + split_seeds

    with tempfile.TemporaryDirectory(prefix="ws_v6_native_state_") as tmp_root:
        tmp_dir = Path(tmp_root)
        records: list[dict[str, Any]] = []
        multisplit_records: dict[str, list[dict[str, Any]]] = {str(s): [] for s in split_seeds}
        for repo in REPOS:
            hf_rev = HF_PINNED_REVISIONS[repo]
            for cell in CELLS:
                print(f"[Native-State V6] Auditing {repo}@{hf_rev[:10]} / {cell} ...", flush=True)
                t0 = time.monotonic()
                sub_dir = tmp_dir / f"{repo.split('/')[-1]}_{cell}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                try:
                    pred_fn = f"zeroshot/{cell}/eval_final.ckpt/{cell}_pred_de.csv"
                    real_fn = f"zeroshot/{cell}/eval_final.ckpt/{cell}_real_de.csv"
                    pred_csv = Path(hf_hub_download(repo_id=repo, filename=pred_fn, revision=hf_rev, local_dir=str(sub_dir)))
                    real_csv = Path(hf_hub_download(repo_id=repo, filename=real_fn, revision=hf_rev, local_dir=str(sub_dir)))
                    pred_sha = _sha256_file(pred_csv)
                    real_sha = _sha256_file(real_csv)
                    mat = _load_aligned_matrices(pred_csv, real_csv)
                finally:
                    shutil.rmtree(sub_dir, ignore_errors=True)
                load_elapsed = time.monotonic() - t0
                for sp_seed in split_seeds:
                    t_sp = time.monotonic()
                    rec = _audit_loaded_pair(
                        repo, cell, hf_rev, pred_sha, real_sha, mat,
                        seed=sp_seed, elapsed=(load_elapsed if sp_seed == 3501 else 0.0) + (time.monotonic() - t_sp),
                    )
                    rec["elapsed_seconds"] = round((load_elapsed if sp_seed == 3501 else 0.0) + (time.monotonic() - t_sp), 2)
                    multisplit_records[str(sp_seed)].append(rec)
                    if sp_seed == 3501:
                        records.append(rec)
                        print(
                            f"  done in {rec['elapsed_seconds']}s | n_total={rec['n_targets']} (n_test={rec['splits']['test']}) | "
                            f"r_tgt: ST={rec['native_st_mean_target_pearson']:.4f} vs MD={rec['meandelta_mean_target_pearson']:.4f} "
                            f"(p={rec['wilcoxon_p_vs_md']:.2e}) | nativeDE_Pl={_fmt_opt(rec['native_de_pooled_fdp'])} | "
                            f"WCRC10_Pl={_fmt_opt(rec['full_wcrc_all']['pooled_fdp'])} | "
                            f"WCRC20_Pl={_fmt_opt(rec['full_wcrc_all_a20']['pooled_fdp'])} | "
                            f"CA20(cert={rec['ca_wcrc_all_a20']['certified_active']},Pl={_fmt_opt(rec['ca_wcrc_all_a20']['pooled_fdp'])},abs={rec['ca_wcrc_all_a20']['abstention_rate']:.2%},TP={rec['ca_wcrc_all_a20']['total_true_positives']})",
                            flush=True,
                        )

    # Apply BH correction across all 8 (repo, cell) comparisons vs Mean-Delta per split
    for sp_key, sp_recs in multisplit_records.items():
        qvals = _bh_fdr([r["wilcoxon_p_vs_md"] for r in sp_recs])
        for rec, q in zip(sp_recs, qvals):
            rec["wilcoxon_q_bh_vs_md"] = q

    out = {
        "stage": "v6_official_native_single_cell_state_audit",
        "hf_pinned_revisions": HF_PINNED_REVISIONS,
        "alpha": 0.10,
        "delta": 0.05,
        "seed": 3501,
        "split_seeds": split_seeds,
        "total_target_evaluations": int(sum(r["n_targets"] for r in records)),
        "total_test_evaluations": int(sum(r["splits"]["test"] for r in records)),
        "records": records,
        "multisplit_records": multisplit_records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[PASS] Saved V6 native State audit ({len(records)} pairs, {out['total_target_evaluations']} total / {out['total_test_evaluations']} blind test evals) -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
