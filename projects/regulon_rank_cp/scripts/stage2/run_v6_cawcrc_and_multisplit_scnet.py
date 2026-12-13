#!/usr/bin/env python3
"""V6.0 SCNet Runner: (A) Theorem 1D CA-WCRC vs Full_WCRC across 5 panels x 10 models,
and (B) 3-Split Cluster-Disjoint Robustness across split_seed in {3501, 3502, 3503}."""

from __future__ import annotations

import argparse
import hashlib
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
    build_target_esm2_matrix,
    cosine_distance_to_nearest,
    fit_predict_b0_tune,
    load_all_panels_stage2,
    load_esm2_dict,
    pca_hvg_features,
)
from projects.regulon_rank_cp.scripts.stage2.run_cpa_and_state_pb_scnet import (
    fit_predict_cpa_esm2_tune,
    fit_predict_state_pb_tune,
)
from projects.regulon_rank_cp.scripts.stage2.run_nonlinear_heads_scnet import (
    fit_predict_rbf_kernel_tune,
    fit_predict_residual_mlp_tune,
)
from projects.regulon_rank_cp.src.operators import (
    fit_univariate_density_ratio_weights,
    floor_project,
    predict_univariate_density_ratio_weights,
    univariate_weighted_crc_select_and_eval,
)
from projects.regulon_rank_cp.src.wellsafe_cawcrc import (
    build_activity_features,
    ca_wcrc_calibrate_and_eval,
)
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import (
    evaluate_model_predictions_v36,
    select_univariate_wcrc_hyperparams_tune_cv,
)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_with_cawcrc(
    *,
    pan: dict[str, Any],
    model_key: str,
    arch_family: str,
    pred_tu: np.ndarray,
    pred_ca: np.ndarray,
    pred_te: np.ndarray,
    seed: int = 3501,
    alpha: float = 0.10,
    delta: float = 0.05,
) -> dict[str, Any]:
    """Run full V3.6 4-way evaluation PLUS Theorem 1D CA-WCRC on far-shift test."""
    res = evaluate_model_predictions_v36(
        panel_name=pan["panel_name"],
        model_name=model_key,
        arch_family=arch_family,
        y_fit=pan["y_fit"],
        y_tune=pan["y_tune"],
        deg_tune=pan["deg_tune"],
        y_cal=pan["y_cal"],
        deg_cal=pan["deg_cal"],
        y_te=pan["y_te"],
        deg_te=pan["deg_te"],
        pred_tune=pred_tu,
        pred_cal=pred_ca,
        pred_te=pred_te,
        b_tgt=pan["b_tgt"],
        dcos_tune=pan["dcos_tune"],
        dcos_cal=pan["dcos_cal"],
        dcos_te=pan["dcos_te"],
        far_mask_te=pan["far_mask_te"],
        cluster_ids_te=pan["cluster_ids_te"],
        deg_truth_type=pan["deg_truth_type"],
        se600m_b0_te=pan["se600m_b0_te"],
        seed=seed,
        alpha=alpha,
        return_arrays=True,
    )
    arr = res.pop("_arrays")
    far_mask = pan["far_mask_te"]
    s_tu = np.abs(arr["a1_tune"])
    s_ca = np.abs(arr["a1_cal"])
    s_te = np.abs(arr["a1_te"])[far_mask]
    f_tu = build_activity_features(arr["a1_tune"], pan["dcos_tune"])
    f_ca = build_activity_features(arr["a1_cal"], pan["dcos_cal"])
    f_te = build_activity_features(arr["a1_te"][far_mask], pan["dcos_te"][far_mask])

    cawcrc_far = ca_wcrc_calibrate_and_eval(
        s_tu,
        pan["deg_tune"],
        f_tu,
        s_ca,
        pan["deg_cal"],
        f_ca,
        s_te,
        pan["deg_te"][far_mask],
        f_te,
        alpha=alpha,
        delta=delta,
        k_min=5,
        max_weight=1.5,
        use_shift_weights=True,
    )
    cawcrc_far_a20 = ca_wcrc_calibrate_and_eval(
        s_tu,
        pan["deg_tune"],
        f_tu,
        s_ca,
        pan["deg_cal"],
        f_ca,
        s_te,
        pan["deg_te"][far_mask],
        f_te,
        alpha=0.20,
        delta=delta,
        k_min=5,
        max_weight=1.5,
        use_shift_weights=True,
    )

    wcrc_far = res["rows"]["Full_WCRC"]["far_shift_eval"]
    raw_pred = res["rows"]["Raw"]["prediction"]
    sil = res["silent_gene_audit"]

    def _summarize_wcrc(s_tu_m: np.ndarray, s_ca_m: np.ndarray, s_te_m: np.ndarray, alpha_val: float) -> dict[str, Any]:
        w_f_tu = f_tu[:, :3]
        w_f_ca = f_ca[:, :3]
        w_f_te = f_te[:, :3]
        hp = select_univariate_wcrc_hyperparams_tune_cv(
            s_tu_m, pan["deg_tune"], w_f_tu, w_f_te, alpha=alpha_val, seed=seed, n_grid=256
        )
        w_m = fit_univariate_density_ratio_weights(w_f_tu, w_f_te, l2_reg=hp["l2_reg"], max_weight=hp["max_weight"])
        w_c = predict_univariate_density_ratio_weights(w_m, w_f_ca, clip=False)
        w_t = predict_univariate_density_ratio_weights(w_m, w_f_te, clip=False)
        out_w = univariate_weighted_crc_select_and_eval(
            s_ca_m, pan["deg_cal"], w_c,
            s_te_m, pan["deg_te"][far_mask], w_t,
            alpha=alpha_val, max_weight=hp["max_weight"], min_selected_genes=hp["min_selected_genes"], n_grid=2048
        )
        abst = np.asarray(out_w.pop("per_pert_abstained"), dtype=bool)
        p_fdp = np.asarray(out_w.pop("per_pert_fdp"), dtype=np.float64)
        p_nsel = np.asarray(out_w.pop("per_pert_n_sel"), dtype=np.int64)
        out_w.pop("per_pert_n_fp", None)
        act_m = ~abst
        n_act = int(np.sum(act_m))
        tot_sel = int(out_w.get("total_selected", 0))
        tot_fp = int(out_w.get("total_false", 0))
        tot_tp = int(tot_sel - tot_fp)
        if n_act > 0 and tot_sel > 0:
            cond_fdp: float | None = float(np.mean(p_fdp[act_m]))
            pl_fdp: float | None = float(tot_fp / tot_sel)
            act_calls = p_nsel[act_m].astype(np.float64)
            c_med: float | None = float(np.median(act_calls))
            c_iqr: list[float] | None = [float(np.quantile(act_calls, 0.25)), float(np.quantile(act_calls, 0.75))]
        else:
            cond_fdp = None
            pl_fdp = None
            c_med = None
            c_iqr = None
        return {
            "alpha": float(alpha_val),
            "n_test": int(len(s_te_m)),
            "n_active": n_act,
            "mean_per_perturbation_fdp": float(out_w["mean_per_perturbation_fdp"]),
            "cond_active_fdp": cond_fdp,
            "pooled_fdp": pl_fdp,
            "abstention_rate": float(out_w["abstention_rate"]),
            "total_selected": tot_sel,
            "total_true_positives": tot_tp,
            "total_false": tot_fp,
            "active_calls_median": c_med,
            "active_calls_iqr": c_iqr,
        }

    full_wcrc_a10 = _summarize_wcrc(s_tu, s_ca, s_te, float(alpha))
    full_wcrc_a20 = _summarize_wcrc(s_tu, s_ca, s_te, 0.20)

    return {
        "raw_pooled_pearson": float(raw_pred["pooled_pearson"]),
        "raw_pooled_pearson_ci95": raw_pred["pooled_pearson_ci95"],
        "silent_viol_raw": int(sil["all_support_violations_raw"]),
        "silent_viol_a1": int(sil["all_support_violations_a1"]),
        "raw_topk_pooled_fdp": float(res["rows"]["Raw"]["far_shift_eval"]["pooled_fdp"]),
        "full_wcrc_mean_fdp": float(full_wcrc_a10["mean_per_perturbation_fdp"]),
        "full_wcrc_cond_active_fdp": full_wcrc_a10["cond_active_fdp"],
        "full_wcrc_pooled_fdp": full_wcrc_a10["pooled_fdp"],
        "full_wcrc_abstention": float(full_wcrc_a10["abstention_rate"]),
        "full_wcrc_n_active": int(full_wcrc_a10["n_active"]),
        "full_wcrc_a10": full_wcrc_a10,
        "full_wcrc_a20": full_wcrc_a20,
        "ca_wcrc_far": cawcrc_far,
        "ca_wcrc_far_a20": cawcrc_far_a20,
    }


def load_panels_cluster_rehashed(
    *,
    inputs_dir: Path,
    embeddings_dir: Path,
    official_root: Path,
    split_manifest_path: Path,
    arc_raw_dir: Path,
    aux_meta_path: Path,
    split_seed: int,
) -> dict[str, dict[str, Any]]:
    """For split_seed==3501 return exact V3.6 splits; for other seeds re-hash Replogle/X-Atlas clusters."""
    if split_seed == 3501:
        return load_all_panels_stage2(
            inputs_dir=inputs_dir,
            embeddings_dir=embeddings_dir,
            official_root=official_root,
            split_manifest_path=split_manifest_path,
            arc_raw_dir=arc_raw_dir,
            aux_meta_path=aux_meta_path,
            seed=split_seed,
        )

    # Arc VCC H1 already re-hashes fit/tune/cal against fixed official ARC_H1_VAL by seed
    base_arc = load_all_panels_stage2(
        inputs_dir=inputs_dir,
        embeddings_dir=embeddings_dir,
        official_root=official_root,
        split_manifest_path=split_manifest_path,
        arc_raw_dir=arc_raw_dir,
        aux_meta_path=aux_meta_path,
        seed=split_seed,
    )
    panels: dict[str, dict[str, Any]] = {"arc_vcc_h1_val": base_arc["arc_vcc_h1_val"]}

    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    aux = np.load(aux_meta_path, allow_pickle=False)
    rep_ensg_to_sym = json.loads(str(aux["replogle_ensg_to_sym_json"].item()))
    pe, pe_mean = load_esm2_dict(official_root)

    def _rehash_clusters(all_targets: list[str], t2c: dict[str, int]) -> tuple[list[str], list[str], list[str], list[str]]:
        fit_t, tune_t, cal_t, te_t = [], [], [], []
        for t in all_targets:
            c = t2c[t]
            hv = int(hashlib.sha256(f"{split_seed}:cluster:{c}".encode("utf-8")).hexdigest()[:8], 16) % 20
            if hv < 11:
                fit_t.append(t)
            elif hv < 14:
                tune_t.append(t)
            elif hv < 17:
                cal_t.append(t)
            else:
                te_t.append(t)
        return fit_t, tune_t, cal_t, te_t

    # Replogle K562 <-> RPE1
    rep_in = np.load(inputs_dir / "replogle_profiles.npz", allow_pickle=False)
    rep_rows = rep_in["rows"].astype(str)
    rep_genes = rep_in["genes"].astype(str).tolist()
    rep_mat = np.asarray(rep_in["matrix"], dtype=np.float64)
    rep_rmap = {str(r): i for i, r in enumerate(rep_rows)}
    emb_sc_rep = np.load(embeddings_dir / "scgpt_replogle.npz", allow_pickle=False)["embedding"]
    emb_se_rep = np.load(embeddings_dir / "se600m_replogle.npz", allow_pickle=False)["embedding"]
    l2_rep = manifest["splits"]["replogle"]["level2_unseen_target_far_pathway_cluster"]

    for direction, src_ctx, tgt_ctx in (("K562_to_RPE1", "K562", "RPE1"), ("RPE1_to_K562", "RPE1", "K562")):
        blk = l2_rep[direction]
        t2c = blk["target_to_cluster"]
        all_t = blk["train_targets"] + blk["calibration_targets"] + blk["test_targets"]
        fit_t, tune_t, ca_t, te_t = _rehash_clusters(all_t, t2c)
        cluster_ids_te = np.array([t2c[t] for t in te_t], dtype=np.int64)

        b_src = rep_mat[rep_rmap[f"{src_ctx}::CONTROL"]]
        b_tgt = rep_mat[rep_rmap[f"{tgt_ctx}::CONTROL"]]
        sidx = lambda ts: [rep_rmap[f"{src_ctx}::{t}"] for t in ts]
        tidx = lambda ts: [rep_rmap[f"{tgt_ctx}::{t}"] for t in ts]

        x_f, x_tu, x_ca, x_te = (
            rep_mat[sidx(fit_t)] - b_src,
            rep_mat[sidx(tune_t)] - b_src,
            rep_mat[sidx(ca_t)] - b_src,
            rep_mat[sidx(te_t)] - b_src,
        )
        y_f, y_tu, y_ca, y_te = (
            rep_mat[tidx(fit_t)] - b_tgt,
            rep_mat[tidx(tune_t)] - b_tgt,
            rep_mat[tidx(ca_t)] - b_tgt,
            rep_mat[tidx(te_t)] - b_tgt,
        )

        def _proxy_deg(ym: np.ndarray) -> np.ndarray:
            q95 = np.quantile(np.abs(ym), 0.95, axis=1, keepdims=True)
            return np.abs(ym) >= np.maximum(q95, 0.05)

        pca_f, pca_tu, pca_ca = pca_hvg_features(x_f, x_tu, x_ca)
        _, _, pca_te = pca_hvg_features(x_f, x_tu, x_te)
        c_emb = rep_rmap[f"{src_ctx}::CONTROL"]
        sc_feats = tuple(emb_sc_rep[sidx(ts)] - emb_sc_rep[c_emb] for ts in (fit_t, tune_t, ca_t, te_t))
        se_feats = tuple(emb_se_rep[sidx(ts)] - emb_se_rep[c_emb] for ts in (fit_t, tune_t, ca_t, te_t))
        se_b0 = fit_predict_b0_tune(se_feats[0], y_f, se_feats[1], y_tu, se_feats[2], se_feats[3], seed=split_seed)
        dcos_tu = cosine_distance_to_nearest(x_tu, x_f)
        dcos_ca = cosine_distance_to_nearest(x_ca, x_f)
        dcos_te = cosine_distance_to_nearest(x_te, x_f)
        far_mask = dcos_te >= float(np.median(dcos_te))

        sym_f, sym_tu, sym_ca, sym_te = (
            [rep_ensg_to_sym.get(t, t) for t in fit_t],
            [rep_ensg_to_sym.get(t, t) for t in tune_t],
            [rep_ensg_to_sym.get(t, t) for t in ca_t],
            [rep_ensg_to_sym.get(t, t) for t in te_t],
        )
        esm_mats = tuple(build_target_esm2_matrix(syms, pe, pe_mean)[0] for syms in (sym_f, sym_tu, sym_ca, sym_te))

        panels[f"replogle_{direction}"] = {
            "panel_name": f"replogle_{direction}",
            "deg_truth_type": "top5pct_abs_delta_proxy",
            "genes": rep_genes,
            "b_src": b_src,
            "b_tgt": b_tgt,
            "fit_targets": fit_t,
            "tune_targets": tune_t,
            "cal_targets": ca_t,
            "test_targets": te_t,
            "fit_symbols": sym_f,
            "tune_symbols": sym_tu,
            "cal_symbols": sym_ca,
            "test_symbols": sym_te,
            "x_raw": (x_f, x_tu, x_ca, x_te),
            "y_fit": y_f,
            "y_tune": y_tu,
            "y_cal": y_ca,
            "y_te": y_te,
            "deg_tune": _proxy_deg(y_tu),
            "deg_cal": _proxy_deg(y_ca),
            "deg_te": _proxy_deg(y_te),
            "dcos_tune": dcos_tu,
            "dcos_cal": dcos_ca,
            "dcos_te": dcos_te,
            "far_mask_te": far_mask,
            "cluster_ids_te": cluster_ids_te,
            "backbones": {"pca_hvg": (pca_f, pca_tu, pca_ca, pca_te), "scgpt": sc_feats, "se600m": se_feats},
            "esm2_targets": esm_mats,
            "se600m_b0_te": se_b0["test"],
        }

    # X-Atlas PIE
    x_in = np.load(inputs_dir / "xatlas_profiles.npz", allow_pickle=False)
    x_genes = x_in["genes"].astype(str).tolist()
    x_mat = x_in["matrix"]
    x_rmap = {str(r): i for i, r in enumerate(x_in["rows"].astype(str))}
    emb_sc_x_obj = np.load(embeddings_dir / "scgpt_xatlas.npz", allow_pickle=False)
    emb_se_x_obj = np.load(embeddings_dir / "se600m_xatlas.npz", allow_pickle=False)
    emb_sc_x, emb_se_x = emb_sc_x_obj["embedding"], emb_se_x_obj["embedding"]
    emb_x_rmap = {str(r): i for i, r in enumerate(emb_sc_x_obj["rows"].astype(str))}
    x_tmap = {str(t): i for i, t in enumerate(aux["xatlas_targets"].astype(str))}
    hct_deg_dense = np.zeros((len(x_tmap), len(x_genes)), dtype=bool)
    hek_deg_dense = np.zeros((len(x_tmap), len(x_genes)), dtype=bool)
    hct_rc, hek_rc = aux["xatlas_hct_sig_rc"], aux["xatlas_hek_sig_rc"]
    hct_deg_dense[hct_rc[:, 0], hct_rc[:, 1]] = True
    hek_deg_dense[hek_rc[:, 0], hek_rc[:, 1]] = True

    l2_x = manifest["splits"]["x_atlas_pie"]["level2_unseen_target_far_pathway_cluster"]
    for direction, src_ctx, tgt_ctx in (("HCT116_to_HEK293T", "hct116", "hek293t"), ("HEK293T_to_HCT116", "hek293t", "hct116")):
        blk = l2_x[direction]
        t2c = blk["target_to_cluster"]
        all_t = blk["train_targets"] + blk["calibration_targets"] + blk["test_targets"]
        fit_t, tune_t, ca_t, te_t = _rehash_clusters(all_t, t2c)
        cluster_ids_te = np.array([t2c[t] for t in te_t], dtype=np.int64)

        b_src = np.asarray(x_mat[x_rmap[f"{src_ctx}::CONTROL"]], dtype=np.float64)
        b_tgt = np.asarray(x_mat[x_rmap[f"{tgt_ctx}::CONTROL"]], dtype=np.float64)
        sidx = lambda ts: [x_rmap[f"{src_ctx}::{t}"] for t in ts]
        tidx = lambda ts: [x_rmap[f"{tgt_ctx}::{t}"] for t in ts]
        esidx = lambda ts: [emb_x_rmap[f"{src_ctx}::{t}"] for t in ts]

        x_f, x_tu, x_ca, x_te = (
            np.asarray(x_mat[sidx(fit_t)], dtype=np.float64) - b_src,
            np.asarray(x_mat[sidx(tune_t)], dtype=np.float64) - b_src,
            np.asarray(x_mat[sidx(ca_t)], dtype=np.float64) - b_src,
            np.asarray(x_mat[sidx(te_t)], dtype=np.float64) - b_src,
        )
        y_f, y_tu, y_ca, y_te = (
            np.asarray(x_mat[tidx(fit_t)], dtype=np.float64) - b_tgt,
            np.asarray(x_mat[tidx(tune_t)], dtype=np.float64) - b_tgt,
            np.asarray(x_mat[tidx(ca_t)], dtype=np.float64) - b_tgt,
            np.asarray(x_mat[tidx(te_t)], dtype=np.float64) - b_tgt,
        )
        deg_src = hek_deg_dense if tgt_ctx == "hek293t" else hct_deg_dense
        deg_tu = deg_src[[x_tmap[t] for t in tune_t]]
        deg_ca = deg_src[[x_tmap[t] for t in ca_t]]
        deg_te = deg_src[[x_tmap[t] for t in te_t]]

        pca_f, pca_tu, pca_ca = pca_hvg_features(x_f, x_tu, x_ca)
        _, _, pca_te = pca_hvg_features(x_f, x_tu, x_te)
        c_emb = emb_x_rmap[f"{src_ctx}::CONTROL"]
        sc_feats = tuple(emb_sc_x[esidx(ts)] - emb_sc_x[c_emb] for ts in (fit_t, tune_t, ca_t, te_t))
        se_feats = tuple(emb_se_x[esidx(ts)] - emb_se_x[c_emb] for ts in (fit_t, tune_t, ca_t, te_t))
        se_b0 = fit_predict_b0_tune(se_feats[0], y_f, se_feats[1], y_tu, se_feats[2], se_feats[3], seed=split_seed)
        dcos_tu = cosine_distance_to_nearest(x_tu, x_f)
        dcos_ca = cosine_distance_to_nearest(x_ca, x_f)
        dcos_te = cosine_distance_to_nearest(x_te, x_f)
        far_mask = dcos_te >= float(np.median(dcos_te))
        esm_mats = tuple(build_target_esm2_matrix(ts, pe, pe_mean)[0] for ts in (fit_t, tune_t, ca_t, te_t))

        panels[f"xatlas_{direction}"] = {
            "panel_name": f"xatlas_{direction}",
            "deg_truth_type": "official_fdr_lt_0_05",
            "genes": x_genes,
            "b_src": b_src,
            "b_tgt": b_tgt,
            "fit_targets": fit_t,
            "tune_targets": tune_t,
            "cal_targets": ca_t,
            "test_targets": te_t,
            "fit_symbols": fit_t,
            "tune_symbols": tune_t,
            "cal_symbols": ca_t,
            "test_symbols": te_t,
            "x_raw": (x_f, x_tu, x_ca, x_te),
            "y_fit": y_f,
            "y_tune": y_tu,
            "y_cal": y_ca,
            "y_te": y_te,
            "deg_tune": deg_tu,
            "deg_cal": deg_ca,
            "deg_te": deg_te,
            "dcos_tune": dcos_tu,
            "dcos_cal": dcos_ca,
            "dcos_te": dcos_te,
            "far_mask_te": far_mask,
            "cluster_ids_te": cluster_ids_te,
            "backbones": {"pca_hvg": (pca_f, pca_tu, pca_ca, pca_te), "scgpt": sc_feats, "se600m": se_feats},
            "esm2_targets": esm_mats,
            "se600m_b0_te": se_b0["test"],
        }

    return panels


def _run_model_on_panel(
    *,
    pan: dict[str, Any],
    model_key: str,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    y_fit, y_tune = pan["y_fit"], pan["y_tune"]
    if model_key == "mean_delta":
        mu = y_fit.mean(axis=0, keepdims=True)
        return _eval_with_cawcrc(
            pan=pan,
            model_key=model_key,
            arch_family="Anchor",
            pred_tu=np.broadcast_to(mu, y_tune.shape).copy(),
            pred_ca=np.broadcast_to(mu, pan["y_cal"].shape).copy(),
            pred_te=np.broadcast_to(mu, pan["y_te"].shape).copy(),
            seed=seed,
        )

    if model_key.startswith("linear_"):
        bb = model_key.replace("linear_", "")
        xf, xtu, xca, xte = pan["backbones"][bb]
        b0 = fit_predict_b0_tune(xf, y_fit, xtu, y_tune, xca, xte, seed=seed)
        return _eval_with_cawcrc(
            pan=pan, model_key=model_key, arch_family="Linear",
            pred_tu=b0["tune"], pred_ca=b0["cal"], pred_te=b0["test"], seed=seed,
        )

    if model_key.startswith("rbf_kernel_"):
        bb = model_key.replace("rbf_kernel_", "")
        xf, xtu, xca, xte = pan["backbones"][bb]
        res = fit_predict_rbf_kernel_tune(xf, y_fit, xtu, y_tune, xca, xte)
        return _eval_with_cawcrc(
            pan=pan, model_key=model_key, arch_family="Nonlinear",
            pred_tu=res["tune"], pred_ca=res["cal"], pred_te=res["test"], seed=seed,
        )

    if model_key.startswith("residual_mlp_"):
        bb = model_key.replace("residual_mlp_", "")
        xf, xtu, xca, xte = pan["backbones"][bb]
        b0 = fit_predict_b0_tune(xf, y_fit, xtu, y_tune, xca, xte, seed=seed)
        res = fit_predict_residual_mlp_tune(
            xf,
            y_fit,
            xtu,
            y_tune,
            xca,
            xte,
            base_fit=b0["oof_fit"],
            base_tune=b0["tune"],
            base_cal=b0["cal"],
            base_te=b0["test"],
            device=device,
            seed=seed,
        )
        return _eval_with_cawcrc(
            pan=pan, model_key=model_key, arch_family="Nonlinear",
            pred_tu=res["tune"], pred_ca=res["cal"], pred_te=res["test"], seed=seed,
        )

    if model_key == "cpa_esm2":
        res = fit_predict_cpa_esm2_tune(pan, device, seed=seed)
        return _eval_with_cawcrc(
            pan=pan, model_key=model_key, arch_family="EndToEnd",
            pred_tu=res["tune"], pred_ca=res["cal"], pred_te=res["test"], seed=seed,
        )

    if model_key == "state_pseudobulk":
        res = fit_predict_state_pb_tune(pan, device, seed=seed)
        return _eval_with_cawcrc(
            pan=pan, model_key=model_key, arch_family="EndToEnd",
            pred_tu=res["tune"], pred_ca=res["cal"], pred_te=res["test"], seed=seed,
        )

    raise ValueError(f"Unsupported model_key: {model_key}")


PART_A_MODELS = [
    "linear_pca_hvg", "linear_scgpt", "linear_se600m",
    "rbf_kernel_pca_hvg", "rbf_kernel_scgpt", "rbf_kernel_se600m",
    "residual_mlp_scgpt", "residual_mlp_se600m",
    "cpa_esm2", "state_pseudobulk",
]

PART_B_MODELS = [
    "mean_delta", "linear_pca_hvg", "linear_scgpt", "linear_se600m",
    "rbf_kernel_pca_hvg", "rbf_kernel_scgpt", "rbf_kernel_se600m",
    "residual_mlp_scgpt", "residual_mlp_se600m",
    "cpa_esm2", "state_pseudobulk",
]


def _fmt_opt(val: float | None) -> str:
    return "NA" if val is None else f"{val:.4f}"


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _aggregate_multisplit(part_a: dict[str, dict[str, Any]], part_b_raw: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    multisplit_summary: dict[str, dict[str, Any]] = {}
    for p_name in part_a:
        multisplit_summary[p_name] = {}
        for m in PART_B_MODELS:
            recs = [part_b_raw[str(s)][p_name][m] for s in (3501, 3502, 3503)]
            rs = [r["raw_pooled_pearson"] for r in recs]
            viols = [r["silent_viol_raw"] for r in recs]
            wcrc_pls = [r["full_wcrc_pooled_fdp"] for r in recs if r["full_wcrc_pooled_fdp"] is not None]
            wcrc20_pls = [r["full_wcrc_a20"]["pooled_fdp"] for r in recs if r.get("full_wcrc_a20", {}).get("pooled_fdp") is not None]
            ca_pls = [r["ca_wcrc_far"]["pooled_fdp"] for r in recs if r["ca_wcrc_far"]["certified_active"] and r["ca_wcrc_far"]["pooled_fdp"] is not None]
            ca_certs = [1 if r["ca_wcrc_far"]["certified_active"] else 0 for r in recs]
            ca20_pls = [r["ca_wcrc_far_a20"]["pooled_fdp"] for r in recs if r["ca_wcrc_far_a20"]["certified_active"] and r["ca_wcrc_far_a20"]["pooled_fdp"] is not None]
            ca20_certs = [1 if r["ca_wcrc_far_a20"]["certified_active"] else 0 for r in recs]
            multisplit_summary[p_name][m] = {
                "n_splits": 3,
                "raw_pooled_pearson": {"mean": float(np.mean(rs)), "sd": float(np.std(rs, ddof=1)), "values": rs},
                "silent_viol_raw": {"mean": float(np.mean(viols)), "sd": float(np.std(viols, ddof=1)), "values": viols},
                "silent_viol_a1_max": int(max(r["silent_viol_a1"] for r in recs)),
                "wcrc_pooled_fdp": {
                    "mean": float(np.mean(wcrc_pls)) if wcrc_pls else None,
                    "sd": float(np.std(wcrc_pls, ddof=1)) if len(wcrc_pls) > 1 else None,
                    "n_active_splits": len(wcrc_pls),
                    "values": [r["full_wcrc_pooled_fdp"] for r in recs],
                },
                "wcrc_a20_pooled_fdp": {
                    "mean": float(np.mean(wcrc20_pls)) if wcrc20_pls else None,
                    "sd": float(np.std(wcrc20_pls, ddof=1)) if len(wcrc20_pls) > 1 else None,
                    "n_active_splits": len(wcrc20_pls),
                    "values": [r.get("full_wcrc_a20", {}).get("pooled_fdp") for r in recs],
                },
                "ca_wcrc_n_certified": int(sum(ca_certs)),
                "ca_wcrc_certified_pooled_fdp_mean": float(np.mean(ca_pls)) if ca_pls else None,
                "ca_wcrc_a20_n_certified": int(sum(ca20_certs)),
                "ca_wcrc_a20_certified_pooled_fdp_mean": float(np.mean(ca20_pls)) if ca20_pls else None,
            }
    return multisplit_summary


def merge_split_outputs(out_dir: Path) -> Path:
    """Merge stage2_v6_split_{3501,3502,3503}.json into canonical stage2_v6_cawcrc_and_multisplit.json."""
    s1 = json.loads((out_dir / "stage2_v6_split_3501.json").read_text(encoding="utf-8"))
    s2 = json.loads((out_dir / "stage2_v6_split_3502.json").read_text(encoding="utf-8"))
    s3 = json.loads((out_dir / "stage2_v6_split_3503.json").read_text(encoding="utf-8"))

    part_a: dict[str, dict[str, Any]] = {}
    part_b_raw: dict[str, dict[str, dict[str, Any]]] = {"3501": {}, "3502": {}, "3503": {}}
    for p_name, mdict in s1["panels"].items():
        part_a[p_name] = {m: mdict[m] for m in PART_A_MODELS}
        part_b_raw["3501"][p_name] = {m: mdict[m] for m in PART_B_MODELS}
    part_b_raw["3502"] = s2["panels"]
    part_b_raw["3503"] = s3["panels"]

    wall_total = round(sum(float(x["wall_seconds"]) for x in (s1, s2, s3)), 3)
    gpu_total = round(sum(float(x["gpu_hours_used"]) for x in (s1, s2, s3)), 6)
    split_jobs = {
        "3501": {"slurm_job_id": str(s1["slurm_job_id"]), "wall_seconds": s1["wall_seconds"], "gpu_hours_used": s1["gpu_hours_used"], "device": s1["device"]},
        "3502": {"slurm_job_id": str(s2["slurm_job_id"]), "wall_seconds": s2["wall_seconds"], "gpu_hours_used": s2["gpu_hours_used"], "device": s2["device"]},
        "3503": {"slurm_job_id": str(s3["slurm_job_id"]), "wall_seconds": s3["wall_seconds"], "gpu_hours_used": s3["gpu_hours_used"], "device": s3["device"]},
    }
    out = {
        "stage": "v6_cawcrc_and_multisplit_robustness",
        "slurm_job_id": ",".join(split_jobs[k]["slurm_job_id"] for k in ("3501", "3502", "3503")),
        "split_jobs": split_jobs,
        "device": str(s1["device"]),
        "wall_seconds": wall_total,
        "gpu_hours_used": gpu_total,
        "alpha": 0.10,
        "delta": 0.05,
        "part_a_cawcrc_vs_wcrc_5panels": part_a,
        "part_b_multisplit_raw": part_b_raw,
        "part_b_multisplit_summary": _aggregate_multisplit(part_a, part_b_raw),
    }
    out_path = out_dir / "stage2_v6_cawcrc_and_multisplit.json"
    _atomic_write_json(out_path, out)
    print(f"[PASS] Merged 3 splits ({wall_total:.2f}s total, {gpu_total:.6f} GPUh) -> {out_path}", flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs-dir", type=Path, required=False)
    ap.add_argument("--embeddings-dir", type=Path, required=False)
    ap.add_argument("--official-root", type=Path, required=False)
    ap.add_argument("--split-manifest", type=Path, required=False)
    ap.add_argument("--arc-raw-dir", type=Path, required=False)
    ap.add_argument("--aux-meta", type=Path, required=False)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split-seed", choices=("all", "3501", "3502", "3503"), default="all")
    ap.add_argument("--merge-splits", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_splits:
        merge_split_outputs(args.out_dir)
        return 0

    for req_name in ("inputs_dir", "embeddings_dir", "official_root", "split_manifest", "arc_raw_dir", "aux_meta"):
        if getattr(args, req_name) is None:
            raise ValueError(f"--{req_name.replace('_', '-')} is required unless --merge-splits is set.")

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V6-SCNet] device={device} split_seed={args.split_seed}", flush=True)

    if args.split_seed in ("3501", "3502", "3503"):
        sp_seed = int(args.split_seed)
        models_to_run = list(dict.fromkeys(PART_A_MODELS + PART_B_MODELS)) if sp_seed == 3501 else PART_B_MODELS
        panels_sp = load_panels_cluster_rehashed(
            inputs_dir=args.inputs_dir,
            embeddings_dir=args.embeddings_dir,
            official_root=args.official_root,
            split_manifest_path=args.split_manifest,
            arc_raw_dir=args.arc_raw_dir,
            aux_meta_path=args.aux_meta,
            split_seed=sp_seed,
        )
        split_out_path = args.out_dir / f"stage2_v6_split_{sp_seed}.json"
        panels_res: dict[str, dict[str, Any]] = {}
        for p_name, pan in panels_sp.items():
            panels_res[p_name] = {}
            for m in models_to_run:
                _set_seed(sp_seed)
                rec = _run_model_on_panel(pan=pan, model_key=m, device=device, seed=sp_seed)
                panels_res[p_name][m] = rec
                cw = rec["ca_wcrc_far"]
                cw20 = rec["ca_wcrc_far_a20"]
                print(
                    f"[s={sp_seed}] {p_name} | {m:18s} | r={rec['raw_pooled_pearson']:.4f} | "
                    f"WCRC Pl={_fmt_opt(rec['full_wcrc_pooled_fdp'])} | "
                    f"CA10={cw['certified_active']} | CA20={cw20['certified_active']} Pl={_fmt_opt(cw20['pooled_fdp'])} TP={cw20['total_true_positives']}",
                    flush=True,
                )
            wall_s = float(time.monotonic() - t0)
            _atomic_write_json(
                split_out_path,
                {
                    "stage": f"v6_split_{sp_seed}",
                    "split_seed": sp_seed,
                    "slurm_job_id": str(os.environ.get("SLURM_JOB_ID", "local")),
                    "device": str(device),
                    "wall_seconds": round(wall_s, 3),
                    "gpu_hours_used": round(wall_s / 3600.0, 6),
                    "panels": panels_res,
                },
            )
            print(f"[CKPT] Saved {len(panels_res)}/5 panels -> {split_out_path} ({wall_s:.1f}s)", flush=True)
        print(f"[PASS] Completed split_seed={sp_seed} -> {split_out_path}", flush=True)
        return 0

    # Full sequential mode (split_seed == "all")
    panels_3501 = load_panels_cluster_rehashed(
        inputs_dir=args.inputs_dir,
        embeddings_dir=args.embeddings_dir,
        official_root=args.official_root,
        split_manifest_path=args.split_manifest,
        arc_raw_dir=args.arc_raw_dir,
        aux_meta_path=args.aux_meta,
        split_seed=3501,
    )
    part_a: dict[str, dict[str, Any]] = {}
    for p_name, pan in panels_3501.items():
        part_a[p_name] = {}
        for m in PART_A_MODELS:
            _set_seed(3501)
            rec = _run_model_on_panel(pan=pan, model_key=m, device=device, seed=3501)
            part_a[p_name][m] = rec
            cw = rec["ca_wcrc_far"]
            cw20 = rec["ca_wcrc_far_a20"]
            print(
                f"[PartA s=3501] {p_name} | {m:18s} | WCRC Pl={_fmt_opt(rec['full_wcrc_pooled_fdp'])} (abs={rec['full_wcrc_abstention']:.2%}) "
                f"| CA10 cert={cw['certified_active']} Pl={_fmt_opt(cw['pooled_fdp'])} (abs={cw['abstention_rate']:.2%}) "
                f"| CA20 cert={cw20['certified_active']} Pl={_fmt_opt(cw20['pooled_fdp'])} (abs={cw20['abstention_rate']:.2%}, TP={cw20['total_true_positives']})",
                flush=True,
            )

    part_b_raw: dict[str, dict[str, dict[str, Any]]] = {"3501": {}, "3502": {}, "3503": {}}
    for p_name, pan in panels_3501.items():
        part_b_raw["3501"][p_name] = {}
        for m in PART_B_MODELS:
            if m in part_a[p_name]:
                part_b_raw["3501"][p_name][m] = part_a[p_name][m]
            else:
                _set_seed(3501)
                part_b_raw["3501"][p_name][m] = _run_model_on_panel(pan=pan, model_key=m, device=device, seed=3501)

    for sp_seed in (3502, 3503):
        panels_sp = load_panels_cluster_rehashed(
            inputs_dir=args.inputs_dir,
            embeddings_dir=args.embeddings_dir,
            official_root=args.official_root,
            split_manifest_path=args.split_manifest,
            arc_raw_dir=args.arc_raw_dir,
            aux_meta_path=args.aux_meta,
            split_seed=sp_seed,
        )
        part_b_raw[str(sp_seed)] = {}
        for p_name, pan in panels_sp.items():
            part_b_raw[str(sp_seed)][p_name] = {}
            for m in PART_B_MODELS:
                _set_seed(sp_seed)
                rec = _run_model_on_panel(pan=pan, model_key=m, device=device, seed=sp_seed)
                part_b_raw[str(sp_seed)][p_name][m] = rec
                print(
                    f"[PartB s={sp_seed}] {p_name} | {m:18s} | r={rec['raw_pooled_pearson']:.4f} | "
                    f"viol={rec['silent_viol_raw']}->{rec['silent_viol_a1']} | "
                    f"CA cert={rec['ca_wcrc_far']['certified_active']} Pl={_fmt_opt(rec['ca_wcrc_far']['pooled_fdp'])}",
                    flush=True,
                )

    multisplit_summary = _aggregate_multisplit(part_a, part_b_raw)
    wall_s = float(time.monotonic() - t0)
    gpu_h = round(wall_s / 3600.0, 6)
    out = {
        "stage": "v6_cawcrc_and_multisplit_robustness",
        "slurm_job_id": str(os.environ.get("SLURM_JOB_ID", "local")),
        "device": str(device),
        "wall_seconds": round(wall_s, 3),
        "gpu_hours_used": gpu_h,
        "alpha": 0.10,
        "delta": 0.05,
        "part_a_cawcrc_vs_wcrc_5panels": part_a,
        "part_b_multisplit_raw": part_b_raw,
        "part_b_multisplit_summary": multisplit_summary,
    }
    out_path = args.out_dir / "stage2_v6_cawcrc_and_multisplit.json"
    _atomic_write_json(out_path, out)
    print(f"[PASS] Saved V6 SCNet results in {wall_s:.2f}s ({gpu_h:.6f} GPUh) -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
