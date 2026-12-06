"""Shared zero-leakage 4-way dataset & feature loader for SCNet Stage 2 runners."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def split_train_to_fit_tune_by_cluster(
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

    s_fit, s_tune, s_cal, s_te = set(fit_t), set(tune_t), set(cal_targets), set(test_targets)
    assert len(s_fit) > 0 and len(s_tune) > 0 and len(s_cal) > 0 and len(s_te) > 0
    assert not (s_fit & s_tune) and not (s_fit & s_cal) and not (s_fit & s_te)
    assert not (s_tune & s_cal) and not (s_tune & s_te) and not (s_cal & s_te)
    return fit_t, tune_t


def cosine_distance_to_nearest(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    qn = np.linalg.norm(query, axis=1, keepdims=True)
    rn = np.linalg.norm(ref, axis=1, keepdims=True)
    qs = np.where(qn > 1e-12, query / np.maximum(qn, 1e-12), 0.0)
    rs = np.where(rn > 1e-12, ref / np.maximum(rn, 1e-12), 0.0)
    sim = np.clip(qs @ rs.T, -1.0, 1.0)
    return np.clip(1.0 - np.max(sim, axis=1), 0.0, 2.0)


def pca_hvg_features(
    x_fit: np.ndarray,
    x_tune: np.ndarray,
    x_eval: np.ndarray,
    n_hvg: int = 2000,
    n_comp: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit HVG selection + SVD strictly on x_fit, transform x_tune and x_eval."""
    var = np.var(x_fit, axis=0)
    top_idx = np.argsort(-var, kind="stable")[: min(n_hvg, x_fit.shape[1])]
    xf = x_fit[:, top_idx]
    xt = x_tune[:, top_idx]
    xe = x_eval[:, top_idx]
    mu = xf.mean(axis=0, keepdims=True)
    sd = np.maximum(xf.std(axis=0, keepdims=True), 1e-6)
    zf = (xf - mu) / sd
    zt = (xt - mu) / sd
    ze = (xe - mu) / sd
    k = min(n_comp, zf.shape[0], zf.shape[1])
    _, _, vt = np.linalg.svd(zf, full_matrices=False)
    proj = vt[:k].T
    return zf @ proj, zt @ proj, ze @ proj


def fit_ridge_features(x: np.ndarray, y: np.ndarray, lam: float) -> dict[str, Any]:
    mu_x = x.mean(axis=0)
    sd_x = np.maximum(x.std(axis=0), 1e-6)
    xs = (x - mu_x) / sd_x
    mu_y = y.mean(axis=0)
    yc = y - mu_y
    n, d = xs.shape
    if n >= d:
        w = np.linalg.solve(xs.T @ xs + lam * np.eye(d), xs.T @ yc)
        return {"mode": "primal", "mu_x": mu_x, "sd_x": sd_x, "mu_y": mu_y, "w": w}
    alpha = np.linalg.solve(xs @ xs.T + lam * np.eye(n), yc)
    return {"mode": "dual", "mu_x": mu_x, "sd_x": sd_x, "mu_y": mu_y, "xs": xs, "alpha": alpha}


def predict_ridge_features(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    xs = (x - model["mu_x"]) / model["sd_x"]
    if model["mode"] == "primal":
        return xs @ model["w"] + model["mu_y"]
    return (xs @ model["xs"].T) @ model["alpha"] + model["mu_y"]


def fit_predict_b0_tune(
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
    """Fit B0 ridge on fit, select lambda strictly on tune, emit oof_fit/tune/cal/test."""
    best_lam = lambdas[0]
    best_corr = -np.inf
    best_model: dict[str, Any] | None = None
    for lam in lambdas:
        mod = fit_ridge_features(x_fit, y_fit, lam)
        pt = predict_ridge_features(mod, x_tune)
        corr = float(np.corrcoef(pt.ravel(), y_tune.ravel())[0, 1]) if np.std(pt) > 1e-12 and np.std(y_tune) > 1e-12 else -1.0
        if corr > best_corr:
            best_corr = corr
            best_lam = lam
            best_model = mod

    assert best_model is not None
    rng = np.random.default_rng(seed)
    n_fit = len(x_fit)
    perm = rng.permutation(n_fit)
    oof_b0 = np.empty_like(y_fit, dtype=np.float64)
    for val_idx in np.array_split(perm, min(n_oof_folds, max(2, n_fit // 10))):
        tr_mask = np.ones(n_fit, dtype=bool)
        tr_mask[val_idx] = False
        fm = fit_ridge_features(x_fit[tr_mask], y_fit[tr_mask], best_lam)
        oof_b0[val_idx] = predict_ridge_features(fm, x_fit[val_idx])

    return {
        "best_lambda": float(best_lam),
        "oof_fit": oof_b0,
        "tune": predict_ridge_features(best_model, x_tune),
        "cal": predict_ridge_features(best_model, x_cal),
        "test": predict_ridge_features(best_model, x_te),
    }


def load_esm2_dict(official_root: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    pe_raw = torch.load(official_root / "se600m/protein_embeddings.pt", map_location="cpu", weights_only=False)
    pe = {str(k): v.float().numpy() for k, v in pe_raw.items()}
    mean_vec = np.mean(np.stack(list(pe.values())), axis=0)
    return pe, mean_vec


def build_target_esm2_matrix(
    symbols: list[str],
    pe: dict[str, np.ndarray],
    fallback_vec: np.ndarray,
) -> tuple[np.ndarray, int]:
    rows = []
    n_hit = 0
    for s in symbols:
        if s in pe:
            rows.append(pe[s])
            n_hit += 1
        else:
            rows.append(fallback_vec)
    return np.stack(rows).astype(np.float32), n_hit


def load_all_panels_stage2(
    *,
    inputs_dir: Path,
    embeddings_dir: Path,
    official_root: Path,
    split_manifest_path: Path,
    arc_raw_dir: Path,
    aux_meta_path: Path,
    seed: int = 3501,
) -> dict[str, dict[str, Any]]:
    """Load all 5 V3.6 4-way panels strictly from cloud inputs/embeddings/aux_meta."""
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    aux = np.load(aux_meta_path, allow_pickle=False)
    rep_ensg_to_sym = json.loads(str(aux["replogle_ensg_to_sym_json"].item()))
    pe, pe_mean = load_esm2_dict(official_root)

    sc_vocab = json.loads((official_root / "scgpt_human/vocab.json").read_text(encoding="utf-8"))
    sc_ckpt = torch.load(official_root / "scgpt_human/best_model.pt", map_location="cpu", weights_only=False)
    sc_emb_w = sc_ckpt["encoder.embedding.weight"].float().numpy()

    panels: dict[str, dict[str, Any]] = {}

    # 1-2. Replogle K562 <-> RPE1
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
        tr_t, ca_t, te_t = blk["train_targets"], blk["calibration_targets"], blk["test_targets"]
        fit_t, tune_t = split_train_to_fit_tune_by_cluster(tr_t, t2c, ca_t, te_t)
        far_set = set(blk["far_shift_test_targets"])
        far_mask = np.array([t in far_set for t in te_t], dtype=bool)
        cluster_ids_te = np.array([t2c[t] for t in te_t], dtype=np.int64)

        b_src = rep_mat[rep_rmap[f"{src_ctx}::CONTROL"]]
        b_tgt = rep_mat[rep_rmap[f"{tgt_ctx}::CONTROL"]]
        sidx = lambda ts: [rep_rmap[f"{src_ctx}::{t}"] for t in ts]
        tidx = lambda ts: [rep_rmap[f"{tgt_ctx}::{t}"] for t in ts]

        x_raw_fit = rep_mat[sidx(fit_t)] - b_src
        x_raw_tune = rep_mat[sidx(tune_t)] - b_src
        x_raw_cal = rep_mat[sidx(ca_t)] - b_src
        x_raw_te = rep_mat[sidx(te_t)] - b_src

        y_fit = rep_mat[tidx(fit_t)] - b_tgt
        y_tune = rep_mat[tidx(tune_t)] - b_tgt
        y_cal = rep_mat[tidx(ca_t)] - b_tgt
        y_te = rep_mat[tidx(te_t)] - b_tgt

        def _proxy_deg(ym: np.ndarray) -> np.ndarray:
            q95 = np.quantile(np.abs(ym), 0.95, axis=1, keepdims=True)
            return np.abs(ym) >= np.maximum(q95, 0.05)

        pca_fit, pca_tune, pca_cal = pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_cal)
        _, _, pca_te = pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_te)

        c_emb = rep_rmap[f"{src_ctx}::CONTROL"]
        sc_feats = (
            emb_sc_rep[sidx(fit_t)] - emb_sc_rep[c_emb],
            emb_sc_rep[sidx(tune_t)] - emb_sc_rep[c_emb],
            emb_sc_rep[sidx(ca_t)] - emb_sc_rep[c_emb],
            emb_sc_rep[sidx(te_t)] - emb_sc_rep[c_emb],
        )
        se_feats = (
            emb_se_rep[sidx(fit_t)] - emb_se_rep[c_emb],
            emb_se_rep[sidx(tune_t)] - emb_se_rep[c_emb],
            emb_se_rep[sidx(ca_t)] - emb_se_rep[c_emb],
            emb_se_rep[sidx(te_t)] - emb_se_rep[c_emb],
        )
        se_b0 = fit_predict_b0_tune(se_feats[0], y_fit, se_feats[1], y_tune, se_feats[2], se_feats[3], seed=seed)

        sym_fit = [rep_ensg_to_sym.get(t, t) for t in fit_t]
        sym_tune = [rep_ensg_to_sym.get(t, t) for t in tune_t]
        sym_cal = [rep_ensg_to_sym.get(t, t) for t in ca_t]
        sym_te = [rep_ensg_to_sym.get(t, t) for t in te_t]
        esm_fit, _ = build_target_esm2_matrix(sym_fit, pe, pe_mean)
        esm_tune, _ = build_target_esm2_matrix(sym_tune, pe, pe_mean)
        esm_cal, _ = build_target_esm2_matrix(sym_cal, pe, pe_mean)
        esm_te, _ = build_target_esm2_matrix(sym_te, pe, pe_mean)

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
            "fit_symbols": sym_fit,
            "tune_symbols": sym_tune,
            "cal_symbols": sym_cal,
            "test_symbols": sym_te,
            "x_raw": (x_raw_fit, x_raw_tune, x_raw_cal, x_raw_te),
            "y_fit": y_fit,
            "y_tune": y_tune,
            "y_cal": y_cal,
            "y_te": y_te,
            "deg_tune": _proxy_deg(y_tune),
            "deg_cal": _proxy_deg(y_cal),
            "deg_te": _proxy_deg(y_te),
            "dcos_tune": cosine_distance_to_nearest(x_raw_tune, x_raw_fit),
            "dcos_cal": cosine_distance_to_nearest(x_raw_cal, x_raw_fit),
            "dcos_te": cosine_distance_to_nearest(x_raw_te, x_raw_fit),
            "far_mask_te": far_mask,
            "cluster_ids_te": cluster_ids_te,
            "backbones": {
                "pca_hvg": (pca_fit, pca_tune, pca_cal, pca_te),
                "scgpt": sc_feats,
                "se600m": se_feats,
            },
            "esm2_targets": (esm_fit, esm_tune, esm_cal, esm_te),
            "se600m_b0_te": se_b0["test"],
        }

    # 3-4. X-Atlas PIE HCT116 <-> HEK293T
    x_in = np.load(inputs_dir / "xatlas_profiles.npz", allow_pickle=False)
    x_rows = x_in["rows"].astype(str)
    x_genes = x_in["genes"].astype(str).tolist()
    x_mat = x_in["matrix"]
    x_rmap = {str(r): i for i, r in enumerate(x_rows)}

    emb_sc_x_obj = np.load(embeddings_dir / "scgpt_xatlas.npz", allow_pickle=False)
    emb_se_x_obj = np.load(embeddings_dir / "se600m_xatlas.npz", allow_pickle=False)
    emb_sc_x = emb_sc_x_obj["embedding"]
    emb_se_x = emb_se_x_obj["embedding"]
    emb_x_rmap = {str(r): i for i, r in enumerate(emb_sc_x_obj["rows"].astype(str))}

    x_tmap = {str(t): i for i, t in enumerate(aux["xatlas_targets"].astype(str))}
    hct_deg_dense = np.zeros((len(x_tmap), len(x_genes)), dtype=bool)
    hek_deg_dense = np.zeros((len(x_tmap), len(x_genes)), dtype=bool)
    hct_rc = aux["xatlas_hct_sig_rc"]
    hek_rc = aux["xatlas_hek_sig_rc"]
    hct_deg_dense[hct_rc[:, 0], hct_rc[:, 1]] = True
    hek_deg_dense[hek_rc[:, 0], hek_rc[:, 1]] = True

    l2_x = manifest["splits"]["x_atlas_pie"]["level2_unseen_target_far_pathway_cluster"]
    for direction, src_ctx, tgt_ctx in (("HCT116_to_HEK293T", "hct116", "hek293t"), ("HEK293T_to_HCT116", "hek293t", "hct116")):
        blk = l2_x[direction]
        t2c = blk["target_to_cluster"]
        tr_t, ca_t, te_t = blk["train_targets"], blk["calibration_targets"], blk["test_targets"]
        fit_t, tune_t = split_train_to_fit_tune_by_cluster(tr_t, t2c, ca_t, te_t)
        far_set = set(blk["far_shift_test_targets"])
        far_mask = np.array([t in far_set for t in te_t], dtype=bool)
        cluster_ids_te = np.array([t2c[t] for t in te_t], dtype=np.int64)

        b_src = np.asarray(x_mat[x_rmap[f"{src_ctx}::CONTROL"]], dtype=np.float64)
        b_tgt = np.asarray(x_mat[x_rmap[f"{tgt_ctx}::CONTROL"]], dtype=np.float64)
        sidx = lambda ts: [x_rmap[f"{src_ctx}::{t}"] for t in ts]
        tidx = lambda ts: [x_rmap[f"{tgt_ctx}::{t}"] for t in ts]
        esidx = lambda ts: [emb_x_rmap[f"{src_ctx}::{t}"] for t in ts]

        x_raw_fit = np.asarray(x_mat[sidx(fit_t)], dtype=np.float64) - b_src
        x_raw_tune = np.asarray(x_mat[sidx(tune_t)], dtype=np.float64) - b_src
        x_raw_cal = np.asarray(x_mat[sidx(ca_t)], dtype=np.float64) - b_src
        x_raw_te = np.asarray(x_mat[sidx(te_t)], dtype=np.float64) - b_src

        y_fit = np.asarray(x_mat[tidx(fit_t)], dtype=np.float64) - b_tgt
        y_tune = np.asarray(x_mat[tidx(tune_t)], dtype=np.float64) - b_tgt
        y_cal = np.asarray(x_mat[tidx(ca_t)], dtype=np.float64) - b_tgt
        y_te = np.asarray(x_mat[tidx(te_t)], dtype=np.float64) - b_tgt

        deg_src = hek_deg_dense if tgt_ctx == "hek293t" else hct_deg_dense
        deg_tune = deg_src[[x_tmap[t] for t in tune_t]]
        deg_cal = deg_src[[x_tmap[t] for t in ca_t]]
        deg_te = deg_src[[x_tmap[t] for t in te_t]]

        pca_fit, pca_tune, pca_cal = pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_cal)
        _, _, pca_te = pca_hvg_features(x_raw_fit, x_raw_tune, x_raw_te)

        c_emb = emb_x_rmap[f"{src_ctx}::CONTROL"]
        sc_feats = (
            emb_sc_x[esidx(fit_t)] - emb_sc_x[c_emb],
            emb_sc_x[esidx(tune_t)] - emb_sc_x[c_emb],
            emb_sc_x[esidx(ca_t)] - emb_sc_x[c_emb],
            emb_sc_x[esidx(te_t)] - emb_sc_x[c_emb],
        )
        se_feats = (
            emb_se_x[esidx(fit_t)] - emb_se_x[c_emb],
            emb_se_x[esidx(tune_t)] - emb_se_x[c_emb],
            emb_se_x[esidx(ca_t)] - emb_se_x[c_emb],
            emb_se_x[esidx(te_t)] - emb_se_x[c_emb],
        )
        se_b0 = fit_predict_b0_tune(se_feats[0], y_fit, se_feats[1], y_tune, se_feats[2], se_feats[3], seed=seed)

        esm_fit, _ = build_target_esm2_matrix(fit_t, pe, pe_mean)
        esm_tune, _ = build_target_esm2_matrix(tune_t, pe, pe_mean)
        esm_cal, _ = build_target_esm2_matrix(ca_t, pe, pe_mean)
        esm_te, _ = build_target_esm2_matrix(te_t, pe, pe_mean)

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
            "x_raw": (x_raw_fit, x_raw_tune, x_raw_cal, x_raw_te),
            "y_fit": y_fit,
            "y_tune": y_tune,
            "y_cal": y_cal,
            "y_te": y_te,
            "deg_tune": deg_tune,
            "deg_cal": deg_cal,
            "deg_te": deg_te,
            "dcos_tune": cosine_distance_to_nearest(x_raw_tune, x_raw_fit),
            "dcos_cal": cosine_distance_to_nearest(x_raw_cal, x_raw_fit),
            "dcos_te": cosine_distance_to_nearest(x_raw_te, x_raw_fit),
            "far_mask_te": far_mask,
            "cluster_ids_te": cluster_ids_te,
            "backbones": {
                "pca_hvg": (pca_fit, pca_tune, pca_cal, pca_te),
                "scgpt": sc_feats,
                "se600m": se_feats,
            },
            "esm2_targets": (esm_fit, esm_tune, esm_cal, esm_te),
            "se600m_b0_te": se_b0["test"],
        }

    # 5. Arc VCC 2025 H1 -> ARC_H1_VAL
    pre = arc_raw_dir / "preprocessed"
    arc_meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    ctrl_means = np.load(pre / "ctrl_means.npy")
    delta_p = np.load(pre / "delta_p.npy")
    fdr = np.load(pre / "fdr.npy")
    tested = np.load(pre / "tested.npy")

    id2p = {int(v): k for k, v in arc_meta["pert_to_id"].items()}
    arc_genes = list(arc_meta["genes"])
    tr_cid = int(arc_meta["context_to_id"]["ARC_H1"])
    va_cid = int(arc_meta["context_to_id"]["ARC_H1_VAL"])
    tr_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == tr_cid)[0]}
    va_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == va_cid)[0]}

    tr_all = sorted(tr_pmap.keys())
    va_all = sorted(va_pmap.keys())
    fit_t, tune_t, cal_t = [], [], []
    for t in tr_all:
        hv = int(hashlib.sha256(f"{seed}:arc_4way:{t}".encode("utf-8")).hexdigest()[:8], 16) % 20
        if hv < 13:
            fit_t.append(t)
        elif hv < 16:
            tune_t.append(t)
        else:
            cal_t.append(t)

    def _load_arc(pmap: dict[str, int], ts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = [pmap[t] for t in ts]
        tm = tested[idx].astype(bool)
        return np.where(tm, delta_p[idx], 0.0).astype(np.float64), tm & (fdr[idx] < 0.05)

    y_fit, _ = _load_arc(tr_pmap, fit_t)
    y_tune, deg_tune = _load_arc(tr_pmap, tune_t)
    y_cal, deg_cal = _load_arc(tr_pmap, cal_t)
    y_val, deg_val = _load_arc(va_pmap, va_all)
    b_ctrl = np.maximum(0.0, np.asarray(ctrl_means[tr_cid], dtype=np.float64))

    emb_sc_arc_obj = np.load(embeddings_dir / "scgpt_arc_vcc.npz", allow_pickle=False)
    emb_se_arc_obj = np.load(embeddings_dir / "se600m_arc_vcc.npz", allow_pickle=False)
    sc_rmap = {str(r): i for i, r in enumerate(emb_sc_arc_obj["rows"].astype(str))}
    se_rmap = {str(r): i for i, r in enumerate(emb_se_arc_obj["rows"].astype(str))}

    def _build_st(raw_fn, emb_mat: np.ndarray, rmap_obj: dict[str, int]):
        z_fit = emb_mat[[rmap_obj[f"ARC_H1::{t}"] for t in fit_t]] - emb_mat[rmap_obj["ARC_H1::CONTROL"]]
        pf, ptu, pca, pva = raw_fn(fit_t), raw_fn(tune_t), raw_fn(cal_t), raw_fn(va_all)
        stm = fit_ridge_features(pf, z_fit, lam=100.0)
        return (
            predict_ridge_features(stm, pf),
            predict_ridge_features(stm, ptu),
            predict_ridge_features(stm, pca),
            predict_ridge_features(stm, pva),
        )

    se_feats = _build_st(lambda ts: np.stack([pe[t] for t in ts]), emb_se_arc_obj["embedding"], se_rmap)
    sc_feats = _build_st(lambda ts: np.stack([sc_emb_w[sc_vocab[t]] for t in ts]), emb_sc_arc_obj["embedding"], sc_rmap)

    g2i = {g: i for i, g in enumerate(arc_genes)}
    fit_gene_cols = y_fit.T
    mu_fg = fit_gene_cols.mean(axis=0)
    sd_fg = np.maximum(fit_gene_cols.std(axis=0), 1e-6)
    z_fg = (fit_gene_cols - mu_fg) / sd_fg
    _, _, vt_fg = np.linalg.svd(z_fg, full_matrices=False)
    k_pca = min(32, vt_fg.shape[0])
    gene_pca = z_fg @ vt_fg[:k_pca].T

    def _pca_t(ts: list[str]) -> np.ndarray:
        out_m = np.zeros((len(ts), k_pca), dtype=np.float64)
        for i, t in enumerate(ts):
            gi = g2i.get(t, -1)
            if gi >= 0:
                out_m[i] = gene_pca[gi]
        return out_m

    pca_feats = (_pca_t(fit_t), _pca_t(tune_t), _pca_t(cal_t), _pca_t(va_all))
    se_b0 = fit_predict_b0_tune(se_feats[0], y_fit, se_feats[1], y_tune, se_feats[2], se_feats[3], seed=seed)

    mu_pe = np.stack([pe[t] for t in fit_t]).mean(axis=0)
    p_fit_se = np.stack([pe[t] for t in fit_t]) - mu_pe[None, :]
    p_tune_se = np.stack([pe[t] for t in tune_t]) - mu_pe[None, :]
    p_cal_se = np.stack([pe[t] for t in cal_t]) - mu_pe[None, :]
    p_val_se = np.stack([pe[t] for t in va_all]) - mu_pe[None, :]
    dcos_tune = cosine_distance_to_nearest(p_tune_se, p_fit_se)
    dcos_cal = cosine_distance_to_nearest(p_cal_se, p_fit_se)
    dcos_val = cosine_distance_to_nearest(p_val_se, p_fit_se)

    esm_fit, _ = build_target_esm2_matrix(fit_t, pe, pe_mean)
    esm_tune, _ = build_target_esm2_matrix(tune_t, pe, pe_mean)
    esm_cal, _ = build_target_esm2_matrix(cal_t, pe, pe_mean)
    esm_val, _ = build_target_esm2_matrix(va_all, pe, pe_mean)

    panels["arc_vcc_h1_val"] = {
        "panel_name": "arc_vcc_h1_val",
        "deg_truth_type": "official_fdr_lt_0_05",
        "genes": arc_genes,
        "b_src": b_ctrl,
        "b_tgt": b_ctrl,
        "fit_targets": fit_t,
        "tune_targets": tune_t,
        "cal_targets": cal_t,
        "test_targets": va_all,
        "fit_symbols": fit_t,
        "tune_symbols": tune_t,
        "cal_symbols": cal_t,
        "test_symbols": va_all,
        "x_raw": None,
        "y_fit": y_fit,
        "y_tune": y_tune,
        "y_cal": y_cal,
        "y_te": y_val,
        "deg_tune": deg_tune,
        "deg_cal": deg_cal,
        "deg_te": deg_val,
        "dcos_tune": dcos_tune,
        "dcos_cal": dcos_cal,
        "dcos_te": dcos_val,
        "far_mask_te": dcos_val > 0.5,
        "cluster_ids_te": np.arange(len(va_all), dtype=np.int64),
        "backbones": {
            "pca_hvg": pca_feats,
            "scgpt": sc_feats,
            "se600m": se_feats,
        },
        "esm2_targets": (esm_fit, esm_tune, esm_cal, esm_val),
        "se600m_b0_te": se_b0["test"],
    }
    return panels
