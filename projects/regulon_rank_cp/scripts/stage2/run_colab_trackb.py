#!/usr/bin/env python3
"""Colab GPU Track B runner: official Arc State ST (PertSets) + official GEARS across all 5 Stage 2 panels."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gears.model import GEARS_Model
from state.tx.models.pert_sets import PertSetsPerturbationModel

from projects.regulon_rank_cp.scripts.stage2.common_stage2 import load_all_panels_stage2
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import evaluate_model_predictions_v36


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_pert_inputs(pan: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    esm_f, esm_tu, esm_ca, esm_te = pan["esm2_targets"]
    se_f, se_tu, se_ca, se_te = pan["backbones"]["se600m"]
    xf = np.hstack([se_f, esm_f])
    xtu = np.hstack([se_tu, esm_tu])
    xca = np.hstack([se_ca, esm_ca])
    xte = np.hstack([se_te, esm_te])
    mu = xf.mean(axis=0, keepdims=True)
    sd = np.maximum(xf.std(axis=0, keepdims=True), 1e-6)
    return (
        ((xf - mu) / sd).astype(np.float32),
        ((xtu - mu) / sd).astype(np.float32),
        ((xca - mu) / sd).astype(np.float32),
        ((xte - mu) / sd).astype(np.float32),
    )


def fit_predict_arc_state_st_tune(
    pan: dict[str, Any],
    device: torch.device,
    seed: int = 3501,
) -> dict[str, Any]:
    """Train official Arc State ST (PertSetsPerturbationModel + Energy loss) strictly on fit/tune."""
    pf, ptu, pca, pte = _build_pert_inputs(pan)
    b_tgt = pan["b_tgt"].astype(np.float32)
    b_scale = float(max(b_tgt.std(), 1e-3))

    yf_t = torch.tensor(pan["y_fit"], dtype=torch.float32, device=device)
    ytu_t = torch.tensor(pan["y_tune"], dtype=torch.float32, device=device)
    pf_t = torch.tensor(pf, dtype=torch.float32, device=device)
    ptu_t = torch.tensor(ptu, dtype=torch.float32, device=device)
    pca_t = torch.tensor(pca, dtype=torch.float32, device=device)
    pte_t = torch.tensor(pte, dtype=torch.float32, device=device)
    b_t = torch.tensor(b_tgt[None, :], dtype=torch.float32, device=device)

    gene_dim = pan["y_fit"].shape[1]
    pert_dim = pf.shape[1]
    cell_set_len = 8

    best_tune_mse = np.inf
    best_preds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_hp: dict[str, Any] = {}

    for h_dim, n_layers, wd in ((192, 4, 1e-3), (256, 4, 1e-2)):
        _set_seed(seed)
        model = PertSetsPerturbationModel(
            input_dim=gene_dim,
            hidden_dim=h_dim,
            output_dim=gene_dim,
            pert_dim=pert_dim,
            predict_residual=True,
            distributional_loss="energy",
            loss="energy",
            blur=0.05,
            transformer_backbone_key="llama",
            transformer_backbone_kwargs={
                "hidden_size": h_dim,
                "intermediate_size": h_dim * 2,
                "num_hidden_layers": n_layers,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "vocab_size": 1,
                "max_position_embeddings": cell_set_len + 8,
                "use_cache": False,
            },
            output_space="gene",
            gene_dim=gene_dim,
            cell_set_len=cell_set_len,
            embed_key=None,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
        max_epochs = 36
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        pert_bs = min(24, max(8, len(pf_t) // 8))
        best_local = np.inf
        best_state = None
        stale = 0

        @torch.no_grad()
        def _pred_split(pt_tensor: torch.Tensor) -> np.ndarray:
            outs = []
            for s in range(0, len(pt_tensor), 32):
                chunk = pt_tensor[s : s + 32]
                m = len(chunk)
                p_rep = chunk.unsqueeze(1).expand(m, cell_set_len, -1).reshape(m * cell_set_len, -1)
                c_rep = b_t.expand(m * cell_set_len, -1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out_post = model({"pert_emb": p_rep, "ctrl_cell_emb": c_rep}, padded=True)
                out_delta = out_post.float().reshape(m, cell_set_len, gene_dim).mean(dim=1) - b_t
                outs.append(out_delta.cpu().numpy())
            return np.vstack(outs).astype(np.float64)

        for epoch in range(max_epochs):
            model.train()
            perm = torch.randperm(len(pf_t), device=device)
            for start in range(0, len(pf_t), pert_bs):
                idx = perm[start : start + pert_bs]
                m = len(idx)
                noise_c = 0.02 * b_scale * torch.randn(m, cell_set_len, gene_dim, device=device)
                noise_t = 0.02 * b_scale * torch.randn(m, cell_set_len, gene_dim, device=device)
                ctrl_cells = torch.clamp(b_t.unsqueeze(1) + noise_c, min=0.0)
                tgt_cells = torch.clamp(b_t.unsqueeze(1) + yf_t[idx].unsqueeze(1) + noise_t, min=0.0)
                pert_rep = pf_t[idx].unsqueeze(1).expand(m, cell_set_len, -1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred_cells = model(
                        {
                            "pert_emb": pert_rep.reshape(m * cell_set_len, -1),
                            "ctrl_cell_emb": ctrl_cells.reshape(m * cell_set_len, -1),
                        },
                        padded=True,
                    ).reshape(m, cell_set_len, gene_dim)
                    loss = model.loss_fn(pred_cells.float(), tgt_cells.float()).nanmean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            if (epoch + 1) % 3 == 0 or epoch == max_epochs - 1:
                model.eval()
                pred_tu = torch.tensor(_pred_split(ptu_t), dtype=torch.float32, device=device)
                mse_tu = float(F.mse_loss(pred_tu, ytu_t).item())
                if mse_tu < best_local - 1e-7:
                    best_local = mse_tu
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= 4:
                        break

        assert best_state is not None
        if best_local < best_tune_mse:
            best_tune_mse = best_local
            best_hp = {
                "backbone": "llama_bidirectional",
                "hidden_dim": h_dim,
                "n_layers": n_layers,
                "cell_set_len": cell_set_len,
                "loss": "energy_geomloss",
                "wd": wd,
                "tune_mse": best_local,
            }
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            best_preds = (_pred_split(ptu_t), _pred_split(pca_t), _pred_split(pte_t))

        del model, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert best_preds is not None
    return {"tune": best_preds[0], "cal": best_preds[1], "test": best_preds[2], "hp": best_hp}


def _load_gene_to_go(gmt_path: Path) -> dict[str, set[str]]:
    gene2go: dict[str, set[str]] = {}
    if not gmt_path.exists():
        return gene2go
    with gmt_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            go_id = parts[0].strip()
            for sym in parts[2:]:
                s = sym.strip().upper()
                if s:
                    gene2go.setdefault(s, set()).add(go_id)
    return gene2go


def _build_fit_coexpress_graph(
    y_fit: np.ndarray,
    top_k: int = 8,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fit-only gene co-expression graph via chunked top-k (low RAM on 22k+ genes)."""
    g = y_fit.shape[1]
    yf = y_fit.astype(np.float32)
    yf = yf - yf.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(yf, axis=0, keepdims=True)
    zn = np.where(norms > 1e-8, yf / np.maximum(norms, 1e-8), 0.0)
    k_eff = min(top_k, g - 1)
    src_parts, dst_parts, w_parts = [], [], []
    chunk_rows = 1024
    for s in range(0, g, chunk_rows):
        e = min(g, s + chunk_rows)
        corr_blk = zn[:, s:e].T @ zn
        rows_local = np.arange(s, e)
        corr_blk[np.arange(e - s), rows_local] = 0.0
        idx_part = np.argpartition(corr_blk, -k_eff, axis=1)[:, -k_eff:]
        vals = corr_blk[np.arange(e - s)[:, None], idx_part]
        mask = vals > 0.05
        r_loc, c_pos = np.where(mask)
        if len(r_loc):
            src_parts.append(idx_part[r_loc, c_pos])
            dst_parts.append(s + r_loc)
            w_parts.append(np.clip(vals[r_loc, c_pos], 0.05, 1.0))
    self_idx = np.arange(g, dtype=np.int64)
    src_parts.append(self_idx)
    dst_parts.append(self_idx)
    w_parts.append(np.ones(g, dtype=np.float32))
    ei = torch.tensor(np.vstack([np.concatenate(src_parts), np.concatenate(dst_parts)]), dtype=torch.long, device=device)
    ew = torch.tensor(np.concatenate(w_parts), dtype=torch.float32, device=device)
    return ei, ew


def _build_go_similarity_graph(
    all_pert_syms: list[str],
    gene2go: dict[str, set[str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    n_p = len(all_pert_syms)
    sets = [gene2go.get(s.upper(), set()) for s in all_pert_syms]
    go_vocab: dict[str, int] = {}
    for gs in sets:
        for term in gs:
            if term not in go_vocab:
                go_vocab[term] = len(go_vocab)

    if go_vocab:
        # Sparse binary incidence matrix for fast exact GO Jaccard
        rows, cols = [], []
        for i, gs in enumerate(sets):
            for term in gs:
                rows.append(i)
                cols.append(go_vocab[term])
        mat = torch.zeros((n_p, len(go_vocab)), dtype=torch.float32)
        if rows:
            mat[rows, cols] = 1.0
        inter = (mat @ mat.T).numpy()
        deg = mat.sum(dim=1).numpy()
        union = deg[:, None] + deg[None, :] - inter
        jacc = np.where(union > 0, inter / np.maximum(union, 1e-8), 0.0)
        np.fill_diagonal(jacc, 0.0)
        # Keep edges > 0.1 (official GEARS threshold), fallback top-5 if sparse
        r_idx, c_idx = np.where(jacc > 0.1)
        w_vals = jacc[r_idx, c_idx].astype(np.float32)
    else:
        r_idx = np.array([], dtype=np.int64)
        c_idx = np.array([], dtype=np.int64)
        w_vals = np.array([], dtype=np.float32)

    self_idx = np.arange(n_p, dtype=np.int64)
    all_src = np.concatenate([c_idx, self_idx])
    all_dst = np.concatenate([r_idx, self_idx])
    all_w = np.concatenate([w_vals, np.ones(n_p, dtype=np.float32)])
    ei = torch.tensor(np.vstack([all_src, all_dst]), dtype=torch.long, device=device)
    ew = torch.tensor(all_w, dtype=torch.float32, device=device)
    return ei, ew, len(r_idx)


def fit_predict_gears_tune(
    pan: dict[str, Any],
    gene2go: dict[str, set[str]],
    device: torch.device,
    seed: int = 3501,
) -> dict[str, Any]:
    """Train official GEARS_Model using fit-only co-expression GNN + Enrichr human GO graph."""
    all_syms = pan["fit_symbols"] + pan["tune_symbols"] + pan["cal_symbols"] + pan["test_symbols"]
    unique_syms = sorted(set(all_syms))
    sym_to_pid = {s: i for i, s in enumerate(unique_syms)}
    n_perts = len(unique_syms)
    n_genes = pan["y_fit"].shape[1]

    fit_pids = [sym_to_pid[s] for s in pan["fit_symbols"]]
    tune_pids = [sym_to_pid[s] for s in pan["tune_symbols"]]
    cal_pids = [sym_to_pid[s] for s in pan["cal_symbols"]]
    test_pids = [sym_to_pid[s] for s in pan["test_symbols"]]

    g_co_ei, g_co_ew = _build_fit_coexpress_graph(pan["y_fit"], top_k=8, device=device)
    g_go_ei, g_go_ew, n_go_edges = _build_go_similarity_graph(unique_syms, gene2go, device=device)

    b_tgt = pan["b_tgt"].astype(np.float32)
    b_scale = float(max(b_tgt.std(), 1e-3))
    b_col = torch.tensor(b_tgt[:, None], dtype=torch.float32)
    b_row = torch.tensor(b_tgt[None, :], dtype=torch.float32, device=device)
    yf_t = torch.tensor(pan["y_fit"], dtype=torch.float32, device=device)
    ytu_t = torch.tensor(pan["y_tune"], dtype=torch.float32, device=device)

    best_tune_mse = np.inf
    best_preds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_hp: dict[str, Any] = {}
    batch_sz = 4 if n_genes > 15000 else (8 if n_genes > 9000 else 16)

    for h_dim, lr in ((64, 1e-3), (64, 5e-4)):
        _set_seed(seed)
        g_args = {
            "num_genes": n_genes,
            "num_perts": n_perts,
            "hidden_size": h_dim,
            "uncertainty": False,
            "num_go_gnn_layers": 1,
            "num_gene_gnn_layers": 1,
            "decoder_hidden_size": 16,
            "no_perturb": False,
            "G_coexpress": g_co_ei,
            "G_coexpress_weight": g_co_ew,
            "G_go": g_go_ei,
            "G_go_weight": g_go_ew,
            "device": device,
        }
        model = GEARS_Model(g_args).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
        max_epochs = 20
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best_local = np.inf
        best_state = None
        stale = 0

        def _make_batch(pids_chunk: list[int], add_noise: bool = False) -> Batch:
            data_list = []
            for _ in pids_chunk:
                x_in = b_col + (0.02 * b_scale * torch.randn_like(b_col) if add_noise else 0.0)
                data_list.append(Data(x=torch.clamp(x_in, min=0.0)))
            b = Batch.from_data_list(data_list).to(device)
            b.pert_idx = [[pid] for pid in pids_chunk]
            return b

        @torch.no_grad()
        def _pred_pids(pids: list[int]) -> np.ndarray:
            outs = []
            for s in range(0, len(pids), batch_sz):
                chunk = pids[s : s + batch_sz]
                b = _make_batch(chunk, add_noise=False)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out_post = model(b)
                outs.append((out_post.float() - b_row).cpu().numpy())
            return np.vstack(outs).astype(np.float64)

        for epoch in range(max_epochs):
            model.train()
            perm = np.random.permutation(len(fit_pids))
            for s in range(0, len(fit_pids), batch_sz):
                idx = perm[s : s + batch_sz]
                if len(idx) == 1 and len(fit_pids) >= 2:
                    idx = perm[-2:]
                chunk_pids = [fit_pids[i] for i in idx]
                b = _make_batch(chunk_pids, add_noise=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred_delta = model(b) - b_row
                    loss = F.mse_loss(pred_delta.float(), yf_t[idx])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            if (epoch + 1) % 2 == 0 or epoch == max_epochs - 1:
                model.eval()
                pred_tu = torch.tensor(_pred_pids(tune_pids), dtype=torch.float32, device=device)
                mse_tu = float(F.mse_loss(pred_tu, ytu_t).item())
                if mse_tu < best_local - 1e-7:
                    best_local = mse_tu
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= 4:
                        break

        assert best_state is not None
        if best_local < best_tune_mse:
            best_tune_mse = best_local
            best_hp = {
                "hidden_size": h_dim,
                "lr": lr,
                "n_go_edges": n_go_edges,
                "n_coexpress_edges": int(g_co_ei.shape[1]),
                "tune_mse": best_local,
            }
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            best_preds = (_pred_pids(tune_pids), _pred_pids(cal_pids), _pred_pids(test_pids))

        del model, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert best_preds is not None
    return {"tune": best_preds[0], "cal": best_preds[1], "test": best_preds[2], "hp": best_hp}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--embeddings-dir", type=Path, required=True)
    p.add_argument("--official-root", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--arc-raw-dir", type=Path, required=True)
    p.add_argument("--aux-meta", type=Path, required=True)
    p.add_argument("--go-gmt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--panels", nargs="*", default=None)
    p.add_argument("--merge-existing", action="store_true")
    p.add_argument("--seed", type=int, default=3501)
    args = p.parse_args()

    t0 = time.monotonic()
    _set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[TrackB] Running Arc State ST + GEARS on device={device} ({gpu_name})", flush=True)

    gene2go = _load_gene_to_go(args.go_gmt)
    print(f"[TrackB] Loaded GO terms for {len(gene2go)} human gene symbols from {args.go_gmt}", flush=True)

    metrics_path = args.out_dir / "stage2_colab_trackb_metrics.json"
    results: dict[str, dict[str, Any]] = {}
    prior_wall = 0.0
    if args.merge_existing and metrics_path.exists():
        prev = json.loads(metrics_path.read_text(encoding="utf-8"))
        results = dict(prev.get("panels", {}))
        prior_wall = float(prev.get("wall_seconds", 0.0) or 0.0)
        print(f"[TrackB] Loaded existing panels={list(results.keys())} prior_wall={prior_wall:.1f}s", flush=True)

    panels = load_all_panels_stage2(
        inputs_dir=args.inputs_dir,
        embeddings_dir=args.embeddings_dir,
        official_root=args.official_root,
        split_manifest_path=args.split_manifest,
        arc_raw_dir=args.arc_raw_dir,
        aux_meta_path=args.aux_meta,
        seed=args.seed,
    )

    arc_preds: dict[str, np.ndarray] = {}
    panel_order = [
        "arc_vcc_h1_val",
        "replogle_K562_to_RPE1",
        "replogle_RPE1_to_K562",
        "xatlas_HCT116_to_HEK293T",
        "xatlas_HEK293T_to_HCT116",
    ]
    ordered_names = [n for n in panel_order if n in panels] + [n for n in panels if n not in panel_order]
    if args.panels:
        req_set = set(args.panels)
        ordered_names = [n for n in ordered_names if n in req_set]
    for drop_k in [k for k in list(panels.keys()) if k not in set(ordered_names)]:
        del panels[drop_k]
    for k in ordered_names:
        panels[k]["x_raw"] = None
    gc.collect()

    def _flush_outputs() -> None:
        wall_now = round(prior_wall + (time.monotonic() - t0), 3)
        payload_now = {
            "stage": "stage2_colab_trackb_state_st_and_gears",
            "slurm_job_id": f"colab_{gpu_name.replace(' ', '_')}",
            "device": str(device),
            "gpu_name": gpu_name,
            "seed": args.seed,
            "wall_seconds": wall_now,
            "gpu_hours_used": round(wall_now / 3600.0, 6) if device.type == "cuda" else 0.0,
            "panels": results,
        }
        metrics_path.write_text(json.dumps(payload_now, indent=2), encoding="utf-8")
        if arc_preds:
            np.savez(args.out_dir / "arc_val_preds_colab_trackb.npz", **arc_preds)

    for p_name in ordered_names:
        pan = panels[p_name]
        results[p_name] = {}

        st_out = fit_predict_arc_state_st_tune(pan, device=device, seed=args.seed)
        res_st = evaluate_model_predictions_v36(
            panel_name=p_name,
            model_name="arc_state_st",
            arch_family="arc_state_st_set_transformer",
            y_fit=pan["y_fit"],
            y_tune=pan["y_tune"],
            deg_tune=pan["deg_tune"],
            y_cal=pan["y_cal"],
            deg_cal=pan["deg_cal"],
            y_te=pan["y_te"],
            deg_te=pan["deg_te"],
            pred_tune=st_out["tune"],
            pred_cal=st_out["cal"],
            pred_te=st_out["test"],
            b_tgt=pan["b_tgt"],
            dcos_tune=pan["dcos_tune"],
            dcos_cal=pan["dcos_cal"],
            dcos_te=pan["dcos_te"],
            far_mask_te=pan["far_mask_te"],
            cluster_ids_te=pan["cluster_ids_te"],
            deg_truth_type=pan["deg_truth_type"],
            se600m_b0_te=pan["se600m_b0_te"],
            seed=args.seed,
        )
        res_st["hyperparams"] = st_out["hp"]
        results[p_name]["arc_state_st"] = res_st

        ge_out = fit_predict_gears_tune(pan, gene2go=gene2go, device=device, seed=args.seed)
        res_ge = evaluate_model_predictions_v36(
            panel_name=p_name,
            model_name="gears",
            arch_family="gears_go_gnn",
            y_fit=pan["y_fit"],
            y_tune=pan["y_tune"],
            deg_tune=pan["deg_tune"],
            y_cal=pan["y_cal"],
            deg_cal=pan["deg_cal"],
            y_te=pan["y_te"],
            deg_te=pan["deg_te"],
            pred_tune=ge_out["tune"],
            pred_cal=ge_out["cal"],
            pred_te=ge_out["test"],
            b_tgt=pan["b_tgt"],
            dcos_tune=pan["dcos_tune"],
            dcos_cal=pan["dcos_cal"],
            dcos_te=pan["dcos_te"],
            far_mask_te=pan["far_mask_te"],
            cluster_ids_te=pan["cluster_ids_te"],
            deg_truth_type=pan["deg_truth_type"],
            se600m_b0_te=pan["se600m_b0_te"],
            seed=args.seed,
        )
        res_ge["hyperparams"] = ge_out["hp"]
        results[p_name]["gears"] = res_ge

        if p_name == "arc_vcc_h1_val":
            for tag, obj in (("arc_state_st", st_out), ("gears", ge_out)):
                arc_preds[f"{tag}__tune"] = obj["tune"].astype(np.float16)
                arc_preds[f"{tag}__cal"] = obj["cal"].astype(np.float16)
                arc_preds[f"{tag}__val"] = obj["test"].astype(np.float16)

        _flush_outputs()
        print(
            f"[TrackB] {p_name}: StateST r={res_st['rows']['A1_Floor']['prediction']['pooled_pearson']:.4f} | "
            f"GEARS r={res_ge['rows']['A1_Floor']['prediction']['pooled_pearson']:.4f} "
            f"(viol={res_ge['silent_gene_audit']['false_down_raw']}->{res_ge['silent_gene_audit']['false_down_a1']})",
            flush=True,
        )
        del st_out, ge_out
        panels.pop(p_name, None)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    wall = round(prior_wall + (time.monotonic() - t0), 3)
    _flush_outputs()
    gpu_h = round(wall / 3600.0, 6) if device.type == "cuda" else 0.0
    print(f"[PASS] Track B complete in {wall:.2f}s ({gpu_h:.6f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
