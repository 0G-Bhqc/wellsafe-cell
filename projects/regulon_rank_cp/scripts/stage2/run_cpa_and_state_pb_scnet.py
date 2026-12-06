#!/usr/bin/env python3
"""Stage 2 Job A2: CPA + ESM-2 (adversarial autoencoder) & State-Pseudobulk (bidirectional transformer)."""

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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.stage2.common_stage2 import load_all_panels_stage2
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import evaluate_model_predictions_v36


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def _mlp(in_d: int, h_d: int, out_d: int, n_layers: int, drop: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_d
    for _ in range(max(0, n_layers - 1)):
        layers.extend([nn.Linear(cur, h_d), nn.LayerNorm(h_d), nn.GELU(), nn.Dropout(drop)])
        cur = h_d
    layers.append(nn.Linear(cur, out_d))
    return nn.Sequential(*layers)


class CPAWithESM2Model(nn.Module):
    """Faithful CPA disentangling autoencoder conditioned on continuous ESM-2/backbone pert features."""

    def __init__(
        self,
        gene_dim: int,
        pert_dim: int,
        n_latent: int = 84,
        n_hidden: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.basal_encoder = _mlp(gene_dim, n_hidden, n_latent, n_layers=4, drop=dropout)
        self.pert_encoder = _mlp(pert_dim, n_hidden, n_latent, n_layers=3, drop=dropout)
        self.decoder = _mlp(n_latent, n_hidden, gene_dim, n_layers=4, drop=dropout)
        # Adversarial predictor attempting to predict L2-normalized pert direction from z_basal
        self.adv_head = _mlp(n_latent, 128, pert_dim, n_layers=3, drop=0.25)

    def forward(
        self,
        basal_expr: torch.Tensor,
        pert_feat: torch.Tensor,
        adv_lambda: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_basal = self.basal_encoder(basal_expr)
        z_pert = self.pert_encoder(pert_feat)
        z_comp = z_basal + z_pert
        pred_delta = self.decoder(z_comp)
        adv_pred = self.adv_head(_GradReverse.apply(z_basal, adv_lambda))
        return pred_delta, adv_pred


def _build_pert_inputs(pan: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    esm_f, esm_tu, esm_ca, esm_te = pan["esm2_targets"]
    if pan["panel_name"] == "arc_vcc_h1_val":
        # Zero target-expression leakage on Arc: use target ESM-2 + SE-600M ST features
        se_f, se_tu, se_ca, se_te = pan["backbones"]["se600m"]
        xf = np.hstack([se_f, esm_f])
        xtu = np.hstack([se_tu, esm_tu])
        xca = np.hstack([se_ca, esm_ca])
        xte = np.hstack([se_te, esm_te])
    else:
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


def fit_predict_cpa_esm2_tune(
    pan: dict[str, Any],
    device: torch.device,
    seed: int = 3501,
) -> dict[str, Any]:
    pf, ptu, pca, pte = _build_pert_inputs(pan)
    b_tgt = pan["b_tgt"].astype(np.float32)
    mu_b = np.maximum(b_tgt.mean(), 1e-6)
    b_norm = (b_tgt / (b_tgt.std() + 1e-6))[None, :]

    yf_t = torch.tensor(pan["y_fit"], dtype=torch.float32, device=device)
    ytu_t = torch.tensor(pan["y_tune"], dtype=torch.float32, device=device)
    pf_t = torch.tensor(pf, dtype=torch.float32, device=device)
    ptu_t = torch.tensor(ptu, dtype=torch.float32, device=device)
    pca_t = torch.tensor(pca, dtype=torch.float32, device=device)
    pte_t = torch.tensor(pte, dtype=torch.float32, device=device)
    b_t = torch.tensor(b_norm, dtype=torch.float32, device=device)

    gene_dim = pan["y_fit"].shape[1]
    pert_dim = pf.shape[1]
    best_tune_mse = np.inf
    best_preds = None
    best_hp = {}

    for n_hidden, drop, adv_w, wd in ((384, 0.2, 0.05, 1e-3), (512, 0.3, 0.1, 1e-2)):
        _set_seed(seed)
        model = CPAWithESM2Model(gene_dim, pert_dim, n_latent=84, n_hidden=n_hidden, dropout=drop).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=wd)
        max_epochs = 100
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        batch_size = min(128, max(16, len(pf_t) // 4))
        best_local = np.inf
        best_state = None
        stale = 0

        for epoch in range(max_epochs):
            model.train()
            perm = torch.randperm(len(pf_t), device=device)
            for start in range(0, len(pf_t), batch_size):
                idx = perm[start : start + batch_size]
                bs = len(idx)
                b_in = b_t.expand(bs, -1) + 0.05 * torch.randn(bs, gene_dim, device=device)
                opt.zero_grad()
                pred_d, adv_p = model(b_in, pf_t[idx], adv_lambda=adv_w)
                recon_loss = F.mse_loss(pred_d, yf_t[idx])
                adv_loss = 1.0 - F.cosine_similarity(adv_p, pf_t[idx], dim=1).mean()
                loss = recon_loss + 0.05 * adv_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (epoch + 1) % 4 == 0 or epoch == max_epochs - 1:
                model.eval()
                with torch.no_grad():
                    pt_tu, _ = model(b_t.expand(len(ptu_t), -1), ptu_t, adv_lambda=0.0)
                    mse_tu = float(F.mse_loss(pt_tu, ytu_t).item())
                if mse_tu < best_local - 1e-7:
                    best_local = mse_tu
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= 6:
                        break

        assert best_state is not None
        if best_local < best_tune_mse:
            best_tune_mse = best_local
            best_hp = {"n_hidden": n_hidden, "dropout": drop, "adv_w": adv_w, "wd": wd, "tune_mse": best_local}
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                def _pred_batched(pt_tensor: torch.Tensor) -> np.ndarray:
                    outs = []
                    for s in range(0, len(pt_tensor), 256):
                        chunk = pt_tensor[s : s + 256]
                        pd_c, _ = model(b_t.expand(len(chunk), -1), chunk, adv_lambda=0.0)
                        outs.append(pd_c.cpu().numpy())
                    return np.vstack(outs).astype(np.float64)

                best_preds = (_pred_batched(ptu_t), _pred_batched(pca_t), _pred_batched(pte_t))

    assert best_preds is not None
    return {"tune": best_preds[0], "cal": best_preds[1], "test": best_preds[2], "hp": best_hp}


class StatePseudobulkTransformer(nn.Module):
    """Bidirectional Transformer perturbation predictor (mirrors state.tx.models.pseudobulk)."""

    def __init__(
        self,
        gene_dim: int,
        pert_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.basal_encoder = _mlp(gene_dim, hidden_dim, hidden_dim, n_layers=2, drop=dropout)
        self.pert_encoder = _mlp(pert_dim, hidden_dim, hidden_dim, n_layers=2, drop=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.project_out = _mlp(hidden_dim, hidden_dim, gene_dim, n_layers=2, drop=dropout)

    def forward(self, basal_expr: torch.Tensor, pert_feat: torch.Tensor) -> torch.Tensor:
        # Form 2-token bidirectional sequence [basal_state, pert_effect] per perturbation
        # and attend across tokens in the batch (mini-set self-attention over perturbations)
        b_tok = self.basal_encoder(basal_expr)
        p_tok = self.pert_encoder(pert_feat)
        seq = torch.stack([b_tok, p_tok, b_tok + p_tok], dim=1)  # (B, 3, H)
        h = self.transformer(seq)
        return self.project_out(h[:, 2, :])


def fit_predict_state_pb_tune(
    pan: dict[str, Any],
    device: torch.device,
    seed: int = 3501,
) -> dict[str, Any]:
    pf, ptu, pca, pte = _build_pert_inputs(pan)
    b_tgt = pan["b_tgt"].astype(np.float32)
    b_norm = (b_tgt / (b_tgt.std() + 1e-6))[None, :]

    yf_t = torch.tensor(pan["y_fit"], dtype=torch.float32, device=device)
    ytu_t = torch.tensor(pan["y_tune"], dtype=torch.float32, device=device)
    pf_t = torch.tensor(pf, dtype=torch.float32, device=device)
    ptu_t = torch.tensor(ptu, dtype=torch.float32, device=device)
    pca_t = torch.tensor(pca, dtype=torch.float32, device=device)
    pte_t = torch.tensor(pte, dtype=torch.float32, device=device)
    b_t = torch.tensor(b_norm, dtype=torch.float32, device=device)

    gene_dim = pan["y_fit"].shape[1]
    pert_dim = pf.shape[1]
    best_tune_mse = np.inf
    best_preds = None
    best_hp = {}

    for h_dim, n_lay, drop, wd in ((256, 4, 0.2, 1e-3), (384, 4, 0.3, 1e-2)):
        _set_seed(seed)
        model = StatePseudobulkTransformer(
            gene_dim=gene_dim, pert_dim=pert_dim, hidden_dim=h_dim, n_layers=n_lay, n_heads=8, dropout=drop
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
        max_epochs = 100
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        batch_size = min(128, max(16, len(pf_t) // 4))
        best_local = np.inf
        best_state = None
        stale = 0

        for epoch in range(max_epochs):
            model.train()
            perm = torch.randperm(len(pf_t), device=device)
            for start in range(0, len(pf_t), batch_size):
                idx = perm[start : start + batch_size]
                bs = len(idx)
                b_in = b_t.expand(bs, -1) + 0.03 * torch.randn(bs, gene_dim, device=device)
                opt.zero_grad()
                pred_d = model(b_in, pf_t[idx])
                loss = F.mse_loss(pred_d, yf_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (epoch + 1) % 4 == 0 or epoch == max_epochs - 1:
                model.eval()
                with torch.no_grad():
                    pt_tu = model(b_t.expand(len(ptu_t), -1), ptu_t)
                    mse_tu = float(F.mse_loss(pt_tu, ytu_t).item())
                if mse_tu < best_local - 1e-7:
                    best_local = mse_tu
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= 6:
                        break

        assert best_state is not None
        if best_local < best_tune_mse:
            best_tune_mse = best_local
            best_hp = {"hidden_dim": h_dim, "n_layers": n_lay, "dropout": drop, "wd": wd, "tune_mse": best_local}
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                def _pred_batched(pt_tensor: torch.Tensor) -> np.ndarray:
                    outs = []
                    for s in range(0, len(pt_tensor), 256):
                        chunk = pt_tensor[s : s + 256]
                        outs.append(model(b_t.expand(len(chunk), -1), chunk).cpu().numpy())
                    return np.vstack(outs).astype(np.float64)

                best_preds = (_pred_batched(ptu_t), _pred_batched(pca_t), _pred_batched(pte_t))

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
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3501)
    args = p.parse_args()

    t0 = time.monotonic()
    _set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[A2] Running CPA+ESM2 & State-Pseudobulk on device={device}", flush=True)

    panels = load_all_panels_stage2(
        inputs_dir=args.inputs_dir,
        embeddings_dir=args.embeddings_dir,
        official_root=args.official_root,
        split_manifest_path=args.split_manifest,
        arc_raw_dir=args.arc_raw_dir,
        aux_meta_path=args.aux_meta,
        seed=args.seed,
    )

    results: dict[str, dict[str, Any]] = {}
    arc_preds: dict[str, np.ndarray] = {}

    for p_name, pan in panels.items():
        results[p_name] = {}

        cpa = fit_predict_cpa_esm2_tune(pan, device=device, seed=args.seed)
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
            seed=args.seed,
        )
        res_cpa["hyperparams"] = cpa["hp"]
        results[p_name]["cpa_esm2"] = res_cpa

        spb = fit_predict_state_pb_tune(pan, device=device, seed=args.seed)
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
            seed=args.seed,
        )
        res_spb["hyperparams"] = spb["hp"]
        results[p_name]["state_pseudobulk"] = res_spb

        if p_name == "arc_vcc_h1_val":
            for tag, obj in (("cpa_esm2", cpa), ("state_pseudobulk", spb)):
                arc_preds[f"{tag}__tune"] = obj["tune"].astype(np.float16)
                arc_preds[f"{tag}__cal"] = obj["cal"].astype(np.float16)
                arc_preds[f"{tag}__val"] = obj["test"].astype(np.float16)

        print(
            f"[A2] {p_name}: CPA r={res_cpa['rows']['A1_Floor']['prediction']['pooled_pearson']:.4f} "
            f"(viol={res_cpa['silent_gene_audit']['false_down_raw']}->{res_cpa['silent_gene_audit']['false_down_a1']}) | "
            f"StatePB r={res_spb['rows']['A1_Floor']['prediction']['pooled_pearson']:.4f}",
            flush=True,
        )

    wall = round(time.monotonic() - t0, 3)
    payload = {
        "stage": "stage2_job_a2_cpa_and_state_pb",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "device": str(device),
        "seed": args.seed,
        "wall_seconds": wall,
        "gpu_hours_used": round(wall / 3600.0, 6) if device.type == "cuda" else 0.0,
        "panels": results,
    }
    (args.out_dir / "stage2_cpa_state_pb_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    np.savez(args.out_dir / "arc_val_preds_cpa_state_pb.npz", **arc_preds)
    print(f"[PASS] Job A2 complete in {wall:.2f}s ({payload['gpu_hours_used']:.6f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
