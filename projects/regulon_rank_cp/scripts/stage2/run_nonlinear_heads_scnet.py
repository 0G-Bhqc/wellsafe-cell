#!/usr/bin/env python3
"""Stage 2 Job A1: Fit-only RBF Kernel Ridge & Residual-MLP heads across 3 backbones x 5 panels."""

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

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.stage2.common_stage2 import (
    fit_predict_b0_tune,
    load_all_panels_stage2,
)
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import evaluate_model_predictions_v36


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_predict_rbf_kernel_tune(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_tune: np.ndarray,
    y_tune: np.ndarray,
    x_cal: np.ndarray,
    x_te: np.ndarray,
) -> dict[str, Any]:
    """Fit-only RBF kernel ridge with (gamma_mult, reg) selected strictly on tune MSE."""
    mu_x = x_fit.mean(axis=0, keepdims=True)
    sd_x = np.maximum(x_fit.std(axis=0, keepdims=True), 1e-6)
    xf = (x_fit - mu_x) / sd_x
    xtu = (x_tune - mu_x) / sd_x
    xca = (x_cal - mu_x) / sd_x
    xte = (x_te - mu_x) / sd_x

    mu_y = y_fit.mean(axis=0, keepdims=True)
    yc = y_fit - mu_y

    def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=1, keepdims=True)
        b2 = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))

    d2_ff = _sqdist(xf, xf)
    tri = d2_ff[np.triu_indices(len(xf), k=1)]
    med_d = float(np.median(tri)) if len(tri) else 1.0
    base_gamma = 1.0 / max(med_d, 1e-4)

    d2_tf = _sqdist(xtu, xf)
    d2_cf = _sqdist(xca, xf)
    d2_ef = _sqdist(xte, xf)

    best_mse = np.inf
    best_hp = {}
    best_dual = None
    best_gamma = base_gamma
    n_f = len(xf)
    eye_n = np.eye(n_f, dtype=np.float64)

    for g_mult in (0.25, 0.5, 1.0, 2.0, 4.0):
        gamma = base_gamma * g_mult
        k_ff = np.exp(-gamma * d2_ff)
        k_tf = np.exp(-gamma * d2_tf)
        for reg in (1e-2, 1e-1, 1.0, 10.0, 100.0):
            dual = np.linalg.solve(k_ff + reg * eye_n, yc)
            pred_tu = k_tf @ dual + mu_y
            mse = float(np.mean((pred_tu - y_tune) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_hp = {"gamma_mult": g_mult, "reg": reg, "tune_mse": mse}
                best_dual = dual
                best_gamma = gamma

    assert best_dual is not None
    pred_tune = np.exp(-best_gamma * d2_tf) @ best_dual + mu_y
    pred_cal = np.exp(-best_gamma * d2_cf) @ best_dual + mu_y
    pred_te = np.exp(-best_gamma * d2_ef) @ best_dual + mu_y
    return {"tune": pred_tune, "cal": pred_cal, "test": pred_te, "hp": best_hp}


class _ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_predict_residual_mlp_tune(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_tune: np.ndarray,
    y_tune: np.ndarray,
    x_cal: np.ndarray,
    x_te: np.ndarray,
    *,
    base_fit: np.ndarray,
    base_tune: np.ndarray,
    base_cal: np.ndarray,
    base_te: np.ndarray,
    device: torch.device,
    seed: int = 3501,
) -> dict[str, Any]:
    """Train 2-layer LayerNorm+GELU residual MLP on (y_fit - base_fit), tune/early-stop strictly on tune."""
    mu_x = x_fit.mean(axis=0, keepdims=True)
    sd_x = np.maximum(x_fit.std(axis=0, keepdims=True), 1e-6)
    xf_t = torch.tensor((x_fit - mu_x) / sd_x, dtype=torch.float32, device=device)
    xtu_t = torch.tensor((x_tune - mu_x) / sd_x, dtype=torch.float32, device=device)
    xca_t = torch.tensor((x_cal - mu_x) / sd_x, dtype=torch.float32, device=device)
    xte_t = torch.tensor((x_te - mu_x) / sd_x, dtype=torch.float32, device=device)

    res_fit_t = torch.tensor(y_fit - base_fit, dtype=torch.float32, device=device)
    y_tune_t = torch.tensor(y_tune, dtype=torch.float32, device=device)
    base_tune_t = torch.tensor(base_tune, dtype=torch.float32, device=device)

    best_tune_mse = np.inf
    best_preds = None
    best_hp = {}
    in_dim, out_dim = x_fit.shape[1], y_fit.shape[1]

    configs = [
        (256, 0.2, 1e-3, 1e-4),
        (512, 0.3, 1e-3, 1e-2),
        (256, 0.3, 5e-4, 1e-2),
    ]
    for h_dim, drop, lr, wd in configs:
        _set_seed(seed)
        model = _ResidualMLP(in_dim, out_dim, h_dim, drop).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        max_epochs = 120
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        batch_size = min(128, max(16, len(xf_t) // 4))

        best_local_mse = np.inf
        best_state = None
        stale = 0
        for epoch in range(max_epochs):
            model.train()
            perm = torch.randperm(len(xf_t), device=device)
            for start in range(0, len(xf_t), batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                pred_res = model(xf_t[idx])
                loss = torch.mean((pred_res - res_fit_t[idx]) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (epoch + 1) % 3 == 0 or epoch == max_epochs - 1:
                model.eval()
                with torch.no_grad():
                    pred_tu = base_tune_t + model(xtu_t)
                    mse_tu = float(torch.mean((pred_tu - y_tune_t) ** 2).item())
                if mse_tu < best_local_mse - 1e-7:
                    best_local_mse = mse_tu
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= 6:
                        break

        assert best_state is not None
        if best_local_mse < best_tune_mse:
            best_tune_mse = best_local_mse
            best_hp = {"hidden_dim": h_dim, "dropout": drop, "lr": lr, "weight_decay": wd, "tune_mse": best_local_mse}
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                best_preds = (
                    base_tune + model(xtu_t).cpu().numpy().astype(np.float64),
                    base_cal + model(xca_t).cpu().numpy().astype(np.float64),
                    base_te + model(xte_t).cpu().numpy().astype(np.float64),
                )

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
    print(f"[A1] Running Nonlinear Residual Heads on device={device}", flush=True)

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
        for bb_name in ("pca_hvg", "scgpt", "se600m"):
            xf, xtu, xca, xte = pan["backbones"][bb_name]
            b0 = fit_predict_b0_tune(xf, pan["y_fit"], xtu, pan["y_tune"], xca, xte, seed=args.seed)

            # 1. Standalone RBF Kernel Ridge
            rbf = fit_predict_rbf_kernel_tune(xf, pan["y_fit"], xtu, pan["y_tune"], xca, xte)
            m_rbf = f"rbf_kernel_{bb_name}"
            res_rbf = evaluate_model_predictions_v36(
                panel_name=p_name,
                model_name=m_rbf,
                arch_family="rbf_kernel",
                y_fit=pan["y_fit"],
                y_tune=pan["y_tune"],
                deg_tune=pan["deg_tune"],
                y_cal=pan["y_cal"],
                deg_cal=pan["deg_cal"],
                y_te=pan["y_te"],
                deg_te=pan["deg_te"],
                pred_tune=rbf["tune"],
                pred_cal=rbf["cal"],
                pred_te=rbf["test"],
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
            res_rbf["hyperparams"] = rbf["hp"]
            results[p_name][m_rbf] = res_rbf

            # 2. Residual-MLP (for scgpt & se600m; plus B0+RBF residual for se600m)
            if bb_name in ("scgpt", "se600m"):
                mlp = fit_predict_residual_mlp_tune(
                    xf, pan["y_fit"], xtu, pan["y_tune"], xca, xte,
                    base_fit=b0["oof_fit"], base_tune=b0["tune"], base_cal=b0["cal"], base_te=b0["test"],
                    device=device, seed=args.seed,
                )
                m_mlp = f"residual_mlp_{bb_name}"
                res_mlp = evaluate_model_predictions_v36(
                    panel_name=p_name,
                    model_name=m_mlp,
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
                    seed=args.seed,
                )
                res_mlp["hyperparams"] = mlp["hp"]
                results[p_name][m_mlp] = res_mlp

                if p_name == "arc_vcc_h1_val":
                    for tag, obj in ((m_rbf, rbf), (m_mlp, mlp)):
                        arc_preds[f"{tag}__tune"] = obj["tune"].astype(np.float16)
                        arc_preds[f"{tag}__cal"] = obj["cal"].astype(np.float16)
                        arc_preds[f"{tag}__val"] = obj["test"].astype(np.float16)
            elif p_name == "arc_vcc_h1_val":
                arc_preds[f"{m_rbf}__tune"] = rbf["tune"].astype(np.float16)
                arc_preds[f"{m_rbf}__cal"] = rbf["cal"].astype(np.float16)
                arc_preds[f"{m_rbf}__val"] = rbf["test"].astype(np.float16)

            print(
                f"[A1] {p_name} | {bb_name}: RBF r={res_rbf['rows']['A1_Floor']['prediction']['pooled_pearson']:.4f} "
                f"WCRC(abs={res_rbf['rows']['Full_WCRC']['far_shift_eval']['abstention_rate']:.3f}, "
                f"pool={res_rbf['rows']['Full_WCRC']['far_shift_eval']['pooled_fdp']:.3f})",
                flush=True,
            )

    wall = round(time.monotonic() - t0, 3)
    payload = {
        "stage": "stage2_job_a1_nonlinear_heads",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "device": str(device),
        "seed": args.seed,
        "wall_seconds": wall,
        "gpu_hours_used": round(wall / 3600.0, 6) if device.type == "cuda" else 0.0,
        "panels": results,
    }
    (args.out_dir / "stage2_nonlinear_heads_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    np.savez(args.out_dir / "arc_val_preds_nonlinear.npz", **arc_preds)
    print(f"[PASS] Job A1 complete in {wall:.2f}s ({payload['gpu_hours_used']:.6f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
