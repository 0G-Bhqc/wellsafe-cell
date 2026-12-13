#!/usr/bin/env python3
"""Stage 2 Job A3: End-to-End Fine-Tuned scGPT-human (scGPT-FT) perturbation generator."""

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
from projects.regulon_rank_cp.src.scgpt_adapter import _tokenize_and_bin_row, load_scgpt_model
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import evaluate_model_predictions_v36


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ScGPTFineTuner(nn.Module):
    """End-to-end perturbation fine-tuning wrapper around audited scGPT TransformerModel."""

    def __init__(
        self,
        base_model: nn.Module,
        embsize: int,
        gene_dim: int,
        n_unfreeze: int = 2,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        # Freeze everything first, then unfreeze top n_unfreeze transformer layers + pert_flag_emb + delta_head
        for p in self.base_model.parameters():
            p.requires_grad = False
        layers = self.base_model.transformer_encoder.layers
        self.n_unfreeze = int(n_unfreeze)
        self.n_frozen = max(0, len(layers) - self.n_unfreeze)
        for layer in layers[-self.n_unfreeze:]:
            for p in layer.parameters():
                p.requires_grad = True
        if hasattr(self.base_model.transformer_encoder, "norm") and self.base_model.transformer_encoder.norm is not None:
            for p in self.base_model.transformer_encoder.norm.parameters():
                p.requires_grad = True

        self.pert_flag_emb = nn.Embedding(2, embsize)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(embsize),
            nn.Linear(embsize, embsize),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(embsize, gene_dim),
        )

    def train(self, mode: bool = True) -> "ScGPTFineTuner":
        super().train(mode)
        self.base_model.encoder.eval()
        self.base_model.value_encoder.eval()
        if hasattr(self.base_model, "bn") and isinstance(self.base_model.bn, nn.BatchNorm1d):
            self.base_model.bn.eval()
        layers = self.base_model.transformer_encoder.layers
        for layer in layers[: self.n_frozen]:
            layer.eval()
        return self

    def forward(
        self,
        gene_ids: torch.Tensor,
        values: torch.Tensor,
        pert_flags: torch.Tensor,
        pad_id: int,
    ) -> torch.Tensor:
        layers = self.base_model.transformer_encoder.layers
        pad_mask = gene_ids.eq(pad_id)
        with torch.no_grad():
            h = self.base_model.encoder(gene_ids) + self.base_model.value_encoder(values)
            if hasattr(self.base_model, "bn") and isinstance(self.base_model.bn, nn.BatchNorm1d):
                h = self.base_model.bn(h.permute(0, 2, 1)).permute(0, 2, 1)
            for layer in layers[: self.n_frozen]:
                h = layer(h, src_key_padding_mask=pad_mask)
        h = h.detach() + self.pert_flag_emb(pert_flags)
        for layer in layers[self.n_frozen :]:
            h = layer(h, src_key_padding_mask=pad_mask)
        norm = getattr(self.base_model.transformer_encoder, "norm", None)
        if norm is not None:
            h = norm(h)
        cls_emb = F.normalize(h[:, 0, :], dim=1)
        return self.delta_head(cls_emb)


def _prepare_scgpt_tokens(
    pan: dict[str, Any],
    vocab: dict[str, int],
    model_args: dict[str, Any],
    seed: int = 3501,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build deterministic padded (gene_ids, values, pert_flags) tensors for fit/tune/cal/test."""
    pad_id = int(vocab[model_args["pad_token"]])
    cls_id = int(vocab["<cls>"])
    pad_value = float(model_args["pad_value"])
    n_bins = int(model_args["n_bins"])
    max_length = int(model_args["max_seq_len"])

    genes = pan["genes"]
    col_indices, vocab_ids = [], []
    seen = set()
    for j, sym in enumerate(genes):
        s = str(sym)
        if s in vocab and vocab[s] not in seen and vocab[s] not in (pad_id, cls_id):
            col_indices.append(j)
            vocab_ids.append(int(vocab[s]))
            seen.add(int(vocab[s]))
    mapped_vids = np.asarray(vocab_ids, dtype=np.int64)

    def _encode_split(split_key: str, raw_delta: np.ndarray | None, syms: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(syms)
        if raw_delta is None:
            # Arc: condition on target basal profile b_tgt + target gene pert_flag=1
            base_mat = np.broadcast_to(pan["b_tgt"][None, :], (n, len(genes))).astype(np.float32)
        else:
            # Replogle / X-Atlas: source perturbed log1p expression profile + target gene pert_flag=1
            base_mat = np.maximum(0.0, pan["b_src"][None, :] + raw_delta).astype(np.float32)

        sub_mat = base_mat[:, col_indices]
        seqs_g, seqs_e, seqs_f = [], [], []
        max_len = 1
        for i in range(n):
            rng = np.random.default_rng(seed + i)
            g, e = _tokenize_and_bin_row(sub_mat[i], mapped_vids, cls_id, pad_value, n_bins, max_length - 1, rng)
            t_sym = str(syms[i])
            t_vid = int(vocab[t_sym]) if t_sym in vocab and vocab[t_sym] not in (pad_id, cls_id) else -1
            flags = np.zeros(len(g), dtype=np.int64)
            if t_vid >= 0:
                hits = np.where(g == t_vid)[0]
                if len(hits) > 0:
                    flags[hits] = 1
                else:
                    # Append target gene token with pert_flag=1 so transformer attends directly to perturbed target
                    g = np.append(g, t_vid)
                    e = np.append(e, np.float32(0.0))
                    flags = np.append(flags, 1)
            seqs_g.append(g)
            seqs_e.append(e)
            seqs_f.append(flags)
            if len(g) > max_len:
                max_len = len(g)

        bg = torch.full((n, max_len), pad_id, dtype=torch.long)
        be = torch.full((n, max_len), pad_value, dtype=torch.float32)
        bf = torch.zeros((n, max_len), dtype=torch.long)
        for k, (g, e, fl) in enumerate(zip(seqs_g, seqs_e, seqs_f)):
            bg[k, : len(g)] = torch.from_numpy(g)
            be[k, : len(e)] = torch.from_numpy(e)
            bf[k, : len(fl)] = torch.from_numpy(fl)
        return bg, be, bf

    xr = pan["x_raw"]
    return {
        "fit": _encode_split("fit", xr[0] if xr is not None else None, pan["fit_symbols"]),
        "tune": _encode_split("tune", xr[1] if xr is not None else None, pan["tune_symbols"]),
        "cal": _encode_split("cal", xr[2] if xr is not None else None, pan["cal_symbols"]),
        "test": _encode_split("test", xr[3] if xr is not None else None, pan["test_symbols"]),
    }


def fit_predict_scgpt_ft_panel(
    pan: dict[str, Any],
    scgpt_repo: Path,
    ckpt_dir: Path,
    device: torch.device,
    seed: int = 3501,
    smoke_mode: bool = False,
) -> dict[str, Any]:
    _, vocab, model_args = load_scgpt_model(scgpt_repo, ckpt_dir, device="cpu")
    pad_id = int(vocab[model_args["pad_token"]])
    embsize = int(model_args["embsize"])
    toks = _prepare_scgpt_tokens(pan, vocab, model_args, seed=seed)

    yf_t = torch.tensor(pan["y_fit"], dtype=torch.float32)
    ytu_t = torch.tensor(pan["y_tune"], dtype=torch.float32, device=device)

    n_unfreeze_grid = (2,) if smoke_mode else (2, 4)
    max_epochs = 12 if smoke_mode else 28
    micro_batch_size = 4
    grad_accum_steps = 4
    eval_batch_size = 4

    best_tune_mse = np.inf
    best_preds = None
    best_hp = {}

    for n_unf in n_unfreeze_grid:
        _set_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        base_m, _, _ = load_scgpt_model(scgpt_repo, ckpt_dir, device=device)
        model = ScGPTFineTuner(base_m, embsize=embsize, gene_dim=pan["y_fit"].shape[1], n_unfreeze=n_unf).to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

        bg_f, be_f, bf_f = toks["fit"]
        bg_tu, be_tu, bf_tu = toks["tune"]

        best_local = np.inf
        best_state = None
        stale = 0
        n_fit = len(bg_f)

        for epoch in range(max_epochs):
            model.train()
            perm = torch.randperm(n_fit)
            opt.zero_grad(set_to_none=True)
            steps = list(range(0, n_fit, micro_batch_size))
            for step_i, start in enumerate(steps):
                idx = perm[start : start + micro_batch_size]
                if step_i % grad_accum_steps == 0:
                    rem = len(steps) - step_i
                    accum_denom = float(min(grad_accum_steps, rem))
                pred_d = model(bg_f[idx].to(device), be_f[idx].to(device), bf_f[idx].to(device), pad_id)
                loss = F.mse_loss(pred_d, yf_t[idx].to(device)) / accum_denom
                loss.backward()
                if (step_i + 1) % grad_accum_steps == 0 or (step_i + 1) == len(steps):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()

            if smoke_mode and epoch == 0 and device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                print(f"[A3_VRAM] n_unf={n_unf} epoch0 peak_allocated={peak_gb:.3f} GiB", flush=True)

            if (epoch + 1) % 2 == 0 or epoch == max_epochs - 1:
                model.eval()
                with torch.no_grad():
                    outs = []
                    for s in range(0, len(bg_tu), eval_batch_size):
                        outs.append(
                            model(
                                bg_tu[s : s + eval_batch_size].to(device),
                                be_tu[s : s + eval_batch_size].to(device),
                                bf_tu[s : s + eval_batch_size].to(device),
                                pad_id,
                            )
                        )
                    pred_tu = torch.cat(outs, dim=0)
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
            best_hp = {"n_unfreeze": n_unf, "max_epochs": max_epochs, "tune_mse": best_local}
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()

            def _eval_split(split_name: str) -> np.ndarray:
                bg, be, bf = toks[split_name]
                outs = []
                with torch.no_grad():
                    for s in range(0, len(bg), eval_batch_size):
                        outs.append(
                            model(
                                bg[s : s + eval_batch_size].to(device),
                                be[s : s + eval_batch_size].to(device),
                                bf[s : s + eval_batch_size].to(device),
                                pad_id,
                            )
                            .cpu()
                            .numpy()
                        )
                return np.vstack(outs).astype(np.float64)

            best_preds = (_eval_split("tune"), _eval_split("cal"), _eval_split("test"))

        del base_m, model, opt, sched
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
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3501)
    p.add_argument("--smoke-arc", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    _set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[A3] Running scGPT-FT (smoke_arc={args.smoke_arc}) on device={device}", flush=True)

    panels = load_all_panels_stage2(
        inputs_dir=args.inputs_dir,
        embeddings_dir=args.embeddings_dir,
        official_root=args.official_root,
        split_manifest_path=args.split_manifest,
        arc_raw_dir=args.arc_raw_dir,
        aux_meta_path=args.aux_meta,
        seed=args.seed,
    )
    target_panels = ["arc_vcc_h1_val"] if args.smoke_arc else list(panels.keys())

    scgpt_repo = args.official_root / "scGPT"
    ckpt_dir = args.official_root / "scgpt_human"

    results: dict[str, dict[str, Any]] = {}
    arc_preds: dict[str, np.ndarray] = {}

    for p_name in target_panels:
        pan = panels[p_name]
        pt0 = time.monotonic()
        ft = fit_predict_scgpt_ft_panel(
            pan, scgpt_repo, ckpt_dir, device=device, seed=args.seed, smoke_mode=args.smoke_arc
        )
        res_ft = evaluate_model_predictions_v36(
            panel_name=p_name,
            model_name="scgpt_ft",
            arch_family="scgpt_finetuned",
            y_fit=pan["y_fit"],
            y_tune=pan["y_tune"],
            deg_tune=pan["deg_tune"],
            y_cal=pan["y_cal"],
            deg_cal=pan["deg_cal"],
            y_te=pan["y_te"],
            deg_te=pan["deg_te"],
            pred_tune=ft["tune"],
            pred_cal=ft["cal"],
            pred_te=ft["test"],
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
        res_ft["hyperparams"] = ft["hp"]
        res_ft["panel_wall_seconds"] = round(time.monotonic() - pt0, 3)
        results[p_name] = {"scgpt_ft": res_ft}

        if p_name == "arc_vcc_h1_val":
            arc_preds["scgpt_ft__tune"] = ft["tune"].astype(np.float16)
            arc_preds["scgpt_ft__cal"] = ft["cal"].astype(np.float16)
            arc_preds["scgpt_ft__val"] = ft["test"].astype(np.float16)

        print(
            f"[A3] {p_name}: scGPT-FT r={res_ft['rows']['A1_Floor']['prediction']['pooled_pearson']:.4f} "
            f"({res_ft['panel_wall_seconds']:.1f}s)",
            flush=True,
        )

    wall = round(time.monotonic() - t0, 3)
    tag = "smoke_arc" if args.smoke_arc else "full"
    payload = {
        "stage": f"stage2_job_a3_scgpt_ft_{tag}",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "device": str(device),
        "seed": args.seed,
        "wall_seconds": wall,
        "gpu_hours_used": round(wall / 3600.0, 6) if device.type == "cuda" else 0.0,
        "panels": results,
    }
    out_json = "stage2_scgpt_ft_smoke_metrics.json" if args.smoke_arc else "stage2_scgpt_ft_metrics.json"
    (args.out_dir / out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if arc_preds and not args.smoke_arc:
        np.savez(args.out_dir / "arc_val_preds_scgpt_ft.npz", **arc_preds)
    print(f"[PASS] Job A3 ({tag}) complete in {wall:.2f}s ({payload['gpu_hours_used']:.6f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
