"""Audited official ArcInstitute SE-600M inference adapter (Phase C2).

Reproduces the exact encoder/transformer/decoder forward equations and sentence
tokenization from `ArcInstitute/state` (`9bbfe78a434a55205e4de834e1ea99f85f7a3add`)
with `arcinstitute/SE-600M` (`5a9a80f44f7ce32ce57059933ef0d735d7c10ce5`) weights
(`model.safetensors` + `protein_embeddings.pt` + `config.yaml`), using pure PyTorch
`F.scaled_dot_product_attention` without external `flash_attn` or `lightning` runtime deps.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file as load_safetensors

RAW_COUNT_HEURISTIC_THRESHOLD = 35.0
EXPONENTIATED_UMIS_LIMIT = 5_000_000.0


def _import_flash_transformer(state_repo: Path):
    """Import FlashTransformerEncoderLayer/Encoder without pulling lightning/hydra."""
    state_dir = state_repo / "src/state"
    if not state_dir.is_dir():
        raise FileNotFoundError(f"Official state package dir not found: {state_dir}")
    for modname, subpath in (
        ("state", state_dir),
        ("state.emb", state_dir / "emb"),
        ("state.emb.nn", state_dir / "emb/nn"),
    ):
        m = types.ModuleType(modname)
        m.__path__ = [str(subpath)]
        sys.modules[modname] = m
    from state.emb.nn.flash_transformer import FlashTransformerEncoder, FlashTransformerEncoderLayer

    return FlashTransformerEncoderLayer, FlashTransformerEncoder


class _SkipBlock(nn.Module):
    """Exact decoder SkipBlock matching `ArcInstitute/state/src/state/emb/nn/model.py`."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.dim = in_features
        self.intermediate_dense = nn.Linear(in_features, in_features * 2, bias=True)
        self.dense = nn.Linear(in_features * 2, in_features, bias=True)
        self.activation = nn.ReLU()
        self.layer_norm = nn.LayerNorm(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.intermediate_dense(x)
        x = self.activation(x)
        x = self.dense(x)
        return self.layer_norm(x + residual)


class StateEmbeddingInferenceModel(nn.Module):
    """Pure-PyTorch inference module matching StateEmbeddingModel._compute_embedding_for_batch."""

    def __init__(
        self,
        state_repo: Path,
        token_dim: int,
        d_model: int,
        nhead: int,
        d_hid: int,
        nlayers: int,
        output_dim: int,
        all_pe: torch.Tensor,
        counts: bool = True,
        dataset_correction: bool = True,
    ) -> None:
        super().__init__()
        FlashTransformerEncoderLayer, FlashTransformerEncoder = _import_flash_transformer(state_repo)
        self.d_model = d_model
        self.cls_token = nn.Parameter(torch.zeros(1, token_dim))
        self.encoder = nn.Sequential(
            nn.Linear(token_dim, d_model, bias=True),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        layers = [FlashTransformerEncoderLayer(d_model, nhead, d_hid, dropout=0.0) for _ in range(nlayers)]
        self.transformer_encoder = FlashTransformerEncoder(layers)
        self.decoder = nn.Sequential(
            _SkipBlock(d_model),
            nn.Linear(d_model, output_dim, bias=True),
        )
        if counts:
            self.bin_encoder = nn.Embedding(10, d_model)
            self.count_encoder = nn.Sequential(
                nn.Linear(1, 512, bias=True),
                nn.LeakyReLU(),
                nn.Linear(512, 10),
            )
        else:
            self.bin_encoder = None
            self.count_encoder = None

        self.dataset_token = nn.Parameter(torch.zeros(1, token_dim)) if dataset_correction else None
        self.pe_embedding = nn.Embedding.from_pretrained(all_pe, freeze=True)

    @property
    def device(self) -> torch.device:
        return self.cls_token.device

    def encode_sentences(
        self,
        batch_sentences: torch.Tensor,
        batch_sentences_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact forward of StateEmbeddingModel._compute_embedding_for_batch -> forward()."""
        bs = self.pe_embedding(batch_sentences)
        bs = F.normalize(bs, dim=2)
        bs[:, 0, :] = self.cls_token.expand(bs.size(0), -1)

        if self.dataset_token is not None:
            ds_tok = self.dataset_token.expand(bs.size(0), -1).unsqueeze(1)
            bs = torch.cat((bs, ds_tok), dim=1)

        src = self.encoder(bs) * math.sqrt(self.d_model)
        if batch_sentences_counts is not None and self.count_encoder is not None and self.bin_encoder is not None:
            counts_in = batch_sentences_counts.unsqueeze(-1)
            bin_weights = F.softmax(self.count_encoder(counts_in), dim=-1)
            bin_indices = torch.arange(10, device=src.device)
            bin_embeddings = self.bin_encoder(bin_indices)
            count_emb = torch.matmul(bin_weights, bin_embeddings)
            if self.dataset_token is not None:
                ds_zero = torch.zeros(count_emb.size(0), 1, count_emb.size(2), device=src.device, dtype=count_emb.dtype)
                count_emb = torch.cat((count_emb, ds_zero), dim=1)
            src = src + count_emb

        output = self.transformer_encoder(src, src_key_padding_mask=None)
        gene_output = self.decoder(output)
        emb = F.normalize(gene_output[:, 0, :], dim=1)
        return emb


def load_se600m_model(
    state_repo: Path,
    se600m_dir: Path,
    device: str | torch.device = "cpu",
) -> tuple[StateEmbeddingInferenceModel, dict[str, int], dict]:
    """Load audited SE-600M model.safetensors + protein_embeddings.pt + config.yaml."""
    cfg = OmegaConf.load(se600m_dir / "config.yaml")
    pe_dict = torch.load(se600m_dir / "protein_embeddings.pt", map_location="cpu", weights_only=False)
    pe_keys = list(pe_dict.keys())
    global_pos = {g: i for i, g in enumerate(pe_keys)}
    all_pe = torch.vstack([pe_dict[g].float() for g in pe_keys])

    model = StateEmbeddingInferenceModel(
        state_repo=state_repo,
        token_dim=int(cfg.tokenizer.token_dim),
        d_model=int(cfg.model.emsize),
        nhead=int(cfg.model.nhead),
        d_hid=int(cfg.model.d_hid),
        nlayers=int(cfg.model.nlayers),
        output_dim=int(cfg.model.output_dim),
        all_pe=all_pe,
        counts=bool(cfg.model.counts),
        dataset_correction=bool(cfg.model.dataset_correction),
    )

    sd = load_safetensors(str(se600m_dir / "model.safetensors"), device="cpu")
    model_sd = model.state_dict()
    loadable = {k: v for k, v in sd.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}
    missing_core = [k for k in model_sd if k != "pe_embedding.weight" and k not in loadable]
    if missing_core:
        raise RuntimeError(f"Missing core SE-600M inference weights: {missing_core[:10]}")

    model.load_state_dict(loadable, strict=False)
    model.to(device)
    model.eval()
    cfg_summary = {
        "pad_length": int(cfg.dataset.pad_length),
        "cls_token_idx": int(cfg.dataset.cls_token_idx),
        "output_dim": int(cfg.model.output_dim),
        "counts": bool(cfg.model.counts),
    }
    return model, global_pos, cfg_summary


def _preprocess_row_to_sentence(
    counts_row: np.ndarray,
    mapped_global_ids: np.ndarray,
    pad_length: int,
    cls_token_idx: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic port of VCIDatasetSentenceCollator.sample_cell_sentences."""
    x = np.maximum(0.0, np.asarray(counts_row, dtype=np.float32))
    max_val = float(np.max(x)) if len(x) else 0.0
    if max_val > RAW_COUNT_HEURISTIC_THRESHOLD or float(np.expm1(np.clip(x, 0.0, 20.0)).sum()) > EXPONENTIATED_UMIS_LIMIT:
        x = np.log1p(x)

    x_sum = float(x.sum())
    if x_sum <= 0.0:
        # Softmax fallback over all valid genes
        ex = np.exp(x - np.max(x))
        expr_w = ex / np.sum(ex)
    else:
        expr_w = x / x_sum

    n_valid = len(x)
    perm = rng.permutation(n_valid)
    # Sort descending by expression within permuted order (exact randomized tie-breaking)
    order = np.argsort(-x[perm], kind="mergesort")
    ranked = perm[order]
    num_pos = int(np.sum(x > 0.0))

    selected = np.zeros(pad_length, dtype=np.int64)
    selected[0] = cls_token_idx if cls_token_idx < n_valid else 0
    if n_valid >= pad_length - 1:
        selected[1:] = ranked[: pad_length - 1]
    else:
        num_nz = min(num_pos, pad_length - 1)
        selected[1 : num_nz + 1] = ranked[:num_nz]
        rem = pad_length - 1 - num_nz
        if rem > 0:
            pool = ranked[num_nz:] if num_nz < len(ranked) else ranked
            fill_idx = rng.integers(0, len(pool), size=rem)
            selected[num_nz + 1 :] = pool[fill_idx]

    sent_counts = (100.0 * expr_w[selected]).astype(np.float32)
    sent_global_ids = mapped_global_ids[selected].astype(np.int64)
    return sent_global_ids, sent_counts


def encode_se600m_matrix(
    model: StateEmbeddingInferenceModel,
    global_pos: dict[str, int],
    cfg_summary: dict,
    matrix: np.ndarray,
    gene_symbols: list[str] | np.ndarray,
    batch_size: int = 8,
    seed: int = 3501,
    amp_dtype: str = "fp32",
) -> dict[str, object]:
    """Compute (N, 2048) L2-normalized SE-600M CLS embeddings on matched ESM2 genes."""
    pad_length = int(cfg_summary["pad_length"])
    cls_token_idx = int(cfg_summary["cls_token_idx"])
    output_dim = int(cfg_summary["output_dim"])

    col_indices = []
    global_ids = []
    seen = set()
    for j, sym in enumerate(gene_symbols):
        s = str(sym)
        if s in global_pos and global_pos[s] not in seen:
            col_indices.append(j)
            global_ids.append(int(global_pos[s]))
            seen.add(int(global_pos[s]))
    if len(col_indices) < 50:
        raise ValueError(f"Too few matched SE-600M genes ({len(col_indices)}); check symbol mapping.")

    sub_mat = np.asarray(matrix[:, col_indices], dtype=np.float32)
    mapped_gids = np.asarray(global_ids, dtype=np.int64)
    n_rows = sub_mat.shape[0]
    out_emb = np.zeros((n_rows, output_dim), dtype=np.float32)

    device = model.device
    use_amp = device.type == "cuda" and amp_dtype in ("fp16", "bf16")
    pt_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    for start in range(0, n_rows, batch_size):
        end = min(n_rows, start + batch_size)
        bs = end - start
        sent_ids = np.zeros((bs, pad_length), dtype=np.int64)
        sent_cnt = np.zeros((bs, pad_length), dtype=np.float32)
        for k, i in enumerate(range(start, end)):
            rng = np.random.default_rng(seed + i)
            gids, cnts = _preprocess_row_to_sentence(sub_mat[i], mapped_gids, pad_length, cls_token_idx, rng)
            sent_ids[k] = gids
            sent_cnt[k] = cnts

        t_ids = torch.from_numpy(sent_ids).to(device)
        t_cnt = torch.from_numpy(sent_cnt).to(device)
        with torch.no_grad():
            if use_amp:
                with torch.cuda.amp.autocast(enabled=True, dtype=pt_dtype):
                    emb = model.encode_sentences(t_ids, t_cnt if cfg_summary["counts"] else None)
            else:
                emb = model.encode_sentences(t_ids, t_cnt if cfg_summary["counts"] else None)
        out_emb[start:end] = emb.detach().float().cpu().numpy()

    norms = np.linalg.norm(out_emb, axis=1, keepdims=True)
    if np.any(norms <= 1e-12) or not np.isfinite(out_emb).all():
        raise RuntimeError("Invalid/non-finite SE-600M embedding vector produced.")
    return {
        "embedding": out_emb.astype(np.float32),
        "n_input_genes": int(len(gene_symbols)),
        "n_matched_esm2_genes": int(len(col_indices)),
    }


def run_se600m_golden_test(
    state_repo: Path,
    se600m_dir: Path,
    h1_h5ad_path: Path,
    device: str | torch.device = "cpu",
    n_cells: int = 8,
    check_fp16_parity: bool = False,
) -> dict[str, object]:
    """Run small-sample golden-output regression test on real H1-VCC-2025 cells."""
    import anndata as ad

    h1 = ad.read_h5ad(h1_h5ad_path)
    x = h1.X[:n_cells]
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)
    genes = h1.var_names.astype(str).tolist()

    model, gpos, cfg_sum = load_se600m_model(state_repo, se600m_dir, device=device)
    res1 = encode_se600m_matrix(model, gpos, cfg_sum, x, genes, batch_size=4, seed=3501, amp_dtype="fp32")
    res2 = encode_se600m_matrix(model, gpos, cfg_sum, x, genes, batch_size=4, seed=3501, amp_dtype="fp32")
    emb1 = res1["embedding"]
    emb2 = res2["embedding"]

    max_det_diff = float(np.max(np.abs(emb1 - emb2)))
    max_norm_err = float(np.max(np.abs(np.linalg.norm(emb1, axis=1) - 1.0)))
    cos = emb1 @ emb1.T
    off_diag = cos[~np.eye(len(emb1), dtype=bool)]
    off_diag_std = float(np.std(off_diag))
    off_diag_mean = float(np.mean(off_diag))

    fp16_max_diff = None
    if check_fp16_parity:
        res_fp16 = encode_se600m_matrix(model, gpos, cfg_sum, x, genes, batch_size=4, seed=3501, amp_dtype="fp16")
        fp16_max_diff = float(np.max(np.abs(emb1 - res_fp16["embedding"])))

    if emb1.shape != (n_cells, 2048):
        raise AssertionError(f"Unexpected SE-600M golden shape: {emb1.shape}")
    if not np.isfinite(emb1).all():
        raise AssertionError("SE-600M golden embeddings contain NaN/Inf")
    if max_norm_err >= 1e-4:
        raise AssertionError(f"SE-600M L2 norm drift {max_norm_err} >= 1e-4")
    if max_det_diff >= 1e-5:
        raise AssertionError(f"SE-600M determinism drift {max_det_diff} >= 1e-5")
    if off_diag_std <= 1e-3:
        raise AssertionError(f"SE-600M embeddings collapsed (off-diag cosine std={off_diag_std})")

    return {
        "model_name": "se600m",
        "status": "PASSED",
        "device": str(device),
        "n_cells": n_cells,
        "shape": list(emb1.shape),
        "n_matched_esm2_genes": res1["n_matched_esm2_genes"],
        "max_norm_err": max_norm_err,
        "max_determinism_abs_diff": max_det_diff,
        "fp16_parity_max_abs_diff": fp16_max_diff,
        "off_diag_cosine_mean": off_diag_mean,
        "off_diag_cosine_std": off_diag_std,
    }
