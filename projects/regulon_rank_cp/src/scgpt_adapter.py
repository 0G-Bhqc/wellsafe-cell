"""Audited official scGPT zero-shot cell/profile embedding adapter (Phase C2).

Uses the upstream `bowang-lab/scGPT` (`cebd6fae655b9c585a4807daa3ac31bb764f06b4`)
`TransformerModel` architecture with `use_fast_transformer=False` (native PyTorch
multi-head attention, compatible with CPU and Hygon DCU ROCm/DTK without `flash-attn`)
and `wanglab/scGPT-human` (`a24c237737a40f3720f75abb555489e9fe753be6`) weights.
"""

from __future__ import annotations

import importlib.machinery
import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import torch


def _import_scgpt_transformer(scgpt_repo: Path):
    """Import TransformerModel without triggering optional scvi/IPython/wandb deps."""
    scgpt_pkg_dir = scgpt_repo / "scgpt"
    if not scgpt_pkg_dir.is_dir():
        raise FileNotFoundError(f"Official scGPT package dir not found: {scgpt_pkg_dir}")
    pkg = types.ModuleType("scgpt")
    pkg.__path__ = [str(scgpt_pkg_dir)]
    pkg.__spec__ = importlib.machinery.ModuleSpec("scgpt", None, is_package=True)
    pkg.logger = logging.getLogger("scGPT")
    sys.modules["scgpt"] = pkg
    mpkg = types.ModuleType("scgpt.model")
    mpkg.__path__ = [str(scgpt_pkg_dir / "model")]
    mpkg.__spec__ = importlib.machinery.ModuleSpec("scgpt.model", None, is_package=True)
    sys.modules["scgpt.model"] = mpkg
    try:
        import tqdm  # noqa: F401
    except ImportError:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.__spec__ = importlib.machinery.ModuleSpec("tqdm", None)
        tqdm_mod.trange = range
        tqdm_mod.tqdm = lambda iterable=None, *a, **kw: iterable
        sys.modules["tqdm"] = tqdm_mod
    from scgpt.model.model import TransformerModel

    return TransformerModel


def load_scgpt_model(
    scgpt_repo: Path,
    ckpt_dir: Path,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict[str, int], dict]:
    """Load audited scGPT TransformerModel with Wqkv -> in_proj_ key mapping."""
    args = json.loads((ckpt_dir / "args.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = json.loads((ckpt_dir / "vocab.json").read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location="cpu", weights_only=False)

    TransformerModel = _import_scgpt_transformer(scgpt_repo)
    model = TransformerModel(
        len(vocab),
        d_model=int(args["embsize"]),
        nhead=int(args["nheads"]),
        d_hid=int(args["d_hid"]),
        nlayers=int(args["nlayers"]),
        vocab=vocab,
        pad_token=args["pad_token"],
        pad_value=int(args["pad_value"]),
        n_input_bins=int(args["n_bins"]),
        input_emb_style=args["input_emb_style"],
        do_mvc=bool(args.get("MVC", False)),
        use_fast_transformer=False,
    )

    renamed = {}
    for k, v in ckpt.items():
        nk = (
            k.replace("self_attn._impl.Wqkv.", "self_attn.in_proj_")
            .replace("self_attn.Wqkv.", "self_attn.in_proj_")
            .replace("self_attn._impl.out_proj.", "self_attn.out_proj.")
        )
        renamed[nk] = v

    model_sd = model.state_dict()
    loadable = {k: v for k, v in renamed.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}
    missing_core = [
        k
        for k in model_sd
        if k not in loadable and k.startswith(("encoder.", "value_encoder.", "transformer_encoder."))
    ]
    if missing_core:
        raise RuntimeError(f"Missing core scGPT weights: {missing_core[:10]}")

    model.load_state_dict(loadable, strict=False)
    model.to(device)
    model.eval()
    return model, vocab, args


def _deterministic_bin_nonzero(values: np.ndarray, n_bins: int, rng: np.random.Generator) -> np.ndarray:
    """Exact deterministic port of `scgpt.preprocess.binning` on positive entries."""
    if len(values) == 0 or float(np.max(values)) <= 0.0:
        return np.zeros_like(values, dtype=np.float32)
    bins = np.quantile(values, np.linspace(0, 1, n_bins - 1))
    left_digits = np.digitize(values, bins)
    right_digits = np.digitize(values, bins, right=True)
    rands = rng.random(len(values))
    digits = np.ceil(rands * (right_digits - left_digits) + left_digits).astype(np.float32)
    return digits


def _tokenize_and_bin_row(
    row: np.ndarray,
    mapped_vocab_ids: np.ndarray,
    cls_id: int,
    pad_value: float,
    n_bins: int,
    max_length: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic scGPT tokenization + 51-bin quantile binning + truncation to max_length."""
    row_pos = np.maximum(0.0, np.asarray(row, dtype=np.float32))
    nz = np.nonzero(row_pos > 0.0)[0]
    vals = row_pos[nz]
    gids = mapped_vocab_ids[nz]

    # Bin across all nonzero expressed genes first (matching cell_emb Dataset -> DataCollator)
    binned = _deterministic_bin_nonzero(vals, n_bins=n_bins, rng=rng)

    # Deterministically keep highest-expressed genes (ties broken by vocab id) when > max_length - 1
    cap = max_length - 1
    if len(gids) > cap:
        order = np.lexsort((gids, -vals))[:cap]
        gids = gids[order]
        binned = binned[order]

    out_genes = np.insert(gids.astype(np.int64), 0, cls_id)
    out_expr = np.insert(binned.astype(np.float32), 0, float(pad_value))
    return out_genes, out_expr


def encode_scgpt_matrix(
    model: torch.nn.Module,
    vocab: dict[str, int],
    args: dict,
    matrix: np.ndarray,
    gene_symbols: list[str] | np.ndarray,
    batch_size: int = 64,
    seed: int = 3501,
    amp_dtype: str = "fp32",
) -> dict[str, object]:
    """Compute (N, 512) L2-normalized scGPT CLS embeddings on matched vocab genes."""
    pad_token = args["pad_token"]
    pad_id = int(vocab[pad_token])
    cls_id = int(vocab["<cls>"])
    pad_value = float(args["pad_value"])
    n_bins = int(args["n_bins"])
    max_length = int(args["max_seq_len"])
    embsize = int(args["embsize"])

    col_indices = []
    vocab_ids = []
    seen_vocab = set()
    for j, sym in enumerate(gene_symbols):
        s = str(sym)
        if s in vocab and vocab[s] not in seen_vocab and vocab[s] not in (pad_id, cls_id):
            col_indices.append(j)
            vocab_ids.append(int(vocab[s]))
            seen_vocab.add(int(vocab[s]))
    if len(col_indices) < 50:
        raise ValueError(f"Too few matched scGPT genes ({len(col_indices)}); check symbol mapping.")

    sub_mat = np.asarray(matrix[:, col_indices], dtype=np.float32)
    mapped_vids = np.asarray(vocab_ids, dtype=np.int64)
    n_rows = sub_mat.shape[0]
    out_emb = np.zeros((n_rows, embsize), dtype=np.float32)

    device = next(model.parameters()).device
    use_amp = device.type == "cuda" and amp_dtype in ("fp16", "bf16")
    pt_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    for start in range(0, n_rows, batch_size):
        end = min(n_rows, start + batch_size)
        seqs_g, seqs_e = [], []
        max_len = 1
        for i in range(start, end):
            rng = np.random.default_rng(seed + i)
            g, e = _tokenize_and_bin_row(sub_mat[i], mapped_vids, cls_id, pad_value, n_bins, max_length, rng)
            seqs_g.append(g)
            seqs_e.append(e)
            if len(g) > max_len:
                max_len = len(g)

        batch_g = torch.full((end - start, max_len), pad_id, dtype=torch.long)
        batch_e = torch.full((end - start, max_len), pad_value, dtype=torch.float32)
        for k, (g, e) in enumerate(zip(seqs_g, seqs_e)):
            batch_g[k, : len(g)] = torch.from_numpy(g)
            batch_e[k, : len(e)] = torch.from_numpy(e)

        batch_g = batch_g.to(device)
        batch_e = batch_e.to(device)
        src_pad_mask = batch_g.eq(pad_id)

        with torch.no_grad():
            if use_amp:
                with torch.cuda.amp.autocast(enabled=True, dtype=pt_dtype):
                    enc = model._encode(batch_g, batch_e, src_key_padding_mask=src_pad_mask)
            else:
                enc = model._encode(batch_g, batch_e, src_key_padding_mask=src_pad_mask)
        cls_vec = enc[:, 0, :].detach().float().cpu().numpy()
        out_emb[start:end] = cls_vec

    norms = np.linalg.norm(out_emb, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise RuntimeError("Zero-norm embedding vector produced by scGPT.")
    out_emb = (out_emb / norms).astype(np.float32)
    return {
        "embedding": out_emb,
        "n_input_genes": int(len(gene_symbols)),
        "n_matched_vocab_genes": int(len(col_indices)),
    }


def run_scgpt_golden_test(
    scgpt_repo: Path,
    ckpt_dir: Path,
    h1_h5ad_path: Path,
    device: str | torch.device = "cpu",
    n_cells: int = 8,
) -> dict[str, object]:
    """Run small-sample golden-output regression test on real H1-VCC-2025 cells."""
    import anndata as ad

    h1 = ad.read_h5ad(h1_h5ad_path)
    x = h1.X[:n_cells]
    x = np.log1p(x.toarray() if hasattr(x, "toarray") else np.asarray(x, dtype=np.float32))
    genes = h1.var_names.astype(str).tolist()

    model, vocab, args = load_scgpt_model(scgpt_repo, ckpt_dir, device=device)
    res1 = encode_scgpt_matrix(model, vocab, args, x, genes, batch_size=4, seed=3501, amp_dtype="fp32")
    res2 = encode_scgpt_matrix(model, vocab, args, x, genes, batch_size=4, seed=3501, amp_dtype="fp32")
    emb1 = res1["embedding"]
    emb2 = res2["embedding"]

    max_det_diff = float(np.max(np.abs(emb1 - emb2)))
    norms = np.linalg.norm(emb1, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    cos = emb1 @ emb1.T
    off_diag = cos[~np.eye(len(emb1), dtype=bool)]
    off_diag_std = float(np.std(off_diag))
    off_diag_mean = float(np.mean(off_diag))

    if emb1.shape != (n_cells, 512):
        raise AssertionError(f"Unexpected scGPT golden shape: {emb1.shape}")
    if not np.isfinite(emb1).all():
        raise AssertionError("scGPT golden embeddings contain NaN/Inf")
    if max_norm_err >= 1e-5:
        raise AssertionError(f"scGPT L2 norm drift {max_norm_err} >= 1e-5")
    if max_det_diff >= 1e-5:
        raise AssertionError(f"scGPT determinism drift {max_det_diff} >= 1e-5")
    if off_diag_std <= 1e-3:
        raise AssertionError(f"scGPT embeddings collapsed (off-diag cosine std={off_diag_std})")

    return {
        "model_name": "scgpt",
        "status": "PASSED",
        "device": str(device),
        "n_cells": n_cells,
        "shape": list(emb1.shape),
        "n_matched_vocab_genes": res1["n_matched_vocab_genes"],
        "max_norm_err": max_norm_err,
        "max_determinism_abs_diff": max_det_diff,
        "off_diag_cosine_mean": off_diag_mean,
        "off_diag_cosine_std": off_diag_std,
    }
