"""Validation helpers for a separately reviewed SolubleMPNN adapter.

These functions do not load a model or claim that LoRA/DPO was run. They guard
its actual tensor operations and measured conditional log-probability traces.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def pairwise_dpo_tensors(pos_logits, neg_logits, reward_margin: float, beta: float = 0.25):
    """Return -mean(logsigmoid(beta * margin * delta_logp)) for real tensors."""
    if not np.isfinite(reward_margin) or reward_margin <= 0.0:
        raise ValueError("DPO pair requires a finite positive training-only reward margin.")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("DPO beta must be finite and positive.")
    if any(not hasattr(pos_logits, name) for name in ("sub", "sigmoid", "log")):
        raise TypeError("Supply real framework tensors, not numpy arrays or scalar scores.")
    if pos_logits.shape != neg_logits.shape:
        raise ValueError("Positive/negative conditional log-probability tensors must have equal shape.")
    margin = beta * reward_margin * (pos_logits - neg_logits)
    return -((margin.sigmoid() + 1e-12).log().mean())


def validate_log_probability_trace(log_probs: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Require finite per-position conditional log p(observed residue | backbone)."""
    lp = np.asarray(log_probs, dtype=np.float64)
    lengths = np.asarray(lengths)
    if not np.issubdtype(lengths.dtype, np.integer):
        raise ValueError("Sequence lengths must be integers.")
    if lp.ndim != 2 or len(lengths) != lp.shape[0] or len(lengths) == 0:
        raise ValueError("Expected non-empty (n_sequences, max_length) log probabilities.")
    if np.any(lengths <= 0) or np.any(lengths > lp.shape[1]):
        raise ValueError("Lengths must be in [1, max_length].")
    mask = np.arange(lp.shape[1])[None, :] < lengths[:, None]
    if not np.isfinite(lp[mask]).all() or np.any(lp[mask] > 1e-8):
        raise ValueError("Observed-token conditional log probabilities must be finite and <=0.")
    if np.any(lp[~mask] != 0.0):
        raise ValueError("Padding must be exactly zero, not arbitrary finite values.")
    return np.sum(lp * mask, axis=1)


def load_trace_contract(path: Path, checkpoint_sha256: str) -> dict[str, object]:
    """Validate NPZ metadata, IDs and actual traces; no synthetic stand-in."""
    with np.load(path, allow_pickle=False) as z:
        required = {"log_probs", "lengths", "rows", "fold_ids", "metadata_json"}
        if not required <= set(z.files):
            raise ValueError(f"Trace NPZ must contain {sorted(required)}.")
        lengths = np.asarray(z["lengths"])
        summed = validate_log_probability_trace(z["log_probs"], lengths)
        rows = np.asarray(z["rows"]).astype(str)
        folds = np.asarray(z["fold_ids"]).astype(str)
        metadata = json.loads(str(z["metadata_json"]).strip())
    if len(rows) != len(lengths) or len(folds) != len(lengths) or len(set(rows.tolist())) != len(rows):
        raise ValueError("Trace rows/folds must be unique and align with sequences.")
    if metadata.get("checkpoint_sha256") != checkpoint_sha256 or metadata.get("object") != "fixed_backbone_observed_residue_conditional_log_probability":
        raise ValueError("Trace does not identify the expected model object and checkpoint.")
    return {"rows": rows, "fold_ids": folds, "lengths": lengths, "summed_log_probability": summed, "metadata": metadata}


def hash_backbones(directory: Path) -> str:
    files = sorted(p for p in directory.rglob("*.pdb") if p.is_file())
    if not files:
        raise FileNotFoundError("No real PDB backbones were supplied.")
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(directory).as_posix().encode())
        h.update(checkpoint_digest(p).encode())
    return h.hexdigest()


def checkpoint_digest(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing actual model checkpoint: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
