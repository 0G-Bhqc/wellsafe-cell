"""Explicit V3.5 model prerequisites.

This module deliberately does not infer neural-model execution from a path,
checkpoint argument or a CPU surrogate.  Real neural inference is provided by
independently pinned model images and frozen embedding NPZ files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_embedding(
    path: Path,
    key: str,
    model_name: str,
    source: str,
    expected_checkpoint_sha256: str | None = None,
    expected_input_sha256: str | None = None,
) -> dict[str, object]:
    """Load an actual precomputed embedding matrix, never synthesize one.

    Required metadata records the source and SHA256 of each source table.  The
    row key must be checked by the caller against its real pseudobulk index.
    """
    if model_name not in {"scgpt", "se600m"}:
        raise ValueError("Frozen embedding evidence is only for scgpt or se600m.")
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} frozen embedding is absent: {path}. Run the official model image first.")
    with np.load(path, allow_pickle=False) as z:
        if key not in z.files or "rows" not in z.files or "metadata_json" not in z.files:
            raise ValueError("Embedding NPZ requires the named matrix, string 'rows', and 'metadata_json'.")
        emb = np.asarray(z[key], dtype=np.float64)
        rows = np.asarray(z["rows"]).astype(str)
        metadata = json.loads(str(z["metadata_json"].item()))
    if emb.ndim != 2 or emb.shape[0] != len(rows) or emb.shape[0] < 2 or not np.isfinite(emb).all():
        raise ValueError("Embedding matrix is empty, non-finite or row-inconsistent.")
    if len(set(rows.tolist())) != len(rows):
        raise ValueError("Embedding row identifiers must be unique.")
    required = {"model_name", "model_source", "checkpoint_sha256", "input_sha256"}
    if not required <= metadata.keys():
        raise ValueError(f"Embedding metadata must contain {sorted(required)}.")
    if metadata["model_name"] != model_name or metadata["model_source"] != source:
        raise ValueError("Declared model name/source does not match frozen embedding provenance.")
    if any(not isinstance(metadata[field], str) or len(metadata[field]) != 64 or any(c not in "0123456789abcdef" for c in metadata[field]) for field in ("checkpoint_sha256", "input_sha256")):
        raise ValueError("Invalid checkpoint/input SHA256 in embedding metadata.")
    for field, expected in (
        ("checkpoint_sha256", expected_checkpoint_sha256),
        ("input_sha256", expected_input_sha256),
    ):
        if expected is not None:
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError(f"Expected {field} must be a lowercase SHA256.")
            if metadata[field] != expected:
                raise ValueError(f"Embedding {field} does not match the reviewed source digest.")
    return {"matrix": emb, "rows": rows, "metadata": metadata, "file_sha256": _digest(path)}


def blocked_payload(project: str, gate: str, missing: list[str], mode: str) -> dict[str, object]:
    """An explicit non-result.  It cannot be mistaken for a measured metric."""
    if not missing:
        raise ValueError("A BLOCKED payload requires at least one missing prerequisite.")
    return {
        "protocol_version": "3.5.0",
        "project": project,
        "gate": gate,
        "status": "BLOCKED",
        "evidence_tier": "not_measured",
        "mode": mode,
        "full_multilineage_measured": False,
        "protocol_object_measured": False,
        "real_decoder_lora_dpo_measured": False,
        "real_backbones_measured": False,
        "missing_prerequisites": missing,
        "gpu_hours_used": 0.0,
        "note": "No confirmatory metric was measured. Run the pinned model image with the declared real inputs.",
    }
