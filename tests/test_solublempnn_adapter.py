"""Unit tests for the official SolubleMPNN adapter, LOTO pair builder, and trace evaluator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from projects.topo_expr_rc.src.model_prerequisites import load_trace_contract
from projects.topo_expr_rc.src.solublempnn_adapter import (
    AUDITED_DECODER_LORA_MODULES,
    build_fold_training_pairs,
    evaluate_overath_traces,
)

ROOT = Path(__file__).resolve().parent.parent


def _synthetic_overath_df() -> pd.DataFrame:
    rows = []
    specs = [
        ("T1", 12, (True, True, False, False)),
        ("T2", 12, (True, False, True, False)),
        ("T3", 12, (True, True, True, False)),
    ]
    for tid, n_rows, pat in specs:
        for i in range(n_rows):
            is_pos = pat[i % len(pat)] if i < 6 else False
            rows.append(
                {
                    "binder_id": f"{tid}_{i:02d}",
                    "target_id": tid,
                    "binder_chain": "A",
                    "binder": bool(is_pos),
                    "af2_plddt_binder": 90.0 if is_pos else 70.0 + (i % 5),
                    "af2_pae_interaction": 4.0 if is_pos else 12.0 + (i % 4),
                    "boltz1_iptm_avg": 0.85 if is_pos else 0.35 + 0.02 * (i % 5),
                }
            )
    return pd.DataFrame(rows)


def test_audited_decoder_lora_modules_exact_16() -> None:
    assert len(AUDITED_DECODER_LORA_MODULES) == 16
    assert "W_out" in AUDITED_DECODER_LORA_MODULES
    assert "decoder_layers.2.dense.W_out" in AUDITED_DECODER_LORA_MODULES


def test_fold_training_pairs_strictly_exclude_heldout_target() -> None:
    df = _synthetic_overath_df()
    for heldout in ("T1", "T2", "T3"):
        hi, lo, margins = build_fold_training_pairs(df, heldout_target=heldout, seed=42)
        assert len(hi) > 0
        assert len(hi) == len(lo) == len(margins)
        assert np.all(margins > 0.0) and np.all(np.isfinite(margins))
        heldout_mask = df["target_id"].to_numpy() == heldout
        assert not np.any(heldout_mask[hi])
        assert not np.any(heldout_mask[lo])


def test_evaluate_overath_traces_computes_gain_and_ipw(tmp_path: Path) -> None:
    df = _synthetic_overath_df()
    n = len(df)
    L = 10
    base_lp = np.full((n, L), -1.5, dtype=np.float64)
    align_lp = np.full((n, L), -1.5, dtype=np.float64)
    # Increase aligned log-probs for binders cleanly while keeping <= 0
    is_pos = df["binder"].to_numpy(dtype=bool)
    align_lp[is_pos] = -0.8
    align_lp[~is_pos] = -1.6

    lengths = np.full(n, L, dtype=np.int64)
    rows = np.asarray(df["binder_id"].astype(str).tolist(), dtype=str)
    folds = np.asarray(df["target_id"].astype(str).tolist(), dtype=str)

    base_sha = "a" * 64
    align_sha = "b" * 64
    base_path = tmp_path / "base.npz"
    align_path = tmp_path / "align.npz"
    np.savez(
        base_path,
        log_probs=base_lp,
        lengths=lengths,
        rows=rows,
        fold_ids=folds,
        metadata_json=np.array(
            json.dumps(
                {
                    "object": "fixed_backbone_observed_residue_conditional_log_probability",
                    "checkpoint_sha256": base_sha,
                }
            )
        ),
    )
    np.savez(
        align_path,
        log_probs=align_lp,
        lengths=lengths,
        rows=rows,
        fold_ids=folds,
        metadata_json=np.array(
            json.dumps(
                {
                    "object": "fixed_backbone_observed_residue_conditional_log_probability",
                    "checkpoint_sha256": align_sha,
                }
            )
        ),
    )

    bt = load_trace_contract(base_path, base_sha)
    at = load_trace_contract(align_path, align_sha)
    res = evaluate_overath_traces(df, bt, at)
    assert res["n_evaluated_complexes"] == n
    assert res["n_targets"] == 3
    assert res["base_mpnn_pairwise_winrate"] == 0.5
    assert res["aligned_lora_pairwise_winrate"] == 1.0
    assert res["solublempnn_lora_decoy_winrate_gain_min"] == 0.5
    assert res["clipped_hajek_ipw_ess_min"] > 5.0


def test_gate1b_runner_fails_closed_when_missing_prereqs(tmp_path: Path) -> None:
    out = tmp_path / "blocked.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.topo_expr_rc.scripts.run_gate1b_real_solublempnn_v35",
            "--mode",
            "golden",
            "--out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "BLOCKED"
