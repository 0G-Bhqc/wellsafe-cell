#!/usr/bin/env python3
"""Cascade-CRC WP2-3 Turnkey 5-GPUh Stop-Loss Runner (`gate_1b_v3_4_gpu_smoke`).

    The historical ``--smoke-cpu`` mode is the only supported path. It is a
    sequence-composition/statistical proxy on real Garcia rows, not an MPNN
    decoder or likelihood. Its training-only reward pairs, ranking and Hajek
    operators are diagnostic. A checkpoint without a verified official adapter
    is explicitly BLOCKED; use ``run_gate1b_real_solublempnn_v35`` for the real
    model contract. No surrogate number is submission clearance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.scripts.run_a4 import (  # noqa: E402
    _apply_standardizer,
    _fit_standardizer,
    _load_garcia,
    build_raw_features,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_GARCIA,
    fit_staged_cascade,
)
from projects.regulon_rank_cp.src.model_prerequisites import blocked_payload  # noqa: E402
from projects.topo_expr_rc.src.operators import (  # noqa: E402
    clipped_hajek_ipw,
    length_normalized_pairwise_win_rate,
)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


def _aa_composition_features(sequences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """20-D amino-acid composition + length vector (strictly sequence-derived, 0 label info)."""
    n = len(sequences)
    comp = np.zeros((n, len(AA_ORDER)), dtype=np.float64)
    lengths = np.ones(n, dtype=np.int64)
    idx_map = {aa: j for j, aa in enumerate(AA_ORDER)}
    for i, s in enumerate(sequences):
        seq = str(s).strip().upper()
        L = max(len(seq), 1)
        lengths[i] = L
        for ch in seq:
            j = idx_map.get(ch)
            if j is not None:
                comp[i, j] += 1.0 / L
    return comp, lengths


def _fit_rank8_dpo_lora_surrogate(
    seq_feat: np.ndarray,
    struct_feat: np.ndarray,
    base_per_res_ll: np.ndarray,
    cascade_reward: np.ndarray,
    groups: np.ndarray,
    rank: int = 8,
    beta_dpo: float = 0.25,
    l2_reg: float = 1e-2,
    seed: int = 42,
) -> np.ndarray:
    """
    Fit a low-rank (rank=8) bilinear LoRA adapter delta_ll(s, x) = (seq_feat @ A) . (struct_feat @ B) / sqrt(r)
    using strictly unlabeled cascade-reward preference pairs (x_hi vs x_lo within each training cluster,
    weighted by tanh(S_cas(x_hi) - S_cas(x_lo))). Zero experimental success labels `y` are used in fitting!
    """
    rng = np.random.default_rng(seed)
    d_seq = seq_feat.shape[1]
    d_str = struct_feat.shape[1]

    pair_i, pair_j, pair_w = [], [], []
    for g in pd.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 6:
            continue
        order = idx[np.argsort(-cascade_reward[idx])]
        m = min(12, len(order) // 3)
        if m < 2:
            continue
        top_idx = order[:m]
        bot_idx = order[-m:]
        for hi in top_idx:
            for lo in bot_idx:
                gap = float(cascade_reward[hi] - cascade_reward[lo])
                if gap > 0.15:
                    pair_i.append(hi)
                    pair_j.append(lo)
                    pair_w.append(float(np.tanh(gap)))

    if not pair_i:
        return np.zeros((d_seq, d_str), dtype=np.float64)

    pi = np.asarray(pair_i, dtype=np.int64)
    pj = np.asarray(pair_j, dtype=np.int64)
    pw = np.asarray(pair_w, dtype=np.float64)
    base_diff = base_per_res_ll[pi] - base_per_res_ll[pj]

    # Parameterize W = A @ B^T with A in R^{d_seq x rank} initialized small random, B in R^{d_str x rank} initialized 0
    a0 = rng.normal(0.0, 0.15, size=(d_seq, rank))
    b0 = np.zeros((d_str, rank), dtype=np.float64)
    theta0 = np.concatenate([a0.ravel(), b0.ravel()])
    scale = 1.0 / np.sqrt(float(rank))

    def _unpack(theta: np.ndarray) -> np.ndarray:
        a_mat = theta[: d_seq * rank].reshape(d_seq, rank)
        b_mat = theta[d_seq * rank :].reshape(d_str, rank)
        return (a_mat @ b_mat.T) * scale

    def _loss(theta: np.ndarray) -> float:
        w_mat = _unpack(theta)
        delta_all = np.sum((seq_feat @ w_mat) * struct_feat, axis=1)
        margin = beta_dpo * (base_diff + delta_all[pi] - delta_all[pj])
        # Logistic DPO loss: -E[w * log sigma(margin)] + L2 KL trust-region penalty
        dpo_nll = float(np.mean(pw * np.logaddexp(0.0, -np.clip(margin, -30.0, 30.0))))
        kl_pen = l2_reg * float(np.mean(delta_all**2)) + 1e-3 * float(np.sum(theta**2))
        return dpo_nll + kl_pen

    res = minimize(_loss, theta0, method="L-BFGS-B", options={"maxiter": 120})
    return _unpack(res.x)


def run_cpu_lora_smoke_on_garcia(data_dir: Path, seed: int = 42) -> dict:
    """Fold-disjoint rank-8 LoRA DPO smoke audit on real Garcia (570 PDB-unseen rows)."""
    gdf, _, gk, gy, ggroups, n_stages = _load_garcia(str(data_dir))
    seq_col = "Sequence" if "Sequence" in gdf.columns else "sequence"
    seqs = gdf[seq_col].astype(str).to_numpy()
    seq_feat, lengths = _aa_composition_features(seqs)
    raw_X = build_raw_features(gdf, FEATURE_SPECS_GARCIA)

    # Base per-residue log-likelihood from logged MPNN negative log-likelihood
    mpnn_nll = pd.to_numeric(gdf["MPNN Score"], errors="coerce").fillna(gdf["MPNN Score"].median()).to_numpy()
    base_ll_per_res = -mpnn_nll.astype(np.float64)
    plddt = pd.to_numeric(gdf["AlphaFold2 pLDDT 3 recycles"], errors="coerce").fillna(0.0).to_numpy()

    n = len(gy)
    aligned_ll_per_res = np.zeros(n, dtype=np.float64)
    oof_cascade = np.zeros(n, dtype=np.float64)

    for grp in pd.unique(ggroups):
        te = ggroups == grp
        tr = (~te) & (gk >= 0)
        med, mu, sd = _fit_standardizer(raw_X[tr])
        Xtr = _apply_standardizer(raw_X[tr], med, mu, sd)
        Xte = _apply_standardizer(raw_X[te], med, mu, sd)

        cas_mod = fit_staged_cascade(Xtr, gk[tr], n_stages=int(n_stages))
        s_cas_tr = cas_mod.score(Xtr)
        oof_cascade[te] = cas_mod.score(Xte)

        # Fit rank-8 LoRA adapter strictly on training clusters using cascade rewards only
        w_lora = _fit_rank8_dpo_lora_surrogate(
            seq_feat=seq_feat[tr],
            struct_feat=Xtr,
            base_per_res_ll=base_ll_per_res[tr],
            cascade_reward=s_cas_tr,
            groups=ggroups[tr],
            rank=8,
            seed=seed,
        )
        delta_te = np.sum((seq_feat[te] @ w_lora) * Xte, axis=1)
        aligned_ll_per_res[te] = base_ll_per_res[te] + delta_te

    # Evaluate intra-cluster pairwise win rate on positives vs high-pLDDT decoys (top 50% pLDDT negatives in cluster)
    win_base_weighted, win_align_weighted, total_pairs = 0.0, 0.0, 0
    per_cluster = {}
    for grp in pd.unique(ggroups):
        gm = ggroups == grp
        pos_idx = np.flatnonzero(gm & gy)
        neg_pool = np.flatnonzero(gm & (~gy))
        if len(pos_idx) == 0 or len(neg_pool) == 0:
            continue
        plddt_cut = float(np.median(plddt[neg_pool]))
        decoy_idx = neg_pool[plddt[neg_pool] >= plddt_cut]
        if len(decoy_idx) == 0:
            decoy_idx = neg_pool

        # Convert per-residue LL back to total sequence LL so `length_normalized_pairwise_win_rate` divides by L
        pos_tot_base = base_ll_per_res[pos_idx] * lengths[pos_idx]
        dec_tot_base = base_ll_per_res[decoy_idx] * lengths[decoy_idx]
        pos_tot_align = aligned_ll_per_res[pos_idx] * lengths[pos_idx]
        dec_tot_align = aligned_ll_per_res[decoy_idx] * lengths[decoy_idx]

        wb = length_normalized_pairwise_win_rate(
            pos_tot_base, lengths[pos_idx], dec_tot_base, lengths[decoy_idx]
        )
        wa = length_normalized_pairwise_win_rate(
            pos_tot_align, lengths[pos_idx], dec_tot_align, lengths[decoy_idx]
        )
        n_pairs = int(len(pos_idx) * len(decoy_idx))
        win_base_weighted += wb * n_pairs
        win_align_weighted += wa * n_pairs
        total_pairs += n_pairs
        per_cluster[str(grp)] = {
            "n_pos": int(len(pos_idx)),
            "n_high_plddt_decoys": int(len(decoy_idx)),
            "n_pairs": n_pairs,
            "winrate_base": wb,
            "winrate_aligned": wa,
            "winrate_gain_abs": wa - wb,
        }

    base_wr = float(win_base_weighted / max(total_pairs, 1))
    align_wr = float(win_align_weighted / max(total_pairs, 1))
    abs_gain = align_wr - base_wr
    rel_gain = abs_gain / max(base_wr, 1e-9)

    # Clipped Hajek IPW counterfactual policy value audit with ESS
    log_ratios = aligned_ll_per_res - base_ll_per_res
    raw_weights = np.exp(np.clip(log_ratios - np.max(log_ratios), -10.0, 10.0))
    ipw_val, ipw_ess = clipped_hajek_ipw(gy.astype(np.float64), raw_weights, max_weight=10.0)

    return {
        "protocol_version": "3.4.0",
        "project": "cascade_crc",
        "gate": "gate_1b_v3_4_gpu_smoke",
        "mode": "cpu_lora_surrogate_smoke",
        "protocol_object_measured": False,
        "lora_rank": 8,
        "gpu_hours_used": 0.0,
        "max_gpu_hours_cap": 5.0,
        "n_total_intra_cluster_pairs": total_pairs,
        "base_mpnn_pairwise_winrate": base_wr,
        "aligned_lora_pairwise_winrate": align_wr,
        "solublempnn_lora_decoy_winrate_gain_min": float(abs_gain),
        "pairwise_winrate_relative_gain": float(rel_gain),
        "clipped_hajek_ipw_expected_precision": float(ipw_val),
        "clipped_hajek_ipw_ess": float(ipw_ess),
        "per_cluster": per_cluster,
        "honest_disclosure": (
            "CPU smoke surrogate verifying rank-8 fold-disjoint DPO loop & length-normalized pairwise "
            "win-rate / Hajek IPW operators. Run on SCNet with --mpnn-ckpt to measure true SolubleMPNN weights."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cascade-CRC WP2-3 5-GPUh SolubleMPNN LoRA stop-loss runner.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("AI4S_DATA_DIR", "./data")))
    parser.add_argument("--mpnn-ckpt", type=Path, default=Path(os.environ.get("SOLUBLEMPNN_CKPT", "")))
    parser.add_argument("--max-gpu-hours", type=float, default=5.0, help="Hard SCNet stop-loss budget cap (GPUh).")
    parser.add_argument("--smoke-cpu", action="store_true", help="Run deterministic CPU LoRA surrogate verification.")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("AI4S_SEED", "42")))
    parser.add_argument("--out", type=Path, default=Path("outputs/cascade_gate1b_lora_smoke.json"))
    args = parser.parse_args()

    t0 = time.time()
    if not args.smoke_cpu:
        payload = blocked_payload("cascade_crc", "gate_1b_real_solublempnn_v3_5", [
            "official SolubleMPNN decoder adapter", "real PDB backbone manifest",
            "explicit base and aligned checkpoints", "fold-disjoint real evaluation traces",
        ], "legacy_entry_blocked_no_silent_proxy_fallback")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[BLOCKED] {args.out}")
        return 2
    payload = run_cpu_lora_smoke_on_garcia(args.data_dir, seed=args.seed)
    payload["evidence_tier"] = "cpu_surrogate"
    payload["submission_clearance_eligible"] = False
    payload["honest_disclosure"] = "Historical CPU proxy only; run_gate1b_real_solublempnn_v35 owns real-model clearance."
    payload["wall_seconds"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] historical surrogate diagnostic: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
