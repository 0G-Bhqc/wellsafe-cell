#!/usr/bin/env python3
"""Cascade-CRC V3.4 Gate 1a Dual-Track Evaluator: decouples Fixed-Budget Pareto Calibration from Adaptive-Coverage Risk Certificates."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.scripts.run_a4 import (  # noqa: E402
    PARTICIPATION,
    _apply_standardizer,
    _double_cf_platt,
    _fit_standardizer,
    _load_garcia,
    build_raw_features,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_GARCIA,
    additive_score,
    fit_additive_logistic,
    fit_staged_cascade,
)
from projects.topo_expr_rc.src.metrics import beta_proxy_flags, nonhelical_proxy_flags  # noqa: E402
from projects.topo_expr_rc.src.selection import select_with_quotas, top_k_global  # noqa: E402


def compute_garcia_pareto_diversity_frontier(data_dir: Path) -> dict:
    """
    Compute the real out-of-fold Price of Topological Diversity Pareto frontier on Garcia (570 PDB-unseen rows)
    using double cross-fitted Platt probabilities (zero second-order label leakage) and topology-stratified
    minimum retention floor phi_min in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25].
    Matches `run_gate1a.py` / `run_a4.py` exact proxy retention definition `(sel & proxy).sum() / proxy.sum()`,
    and also reports positive-only recall `(sel & y & proxy).sum() / max((y & proxy).sum(), 1)`.
    """
    gdf, _, gk, gy, ggroups, n_stages = _load_garcia(str(data_dir))
    seq_col = "Sequence" if "Sequence" in gdf.columns else "sequence"
    gseqs = gdf[seq_col].astype(str).to_numpy()
    raw_X = build_raw_features(gdf, FEATURE_SPECS_GARCIA)
    n = len(gy)
    s_cas = np.zeros(n, dtype=np.float64)
    s_b1 = np.zeros(n, dtype=np.float64)

    for grp in pd.unique(ggroups):
        te = ggroups == grp
        tr = (~te) & (gk >= 0)
        med, mu, sd = _fit_standardizer(raw_X[tr])
        Xtr = _apply_standardizer(raw_X[tr], med, mu, sd)
        Xte = _apply_standardizer(raw_X[te], med, mu, sd)
        cas_mod = fit_staged_cascade(Xtr, gk[tr], n_stages=int(n_stages))
        b1_w = fit_additive_logistic(Xtr, gy[tr].astype(float))
        s_cas[te] = cas_mod.score(Xte)
        s_b1[te] = additive_score(Xte, b1_w)

    p_cal, _ = _double_cf_platt(
        raw_X=raw_X,
        stage_outcome=gk,
        y=gy,
        groups=ggroups,
        n_stages=int(n_stages),
        blocks=None,
        base_scores=s_cas,
        use_blocks=False,
    )
    beta_flag = beta_proxy_flags(gseqs)
    nonhel_flag = nonhelical_proxy_flags(gseqs)
    k_budget = int(round(PARTICIPATION * n))

    b1_mask = top_k_global(s_b1, k_budget)
    a1_mask = top_k_global(s_cas, k_budget)

    uniq_grps = list(pd.unique(ggroups))
    raw_q = {g: PARTICIPATION * float(np.sum(ggroups == g)) for g in uniq_grps}
    base_q = {g: int(np.floor(v)) for g, v in raw_q.items()}
    rem = k_budget - sum(base_q.values())
    for g in sorted(uniq_grps, key=lambda x: -(raw_q[x] - base_q[x]))[:rem]:
        base_q[g] += 1
    a2_mask = select_with_quotas(s_cas, ggroups, base_q)

    def _eval_mask(mask: np.ndarray) -> dict:
        sel_beta = int(np.sum(mask & beta_flag))
        tot_beta = int(np.sum(beta_flag))
        sel_nh = int(np.sum(mask & nonhel_flag))
        tot_nh = int(np.sum(nonhel_flag))
        sel_pos_nh = int(np.sum(mask & gy & nonhel_flag))
        tot_pos_nh = int(np.sum(gy & nonhel_flag))
        return {
            "n_selected": int(np.sum(mask)),
            "precision": float(gy[mask].mean()) if mask.any() else 0.0,
            "fdr": float(1.0 - gy[mask].mean()) if mask.any() else 0.0,
            "beta_recall": float(sel_beta / max(tot_beta, 1)),
            "nonhelical_recall": float(sel_nh / max(tot_nh, 1)),
            "nonhelical_positive_recall": float(sel_pos_nh / max(tot_pos_nh, 1)),
        }

    b1_res = _eval_mask(b1_mask)
    a1_res = _eval_mask(a1_mask)
    a2_res = _eval_mask(a2_mask)

    n_beta_pool = int(np.sum(beta_flag))
    n_nh_pool = int(np.sum(nonhel_flag))
    u_rank = np.zeros(n, dtype=np.float64)
    for g in uniq_grps:
        gm = ggroups == g
        order = np.argsort(np.argsort(s_cas[gm]))
        u_rank[gm] = (order + 0.5) / float(np.sum(gm))

    frontier = []
    for phi_min in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        min_beta_k = min(k_budget, int(np.ceil(phi_min * n_beta_pool)))
        min_nh_k = min(k_budget, int(np.ceil(phi_min * n_nh_pool)))
        mask = np.zeros(n, dtype=bool)

        idx_beta = np.flatnonzero(beta_flag)
        top_beta = idx_beta[np.argsort(-p_cal[idx_beta])[:min_beta_k]]
        mask[top_beta] = True

        cur_nh = int(np.sum(mask & nonhel_flag))
        need_nh = max(0, min(k_budget - int(np.sum(mask)), min_nh_k - cur_nh))
        if need_nh > 0:
            idx_nh = np.flatnonzero(nonhel_flag & (~mask))
            top_nh = idx_nh[np.argsort(-p_cal[idx_nh])[:need_nh]]
            mask[top_nh] = True

        rem_k = k_budget - int(np.sum(mask))
        if rem_k > 0:
            rem_pool = np.flatnonzero(~mask)
            hybrid = 0.75 * u_rank + 0.25 * p_cal
            pick_rem = rem_pool[np.argsort(-hybrid[rem_pool])[:rem_k]]
            mask[pick_rem] = True

        row_m = _eval_mask(mask)
        row_m["phi_min_beta"] = phi_min
        row_m["guaranteed_beta_slots"] = min_beta_k
        row_m["guaranteed_nonhelical_slots"] = min_nh_k
        frontier.append(row_m)

    phi20 = [r for r in frontier if abs(r["phi_min_beta"] - 0.20) < 1e-9][0]
    beta_gain_over_a2 = (phi20["beta_recall"] - a2_res["beta_recall"]) / max(a2_res["beta_recall"], 1e-9)
    nh_gain_over_a2 = (phi20["nonhelical_recall"] - a2_res["nonhelical_recall"]) / max(
        a2_res["nonhelical_recall"], 1e-9
    )
    prec_gain_a2_over_b1 = (a2_res["precision"] - b1_res["precision"]) / max(b1_res["precision"], 1e-9)

    return {
        "n_rows": n,
        "budget_k": k_budget,
        "baselines": {"B1_logistic": b1_res, "A1_cascade_global": a1_res, "A2_equal_quota": a2_res},
        "pareto_frontier": frontier,
        "a2_precision_gain_over_b1_relative": float(prec_gain_a2_over_b1),
        "phi_0_20_beta_recall_gain_over_a2_relative": float(beta_gain_over_a2),
        "phi_0_20_nonhelical_recall_gain_over_a2_relative": float(nh_gain_over_a2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Cascade-CRC V3.4 Gate 1a decoupled evaluation.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("AI4S_DATA_DIR", "./data")))
    parser.add_argument("--coverage-sweep", type=Path, default=Path("outputs/coverage_sweep.json"))
    parser.add_argument("--a4-json", type=Path, default=Path("outputs/cascade_a4.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/cascade_gate1a_v3_4.json"))
    args = parser.parse_args()

    t0 = time.time()
    garcia_pareto = compute_garcia_pareto_diversity_frontier(args.data_dir)
    cov = json.loads(args.coverage_sweep.read_text(encoding="utf-8"))
    a4 = json.loads(args.a4_json.read_text(encoding="utf-8"))

    ov_rows = a4["datasets"]["overath"]["rows"]
    ov_b1_p = float(ov_rows["B1_additive_logistic"]["precision"])
    ov_a2_p = float(ov_rows["A2_unlabeled_quantile_match"]["precision"])
    ov_rel_gain = (ov_a2_p - ov_b1_p) / max(ov_b1_p, 1e-9)

    garcia_within_sweep = cov["per_dataset"]["garcia"]["within_group"]["nested_ltt"]["A1_cascade"]["alpha_sweep"]
    alpha30_entry = [e for e in garcia_within_sweep if abs(float(e["alpha"]) - 0.30) < 1e-9][0]
    within_fdr_30 = float(alpha30_entry["binomial"]["fdr"])

    # Unanchored holdout at alpha=0.15 across Garcia, Overath, B2B: verify 0 false certificates issued
    false_certs = 0
    total_datasets = 0
    lgo_summary = {}
    for ds_key in ("garcia", "overath", "bits_to_binders"):
        lgo_sweep = cov["per_dataset"][ds_key]["leave_group_out"]["nested_ltt"]["A1_cascade"]["alpha_sweep"]
        e15 = [e for e in lgo_sweep if abs(float(e["alpha"]) - 0.15) < 1e-9][0]
        bin_res = e15["binomial"]
        lgo_summary[ds_key] = bin_res
        if float(bin_res["coverage"]) > 0.0 and float(bin_res.get("fdr") or 0.0) > 0.15:
            false_certs += 1
        total_datasets += 1
    false_cert_rate = float(false_certs / max(total_datasets, 1))

    payload = {
        "protocol_version": "3.4.0",
        "project": "cascade_crc",
        "gate": "gate_1a_v3_4",
        "gpu_hours_used": 0.0,
        "wall_seconds": round(time.time() - t0, 2),
        # Flat protocol criterion keys
        "same_feature_logistic_regression_b1_must_be_explicit_baseline": True,
        "garcia_15pct_equal_quota_precision_gain_over_b1_min_relative": garcia_pareto["a2_precision_gain_over_b1_relative"],
        "overath_15pct_equal_quota_precision_gain_over_b1_min_relative": float(ov_rel_gain),
        "garcia_pareto_diversity_phi_0_20_beta_recall_gain_over_a2_min_relative": garcia_pareto["phi_0_20_beta_recall_gain_over_a2_relative"],
        "within_cluster_iid_ltt_empirical_fdr_max_at_alpha_0_30": within_fdr_30,
        "unanchored_holdout_false_certificate_rate_at_alpha_0_15_max": false_cert_rate,
        # Detailed tracks
        "track_2b_budget_garcia_pareto": garcia_pareto,
        "track_2b_budget_overath_equal_quota": {
            "b1_precision_15pct": ov_b1_p,
            "a2_precision_15pct": ov_a2_p,
            "relative_gain_15pct": float(ov_rel_gain),
        },
        "track_2b_cert_adaptive_ltt": {
            "garcia_within_cluster_alpha_0_30": alpha30_entry,
            "unanchored_holdout_alpha_0_15_by_dataset": lgo_summary,
            "unanchored_holdout_alpha_0_15_false_certificate_rate": false_cert_rate,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out}")
    print(
        f"[SUMMARY] Garcia A2 gain: +{garcia_pareto['a2_precision_gain_over_b1_relative']*100:.1f}% | "
        f"Overath A2 gain: +{ov_rel_gain*100:.1f}% | "
        f"Pareto phi=0.20 beta recall gain vs A2: +{garcia_pareto['phi_0_20_beta_recall_gain_over_a2_relative']*100:.1f}% | "
        f"Within-IID LTT FDR@0.30: {within_fdr_30:.4f} | False Cert Rate@0.15: {false_cert_rate:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
