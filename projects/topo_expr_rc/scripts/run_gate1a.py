#!/usr/bin/env python3
"""Cascade-CRC WP2-2 / Gate 1a: seven-row ablation on public static tables.

Rows (Table 3 of docs/05):

* B0  raw single verifier (AF2 pLDDT for Garcia, Boltz LIS for Bits to Binders)
* B1  same-feature additive logistic regression (mandatory fair baseline)
* B2  worst-case rank aggregation over the fitted stage logits
* A1  serial log-cascade + global equal-coverage
* A2  serial log-cascade + unlabeled per-group quantile matching
* A3  serial log-cascade + per-group Platt calibration (HG-CRC-style fallback)
* Full serial log-cascade + per-group calibration + retention-constrained KKT
      quotas + fixed-sequence LTT risk control

Precision/AP rows are leave-one-group-out out-of-fold.  The risk-control row is
a nested leave-one-group-out LTT: calibration on all other groups, evaluation
on the held-out group.  The external binding anchor (599 rows) is loaded and
reported but is *not* used to claim epsilon_n = 0: its sequence-identity
disjointness from Overath has not been verified (docs/09 section 6.3).

Run from the repo root::

    python projects/topo_expr_rc/scripts/run_gate1a.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.src.calibration import (  # noqa: E402
    apply_group_platt,
    apply_platt,
    estimate_quantile_precision_curves,
    fit_anchor_group_platt,
    fit_group_platt,
    fit_platt,
    group_quantile_quotas,
    load_external_binder_anchor,
    quotas_from_fractions,
    solve_kkt_quotas,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_B2B,
    FEATURE_SPECS_GARCIA,
    additive_score,
    build_features,
    fit_additive_logistic,
    fit_staged_cascade,
    worst_rank_score,
)
from projects.topo_expr_rc.src.ingest import (  # noqa: E402
    bits_to_binders_stage_outcome,
    garcia_stage_outcome,
    load_bits_to_binders,
    load_garcia,
)
from projects.topo_expr_rc.src.metrics import (  # noqa: E402
    average_precision,
    beta_proxy_flags,
    group_fdr_table,
    high_plddt_ke_mask,
    ke_basic_fraction,
    nonhelical_proxy_flags,
    precision,
    recall,
    relative_gain,
    selective_fdr,
)
from projects.topo_expr_rc.src.selection import (  # noqa: E402
    cluster_icc_upper,
    ltt_select,
    ltt_threshold,
    quotas_from_global,
    select_with_quotas,
    top_k_global,
)

PARTICIPATION = 0.15
PHI_MIN = 0.05
ALPHA = 0.15
DELTA = 0.10


def _sanitize(obj):
    """Replace NaN/Inf by None so json.dumps stays valid."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    return obj


def _oof_scores(X, stage_outcome, y, groups, n_stages):
    """Leave-one-group-out staged cascade and additive-logistic scores."""
    n = len(y)
    casc = np.full(n, np.nan)
    logit = np.full(n, np.nan)
    stage_logits = np.full((n, n_stages), np.nan)
    for group in pd.unique(groups):
        te = groups == group
        tr = (~te) & (stage_outcome >= 0)
        if tr.sum() < 30 or len(np.unique(y[tr])) < 2:
            tr = stage_outcome >= 0
        model = fit_staged_cascade(X[tr], stage_outcome[tr], n_stages)
        stage_logits[te] = model.stage_logits(X[te])
        casc[te] = model.score(X[te])
        w = fit_additive_logistic(X[tr], y[tr].astype(float))
        logit[te] = additive_score(X[te], w)
    return casc, logit, stage_logits


def _leave_group_out_calibrated(scores, y, groups):
    """Platt map fitted on all *other* groups and applied to each group."""
    out = np.empty(len(scores), dtype=np.float64)
    global_params = fit_platt(scores, y)
    for group in pd.unique(groups):
        m = groups == group
        tr = ~m
        if tr.sum() >= 30 and len(np.unique(y[tr])) == 2:
            params = fit_platt(scores[tr], y[tr])
        else:
            params = global_params
        out[m] = apply_platt(scores[m], params)
    return out


def _row_metrics(scores, mask, y, groups, sequences, plddt, beta, nonhel):
    labels = np.asarray(y, dtype=bool)
    selected = int(np.asarray(mask, dtype=bool).sum())
    beta_mask = np.asarray(beta, dtype=bool)
    nonhel_mask = np.asarray(nonhel, dtype=bool)
    sel = np.asarray(mask, dtype=bool)
    beta_recall = float((sel & beta_mask).sum() / beta_mask.sum()) if beta_mask.sum() else None
    nonhel_recall = (
        float((sel & nonhel_mask).sum() / nonhel_mask.sum()) if nonhel_mask.sum() else None
    )
    ke_mask = high_plddt_ke_mask(plddt, sequences)
    return {
        "selected": selected,
        "precision": precision(labels, sel),
        "average_precision": average_precision(labels, scores),
        "recall": recall(labels, sel),
        "selective_fdr": selective_fdr(labels, sel),
        "beta_proxy_recall": beta_recall,
        "nonhelical_proxy_recall": nonhel_recall,
        "beta_proxy_n": int(beta_mask.sum()),
        "nonhelical_proxy_n": int(nonhel_mask.sum()),
        "high_plddt_ke_selected_fraction": (
            float(ke_mask[sel].mean()) if selected else 0.0
        ),
        "high_plddt_ke_background_fraction": float(ke_mask.mean()),
        "group_fdr": group_fdr_table(labels, sel, groups, alpha=ALPHA),
    }


def _risk_control(scores, y, groups, n_boot=200):
    """Nested leave-one-group-out fixed-sequence LTT."""
    labels = np.asarray(y, dtype=bool)
    folds = []
    for group in pd.unique(groups):
        test = groups == group
        cal = ~test
        if cal.sum() < 50 or labels[cal].sum() < 3 or (~labels[cal]).sum() < 3:
            continue
        prov = ltt_threshold(scores[cal], labels[cal], alpha=ALPHA, delta=DELTA, n_grid=30)
        rho = 0.0
        if prov["threshold"] is not None:
            rho = cluster_icc_upper(
                scores[cal],
                labels[cal],
                groups[cal],
                prov["threshold"],
                n_boot=n_boot,
            )
        res = ltt_threshold(
            scores[cal],
            labels[cal],
            alpha=ALPHA,
            delta=DELTA,
            cluster_ids=groups[cal],
            rho_icc=rho,
        )
        # Diagnostic only: the exact binomial test ignores clustering and is
        # valid only under A6-SU, which docs/09 §3.4 shows does not hold on
        # Garcia.  Reported to separate "no power" from "no rejection".
        res_binom = ltt_threshold(
            scores[cal], labels[cal], alpha=ALPHA, delta=DELTA
        )
        mask = ltt_select(scores[test], res["threshold"])
        n_sel = int(mask.sum())
        mask_b = ltt_select(scores[test], res_binom["threshold"])
        folds.append(
            {
                "held_out_group": str(group),
                "n_test": int(test.sum()),
                "n_cal": int(cal.sum()),
                "rho_icc_upper": float(rho),
                "mode": res["mode"],
                "threshold": res["threshold"],
                "m_min": res["m_min"],
                "max_selected": res["max_selected"],
                "n_selected": n_sel,
                "coverage": float(n_sel / max(1, int(test.sum()))),
                "selective_fdr": selective_fdr(labels[test], mask),
                "binomial_threshold": res_binom["threshold"],
                "binomial_n_selected": int(mask_b.sum()),
                "binomial_selective_fdr": selective_fdr(labels[test], mask_b),
            }
        )
    evaluated = [f for f in folds if f["n_selected"] >= 5]
    violations = [f for f in evaluated if f["selective_fdr"] > DELTA]
    evaluated_b = [f for f in folds if f["binomial_n_selected"] >= 5]
    violations_b = [f for f in evaluated_b if f["binomial_selective_fdr"] > DELTA]
    coverage = float(np.mean([f["coverage"] for f in folds])) if folds else 0.0
    return {
        "alpha": ALPHA,
        "delta": DELTA,
        "n_folds": len(folds),
        "n_evaluated": len(evaluated),
        "n_violations": len(violations),
        "violation_rate": (len(violations) / len(evaluated)) if evaluated else None,
        "mean_coverage": coverage,
        "status": "ok" if evaluated else "not_evaluable_zero_coverage",
        "binomial_mode": {
            "n_evaluated": len(evaluated_b),
            "n_violations": len(violations_b),
            "violation_rate": (
                len(violations_b) / len(evaluated_b) if evaluated_b else None
            ),
            "note": "A6-SU-dependent diagnostic; not the Gate 1 headline.",
        },
        "folds": folds,
    }


def _ablation(dataset: str, X, stage_outcome, y, groups, n_stages, sequences, plddt):
    casc, logit, stage_logits = _oof_scores(X, stage_outcome, y, groups, n_stages)
    b0 = X[:, 0].copy()
    b2 = worst_rank_score(stage_logits)
    calibrated = _leave_group_out_calibrated(casc, y, groups)

    beta = beta_proxy_flags(sequences)
    nonhel = nonhelical_proxy_flags(sequences)

    n = len(y)
    k = int(round(PARTICIPATION * n))
    a2_quotas = group_quantile_quotas(casc, groups, PARTICIPATION)
    scores = {
        "B0_raw_single_verifier": b0,
        "B1_additive_logistic": logit,
        "B2_worst_rank": b2,
        "A1_log_cascade_global_eq": casc,
        "A2_unlabeled_quantile_match": casc,
        "A3_cascade_group_platt": calibrated,
    }
    masks = {name: top_k_global(score, k) for name, score in scores.items()}
    masks["A2_unlabeled_quantile_match"] = select_with_quotas(casc, groups, a2_quotas)

    # Full: calibrated score + KKT quota with a 5% per-group floor.
    #
    # NOTE (honesty flag): the KKT curves below are estimated on *all* rows,
    # including the rows the quota is later applied to.  The Full row is
    # therefore an oracle ablation, not a held-out deployment claim.  The
    # deployable topology-adaptive row is A2 (equal per-group quotas, no
    # labels); the Gate 1 headline is computed from A2.
    curves = estimate_quantile_precision_curves(casc, y.astype(float), groups, n_grid=101)
    priors = {
        name: float((groups == name).sum() / n) for name in pd.unique(groups)
    }
    fractions = solve_kkt_quotas(curves, priors, PARTICIPATION, phi_min=PHI_MIN)
    full_quotas = quotas_from_fractions(fractions, groups)
    masks["Full_cascade_kkt"] = select_with_quotas(calibrated, groups, full_quotas)
    scores["Full_cascade_kkt"] = calibrated

    rows = {}
    for name, score in scores.items():
        rows[name] = _row_metrics(
            score, masks[name], y, groups, sequences, plddt, beta, nonhel
        )
        rows[name]["uses_eval_labels_for_quota_allocation"] = name == "Full_cascade_kkt"
        rows[name]["kkt_quotas"] = (
            {str(g): int(q) for g, q in full_quotas.items()} if name == "Full_cascade_kkt" else None
        )
        rows[name]["group_quantile_quotas"] = (
            {str(g): int(q) for g, q in a2_quotas.items()}
            if name == "A2_unlabeled_quantile_match"
            else None
        )

    risk = _risk_control(casc, y, groups)
    return {
        "dataset": dataset,
        "n_rows": int(n),
        "n_groups": int(len(pd.unique(groups))),
        "n_positive": int(np.asarray(y, dtype=bool).sum()),
        "participation": PARTICIPATION,
        "selected_total": int(masks["A1_log_cascade_global_eq"].sum()),
        "rows": rows,
        "risk_control": risk,
    }


def _load_garcia(data_dir):
    df = load_garcia(data_dir)
    X, _ = build_features(df, FEATURE_SPECS_GARCIA)
    k = garcia_stage_outcome(df)
    y = df["Experimental Success"].astype(bool).to_numpy()
    groups = df["article"].to_numpy()
    return df, X, k, y, groups, 4


def _load_b2b(data_dir, extra_columns: tuple[str, ...] = ()):
    metric_cols = ["global_id", "team", "sequence"] + [c for c, _ in FEATURE_SPECS_B2B]
    metric_cols = list(dict.fromkeys(metric_cols + list(extra_columns)))
    df = load_bits_to_binders(data_dir, columns=metric_cols)
    X, _ = build_features(df, FEATURE_SPECS_B2B)
    k = bits_to_binders_stage_outcome(df)
    y = k == 3
    groups = df["team"].to_numpy()
    # Evaluate competitor teams only; the organiser rows are not a team entry.
    keep = ~df["is_organiser_team"].to_numpy()
    return (
        df.loc[keep].reset_index(drop=True),
        X[keep],
        k[keep],
        y[keep],
        groups[keep],
        2,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Cascade-CRC Gate 1a.")
    parser.add_argument("--data-dir", default=os.environ.get("AI4S_DATA_DIR", "./data"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_dir = Path(os.environ.get("AI4S_OUT_DIR", "./outputs"))
    out_path = Path(args.out) if args.out else out_dir / "cascade_gate1a.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = {}
    gdf, gX, gk, gy, gg, gM = _load_garcia(args.data_dir)
    datasets["garcia"] = _ablation(
        "garcia", gX, gk, gy, gg, gM, gdf["sequence"].to_numpy(), gdf["AlphaFold2 pLDDT 25 recycles"].to_numpy(float)
    )
    bdf, bX, bk, by, bg, bM = _load_b2b(args.data_dir)
    datasets["bits_to_binders"] = _ablation(
        "bits_to_binders", bX, bk, by, bg, bM, bdf["sequence"].to_numpy(), bdf["boltz_plddt_binder_none"].to_numpy(float)
    )

    # External anchor audit (loaded, reported, not used for epsilon_n = 0).
    anchor = load_external_binder_anchor(args.data_dir)
    anchor_model = fit_anchor_group_platt(anchor)
    anchor_report = {
        "source": "raw/mgnify/figures.zip::figures/fig6__rfdiffusion_binders_predictions.csv",
        "rows": int(len(anchor)),
        "positives": int(anchor["experiment"].sum()),
        "targets": {str(k): int(v) for k, v in anchor["target_norm"].value_counts().items()},
        "fitted_target_maps": sorted(
            k for k in anchor_model["params"].keys() if k != "__pooled__"
        ),
        "used_in_headline": False,
        "reason": "sequence-identity disjointness from Overath is not yet verified",
    }

    g = datasets["garcia"]["rows"]
    b = datasets["bits_to_binders"]["rows"]
    hold_g = g["A2_unlabeled_quantile_match"]
    hold_b = b["A2_unlabeled_quantile_match"]
    full_g = g["Full_cascade_kkt"]
    full_b = b["Full_cascade_kkt"]

    # Gate headline: deployable topology-adaptive row A2 (labels NOT used for
    # quotas).  Full_cascade_kkt is reported alongside as an oracle ablation.
    gain_b1_g = relative_gain(hold_g["precision"], g["B1_additive_logistic"]["precision"])
    gain_a1_g = relative_gain(hold_g["precision"], g["A1_log_cascade_global_eq"]["precision"])
    gain_b1_b = relative_gain(hold_b["precision"], b["B1_additive_logistic"]["precision"])
    gain_a1_b = relative_gain(hold_b["precision"], b["A1_log_cascade_global_eq"]["precision"])

    beta_gains = []
    nonhel_gains = []
    for rows in (g, b):
        beta_gains.append(
            relative_gain(
                rows["A2_unlabeled_quantile_match"]["beta_proxy_recall"],
                rows["A1_log_cascade_global_eq"]["beta_proxy_recall"],
            )
        )
        nonhel_gains.append(
            relative_gain(
                rows["A2_unlabeled_quantile_match"]["nonhelical_proxy_recall"],
                rows["A1_log_cascade_global_eq"]["nonhelical_proxy_recall"],
            )
        )
    beta_gains = [x for x in beta_gains if x is not None]
    nonhel_gains = [x for x in nonhel_gains if x is not None]
    beta_min = min(beta_gains) if beta_gains else None
    nonhel_min = min(nonhel_gains) if nonhel_gains else None

    rc_rates = [
        datasets[name]["risk_control"]["violation_rate"]
        for name in ("garcia", "bits_to_binders")
    ]
    rc_rates = [x for x in rc_rates if x is not None]
    fdr_rate = max(rc_rates) if rc_rates else None

    def _descriptive_violation(row):
        evaluated = [
            v for v in row["group_fdr"].values() if v["n_selected"] >= 5
        ]
        if not evaluated:
            return None
        return float(sum(bool(v["violation"]) for v in evaluated) / len(evaluated))

    desc_viol = {
        name: {
            "A2_unlabeled_quantile_match": _descriptive_violation(
                datasets[name]["rows"]["A2_unlabeled_quantile_match"]
            ),
            "Full_cascade_kkt": _descriptive_violation(
                datasets[name]["rows"]["Full_cascade_kkt"]
            ),
        }
        for name in ("garcia", "bits_to_binders")
    }

    metrics = {
        "gpu_hours_used": 0.0,
        "same_feature_logistic_regression_b1_must_be_explicit_baseline": True,
        "equal_coverage_15pct_precision_gain_over_b1_and_global_eq_min_relative": (
            min(x for x in [gain_b1_g, gain_a1_g] if x is not None)
            if gain_b1_g is not None and gain_a1_g is not None
            else None
        ),
        "beta_barrel_and_non_helical_recall_gain_over_global_eq_min_relative": (
            min(x for x in [beta_min, nonhel_min] if x is not None)
            if beta_min is not None or nonhel_min is not None
            else None
        ),
        "held_out_group_selective_fdr_violation_rate_max_at_delta_0_10": (
            None if fdr_rate is None else float(fdr_rate)
        ),
        "held_out_group_fdr_status": {
            name: datasets[name]["risk_control"]["status"]
            for name in ("garcia", "bits_to_binders")
        },
        "logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min": None,
        "pairwise_winrate_note": "Deferred to WP2-3 / gate_1b (offline SolubleMPNN / ESM3 likelihood audit).",
        "participation": PARTICIPATION,
        "phi_min": PHI_MIN,
        "alpha": ALPHA,
        "delta": DELTA,
        "per_dataset": datasets,
        "external_anchor": anchor_report,
        "headline_detail": {
            "headline_row": "A2_unlabeled_quantile_match (deployable; no eval labels in quotas)",
            "garcia_precision_gain_vs_b1": gain_b1_g,
            "garcia_precision_gain_vs_a1_global_eq": gain_a1_g,
            "b2b_precision_gain_vs_b1": gain_b1_b,
            "b2b_precision_gain_vs_a1_global_eq": gain_a1_b,
            "beta_proxy_gain_min": beta_min,
            "nonhelical_proxy_gain_min": nonhel_min,
            "oracle_full_precision_gain_garcia_vs_a1": relative_gain(
                full_g["precision"], g["A1_log_cascade_global_eq"]["precision"]
            ),
            "oracle_full_precision_gain_b2b_vs_a1": relative_gain(
                full_b["precision"], b["A1_log_cascade_global_eq"]["precision"]
            ),
            "oracle_full_beta_proxy_recall_garcia": full_g["beta_proxy_recall"],
            "oracle_full_nonhelical_proxy_recall_garcia": full_g["nonhelical_proxy_recall"],
            "oracle_full_note": (
                "Full_cascade_kkt allocates quotas from precision curves that use the "
                "evaluated rows' own labels; treat it as an upper bound, not a result."
            ),
            "descriptive_group_fdr_violation_rate": desc_viol,
            "descriptive_group_fdr_note": (
                "Violation rate over held-out groups with >=5 selections, at alpha=0.15, "
                "for the deployed A2 rule and the oracle Full rule. This is the "
                "descriptive complement to the LTT row's zero coverage, not the LTT rate."
            ),
        },
        "notes": [
            "Beta/non-helical flags are Chou-Fasman sequence-composition proxies, not structural topology labels.",
            "Garcia precision uses all 570 clean rows; the staged likelihood is fitted on the 518 rows with a contiguous observed prefix.",
            "Bits to Binders labels are fourclass == 'Up'; the organiser team Leah_labs is excluded from evaluation.",
            "A2 is the deployable topology-adaptive row: equal per-group quotas, no evaluation labels. A3 uses leave-one-group-out Platt maps but a global top-k, so it is deployable only as a ranking baseline.",
            "Full_cascade_kkt is an oracle ablation: its KKT precision curves use the evaluated rows' own labels. Its precision is an upper bound and is excluded from the Gate 1 headline.",
            "Risk control uses a nested leave-one-group-out LTT; the cluster ICC is a one-sided upper bound from the calibration fold and is not re-estimated per threshold.",
            "A6-SU / A6 remain explicit assumptions; the abstention/coverage column records where the test could not reject.",
            "The 599-row external anchor is reported but not used for epsilon_n = 0 because sequence-identity disjointness is unverified.",
            "The pairwise-loglik gate criterion is null until WP2-3 / gate_1b.",
        ],
    }

    out_path.write_text(json.dumps(_sanitize(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[WRITE] {out_path}")
    for ds_name, ds in datasets.items():
        print(f"\n== {ds_name}: n={ds['n_rows']} groups={ds['n_groups']} pos={ds['n_positive']}")
        for row_name, row in ds["rows"].items():
            print(
                f"  {row_name:32s} P={row['precision']:.3f} AP={row['average_precision']:.3f} "
                f"sel={row['selected']:4d} FDR={row['selective_fdr']:.3f} "
                f"betaR={row['beta_proxy_recall']} nonhelR={row['nonhelical_proxy_recall']}"
            )
        rc = ds["risk_control"]
        rc_rate = "NA" if rc["violation_rate"] is None else f"{rc['violation_rate']:.3f}"
        rc_b = rc["binomial_mode"]
        rc_b_rate = "NA" if rc_b["violation_rate"] is None else f"{rc_b['violation_rate']:.3f}"
        print(
            f"  risk-control: folds={rc['n_folds']} status={rc['status']} "
            f"viol={rc_rate} coverage={rc['mean_coverage']:.3f} "
            f"binomial(viol={rc_b_rate} eval={rc_b['n_evaluated']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
