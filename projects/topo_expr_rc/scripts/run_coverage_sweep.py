#!/usr/bin/env python3
"""Coverage-first fixed-sequence LTT sweep (WP2-2b).

Gate 1a fixed participation at 15% and the nested LTT abstained on every
held-out group.  This script asks the complementary question: *if the LTT is
allowed to choose its own coverage*, at which target FDR ``alpha`` does any
subset become certifiable, how large is it, and what is its realized FDR?

Three views are reported for each benchmark:

1. ``nested_ltt``: leave-one-group-out LTT.  The threshold is chosen on all
   other groups, applied to the held-out group.  Both the exact binomial and
   the cluster Beta-Binomial (with a *fixed* ICC upper bound estimated once per
   fold) are swept over ``alpha``.
2. ``oracle_coverage``: on the held-out group itself, the largest prefix with
   ``m >= 15`` and empirical FDR <= alpha.  This is an upper bound on what any
   threshold rule could certify, not a deployable rule.
3. ``fixed_coverage``: descriptive precision/FDR/beta-recall curves for the
   global top-q rule and the equal per-group quota rule (A2), for q in 1%-50%.
   This shows *why* the LTT cannot certify 15%: the score's tail is not pure
   enough at the coverage the gate requires.

Run from the repo root::

    python projects/topo_expr_rc/scripts/run_coverage_sweep.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, rankdata

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.scripts.run_gate1a import (  # noqa: E402
    _leave_group_out_calibrated,
    _load_b2b,
    _load_garcia,
    _oof_scores,
    _sanitize,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_OVERATH,
    build_features,
)
from projects.topo_expr_rc.src.calibration import group_quantile_quotas  # noqa: E402
from projects.topo_expr_rc.src.ingest import load_overath  # noqa: E402
from projects.topo_expr_rc.src.metrics import (  # noqa: E402
    average_precision,
    beta_proxy_flags,
    group_fdr_table,
    nonhelical_proxy_flags,
    precision,
    selective_fdr,
)
from projects.topo_expr_rc.src.selection import (  # noqa: E402
    build_ltt_arrays,
    cluster_icc_upper,
    ltt_select,
    ltt_threshold,
    select_with_quotas,
    top_k_global,
)

ALPHAS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
QS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
DELTA = 0.10
MIN_SEL = 5
MIN_ORACLE = 15
METHODS = ("B0_raw", "B1_additive", "A1_cascade", "A3_group_platt")


def _fold_pairs(groups):
    """Yield ``(group, test_mask, cal_mask)`` leaving each group out entirely."""
    labels = np.asarray(groups)
    for group in pd.unique(labels):
        test = labels == group
        cal = ~test
        if cal.sum() < 50:
            continue
        yield group, test, cal


def _within_pairs(groups):
    """Deterministic even/odd split *inside* each group (exchangeable view).

    This is the IID regime the theorem assumes, as opposed to the
    leave-group-out transport stress test.  Indices are split by position, so
    the split is reproducible without a RNG.
    """
    labels = np.asarray(groups)
    idx = np.arange(len(labels))
    for group in pd.unique(labels):
        ids = idx[labels == group]
        if len(ids) < 20:
            continue
        cal = np.zeros(len(labels), dtype=bool)
        test = np.zeros(len(labels), dtype=bool)
        cal[ids[::2]] = True
        test[ids[1::2]] = True
        yield group, test, cal


def _fixed_rhos(scores: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, pairs=_fold_pairs):
    """One ICC upper bound per fold and method, estimated at alpha=0.5.

    The protocol freezes the ICC and does not re-estimate it per threshold.
    Using the widest alpha (0.5) gives the provisional threshold the best
    chance of existing; folds without one fall back to rho=0.
    """
    out: dict[str, dict[str, float]] = {name: {} for name in scores}
    for name, s in scores.items():
        for group, test, cal in pairs(groups):
            prov = ltt_threshold(
                s[cal], y[cal], alpha=0.50, delta=DELTA, n_grid=30
            )
            rho = 0.0
            if prov["threshold"] is not None:
                rho = cluster_icc_upper(
                    s[cal],
                    y[cal],
                    groups[cal],
                    prov["threshold"],
                    n_boot=100,
                )
            out[name][str(group)] = float(rho)
    return out


def _rank_auc(y, scores):
    """Rank-based AUC with average ranks for ties; ``None`` for one-class input."""
    yy = np.asarray(y, dtype=bool)
    ss = np.asarray(scores, dtype=np.float64)
    n1 = int(yy.sum())
    n0 = int(len(yy) - n1)
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(ss)
    return float((ranks[yy].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _pooled(records: list[dict], beta_n: int, nonhel_n: int, alpha: float):
    """Pool fold-level selections into coverage / precision / FDR."""
    n_selected = int(sum(r["n_selected"] for r in records))
    n_test = int(sum(r["n_test"] for r in records))
    n_tp = int(sum(r["n_tp"] for r in records))
    n_beta = int(sum(r["n_beta_selected"] for r in records))
    n_nonhel = int(sum(r["n_nonhel_selected"] for r in records))
    evaluated = [r for r in records if r["n_selected"] >= MIN_SEL]
    violations = [r for r in evaluated if r["fdr"] > alpha]
    return {
        "n_selected": n_selected,
        "n_test": n_test,
        "coverage": float(n_selected / n_test) if n_test else 0.0,
        "precision": float(n_tp / n_selected) if n_selected else 0.0,
        "fdr": float(1.0 - n_tp / n_selected) if n_selected else None,
        "beta_recall": float(n_beta / beta_n) if beta_n else None,
        "nonhelical_recall": float(n_nonhel / nonhel_n) if nonhel_n else None,
        "n_folds_with_selection": int(sum(1 for r in records if r["n_selected"] > 0)),
        "n_folds_evaluated": len(evaluated),
        "fold_violation_rate": (
            float(len(violations) / len(evaluated)) if evaluated else None
        ),
        "mean_fold_coverage": float(
            np.mean([r["coverage"] for r in records])
        ) if records else 0.0,
    }


def _oracle_coverage(s, y, groups, alpha, pairs=_fold_pairs):
    """Largest held-out prefix with m>=15 and empirical FDR<=alpha (upper bound)."""
    n_test = n_best = 0
    for _, test, _ in pairs(groups):
        st = np.asarray(s)[test]
        yt = np.asarray(y, dtype=bool)[test]
        n_test += len(yt)
        order = np.argsort(-st, kind="stable")
        yy = yt[order]
        m = np.arange(1, len(yy) + 1)
        fp = np.cumsum(~yy)
        valid = (m >= MIN_ORACLE) & (fp / m <= alpha)
        if valid.any():
            n_best += int(m[valid].max())
    return {
        "coverage": float(n_best / n_test) if n_test else 0.0,
        "n_best_selected": int(n_best),
        "n_test": int(n_test),
    }


def _oracle_binomial(s, y, groups, alpha, pairs=_fold_pairs):
    """Non-sequential binomial upper bound on certifiable coverage.

    For each held-out group, scan every prefix and keep the largest one whose
    exact binomial p-value at ``alpha`` is <= ``delta``.  This ignores the
    multiplicity over thresholds and is therefore an upper bound, but it
    separates "risk unreachable" from "fixed-sequence scan lost power".
    """
    n_test = n_best = 0
    first_p = []
    min_p = []
    folds_pass = 0
    for _, test, _ in pairs(groups):
        st = np.asarray(s)[test]
        yt = np.asarray(y, dtype=bool)[test]
        n_test += len(yt)
        order = np.argsort(-st, kind="stable")
        yy = yt[order]
        m = np.arange(1, len(yy) + 1)
        fp = np.cumsum(~yy)
        p = binom.cdf(fp, m, alpha)
        eligible = m >= MIN_ORACLE
        if not eligible.any():
            continue
        first_p.append(float(p[np.argmax(eligible)]))
        min_p.append(float(p[eligible].min()))
        valid = eligible & (p <= DELTA)
        if valid.any():
            n_best += int(m[valid].max())
            folds_pass += 1
    return {
        "coverage": float(n_best / n_test) if n_test else 0.0,
        "n_best_selected": int(n_best),
        "n_folds_pass": int(folds_pass),
        "first_prefix_p_value_median": (
            float(np.median(first_p)) if first_p else None
        ),
        "min_p_value_median": float(np.median(min_p)) if min_p else None,
        "min_p_value_min": float(np.min(min_p)) if min_p else None,
    }


def _single_threshold_sweep(scores, y, groups, beta, nonhel, pairs=_fold_pairs):
    """Pre-specified coverage q, one exact binomial test per fold.

    This is the valid one-threshold alternative to the fixed-sequence scan:
    the cutoff is a q-quantile of the *unlabeled* calibration scores, so no
    label peeking enters the threshold; only one hypothesis is tested per
    fold, so no multiplicity correction is needed.
    """
    labels = np.asarray(y, dtype=bool)
    beta_n = int(np.asarray(beta, dtype=bool).sum())
    nonhel_n = int(np.asarray(nonhel, dtype=bool).sum())
    out: dict[str, list] = {}
    for name, s in scores.items():
        rows = []
        for q in QS:
            for alpha in ALPHAS:
                records = []
                tested = 0
                for group, test, cal in pairs(groups):
                    cal_s = s[cal]
                    cal_y = labels[cal]
                    if cal_y.sum() < 3 or (~cal_y).sum() < 3:
                        continue
                    k = int(round(q * len(cal_s)))
                    if k <= 0:
                        threshold = float("inf")
                    elif k >= len(cal_s):
                        threshold = float("-inf")
                    else:
                        threshold = float(np.sort(cal_s)[::-1][k])
                    mask_cal = cal_s > threshold
                    m = int(mask_cal.sum())
                    v = int((mask_cal & ~cal_y).sum())
                    p_val = float(binom.cdf(v, m, alpha)) if m > 0 else 1.0
                    passed = bool(m >= MIN_ORACLE and p_val <= DELTA)
                    tested += 1
                    mask = ltt_select(s[test], threshold) if passed else np.zeros(
                        int(test.sum()), dtype=bool
                    )
                    yy = labels[test]
                    n_sel = int(mask.sum())
                    records.append(
                        {
                            "held_out_group": str(group),
                            "n_test": int(test.sum()),
                            "n_selected": n_sel,
                            "n_tp": int((mask & yy).sum()),
                            "fdr": float((~(yy[mask])).mean()) if n_sel else 0.0,
                            "coverage": float(n_sel / max(1, int(test.sum()))),
                            "n_beta_selected": int(
                                (mask & np.asarray(beta, bool)[test]).sum()
                            ),
                            "n_nonhel_selected": int(
                                (mask & np.asarray(nonhel, bool)[test]).sum()
                            ),
                            "passed_test": passed,
                            "p_value": p_val,
                        }
                    )
                block = _pooled(records, beta_n, nonhel_n, alpha)
                block.update(
                    {
                        "q": q,
                        "alpha": alpha,
                        "n_folds_tested": tested,
                        "n_folds_passed": int(
                            sum(1 for r in records if r["passed_test"])
                        ),
                        "pass_rate": (
                            float(
                                sum(1 for r in records if r["passed_test"])
                                / len(records)
                            )
                            if records
                            else None
                        ),
                    }
                )
                rows.append(block)
        out[name] = rows
    return out


def _scan_with_floor(cal_s, cal_y, alpha, floor):
    """Fixed-sequence scan with a hard pre-anchor floor on selected count."""
    selected, false_pos, grid = build_ltt_arrays(cal_s, cal_y, n_grid=60)
    started = False
    lam = None
    for j, value in enumerate(grid):
        m = int(selected[:, j].sum())
        if not started:
            if m < floor:
                continue
            started = True
        if m == 0:
            break
        p_val = float(binom.cdf(int(false_pos[:, j].sum()), m, alpha))
        if p_val <= DELTA:
            lam = float(value)
        else:
            break
    return lam


def _anchor_floor_sensitivity(scores, y, groups, beta, nonhel, pairs=_within_pairs):
    """Does a larger pre-anchor floor rescue the power lost at a noisy head?

    The protocol's ``m_min`` shrinks with alpha (4 at alpha=0.5), so the scan
    may start inside a contaminated prefix.  This sensitivity fixes a hard
    floor and reports whether a threshold exists; it is *not* the Gate rule.
    """
    labels = np.asarray(y, dtype=bool)
    beta_n = int(np.asarray(beta, dtype=bool).sum())
    nonhel_n = int(np.asarray(nonhel, dtype=bool).sum())
    out = {}
    for name, s in scores.items():
        rows = []
        for alpha in (0.15, 0.50):
            for floor in (15, 30, 50):
                records = []
                for group, test, cal in pairs(groups):
                    cal_y = labels[cal]
                    if cal_y.sum() < 3 or (~cal_y).sum() < 3:
                        continue
                    lam = _scan_with_floor(s[cal], cal_y, alpha, floor)
                    mask = ltt_select(s[test], lam)
                    n_sel = int(mask.sum())
                    yy = labels[test]
                    records.append(
                        {
                            "n_test": int(test.sum()),
                            "n_selected": n_sel,
                            "n_tp": int((mask & yy).sum()),
                            "fdr": float((~(yy[mask])).mean()) if n_sel else 0.0,
                            "coverage": float(n_sel / max(1, int(test.sum()))),
                            "n_beta_selected": int(
                                (mask & np.asarray(beta, bool)[test]).sum()
                            ),
                            "n_nonhel_selected": int(
                                (mask & np.asarray(nonhel, bool)[test]).sum()
                            ),
                        }
                    )
                block = _pooled(records, beta_n, nonhel_n, alpha)
                block.update({"alpha": alpha, "floor": floor})
                rows.append(block)
        out[name] = rows
    return out


def _nested_sweep(scores, y, groups, beta, nonhel, rhos, pairs=_fold_pairs):
    """Leave-one-group-out LTT sweep over alpha for every method."""
    labels = np.asarray(y, dtype=bool)
    beta_n = int(np.asarray(beta, dtype=bool).sum())
    nonhel_n = int(np.asarray(nonhel, dtype=bool).sum())
    out: dict[str, dict] = {}
    for name, s in scores.items():
        by_alpha = []
        for alpha in ALPHAS:
            bin_records = []
            bb_records = []
            for group, test, cal in pairs(groups):
                cal_y = labels[cal]
                if cal_y.sum() < 3 or (~cal_y).sum() < 3:
                    continue
                res_bin = ltt_threshold(
                    s[cal], cal_y, alpha=alpha, delta=DELTA
                )
                res_bb = ltt_threshold(
                    s[cal],
                    cal_y,
                    alpha=alpha,
                    delta=DELTA,
                    cluster_ids=groups[cal],
                    rho_icc=rhos[name][str(group)],
                )
                for res, records in ((res_bin, bin_records), (res_bb, bb_records)):
                    mask = ltt_select(s[test], res["threshold"])
                    n_sel = int(mask.sum())
                    yy = labels[test]
                    records.append(
                        {
                            "held_out_group": str(group),
                            "n_test": int(test.sum()),
                            "n_selected": n_sel,
                            "n_tp": int((mask & yy).sum()),
                            "fdr": float((~(yy[mask])).mean()) if n_sel else 0.0,
                            "coverage": float(n_sel / max(1, int(test.sum()))),
                            "n_beta_selected": int((mask & np.asarray(beta, bool)[test]).sum()),
                            "n_nonhel_selected": int(
                                (mask & np.asarray(nonhel, bool)[test]).sum()
                            ),
                            "threshold": res["threshold"],
                            "m_min": res["m_min"],
                        }
                    )
            by_alpha.append(
                {
                    "alpha": alpha,
                    "binomial": _pooled(bin_records, beta_n, nonhel_n, alpha),
                    "beta_binomial": _pooled(bb_records, beta_n, nonhel_n, alpha),
                    "oracle_coverage": _oracle_coverage(s, y, groups, alpha, pairs),
                    "oracle_binomial": _oracle_binomial(s, y, groups, alpha, pairs),
                }
            )
        out[name] = {"alpha_sweep": by_alpha}
    return out


def _fixed_coverage(scores, y, groups, beta, nonhel):
    """Descriptive precision/FDR/beta curves for global top-q and equal quotas."""
    labels = np.asarray(y, dtype=bool)
    beta_n = int(np.asarray(beta, dtype=bool).sum())
    nonhel_n = int(np.asarray(nonhel, bool).sum())

    def record(mask, score):
        n_sel = int(mask.sum())
        beta_rec = (
            float((mask & np.asarray(beta, bool)).sum() / beta_n) if beta_n else None
        )
        nonhel_rec = (
            float((mask & np.asarray(nonhel, bool)).sum() / nonhel_n)
            if nonhel_n
            else None
        )
        gf = group_fdr_table(labels, mask, groups, alpha=0.15, min_selected=MIN_SEL)
        evaluated = [v for v in gf.values() if v["n_selected"] >= MIN_SEL]
        return {
            "selected": n_sel,
            "precision": precision(labels, mask),
            "fdr": selective_fdr(labels, mask),
            "beta_recall": beta_rec,
            "nonhelical_recall": nonhel_rec,
            "n_groups_evaluated": len(evaluated),
            "group_violation_rate": (
                float(sum(bool(v["violation"]) for v in evaluated) / len(evaluated))
                if evaluated
                else None
            ),
        }

    global_curves = {}
    for name, s in scores.items():
        global_curves[name] = [
            dict(q=q, **record(top_k_global(s, int(round(q * len(s)))), s))
            for q in QS
        ]
    quota_curve = [
        dict(
            q=q,
            **record(
                select_with_quotas(
                    scores["A1_cascade"],
                    groups,
                    group_quantile_quotas(scores["A1_cascade"], groups, q),
                ),
                scores["A1_cascade"],
            ),
        )
        for q in QS
    ]
    return {
        "global": global_curves,
        "equal_quota_A2": quota_curve,
        "beta_n": beta_n,
        "nonhelical_n": nonhel_n,
    }


def _run_dataset(df, X, k, y, groups, n_stages, sequences):
    casc, logit, _ = _oof_scores(X, k, y, groups, n_stages)
    calibrated = _leave_group_out_calibrated(casc, y, groups)
    scores = {
        "B0_raw": X[:, 0].copy(),
        "B1_additive": logit,
        "A1_cascade": casc,
        "A3_group_platt": calibrated,
    }
    beta = beta_proxy_flags(sequences)
    nonhel = nonhelical_proxy_flags(sequences)

    def view(pairs):
        rhos = _fixed_rhos(scores, y, groups, pairs)
        return {
            "fixed_rho_icc": {
                name: {g: float(r) for g, r in per.items()}
                for name, per in rhos.items()
            },
            "nested_ltt": _nested_sweep(
                scores, y, groups, beta, nonhel, rhos, pairs
            ),
            "single_threshold": _single_threshold_sweep(
                scores, y, groups, beta, nonhel, pairs
            ),
        }

    return {
        "n_rows": int(len(y)),
        "n_groups": int(len(pd.unique(groups))),
        "n_positive": int(np.asarray(y, bool).sum()),
        "prevalence": float(np.asarray(y, bool).mean()),
        "signal": {
            name: {
                "average_precision": float(average_precision(y, s)),
                "auc": _rank_auc(y, s),
            }
            for name, s in scores.items()
        },
        "leave_group_out": view(_fold_pairs),
        "within_group": view(_within_pairs),
        "anchor_floor_sensitivity_within": _anchor_floor_sensitivity(
            scores, y, groups, beta, nonhel
        ),
        "fixed_coverage": _fixed_coverage(scores, y, groups, beta, nonhel),
    }


def _load_overath(data_dir):
    """Load Overath with the Gate 0 three-feature score.

    Overath ships a binary ``binder`` label and no stage chain, so the staged
    outcome is encoded as ``1 = failure, 2 = survival`` with ``n_stages=1``.
    The one-stage cascade is therefore rank-identical to the additive
    logistic B1; the A1 row is kept only for structural comparability.
    """
    cols = [
        "binder_id",
        "target_id",
        "binder",
        "A_seq",
        "B_seq",
        "af2_plddt_binder",
        "af2_pae_interaction",
        "boltz1_iptm_avg",
    ]
    df = load_overath(data_dir, columns=cols)
    df = df[df["binder"].notna()].reset_index(drop=True)
    X, _ = build_features(df, FEATURE_SPECS_OVERATH)
    y = df["binder"].astype(bool).to_numpy()
    groups = df["target_id"].to_numpy()
    k = np.where(y, 2, 1)
    return df, X, k, y, groups, 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Coverage-first LTT sweep.")
    parser.add_argument("--data-dir", default=os.environ.get("AI4S_DATA_DIR", "./data"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_dir = Path(os.environ.get("AI4S_OUT_DIR", "./outputs"))
    out_path = Path(args.out) if args.out else out_dir / "coverage_sweep.json"

    datasets = {}
    gdf, gX, gk, gy, gg, gM = _load_garcia(args.data_dir)
    datasets["garcia"] = _run_dataset(
        gdf, gX, gk, gy, gg, gM, gdf["sequence"].to_numpy()
    )
    bdf, bX, bk, by, bg, bM = _load_b2b(args.data_dir)
    datasets["bits_to_binders"] = _run_dataset(
        bdf, bX, bk, by, bg, bM, bdf["sequence"].to_numpy()
    )
    odf, oX, ok, oy, og, oM = _load_overath(args.data_dir)
    datasets["overath"] = _run_dataset(
        odf, oX, ok, oy, og, oM, odf["A_seq"].to_numpy()
    )
    datasets["overath"]["stage_note"] = (
        "binary binder label; one-stage cascade (1=fail, 2=succeed), so A1 is "
        "rank-identical to B1 and is reported only for structural comparability"
    )

    payload = {
        "alphas": list(ALPHAS),
        "delta": DELTA,
        "min_selection_for_evaluation": MIN_SEL,
        "min_oracle_selection": MIN_ORACLE,
        "fixed_coverage_qs": list(QS),
        "per_dataset": datasets,
        "notes": [
            "leave_group_out fits the LTT on all other groups and applies it to the held-out group; this stresses cross-topology transport.",
            "within_group uses a deterministic even/odd split inside each group and is the IID regime the theorem assumes.",
            "The cluster ICC is estimated once per fold at alpha=0.5 and held fixed across alpha; folds without a provisional threshold use rho=0.",
            "oracle_coverage and oracle_binomial use held-out labels and ignore threshold multiplicity; they are upper bounds, not deployable rules.",
            "single_threshold fixes coverage q a priori and runs one exact binomial test per fold; no multiplicity correction is needed.",
            "anchor_floor_sensitivity_within hard-codes a pre-anchor floor (15/30/50) to test whether a noisy head, not risk, is causing abstention; it is not the Gate rule.",
            "Overath has a binary binder label and no stage chain: the one-stage cascade (1=fail, 2=succeed) is rank-identical to B1.",
            "Fixed-coverage group_violation_rate is descriptive at alpha=0.15, not a fixed-sequence certificate.",
            "Beta/non-helical flags are Chou-Fasman sequence-composition proxies, not structural topology labels.",
            "B2B has no K/R/E/D-rich rows after filtering, so decoy metrics are omitted here.",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(_sanitize(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[WRITE] {out_path}")

    for ds_name, ds in datasets.items():
        print(
            f"\n== {ds_name}: n={ds['n_rows']} groups={ds['n_groups']} "
            f"prevalence={ds['prevalence']:.4f}"
        )
        for view_name in ("leave_group_out", "within_group"):
            view = ds[view_name]
            print(f"  -- {view_name} --")
            for method, block in view["nested_ltt"].items():
                print(f"  {method}")
                for row in block["alpha_sweep"]:
                    b = row["binomial"]
                    bb = row["beta_binomial"]
                    ora = row["oracle_coverage"]
                    ob = row["oracle_binomial"]
                    print(
                        f"    a={row['alpha']:.2f} bin: cov={b['coverage']:.3f} "
                        f"P={b['precision']:.3f} FDR={b['fdr']} n={b['n_selected']} "
                        f"| bb: cov={bb['coverage']:.3f} FDR={bb['fdr']} "
                        f"| oracleFDR={ora['coverage']:.3f} "
                        f"| oracleBin={ob['coverage']:.3f} "
                        f"firstP={ob['first_prefix_p_value_median']} "
                        f"minP={ob['min_p_value_min']}"
                    )
            print("  single-threshold (A1_cascade):")
            for row in view["single_threshold"]["A1_cascade"]:
                if row["alpha"] in (0.15, 0.30, 0.50):
                    print(
                        f"    q={row['q']:.2f} a={row['alpha']:.2f} "
                        f"pass={row['n_folds_passed']}/{row['n_folds_tested']} "
                        f"cov={row['coverage']:.3f} P={row['precision']:.3f} "
                        f"FDR={row['fdr']}"
                    )
        print("  anchor-floor sensitivity (A1, within):")
        for row in ds["anchor_floor_sensitivity_within"]["A1_cascade"]:
            print(
                f"    a={row['alpha']:.2f} floor={row['floor']} "
                f"cov={row['coverage']:.3f} P={row['precision']:.3f} "
                f"FDR={row['fdr']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
