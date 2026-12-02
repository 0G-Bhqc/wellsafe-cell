#!/usr/bin/env python3
"""Cascade-CRC A4-block exploratory ablation: stage-wise feature blocks + cluster normalisation.

This is the follow-up proposed in ``docs/10`` §7 item 2.  It is **post-hoc and
exploratory**: the design was frozen before execution (``docs/13``) but was
motivated by the Gate 1a failure, so it is not a pre-registered confirmatory
experiment and cannot flip Gate 1 on its own — the Gate 1b pairwise-likelihood
criterion fails independently (``-0.0208 < +0.15``).

Rows (see ``docs/13``):

* ``B1`` same-feature additive logistic regression;
* ``A1`` shared-feature staged cascade + global top-15%;
* ``A1_strong_l2`` A1 with a 50x stronger L2 (regularisation-matched control);
* ``A2`` A1 score + unlabeled equal per-cluster quotas;
* ``A3_single_loco`` A1 score + single leave-one-cluster-out Platt (the Gate 1a
  A3 row; **not** fully fold-disjoint, retained for continuity and flagged);
* ``A3_double_cf`` A1 score + double (leave-two-clusters-out) cross-fitted Platt;
* ``A4_block_raw`` per-stage feature blocks, raw score, global top-15%;
* ``A4_block_pct`` **(frozen primary, label-free)** per-stage blocks +
  within-cluster percentile + global top-15%;
* ``A4_block_platt`` per-stage blocks + double cross-fitted Platt + global top-15%;
* ``A4_global_pct`` A1 score + within-cluster percentile (normalisation control);
* ``A4_block_quota`` per-stage blocks + equal per-cluster quotas;
* ``A4_block_robust_z`` per-stage blocks + within-cluster robust z (sensitivity).

All preprocessing (median imputation, mean/sd standardisation) is fitted inside
each training fold; nothing is standardised on the full table.  Groups whose
training fold has fewer than 30 rows or a single staged outcome are excluded and
reported, never scored by a model fitted on their own rows.

Diagnostics beyond the table: tie-aware AP, tie-rule sensitivity at the global
cutoff, group-shuffle null for the normalisation, paired per-group precision
test, cluster bootstrap with the selection rule recomputed, and an optional
within-group label-permutation null (``--null-rounds``).

Run from the repo root::

    py -m projects.topo_expr_rc.scripts.run_a4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.scripts.run_coverage_sweep import _load_overath  # noqa: E402
from projects.topo_expr_rc.scripts.run_gate1a import (  # noqa: E402
    PARTICIPATION,
    _load_b2b,
    _load_garcia,
    _risk_control,
    _row_metrics,
    _sanitize,
)
from projects.topo_expr_rc.src.a4 import (  # noqa: E402
    STAGE_FEATURE_BLOCKS_B2B,
    STAGE_FEATURE_BLOCKS_GARCIA,
    STAGE_FEATURE_BLOCKS_OVERATH,
    fit_staged_cascade_blocks,
    resolve_stage_blocks,
    selected_fraction_by_group,
    top_k_tie_diagnostics,
    within_group_percentile,
    within_group_robust_z,
)
from projects.topo_expr_rc.src.calibration import (  # noqa: E402
    apply_platt,
    fit_platt,
    group_quantile_quotas,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_B2B,
    FEATURE_SPECS_GARCIA,
    FEATURE_SPECS_OVERATH,
    additive_score,
    fit_additive_logistic,
    fit_staged_cascade,
)
from projects.topo_expr_rc.src.metrics import (  # noqa: E402
    beta_proxy_flags,
    nonhelical_proxy_flags,
    relative_gain,
)
from projects.topo_expr_rc.src.selection import (  # noqa: E402
    select_with_quotas,
    top_k_global,
)

MIN_TRAIN_ROWS = 30
BOOTSTRAP_ROUNDS = 1000
SEED = 42
TIE_RULES = ("stable", "all_ties", "reverse")


# ---------------------------------------------------------------------------
# Fold-internal preprocessing
# ---------------------------------------------------------------------------


def build_raw_features(df, specs) -> np.ndarray:
    """Signed raw feature matrix; NaNs are preserved for fold-internal imputation."""
    cols = []
    for name, sign in specs:
        x = np.asarray(df[name], dtype=np.float64)
        cols.append(float(sign) * x)
    return np.column_stack(cols) if cols else np.empty((len(df), 0), dtype=np.float64)


def _fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(X), X, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 0.0, sd, 1.0)
    return med, mu, sd


def _apply_standardizer(X, med, mu, sd) -> np.ndarray:
    filled = np.where(np.isfinite(X), X, med)
    return (filled - mu) / sd


# ---------------------------------------------------------------------------
# Fold-internal OOF fits
# ---------------------------------------------------------------------------


def _strict_oof(
    raw_X,
    stage_outcome,
    y,
    groups,
    n_stages,
    blocks,
    l2_full=1e-3,
    l2_block=1e-3,
    l2_strong=None,
):
    """Leave-one-group-out scores with fold-internal preprocessing and fits.

    Returns a dict of arrays plus ``excluded`` and per-fold training sizes.
    Rows in an excluded group keep ``NaN``.
    """
    n = len(y)
    out = {
        "casc": np.full(n, np.nan),
        "block": np.full(n, np.nan),
        "logit": np.full(n, np.nan),
        "strong_l2": np.full(n, np.nan) if l2_strong is not None else None,
    }
    excluded: list[str] = []
    train_sizes: list[int] = []
    for group in pd.unique(groups):
        test = groups == group
        train = (~test) & (stage_outcome >= 0)
        if train.sum() < MIN_TRAIN_ROWS or len(np.unique(stage_outcome[train])) < 2:
            excluded.append(str(group))
            continue
        med, mu, sd = _fit_standardizer(raw_X[train])
        Xtr = _apply_standardizer(raw_X[train], med, mu, sd)
        Xte = _apply_standardizer(raw_X[test], med, mu, sd)
        train_sizes.append(int(train.sum()))

        full_model = fit_staged_cascade(
            Xtr, stage_outcome[train], n_stages, l2=l2_full
        )
        out["casc"][test] = full_model.score(Xte)
        block_model = fit_staged_cascade_blocks(
            Xtr, stage_outcome[train], blocks, l2=l2_block
        )
        out["block"][test] = block_model.score(Xte)
        w = fit_additive_logistic(Xtr, y[train].astype(float))
        out["logit"][test] = additive_score(Xte, w)
        if l2_strong is not None:
            strong = fit_staged_cascade(
                Xtr, stage_outcome[train], n_stages, l2=l2_strong
            )
            out["strong_l2"][test] = strong.score(Xte)
    out["excluded"] = excluded
    out["train_sizes"] = train_sizes
    return out


def _loco_platt(scores, y, groups):
    """Single leave-one-cluster-out Platt (the Gate 1a A3 construction).

    NOT fully fold-disjoint: the OOF score of cluster ``g'`` depends on the
    model fitted without ``g'``, which includes the evaluated cluster ``g``.
    Retained for continuity with docs/10 and flagged as such.
    """
    out = np.full(len(scores), np.nan)
    for group in pd.unique(groups):
        test = groups == group
        train = (~test) & np.isfinite(scores)
        if train.sum() < MIN_TRAIN_ROWS or len(np.unique(y[train])) < 2:
            continue
        params = fit_platt(scores[train], y[train].astype(float))
        out[test] = apply_platt(scores[test], params)
    return out


def _double_cf_platt(
    raw_X,
    stage_outcome,
    y,
    groups,
    n_stages,
    blocks,
    base_scores,
    use_blocks,
):
    """Double cross-fitted Platt: no evaluated cluster enters its own calibration.

    For held-out cluster ``g`` the calibration data are the scores of every
    ``g' != g`` produced by a model fitted **without both** ``g`` and ``g'``;
    the Platt map is fitted on those scores/labels and applied to the base score
    of ``g`` (whose model already excludes ``g``).
    """
    out = np.full(len(y), np.nan)
    names = list(pd.unique(groups))
    pair_folds_used: dict[str, int] = {}
    for g in names:
        cal_s: list[np.ndarray] = []
        cal_y: list[np.ndarray] = []
        for gp in names:
            if gp == g:
                continue
            test = groups == gp
            train = (groups != g) & (groups != gp) & (stage_outcome >= 0)
            if train.sum() < MIN_TRAIN_ROWS or len(np.unique(stage_outcome[train])) < 2:
                continue
            med, mu, sd = _fit_standardizer(raw_X[train])
            Xtr = _apply_standardizer(raw_X[train], med, mu, sd)
            Xte = _apply_standardizer(raw_X[test], med, mu, sd)
            if use_blocks:
                model = fit_staged_cascade_blocks(
                    Xtr, stage_outcome[train], blocks
                )
            else:
                model = fit_staged_cascade(Xtr, stage_outcome[train], n_stages)
            cal_s.append(model.score(Xte))
            cal_y.append(np.asarray(y, dtype=bool)[test])
        pair_folds_used[str(g)] = len(cal_s)
        if not cal_s:
            continue
        params = fit_platt(np.concatenate(cal_s), np.concatenate(cal_y).astype(float))
        test = groups == g
        if np.isfinite(base_scores[test]).any():
            out[test] = apply_platt(base_scores[test], params)
    return out, pair_folds_used


# ---------------------------------------------------------------------------
# Metrics and diagnostics
# ---------------------------------------------------------------------------


def _rank_auc(y, scores):
    yy = np.asarray(y, dtype=bool)
    ss = np.asarray(scores, dtype=np.float64)
    n1 = int(yy.sum())
    n0 = int(len(yy) - n1)
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(ss)
    return float((ranks[yy].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision_tie_aware(y, scores) -> float:
    """Tie-aware average precision (tied scores form one ranking block).

    For continuous scores this equals the position-wise AP used elsewhere;
    for the percentile rows it removes the row-order dependence of a stable
    sort inside a tie block.
    """
    yy = np.asarray(y, dtype=bool)
    ss = np.asarray(scores, dtype=np.float64)
    if yy.shape != ss.shape or yy.ndim != 1:
        raise ValueError("y and scores must be equal-length 1D arrays.")
    positives = int(yy.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-ss, kind="stable")
    ss_sorted = ss[order]
    yy_sorted = yy[order]
    ends = np.flatnonzero(np.diff(ss_sorted) != 0) + 1
    ends = np.concatenate([ends, [len(ss_sorted)]])
    start = 0
    cum_tp = 0
    cum_n = 0
    ap = 0.0
    for end in ends:
        block_tp = int(yy_sorted[start:end].sum())
        ready = end - start
        cum_tp += block_tp
        cum_n += ready
        ap += (block_tp / positives) * (cum_tp / cum_n)
        start = end
    return float(ap)


def _top_k_mask(scores, k, rule):
    if rule == "stable":
        return top_k_global(scores, k)
    s = np.asarray(scores, dtype=np.float64)
    k = int(max(0, min(k, len(s))))
    if k == 0:
        return np.zeros(len(s), dtype=bool)
    order = np.argsort(-s, kind="stable")
    cutoff = s[order[k - 1]]
    above = s > cutoff
    tied = np.flatnonzero(s == cutoff)
    need = k - int(above.sum())
    mask = above.copy()
    if rule == "all_ties":
        mask[tied] = True
    elif rule == "reverse":
        if need > 0:
            mask[tied[-need:]] = True
    else:
        raise ValueError(f"Unknown tie rule: {rule}")
    return mask


def _tie_rule_sensitivity(y, scores, k):
    out = {}
    for rule in TIE_RULES:
        mask = _top_k_mask(scores, k, rule)
        n_sel = int(mask.sum())
        out[rule] = {
            "n_selected": n_sel,
            "coverage": float(n_sel / len(scores)),
            "precision": float(np.asarray(y, dtype=bool)[mask].mean()) if n_sel else 0.0,
        }
    return out


def _row_table(scores, masks, y, groups, sequences, plddt, beta, nonhel):
    rows = {}
    for name, score in scores.items():
        metrics = _row_metrics(score, masks[name], y, groups, sequences, plddt, beta, nonhel)
        metrics["auc"] = _rank_auc(y, score)
        metrics["average_precision_tie_aware"] = average_precision_tie_aware(y, score)
        metrics["tie_diagnostics_at_k"] = top_k_tie_diagnostics(score, int(masks[name].sum()))
        rows[name] = metrics
    return rows


def _gain_table(rows, names):
    out = {}
    a1 = rows["A1_log_cascade_global_eq"]
    b1 = rows["B1_additive_logistic"]
    for name in names:
        row = rows[name]
        out[name] = {
            "precision_gain_vs_b1": relative_gain(row["precision"], b1["precision"]),
            "precision_gain_vs_a1": relative_gain(row["precision"], a1["precision"]),
            "beta_proxy_gain_vs_a1": relative_gain(
                row["beta_proxy_recall"], a1["beta_proxy_recall"]
            ),
            "nonhelical_gain_vs_a1": relative_gain(
                row["nonhelical_proxy_recall"], a1["nonhelical_proxy_recall"]
            ),
        }
    return out


def _descriptive_violation(row):
    evaluated = [v for v in row["group_fdr"].values() if v["n_selected"] >= 5]
    if not evaluated:
        return None
    return float(sum(bool(v["violation"]) for v in evaluated) / len(evaluated))


def _cluster_bootstrap(
    y,
    scores,
    groups,
    quota_rows=(),
    rounds=BOOTSTRAP_ROUNDS,
    seed=SEED,
):
    """Cluster bootstrap with the selection rule recomputed in every draw.

    Whole clusters are resampled with replacement.  Global top-k rows recompute
    the top-k on the drawn rows; quota rows (``quota_rows``) recompute the
    equal-rate quotas on the drawn clusters.  A **fixed-mask** conditional
    interval (observed masks applied to the resampled rows) is reported
    alongside so the narrowing caused by conditioning is visible.  Models are
    not refitted.
    """
    names = list(scores)
    rng = np.random.default_rng(seed)
    cluster_names = np.unique(groups)
    full: dict[str, list[float]] = {name: [] for name in names if name != "A1_log_cascade_global_eq"}
    fixed: dict[str, list[float]] = {name: [] for name in full}
    base_masks = {
        name: (
            select_with_quotas(
                scores[name],
                groups,
                group_quantile_quotas(scores[name], groups, PARTICIPATION),
            )
            if name in quota_rows
            else top_k_global(scores[name], int(round(PARTICIPATION * len(scores[name]))))
        )
        for name in names
    }
    draws = 0
    for _ in range(rounds):
        draw = rng.choice(cluster_names, size=len(cluster_names), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == name) for name in draw])
        gd = np.asarray(groups)[idx]
        yy = np.asarray(y, dtype=bool)[idx]
        if len(idx) == 0:
            continue
        precision_full = {}
        precision_fixed = {}
        for name in names:
            sd = scores[name][idx]
            if name in quota_rows:
                mask = select_with_quotas(
                    sd, gd, group_quantile_quotas(sd, gd, PARTICIPATION)
                )
            else:
                mask = top_k_global(sd, int(round(PARTICIPATION * len(sd))))
            precision_full[name] = float(yy[mask].mean()) if mask.any() else 0.0
            fm = base_masks[name][idx]
            precision_fixed[name] = float(yy[fm].mean()) if fm.any() else 0.0
        base_full = precision_full["A1_log_cascade_global_eq"]
        base_fixed = precision_fixed["A1_log_cascade_global_eq"]
        for name in full:
            full[name].append(precision_full[name] - base_full)
            fixed[name].append(precision_fixed[name] - base_fixed)
        draws += 1

    def summarise(values):
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        ci = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        # Normal-approximation minimum detectable effect at 80% power (two-sided 5%).
        se = (ci[1] - ci[0]) / (2.0 * 1.959963984540054)
        return {
            "mean_precision_diff_vs_A1": float(arr.mean()),
            "ci95": ci,
            "prob_better_than_A1": float((arr > 0).mean()),
            "mde80_absolute": float(2.801585 * se),
            "rounds": int(len(arr)),
        }

    return {
        "rounds": draws,
        "seed": seed,
        "rule_recomputed": {name: summarise(v) for name, v in full.items()},
        "fixed_mask_conditional": {name: summarise(v) for name, v in fixed.items()},
    }


def _group_paired_test(y, mask_a, mask_b, groups, seed=SEED, n_rand=2000):
    """Paired per-group precision difference with an exact/random sign-flip test.

    Clusters where either arm selects no rows have an undefined per-cluster
    precision; they are reported in ``groups_without_both_arms`` and excluded
    from the sign-flip distribution rather than silently changing its size.
    """
    yy = np.asarray(y, dtype=bool)
    diffs = []
    per_group = {}
    skipped: list[str] = []
    all_groups = [str(g) for g in np.unique(groups)]
    for group in np.unique(groups):
        m = groups == group
        ma = mask_a & m
        mb = mask_b & m
        if ma.sum() == 0 or mb.sum() == 0:
            per_group[str(group)] = None
            skipped.append(str(group))
            continue
        pa = float(yy[ma].mean())
        pb = float(yy[mb].mean())
        diffs.append(pa - pb)
        per_group[str(group)] = {
            "n_selected_a": int(ma.sum()),
            "n_selected_b": int(mb.sum()),
            "precision_a": pa,
            "precision_b": pb,
            "diff": pa - pb,
        }
    if not diffs:
        return {
            "n_groups": 0,
            "n_groups_total": len(all_groups),
            "groups_without_both_arms": skipped,
            "mean_diff": None,
            "p_value": None,
            "per_group": per_group,
        }
    d = np.asarray(diffs, dtype=np.float64)
    observed = float(d.mean())
    if len(d) <= 15:
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * len(d))).T.reshape(-1, len(d))
        null = np.abs((signs * d).mean(axis=1))
        p_value = float((null >= abs(observed)).mean())
    else:
        rng = np.random.default_rng(seed)
        null = np.abs((rng.choice([-1.0, 1.0], size=(n_rand, len(d))) * d).mean(axis=1))
        p_value = float((null >= abs(observed)).mean())
    return {
        "n_groups": int(len(d)),
        "n_groups_total": len(all_groups),
        "groups_without_both_arms": skipped,
        "mean_diff": observed,
        "p_value": p_value,
        "per_group": per_group,
    }


def _group_shuffle_null(y, a1_scores, a4_base_scores, groups, rounds=200, seed=SEED):
    """Permute cluster labels and recompute the percentile-based selection.

    ``a4_base_scores`` must be the **un-normalised** block score: the observed
    statistic applies the percentile map with the true partition, and each null
    draw applies the same map with a permuted partition. Feeding an
    already-normalised score here would percentile it twice and make the null
    incomparable to the observed value.
    """
    yy = np.asarray(y, dtype=bool)
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    k = int(round(PARTICIPATION * len(yy)))
    a1_precision = float(yy[top_k_global(a1_scores, k)].mean())
    observed = float(
        yy[top_k_global(within_group_percentile(a4_base_scores, g), k)].mean()
    ) - a1_precision
    null = []
    for _ in range(rounds):
        perm = rng.permutation(g)
        u = within_group_percentile(a4_base_scores, perm)
        precision = float(yy[top_k_global(u, k)].mean())
        null.append(precision - a1_precision)
    arr = np.asarray(null, dtype=np.float64)
    return {
        "observed_diff_vs_a1": observed,
        "null_mean": float(arr.mean()),
        "null_ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "p_value": float((arr >= observed).mean()),
        "rounds": rounds,
        "note": "Scores fixed; only the cluster partition used by the percentile map is permuted.",
    }


def _label_permutation_null(
    raw_X, stage_outcome, y, groups, n_stages, blocks, rounds, seed=SEED
):
    """Within-group joint permutation of (stage outcome, label), full refit."""
    if rounds <= 0:
        return None
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    k0 = np.asarray(stage_outcome).copy()
    y0 = np.asarray(y, dtype=bool).copy()
    rows = []
    for _ in range(rounds):
        kp = k0.copy()
        yp = y0.copy()
        for group in np.unique(g):
            idx = np.flatnonzero(g == group)
            perm = rng.permutation(idx)
            kp[idx] = k0[perm]
            yp[idx] = y0[perm]
        out = _strict_oof(raw_X, kp, yp, g, n_stages, blocks)
        core = np.isfinite(out["block"]) & np.isfinite(out["casc"])
        if core.sum() == 0:
            continue
        u = within_group_percentile(out["block"][core], g[core])
        k = int(round(PARTICIPATION * core.sum()))
        mask = top_k_global(u, k)
        rows.append(
            {
                "precision": float(yp[core][mask].mean()) if mask.any() else 0.0,
                "auc": _rank_auc(yp[core], u),
                "prevalence": float(yp[core].mean()),
            }
        )
    if not rows:
        return None
    return {
        "rounds": len(rows),
        "precision_mean": float(np.mean([r["precision"] for r in rows])),
        "precision_ci95": [
            float(np.percentile([r["precision"] for r in rows], 2.5)),
            float(np.percentile([r["precision"] for r in rows], 97.5)),
        ],
        "auc_mean": float(np.mean([r["auc"] for r in rows if r["auc"] is not None])),
        "prevalence_mean": float(np.mean([r["prevalence"] for r in rows])),
        "note": "Joint within-group permutation of (stage outcome, label) with full refits.",
    }


def _jaccard(mask_a, mask_b) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 1.0


def _within_cluster_discrimination(y, scores, groups):
    """Macro within-cluster AUC/AP (equal weight per evaluable cluster)."""
    out = {}
    for name, score in scores.items():
        aucs: list[float] = []
        aps: list[float] = []
        per = {}
        for group in np.unique(groups):
            m = groups == group
            yy = np.asarray(y, dtype=bool)[m]
            if m.sum() < 10 or yy.sum() == 0 or yy.sum() == len(yy):
                continue
            auc = _rank_auc(yy, score[m])
            ap = average_precision_tie_aware(yy, score[m])
            aucs.append(auc)
            aps.append(ap)
            per[str(group)] = {"n": int(m.sum()), "prevalence": float(yy.mean()), "auc": auc, "ap": ap}
        out[name] = {
            "n_evaluable_groups": len(aucs),
            "macro_auc": float(np.mean(aucs)) if aucs else None,
            "macro_ap": float(np.mean(aps)) if aps else None,
            "per_group": per,
        }
    return out


def _feasibility_ceiling(y, groups, quotas, metric_mask, a1_recall, participation):
    """Largest recall a rule family can reach for a composition proxy.

    ``R_max = sum_g min(q_g, metric_n_g) / metric_n`` for per-cluster quotas;
    a global top-k rule can reach ``min(k, metric_n) / metric_n``.
    """
    metric = np.asarray(metric_mask, dtype=bool)
    metric_n = int(metric.sum())
    if metric_n == 0:
        return None
    if quotas is None:
        k = int(round(participation * len(y)))
        reach = min(k, metric_n)
        rule = "global_top_k"
    else:
        lookup = {str(key): int(value) for key, value in quotas.items()}
        reach = 0
        for group in np.unique(groups):
            m = groups == group
            reach += min(lookup.get(str(group), 0), int((metric & m).sum()))
        rule = "equal_rate_quota"
    attainable = float(reach / metric_n)
    required = None if a1_recall is None else float(1.25 * a1_recall)
    return {
        "rule": rule,
        "metric_n": metric_n,
        "attainable_recall": attainable,
        "attainable_count": int(reach),
        "a1_recall": a1_recall,
        "required_recall_for_25pct_gain": required,
        "feasible": (
            None
            if required is None
            else bool(attainable >= required)
        ),
    }


def _loco_influence(y, score_a, score_b, groups, quota_a=False, quota_b=False):
    """Drop-one-cluster influence on the precision difference A - B.

    Both arms use their own selection rule at the base and in every drop-one
    subset, and ``k`` is recomputed as 15% of the remaining rows (the full-sample
    ``k`` would give a different participation rate after dropping a cluster).
    """
    yy = np.asarray(y, dtype=bool)
    groups_arr = np.asarray(groups)

    def _mask(score, keep, quota):
        k_keep = int(round(PARTICIPATION * int(keep.sum())))
        if quota:
            gk = groups_arr[keep]
            return select_with_quotas(
                score[keep], gk, group_quantile_quotas(score[keep], gk, PARTICIPATION)
            )
        return top_k_global(score[keep], k_keep)

    per = {}
    diffs = []
    for group in np.unique(groups_arr):
        keep = groups_arr != group
        if keep.sum() < 30:
            continue
        ma = _mask(score_a, keep, quota_a)
        mb = _mask(score_b, keep, quota_b)
        pa = float(yy[keep][ma].mean()) if ma.any() else 0.0
        pb = float(yy[keep][mb].mean()) if mb.any() else 0.0
        per[str(group)] = pa - pb
        diffs.append(pa - pb)
    full = np.ones(len(yy), dtype=bool)
    base_a = float(yy[_mask(score_a, full, quota_a)].mean())
    base_b = float(yy[_mask(score_b, full, quota_b)].mean())
    return {
        "base_diff": base_a - base_b,
        "without_group": per,
        "min": float(min(diffs)) if diffs else None,
        "max": float(max(diffs)) if diffs else None,
        "n_sign_flips_vs_base": int(
            sum(1 for d in diffs if (d > 0) != (base_a - base_b > 0))
        ),
    }


def _calibration_metrics(y, prob, n_bins=10):
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    yy = np.asarray(y, dtype=np.float64)
    brier = float(np.mean((p - yy) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += float(m.mean()) * abs(float(p[m].mean() - yy[m].mean()))
    return {"brier": brier, "ece": float(ece), "mean_pred": float(p.mean()), "prevalence": float(yy.mean())}


def _row_order_shuffle(y, scores, k, rounds=200, seed=SEED):
    """Precision range under row-order shuffling (stable tie-breaking only)."""
    yy = np.asarray(y, dtype=bool)
    rng = np.random.default_rng(seed)
    base = float(yy[top_k_global(scores, k)].mean())
    vals = []
    for _ in range(rounds):
        perm = rng.permutation(len(scores))
        vals.append(float(yy[perm][top_k_global(scores[perm], k)].mean()))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "base_precision": base,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "sd": float(arr.std()),
        "rounds": rounds,
    }


def _evaluate_dataset(
    name,
    raw_X,
    stage_outcome,
    y,
    groups,
    n_stages,
    sequences,
    plddt,
    blocks,
    bootstrap_rounds=BOOTSTRAP_ROUNDS,
    risk_boot=200,
    null_rounds=0,
):
    if blocks is None:
        raise ValueError("A4 requires stage blocks.")
    oof = _strict_oof(
        raw_X, stage_outcome, y, groups, n_stages, blocks, l2_strong=5e-2
    )

    core = (
        np.isfinite(oof["casc"])
        & np.isfinite(oof["block"])
        & np.isfinite(oof["logit"])
        & np.isfinite(oof["strong_l2"])
    )
    idx = np.flatnonzero(core)
    y_c = np.asarray(y, dtype=bool)[idx]
    groups_c = np.asarray(groups)[idx]
    raw_c = raw_X[idx]
    k_c = np.asarray(stage_outcome)[idx]
    casc_c = oof["casc"][idx]
    block_c = oof["block"][idx]
    logit_c = oof["logit"][idx]
    strong_c = oof["strong_l2"][idx]

    platt_a1_c = _loco_platt(casc_c, y_c, groups_c)
    platt_a1_double_c, a3_pairs = _double_cf_platt(
        raw_c, k_c, y_c, groups_c, n_stages, blocks, casc_c, use_blocks=False
    )
    platt_block_double_c, a4_pairs = _double_cf_platt(
        raw_c, k_c, y_c, groups_c, n_stages, blocks, block_c, use_blocks=True
    )
    pct_block_c = within_group_percentile(block_c, groups_c)
    pct_a1_c = within_group_percentile(casc_c, groups_c)
    z_block_c = within_group_robust_z(block_c, groups_c)

    platt_keep = (
        np.isfinite(platt_a1_c)
        & np.isfinite(platt_a1_double_c)
        & np.isfinite(platt_block_double_c)
    )
    keep_c = platt_keep
    platt_dropped_groups = sorted({str(g) for g in groups_c[~platt_keep]})
    n_rows_dropped_by_platt = int((~platt_keep).sum())
    y_k = y_c[keep_c]
    groups_k = groups_c[keep_c]
    seqs_k = np.asarray(sequences, dtype=object)[idx][keep_c]
    plddt_k = np.asarray(plddt, dtype=np.float64)[idx][keep_c]

    scores = {
        "B1_additive_logistic": logit_c[keep_c],
        "A1_log_cascade_global_eq": casc_c[keep_c],
        "A1_strong_l2_0.05": strong_c[keep_c],
        "A2_unlabeled_quantile_match": casc_c[keep_c],
        "A3_single_loco_platt": platt_a1_c[keep_c],
        "A3_double_cf_platt": platt_a1_double_c[keep_c],
        "A4_block_raw": block_c[keep_c],
        "A4_block_pct": pct_block_c[keep_c],
        "A4_block_platt": platt_block_double_c[keep_c],
        "A4_global_pct": pct_a1_c[keep_c],
        "A4_block_quota": block_c[keep_c],
        "A4_block_robust_z": z_block_c[keep_c],
    }
    n = len(y_k)
    k = int(round(PARTICIPATION * n))
    a2_quota = group_quantile_quotas(
        scores["A1_log_cascade_global_eq"], groups_k, PARTICIPATION
    )
    a4_quota = group_quantile_quotas(scores["A4_block_raw"], groups_k, PARTICIPATION)
    masks = {name: top_k_global(score, k) for name, score in scores.items()}
    masks["A2_unlabeled_quantile_match"] = select_with_quotas(
        scores["A1_log_cascade_global_eq"], groups_k, a2_quota
    )
    masks["A4_block_quota"] = select_with_quotas(
        scores["A4_block_raw"], groups_k, a4_quota
    )

    beta = beta_proxy_flags(seqs_k)
    nonhel = nonhelical_proxy_flags(seqs_k)
    rows = _row_table(scores, masks, y_k, groups_k, seqs_k, plddt_k, beta, nonhel)
    gains = _gain_table(rows, list(scores))

    risk_rows = ("A1_log_cascade_global_eq", "A4_block_pct", "A4_block_platt")
    risk = {row: _risk_control(scores[row], y_k, groups_k, n_boot=risk_boot) for row in risk_rows}

    composition = {
        row: selected_fraction_by_group(masks[row], groups_k)
        for row in (
            "A1_log_cascade_global_eq",
            "A2_unlabeled_quantile_match",
            "A4_block_pct",
            "A4_block_platt",
        )
    }
    prevalence = {}
    for group in np.unique(groups_k):
        m = groups_k == group
        prevalence[str(group)] = {
            "n": int(m.sum()),
            "positives": int(y_k[m].sum()),
            "prevalence": float(y_k[m].mean()),
        }

    a1_beta = rows["A1_log_cascade_global_eq"]["beta_proxy_recall"]
    a1_nonhel = rows["A1_log_cascade_global_eq"]["nonhelical_proxy_recall"]
    feasibility = {
        "A2_equal_rate": {
            "beta": _feasibility_ceiling(y_k, groups_k, a2_quota, beta, a1_beta, PARTICIPATION),
            "nonhelical": _feasibility_ceiling(
                y_k, groups_k, a2_quota, nonhel, a1_nonhel, PARTICIPATION
            ),
        },
        "A4_block_quota": {
            "beta": _feasibility_ceiling(y_k, groups_k, a4_quota, beta, a1_beta, PARTICIPATION),
            "nonhelical": _feasibility_ceiling(
                y_k, groups_k, a4_quota, nonhel, a1_nonhel, PARTICIPATION
            ),
        },
        "global_top_k": {
            "beta": _feasibility_ceiling(y_k, groups_k, None, beta, a1_beta, PARTICIPATION),
            "nonhelical": _feasibility_ceiling(
                y_k, groups_k, None, nonhel, a1_nonhel, PARTICIPATION
            ),
        },
    }

    identity = {
        "A4_global_pct_vs_A2": {
            "jaccard": _jaccard(masks["A4_global_pct"], masks["A2_unlabeled_quantile_match"]),
            "precision_a4": rows["A4_global_pct"]["precision"],
            "precision_a2": rows["A2_unlabeled_quantile_match"]["precision"],
        },
        "A4_block_pct_vs_A2": {
            "jaccard": _jaccard(masks["A4_block_pct"], masks["A2_unlabeled_quantile_match"]),
            "precision_a4": rows["A4_block_pct"]["precision"],
            "precision_a2": rows["A2_unlabeled_quantile_match"]["precision"],
        },
        "A4_block_quota_vs_A2": {
            "jaccard": _jaccard(masks["A4_block_quota"], masks["A2_unlabeled_quantile_match"]),
            "precision_a4": rows["A4_block_quota"]["precision"],
            "precision_a2": rows["A2_unlabeled_quantile_match"]["precision"],
        },
        "A4_block_pct_vs_A4_block_quota": {
            "jaccard": _jaccard(masks["A4_block_pct"], masks["A4_block_quota"]),
            "precision_pct": rows["A4_block_pct"]["precision"],
            "precision_quota": rows["A4_block_quota"]["precision"],
        },
    }

    discrimination = _within_cluster_discrimination(
        y_k,
        {
            row: scores[row]
            for row in (
                "A1_log_cascade_global_eq",
                "A2_unlabeled_quantile_match",
                "A4_block_raw",
                "A4_block_pct",
                "A4_block_platt",
            )
        },
        groups_k,
    )

    loco = {
        "A4_block_pct_vs_A1": _loco_influence(
            y_k,
            scores["A4_block_pct"],
            scores["A1_log_cascade_global_eq"],
            groups_k,
        ),
        "A4_block_raw_vs_A1": _loco_influence(
            y_k,
            scores["A4_block_raw"],
            scores["A1_log_cascade_global_eq"],
            groups_k,
        ),
        "A2_vs_A1": _loco_influence(
            y_k,
            scores["A2_unlabeled_quantile_match"],
            scores["A1_log_cascade_global_eq"],
            groups_k,
            quota_a=True,
        ),
    }

    calibration = {
        row: _calibration_metrics(y_k, scores[row])
        for row in ("A3_double_cf_platt", "A4_block_platt")
    }

    order_audit = {
        row: _row_order_shuffle(y_k, scores[row], k)
        for row in ("A1_log_cascade_global_eq", "A4_block_pct", "A4_global_pct")
    }

    boot = _cluster_bootstrap(
        y_k,
        scores,
        groups_k,
        quota_rows=("A2_unlabeled_quantile_match", "A4_block_quota"),
        rounds=bootstrap_rounds,
    )
    ties = {
        row: _tie_rule_sensitivity(y_k, scores[row], k)
        for row in ("A1_log_cascade_global_eq", "A4_block_pct", "A4_global_pct")
    }
    paired = _group_paired_test(
        y_k,
        masks["A4_block_pct"],
        masks["A1_log_cascade_global_eq"],
        groups_k,
    )
    shuffle = _group_shuffle_null(
        y_k,
        scores["A1_log_cascade_global_eq"],
        scores["A4_block_raw"],
        groups_k,
    )
    permutation_null = _label_permutation_null(
        raw_X, stage_outcome, y, groups, n_stages, blocks, null_rounds
    )

    stage_counts = np.bincount(
        np.asarray(stage_outcome)[np.asarray(stage_outcome) >= 1],
        minlength=n_stages + 2,
    )[1 : n_stages + 1]
    return {
        "dataset": name,
        "n_rows": int(n),
        "n_rows_dropped_unscored": int(len(y) - n),
        "n_groups": int(len(np.unique(groups_k))),
        "n_positive": int(y_k.sum()),
        "prevalence": float(y_k.mean()),
        "excluded_groups": oof["excluded"],
        "platt_only_excluded_groups": platt_dropped_groups,
        "n_rows_dropped_by_platt": n_rows_dropped_by_platt,
        "participation": PARTICIPATION,
        "selected_total": int(k),
        "n_free_parameters": {
            "B1": int(raw_X.shape[1] + 1),
            "A1": int(n_stages * (raw_X.shape[1] + 1)),
            "A4_block": int(sum(len(block) + 1 for block in blocks)),
        },
        "stage_first_failure_counts": {
            f"stage_{i + 1}": int(c) for i, c in enumerate(stage_counts)
        },
        "min_training_fold_rows": int(min(oof["train_sizes"])) if oof["train_sizes"] else None,
        "double_cf_pair_folds": {"A3": a3_pairs, "A4_block": a4_pairs},
        "rows": rows,
        "gains": gains,
        "descriptive_group_fdr_violation_rate": {
            row: _descriptive_violation(rows[row])
            for row in (
                "A1_log_cascade_global_eq",
                "A2_unlabeled_quantile_match",
                "A4_block_pct",
                "A4_block_platt",
            )
        },
        "risk_control": risk,
        "risk_control_second_order_leak": {
            "A1_log_cascade_global_eq": True,
            "A4_block_pct": True,
            "A4_block_platt": True,
        },
        "cluster_composition": composition,
        "cluster_prevalence": prevalence,
        "bootstrap": boot,
        "tie_rule_sensitivity": ties,
        "group_paired_test_A4pct_vs_A1": paired,
        "group_shuffle_null": shuffle,
        "label_permutation_null": permutation_null,
        "identity_checks": identity,
        "feasibility_ceiling": feasibility,
        "within_cluster_discrimination": discrimination,
        "leave_one_cluster_out_influence": loco,
        "calibration": calibration,
        "row_order_shuffle_audit": order_audit,
        "row_flags": {
            "A3_single_loco_platt": {
                "fold_disjoint": False,
                "why": "second-order leak: calibration scores of other clusters depend on the evaluated cluster",
            },
            "A3_double_cf_platt": {"fold_disjoint": True},
            "A4_block_platt": {"fold_disjoint": True},
        },
    }


def _feature_names(specs):
    return tuple(name for name, _ in specs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the A4-block exploratory ablation.")
    parser.add_argument("--data-dir", default=os.environ.get("AI4S_DATA_DIR", "./data"))
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--null-rounds",
        type=int,
        default=0,
        help="Within-group label-permutation rounds (full refits); 0 disables.",
    )
    args = parser.parse_args()

    out_dir = Path(os.environ.get("AI4S_OUT_DIR", "./outputs"))
    out_path = Path(args.out) if args.out else out_dir / "cascade_a4.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = {}

    gdf, _, gk, gy, gg, gM = _load_garcia(args.data_dir)
    gblocks = resolve_stage_blocks(
        _feature_names(FEATURE_SPECS_GARCIA), STAGE_FEATURE_BLOCKS_GARCIA
    )
    datasets["garcia"] = _evaluate_dataset(
        "garcia",
        build_raw_features(gdf, FEATURE_SPECS_GARCIA),
        gk,
        gy,
        gg,
        gM,
        gdf["sequence"].to_numpy(),
        gdf["AlphaFold2 pLDDT 25 recycles"].to_numpy(float),
        gblocks,
        null_rounds=args.null_rounds,
    )

    bdf, _, bk, by, bg, bM = _load_b2b(args.data_dir)
    bblocks = resolve_stage_blocks(_feature_names(FEATURE_SPECS_B2B), STAGE_FEATURE_BLOCKS_B2B)
    datasets["bits_to_binders"] = _evaluate_dataset(
        "bits_to_binders",
        build_raw_features(bdf, FEATURE_SPECS_B2B),
        bk,
        by,
        bg,
        bM,
        bdf["sequence"].to_numpy(),
        # B2B stores pLDDT on a 0-1 scale; the KE proxy expects 0-100.
        100.0 * bdf["boltz_plddt_binder_none"].to_numpy(float),
        bblocks,
        null_rounds=args.null_rounds,
    )

    odf, _, ok, oy, og, oM = _load_overath(args.data_dir)
    oblocks = resolve_stage_blocks(
        _feature_names(FEATURE_SPECS_OVERATH), STAGE_FEATURE_BLOCKS_OVERATH
    )
    datasets["overath"] = _evaluate_dataset(
        "overath",
        build_raw_features(odf, FEATURE_SPECS_OVERATH),
        ok,
        oy,
        og,
        oM,
        # ``binder_chain`` is "A" in Overath; ``B_seq`` is the target chain.
        odf["A_seq"].to_numpy(),
        odf["af2_plddt_binder"].to_numpy(float),
        oblocks,
        null_rounds=0,  # normalisation-only table; no gate role
    )
    datasets["overath"]["stage_note"] = (
        "Binary label, one stage: A4_block == A1 == B1 in ranking; this table "
        "measures cluster normalisation only and is not a Gate 1a table."
    )

    primary = "A4_block_pct"
    g = datasets["garcia"]
    b = datasets["bits_to_binders"]

    def _min_precision_gain(ds):
        values = [
            ds["gains"][primary]["precision_gain_vs_b1"],
            ds["gains"][primary]["precision_gain_vs_a1"],
        ]
        values = [v for v in values if v is not None]
        return min(values) if values else None

    gp = _min_precision_gain(g)
    beta_bits = [
        g["gains"][primary]["beta_proxy_gain_vs_a1"],
        g["gains"][primary]["nonhelical_gain_vs_a1"],
        b["gains"][primary]["beta_proxy_gain_vs_a1"],
        b["gains"][primary]["nonhelical_gain_vs_a1"],
    ]
    # Gate 1a takes the minimum over all four legs. A missing leg is not
    # "unevaluable" for threshold purposes: dropping it would let three good
    # legs pass a four-leg criterion, so completeness is required.
    beta_complete = len(beta_bits) == 4 and all(x is not None for x in beta_bits)
    beta_min = min(beta_bits) if beta_complete else None
    fdr_bits = [
        datasets[name]["risk_control"][primary]["violation_rate"]
        for name in ("garcia", "bits_to_binders")
    ]
    fdr_bits = [x for x in fdr_bits if x is not None]
    fdr_max = max(fdr_bits) if fdr_bits else None
    cross = {name: _min_precision_gain(datasets[name]) for name in ("garcia", "bits_to_binders")}
    cross = {k: v for k, v in cross.items() if v is not None}

    meets_precision = gp is not None and gp >= 0.12
    meets_beta = beta_min is not None and beta_min >= 0.25
    infeasible_legs = []
    for ds_name in ("garcia", "bits_to_binders"):
        for metric in ("beta", "nonhelical"):
            f = datasets[ds_name]["feasibility_ceiling"]["A2_equal_rate"][metric]
            if f is not None and f["feasible"] is False:
                infeasible_legs.append(f"{ds_name}:{metric}")
    if infeasible_legs:
        status = "INFEASIBLE_AT_15PCT_FOR_EQUAL_RATE"
    elif meets_precision and meets_beta:
        status = "A4_1A_THRESHOLDS_MET_EXPLORATORY"
    elif meets_beta:
        status = "A4_PRECISION_BELOW_1A_THRESHOLD"
    elif meets_precision:
        status = "A4_RECALL_BELOW_1A_THRESHOLD"
    else:
        status = "A4_DOES_NOT_MEET_1A_THRESHOLDS"

    payload = {
        "analysis": "A4-block exploratory ablation (post-hoc; design frozen before execution; not a gate rerun)",
        "design_freeze": "docs/archive/13_V3.3_WP2-2c_A4block_每关特征子集与簇内校准_20261129.md",
        "primary_row": primary,
        "participation": PARTICIPATION,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        "bootstrap_seed": SEED,
        "null_rounds": args.null_rounds,
        "gpu_hours_used": 0.0,
        "status": status,
        "infeasible_legs": infeasible_legs,
        "thresholds_descriptive": {
            "precision_met": bool(meets_precision),
            "recall_met": bool(meets_beta),
            "recall_legs_complete": bool(beta_complete),
        },
        "gate_1a_criteria_if_a4_were_headline": {
            "precision_gain_min_relative_garcia": gp,
            "beta_nonhelical_recall_gain_min_relative_garcia_and_b2b": beta_min,
            "held_out_group_fdr_violation_rate_max": fdr_max,
            "fdr_status": {
                name: datasets[name]["risk_control"][primary]["status"]
                for name in ("garcia", "bits_to_binders")
            },
            "precision_gain_cross_table_min": min(cross.values()) if cross else None,
            "note": (
                "Gate 1a definitions reused verbatim (precision on Garcia; beta/non-helical "
                "recall min over Garcia and B2B). This is a descriptive threshold check on an "
                "exploratory row, not a confirmatory gate rerun; the pairwise Gate 1b criterion "
                "is unchanged at -0.0208 and still fails, so Gate 1 remains PIVOT."
            ),
        },
        "datasets": datasets,
        "notes": [
            "A4-block is post-hoc and exploratory; Gate 1a/1b results and artifacts are unchanged.",
            "The stage feature blocks were frozen in code before the run but chosen after seeing Gate 1a; they are not pre-registered.",
            "Within-cluster percentile/robust-z are label-free but batch-transductive: a row's score depends on its cluster-mates and cluster size, so single-row deployment is undefined.",
            "Global top-k on within-cluster percentiles behaves like a soft equal-per-cluster quota and discards cluster prevalence by design.",
            "Preprocessing (median, mean, sd) is fitted inside every training fold; no full-table standardisation.",
            "A3_single_loco_platt is retained for continuity with docs/10 but is not fully fold-disjoint; A3_double_cf_platt uses leave-two-clusters-out cross-fitting.",
            "Risk-control LTT on A1/A4_block_pct consumes single-LOCO scores and has the same second-order leak; A4_block_platt uses double-CF scores. All rows return zero coverage, so the LTT status is 'not evaluable', not a pass.",
            "Strict folds: no fallback to all rows; groups with <30 training rows or a single staged outcome are excluded and reported.",
            "The cluster bootstrap recomputes the global top-k inside each resampled cluster draw but does not refit models; a fixed-mask conditional interval is reported alongside.",
            "The external MGnify/RFdiffusion anchor is not used anywhere in A4 (sequence-identity disjointness unverified).",
            "B2B stores pLDDT on a 0-1 scale and it is multiplied by 100 before the high-pLDDT KE-decoy proxy (threshold 90); Overath proxy sequences use the binder chain A_seq, not the target chain B_seq.",
            "Overath is a normalisation-only sensitivity table, not a Gate 1a table and not independent confirmation of the feature blocks.",
            "B2B remains a weak-signal, composition-dominated table (prevalence 0.0587); its A4 numbers are descriptive only.",
        ],
    }

    out_path.write_text(json.dumps(_sanitize(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[WRITE] {out_path}")
    for ds_name, ds in datasets.items():
        print(
            f"\n== {ds_name}: n={ds['n_rows']} groups={ds['n_groups']} "
            f"pos={ds['n_positive']} excluded={ds['excluded_groups']}"
        )
        for row_name, row in ds["rows"].items():
            print(
                f"  {row_name:26s} P={row['precision']:.3f} AP={row['average_precision']:.3f} "
                f"APt={row['average_precision_tie_aware']:.3f} AUC={row['auc']:.3f} "
                f"sel={row['selected']:5d} FDR={row['selective_fdr']:.3f} "
                f"betaR={row['beta_proxy_recall']} nonhelR={row['nonhelical_proxy_recall']}"
            )
        rc = ds["risk_control"][primary]
        print(
            f"  risk-control[{primary}]: status={rc['status']} coverage={rc['mean_coverage']:.3f} "
            f"violation={rc['violation_rate']}"
        )
    print(
        f"\n[STATUS] {status} precision={gp} beta_min={beta_min} fdr_max={fdr_max} "
        f"cross={payload['gate_1a_criteria_if_a4_were_headline']['precision_gain_cross_table_min']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
