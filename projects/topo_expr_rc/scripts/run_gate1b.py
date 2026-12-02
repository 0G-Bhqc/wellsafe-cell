#!/usr/bin/env python3
"""Gate 1b / WP2-3: offline logged-table policy audit against the base MPNN.

The protocol asks for an *aligned* SolubleMPNN / ESM3-open policy to beat the
base MPNN on logged positive-vs-decoy rows, without sampling new sequences.
Training that alignment needs ~20-35 GPUh, which is outside this repository's
zero-GPU constraint, so this script implements the CPU-feasible proxy:

    log pi_tilt(s | x)  =  log pi_base(s | x) + beta * S_cas(s, x)

with ``S_cas`` the Theorem-2A serial log-cascade score and ``beta`` selected on
the *training* groups only.  The protocol object (a fine-tuned alignment head)
is **not** measured here; ``protocol_object_measured`` is false in the output.

Base scores come only from columns the public tables already ship:

* Garcia: ``MPNN Score`` is a ProteinMPNN negative log-likelihood (lower is
  better), so ``log pi_base = -MPNN Score``.  It is already per-residue.
* Bits to Binders: ``boltz_autoregwithseq_solublempnn`` /
  ``..._proteinmpnn`` are LigandMPNN ``mean_of_probs`` values, i.e. a mean
  per-residue *probability* in [0, 1].  A conditional log-likelihood is not
  recoverable from them, so the base log-score is ``log(clip(p))``.  Note
  ``log(mean p)`` is an upper bound on the mean log-probability and is only a
  log-score proxy; the JSON says so explicitly.  ``esm2_binder_LL_car_target``
  is a genuine conditional log-likelihood and is audited as a separate base.

Evaluation protocol (all fold-internal, no held-out labels):

1. For every held-out group, fit the staged cascade and the additive logistic
   on the other groups only, then score *all* rows with that fit.  This removes
   the nested cross-validation leak where a held-out group's labels could
   influence another group's out-of-fold score.
2. Select ``beta`` by the pair-weighted *within-group* win rate on the training
   groups (the same estimand as the reported held-out rate; a pooled objective
   is inflated by group-level score offsets).
3. Report the pair-weighted within-held-out-group win rate.  A grouped 5-fold
   block that pools cross-group pairs is kept as a sensitivity.
4. Cluster bootstrap (1,000 rounds, seed 42) over folds, with each fold's
   selected beta held fixed; the interval is therefore conditional on the
   per-fold beta map and does not propagate beta-selection uncertainty.

No sequence model is evaluated; no GPU is used.  Pairwise win rate is the
probability that a positive outranks a decoy (ties count 1/2), computed with an
exact rank count rather than materialising pairs.  Inside a fold it equals the
binary AUROC.

Outputs ``outputs/cascade_gate1b.json`` and, with ``--merge-with-gate1a``, the
combined ``outputs/cascade_gate1_full.json`` consumed by
``scripts/evaluate_gate.py --gate gate_1``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    additive_score,
    fit_additive_logistic,
    fit_staged_cascade,
    worst_rank_score,
)
from projects.topo_expr_rc.src.metrics import relative_gain  # noqa: E402
from projects.topo_expr_rc.src.operators import clipped_hajek_ipw  # noqa: E402
from projects.topo_expr_rc.scripts.run_gate1a import (  # noqa: E402
    _load_b2b,
    _load_garcia,
    _sanitize,
)

# Symmetric grid around zero (the tilt may disagree with the cascade direction);
# iterated by increasing |beta| so exact ties prefer the null tilt.
BETA_GRID: tuple[float, ...] = (
    0.0,
    -0.02,
    0.02,
    -0.05,
    0.05,
    -0.1,
    0.1,
    -0.2,
    0.2,
    -0.5,
    0.5,
    -1.0,
    1.0,
    -2.0,
    2.0,
)
WIDE_BETA_GRID: tuple[float, ...] = BETA_GRID + (-4.0, 4.0, -8.0, 8.0)
MIN_POS_PER_FOLD = 5
MIN_DEC_PER_FOLD = 5
BOOTSTRAP_ROUNDS = 1000
SEED = 42
IPW_Q = 0.15
IPW_MAX_WEIGHT = 10.0

B2B_BASE_COLUMNS: tuple[str, ...] = (
    "boltz_autoregwithseq_solublempnn",
    "boltz_autoregwithseq_proteinmpnn",
    "esm2_binder_LL_car_target",
)

POLICY_KEYS: tuple[str, ...] = (
    "A1_log_cascade",
    "B1_same_feature_additive",
    "B2_worst_rank",
)

REQUIRED_TABLES: tuple[str, ...] = ("garcia", "bits_to_binders")

BOOTSTRAP_NOTE = (
    "Cluster bootstrap over folds; each fold's selected beta is held fixed, so the "
    "interval is conditional on the per-fold beta map and does not propagate "
    "beta-selection uncertainty."
)


def _pairwise_win_rate(score: np.ndarray, pos_mask: np.ndarray, dec_mask: np.ndarray) -> float | None:
    """Exact ``P(score_pos > score_decoy)`` with ties counted as 1/2."""
    s = np.asarray(score, dtype=np.float64)
    pos = s[pos_mask]
    neg = s[dec_mask]
    if len(pos) == 0 or len(neg) == 0:
        return None
    neg_sorted = np.sort(neg)
    below = np.searchsorted(neg_sorted, pos, side="left")
    at_or_below = np.searchsorted(neg_sorted, pos, side="right")
    wins = float(below.sum()) + 0.5 * float((at_or_below - below).sum())
    return float(wins / (len(pos) * len(neg)))


def _within_group_win_rate(
    score: np.ndarray,
    y: np.ndarray,
    dec: np.ndarray,
    groups: np.ndarray,
    rows: np.ndarray,
) -> tuple[float | None, int]:
    """Pair-weighted win rate using only pairs inside each group of ``rows``."""
    total = 0.0
    pairs = 0
    for group in pd.unique(groups[rows]):
        m = rows & (groups == group)
        wr = _pairwise_win_rate(score, y & m, dec & m)
        if wr is None:
            continue
        p = int((y & m).sum()) * int((dec & m).sum())
        total += wr * p
        pairs += p
    if pairs == 0:
        return None, 0
    return float(total / pairs), int(pairs)


def _choose_beta_grouped(
    base: np.ndarray,
    tilt: np.ndarray,
    y: np.ndarray,
    dec: np.ndarray,
    groups: np.ndarray,
    rows: np.ndarray,
    betas: tuple[float, ...] = BETA_GRID,
) -> tuple[float, float] | None:
    """Pick the tilt strength with the best within-group training win rate."""
    best: tuple[float, float] | None = None
    for beta in sorted(betas, key=abs):
        wr, _ = _within_group_win_rate(base + beta * tilt, y, dec, groups, rows)
        if wr is None:
            continue
        if best is None or wr > best[1] + 1e-12:
            best = (float(beta), float(wr))
    return best


def _bootstrap_gain(records: list[dict], rounds: int = BOOTSTRAP_ROUNDS, seed: int = SEED) -> dict:
    """Group-level bootstrap CI for the pair-weighted relative gain."""
    if not records:
        return {"low": None, "high": None, "rounds": 0, "note": BOOTSTRAP_NOTE}
    tilt = np.array([r["tilt_num"] for r in records], dtype=np.float64)
    base = np.array([r["base_num"] for r in records], dtype=np.float64)
    den = np.array([r["pairs"] for r in records], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(records), size=(rounds, len(records)))
    t = tilt[idx].sum(axis=1) / den[idx].sum(axis=1)
    b = base[idx].sum(axis=1) / den[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (t - b) / b
    rel = rel[np.isfinite(rel)]
    if rel.size == 0:
        return {"low": None, "high": None, "rounds": int(rounds), "note": BOOTSTRAP_NOTE}
    return {
        "low": float(np.percentile(rel, 2.5)),
        "high": float(np.percentile(rel, 97.5)),
        "rounds": int(rounds),
        "note": BOOTSTRAP_NOTE,
    }


def _joint_min_bootstrap(
    records_by_table: dict[str, list[dict]],
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = SEED,
) -> dict:
    """Bootstrap the *minimum* over tables, resampling each table's folds."""
    usable = {k: v for k, v in records_by_table.items() if v}
    if len(usable) < 2:
        return {"low": None, "high": None, "rounds": 0, "note": BOOTSTRAP_NOTE}
    rng = np.random.default_rng(seed)
    per_table: list[np.ndarray] = []
    for records in usable.values():
        tilt = np.array([r["tilt_num"] for r in records], dtype=np.float64)
        base = np.array([r["base_num"] for r in records], dtype=np.float64)
        den = np.array([r["pairs"] for r in records], dtype=np.float64)
        idx = rng.integers(0, len(records), size=(rounds, len(records)))
        t = tilt[idx].sum(axis=1) / den[idx].sum(axis=1)
        b = base[idx].sum(axis=1) / den[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_table.append((t - b) / b)
    stacked = np.vstack(per_table)
    keep = np.all(np.isfinite(stacked), axis=0)
    if not keep.any():
        return {"low": None, "high": None, "rounds": int(rounds), "note": BOOTSTRAP_NOTE}
    mins = stacked[:, keep].min(axis=0)
    return {
        "low": float(np.percentile(mins, 2.5)),
        "high": float(np.percentile(mins, 97.5)),
        "rounds": int(rounds),
        "note": BOOTSTRAP_NOTE,
    }


def _aggregate(records: list[dict], betas: tuple[float, ...] = BETA_GRID) -> dict:
    """Pair-weighted fold aggregate plus macro AUC and a cluster bootstrap CI."""
    boundary = max(abs(b) for b in betas)
    if not records:
        return {
            "status": "not_evaluable_no_eligible_folds",
            "n_folds": 0,
            "n_pairs": 0,
            "base_win_rate": None,
            "tilt_win_rate": None,
            "absolute_gain": None,
            "relative_gain": None,
            "stratified_auc_macro": {"base": None, "tilt": None},
            "bootstrap_95ci_relative_gain": {"low": None, "high": None, "rounds": 0, "note": BOOTSTRAP_NOTE},
            "beta_counts": {},
            "beta_at_grid_boundary": 0,
            "per_fold": [],
        }
    total_pairs = float(sum(r["pairs"] for r in records))
    base_wr = float(sum(r["base_num"] for r in records) / total_pairs)
    tilt_wr = float(sum(r["tilt_num"] for r in records) / total_pairs)
    beta_counts: dict[str, int] = {}
    for r in records:
        key = f"{r['beta']:+.2f}"
        beta_counts[key] = beta_counts.get(key, 0) + 1
    # Within every fold the positive-vs-decoy win rate is exactly the binary
    # AUROC of that fold, so the unweighted fold mean is the stratified AUROC.
    macro_auc = {
        "base": float(np.mean([r["base_win_rate"] for r in records])),
        "tilt": float(np.mean([r["tilt_win_rate"] for r in records])),
    }
    return {
        "status": "ok",
        "n_folds": len(records),
        "n_pairs": int(total_pairs),
        "base_win_rate": base_wr,
        "tilt_win_rate": tilt_wr,
        "absolute_gain": float(tilt_wr - base_wr),
        "relative_gain": relative_gain(tilt_wr, base_wr),
        "stratified_auc_macro": macro_auc,
        "bootstrap_95ci_relative_gain": _bootstrap_gain(records),
        "beta_counts": beta_counts,
        "beta_at_grid_boundary": int(sum(abs(r["beta"]) >= boundary - 1e-12 for r in records)),
        "per_fold": records,
    }


def _fold_trainable(k: np.ndarray, y: np.ndarray, tr: np.ndarray) -> bool:
    if int(tr.sum()) < 30 or len(np.unique(y[tr])) < 2:
        return False
    observed = k[tr][k[tr] >= 0]
    return len(np.unique(observed)) >= 2


def _fit_fold_scores(
    X: np.ndarray,
    k: np.ndarray,
    y: np.ndarray,
    n_stages: int,
    tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the cascade and additive model on ``tr``; score *all* rows."""
    model = fit_staged_cascade(X[tr], k[tr], n_stages)
    stage_logits = model.stage_logits(X)
    casc = np.asarray(model.score(X), dtype=np.float64)
    w = fit_additive_logistic(X[tr], y[tr].astype(float))
    logit = np.asarray(additive_score(X, w), dtype=np.float64)
    return casc, logit, worst_rank_score(stage_logits)


def _fit_fold_scores_cached(
    cache: dict,
    key: tuple,
    X: np.ndarray,
    k: np.ndarray,
    y: np.ndarray,
    n_stages: int,
    tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache fold fits; the fit depends only on (X, k, y, n_stages, tr)."""
    if key not in cache:
        cache[key] = _fit_fold_scores(X, k, y, n_stages, tr)
    return cache[key]


def _ipw_fold(
    base: np.ndarray,
    aligned: np.ndarray,
    y: np.ndarray,
    pool: np.ndarray,
    groups: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    beta: float,
    *,
    q: float = IPW_Q,
    max_weight: float = IPW_MAX_WEIGHT,
) -> dict | None:
    """Clipped Hajek IPW diagnostic for the top-q aligned selection in one fold.

    Treatment is the top-q *within each group's eligible pool* by the aligned
    score.  The propensity model is a 1-D logistic map of the base score fitted
    on the eligible pool of the training groups (prevalence ~q, so the weights
    are not pinned at the clip ceiling by construction).  Selection is a
    deterministic threshold, so positivity is weak by design; ESS and the
    clipped-weight fraction are reported with every estimate.
    """
    treated = np.zeros(len(base), dtype=bool)
    for group in pd.unique(groups):
        pool_idx = np.flatnonzero(pool & (groups == group))
        if len(pool_idx) == 0:
            continue
        k = max(1, int(np.ceil(q * len(pool_idx))))
        top = pool_idx[np.argsort(-aligned[pool_idx], kind="stable")[:k]]
        treated[top] = True

    fit_rows = pool & tr
    if int(fit_rows.sum()) < 30 or len(np.unique(treated[fit_rows])) < 2:
        return None
    w = fit_additive_logistic(base[fit_rows, None], treated[fit_rows].astype(float))
    e = 1.0 / (1.0 + np.exp(-np.clip(w[0] + w[1] * base, -50.0, 50.0)))
    e = np.clip(e, 1e-6, 1.0 - 1e-6)
    sel = treated & pool & te
    n_selected = int(sel.sum())
    if n_selected == 0:
        return None
    raw = 1.0 / e[sel]
    est, ess = clipped_hajek_ipw(y[sel], raw, max_weight=max_weight)
    n_pos = int(y[sel].sum())
    return {
        "group": str(pd.unique(groups[te])[0]),
        "n_selected": n_selected,
        "n_pos_selected": n_pos,
        "naive_selected_rate": float(n_pos / n_selected),
        "ipw_success_rate": float(est),
        "ess": float(ess),
        "ess_fraction": float(ess / n_selected),
        "clipped_fraction": float(np.mean(raw > max_weight)),
        "degenerate_no_overlap": bool(ess >= n_selected - 1e-9),
        "beta": float(beta),
    }


def _audit_folds(
    base: np.ndarray,
    X: np.ndarray,
    k: np.ndarray,
    y: np.ndarray,
    dec: np.ndarray,
    groups: np.ndarray,
    n_stages: int,
    *,
    min_pos: int,
    min_dec: int,
    pool: np.ndarray | None = None,
    cache: dict | None = None,
    betas: tuple[float, ...] = BETA_GRID,
) -> tuple[dict[str, dict], list[str], dict]:
    """Leave-one-group-out audit with fold-internal model fits.

    Returns ``(policy_blocks, skipped_groups, ipw_block)``.
    """
    records: dict[str, list[dict]] = {name: [] for name in POLICY_KEYS}
    skipped: list[str] = []
    ipw_folds: list[dict] = []
    for group in sorted(pd.unique(groups)):
        te = groups == group
        tr = (~te) & (k >= 0)
        n_pos = int((y & te).sum())
        n_dec = int((dec & te).sum())
        if n_pos < min_pos or n_dec < min_dec:
            skipped.append(str(group))
            continue
        if not _fold_trainable(k, y, tr):
            skipped.append(str(group))
            continue

        casc, logit, worst = _fit_fold_scores_cached(
            cache if cache is not None else {},
            ("loo", str(group)),
            X,
            k,
            y,
            n_stages,
            tr,
        )
        tilts = {
            "A1_log_cascade": casc,
            "B1_same_feature_additive": logit,
            "B2_worst_rank": worst,
        }
        w_base = _pairwise_win_rate(base, y & te, dec & te)
        if w_base is None:
            skipped.append(str(group))
            continue
        chosen: dict[str, float] = {}
        for name, tilt in tilts.items():
            choice = _choose_beta_grouped(base, tilt, y, dec, groups, tr, betas=betas)
            if choice is None:
                continue
            beta, train_wr = choice
            w_tilt = _pairwise_win_rate(base + beta * tilt, y & te, dec & te)
            if w_tilt is None:
                continue
            chosen[name] = beta
            pairs = n_pos * n_dec
            records[name].append(
                {
                    "group": str(group),
                    "n_pos": n_pos,
                    "n_dec": n_dec,
                    "pairs": pairs,
                    "beta": beta,
                    "train_win_rate": train_wr,
                    "base_win_rate": w_base,
                    "tilt_win_rate": w_tilt,
                    "tilt_num": w_tilt * pairs,
                    "base_num": w_base * pairs,
                }
            )

        if pool is not None and "A1_log_cascade" in chosen:
            beta = chosen["A1_log_cascade"]
            rec = _ipw_fold(
                base,
                base + beta * casc,
                y,
                pool,
                groups,
                tr,
                te,
                beta,
            )
            if rec is not None:
                ipw_folds.append(rec)

    blocks = {name: _aggregate(rec, betas=betas) for name, rec in records.items()}
    if not ipw_folds:
        ipw = {"status": "not_evaluable", "n_folds": 0, "per_fold": []}
    else:
        total_ess = sum(r["ess"] for r in ipw_folds)
        pooled = (
            float(sum(r["ipw_success_rate"] * r["ess"] for r in ipw_folds) / total_ess)
            if total_ess > 0
            else None
        )
        naive = float(
            sum(r["naive_selected_rate"] * r["n_selected"] for r in ipw_folds)
            / sum(r["n_selected"] for r in ipw_folds)
        )
        ipw = {
            "status": "ok",
            "n_folds": len(ipw_folds),
            "ess_weighted_success_rate": pooled,
            "naive_selected_rate": naive,
            "median_ess": float(np.median([r["ess"] for r in ipw_folds])),
            "median_ess_fraction": float(np.median([r["ess_fraction"] for r in ipw_folds])),
            "n_degenerate_folds": int(sum(r["degenerate_no_overlap"] for r in ipw_folds)),
            "per_fold": ipw_folds,
            "note": (
                "Deterministic top-q selection has weak positivity; when ess_fraction is 1 "
                "the IPW estimate collapses to the naive selected rate and is not a "
                "propensity-corrected value."
            ),
        }
    return blocks, skipped, ipw


def _five_fold_pooled(
    base: np.ndarray,
    X: np.ndarray,
    k: np.ndarray,
    y: np.ndarray,
    dec: np.ndarray,
    groups: np.ndarray,
    n_stages: int,
    cache: dict | None = None,
) -> dict:
    """Grouped 5-fold audit that pools every test pair (cross-group included)."""
    unique = np.array(sorted(pd.unique(groups)))
    folds = {g: i % 5 for i, g in enumerate(unique)}
    fold_id = np.array([folds[g] for g in groups])
    tilt_num = base_num = pairs = 0.0
    chosen_betas: list[float] = []
    used_folds: list[int] = []
    for f in range(5):
        tr = (fold_id != f) & (k >= 0)
        te = fold_id == f
        if not _fold_trainable(k, y, tr):
            continue
        wp = int((y & te).sum())
        wd = int((dec & te).sum())
        if wp == 0 or wd == 0:
            continue
        casc, _, _ = _fit_fold_scores_cached(
            cache if cache is not None else {},
            ("5fold", f),
            X,
            k,
            y,
            n_stages,
            tr,
        )
        choice = _choose_beta_grouped(base, casc, y, dec, groups, tr)
        if choice is None:
            continue
        beta = choice[0]
        w_base = _pairwise_win_rate(base, y & te, dec & te)
        w_tilt = _pairwise_win_rate(base + beta * casc, y & te, dec & te)
        if w_base is None or w_tilt is None:
            continue
        chosen_betas.append(beta)
        used_folds.append(f)
        pairs += wp * wd
        base_num += w_base * wp * wd
        tilt_num += w_tilt * wp * wd
    if pairs == 0:
        return {
            "status": "not_evaluable_no_eligible_folds",
            "n_pairs": 0,
            "base_win_rate": None,
            "tilt_win_rate": None,
            "relative_gain": None,
            "chosen_betas": chosen_betas,
            "used_folds": used_folds,
        }
    base_wr = base_num / pairs
    tilt_wr = tilt_num / pairs
    return {
        "status": "ok",
        "n_pairs": int(pairs),
        "base_win_rate": float(base_wr),
        "tilt_win_rate": float(tilt_wr),
        "absolute_gain": float(tilt_wr - base_wr),
        "relative_gain": relative_gain(tilt_wr, base_wr),
        "chosen_betas": chosen_betas,
        "used_folds": used_folds,
    }


def _log_probability(values: np.ndarray) -> np.ndarray:
    """Log of a published mean per-residue probability (a log-score proxy)."""
    return np.log(np.clip(np.asarray(values, dtype=np.float64), 1e-12, 1.0))


def _garcia_audit(data_dir: str) -> dict:
    df, X, k, y, groups, n_stages = _load_garcia(data_dir)
    base = -df["MPNN Score"].to_numpy(dtype=np.float64)  # ProteinMPNN NLL -> log-likelihood
    dec_high = df["Predicted Success"].eq(True).to_numpy() & ~y
    dec_all = ~y
    cache: dict = {}
    primary, skipped, ipw = _audit_folds(
        base,
        X,
        k,
        y,
        dec_high,
        groups,
        n_stages,
        min_pos=2,
        min_dec=2,
        pool=np.ones(len(y), dtype=bool),
        cache=cache,
    )
    sensitivity, skipped_all, _ = _audit_folds(
        base, X, k, y, dec_all, groups, n_stages, min_pos=3, min_dec=3, cache=cache
    )
    primary["A1_five_fold_pooled"] = _five_fold_pooled(
        base, X, k, y, dec_high, groups, n_stages, cache=cache
    )
    wide, _, _ = _audit_folds(
        base,
        X,
        k,
        y,
        dec_high,
        groups,
        n_stages,
        min_pos=2,
        min_dec=2,
        cache=cache,
        betas=WIDE_BETA_GRID,
    )
    primary["A1_wide_beta_grid"] = wide["A1_log_cascade"]
    sensitivity["A1_five_fold_pooled"] = _five_fold_pooled(
        base, X, k, y, dec_all, groups, n_stages, cache=cache
    )
    return {
        "table": "garcia",
        "n_rows": int(len(y)),
        "n_groups": int(len(pd.unique(groups))),
        "n_positive": int(y.sum()),
        "base_policy": {
            "column": "MPNN Score",
            "orientation": "negated (ProteinMPNN score is a negative log-likelihood)",
            "per_residue": True,
            "log_likelihood": True,
        },
        "decoys": {
            "primary": "high-score waste: failures with Predicted Success == True",
            "sensitivity": "all failures (mixes recovery/expression stages)",
            "n_primary": int(dec_high.sum()),
            "n_sensitivity": int(dec_all.sum()),
        },
        "fold_thresholds": {
            "primary": {"min_pos": 2, "min_dec": 2},
            "sensitivity": {"min_pos": 3, "min_dec": 3},
        },
        "skipped_groups": {"primary": skipped, "sensitivity": skipped_all},
        "primary": primary,
        "sensitivity": sensitivity,
        "ipw_selection_sensitivity": ipw,
    }


def _b2b_audit(data_dir: str) -> dict:
    df, X, k, y, groups, n_stages = _load_b2b(data_dir, extra_columns=B2B_BASE_COLUMNS)
    # Recovery is the stage-1 boundary; the twist DNA-detection flag is upstream.
    rec = df["leah_12k_detected"].eq(True).to_numpy(dtype=bool)
    dec_rec = rec & ~y
    dec_all = ~y
    cache: dict = {}
    by_base: dict[str, dict] = {}
    for name, column in (
        ("solublempnn", "boltz_autoregwithseq_solublempnn"),
        ("proteinmpnn", "boltz_autoregwithseq_proteinmpnn"),
        ("esm2_conditional_ll", "esm2_binder_LL_car_target"),
    ):
        raw = df[column].to_numpy(dtype=np.float64)
        base = raw if name == "esm2_conditional_ll" else _log_probability(raw)
        primary, skipped, ipw = _audit_folds(
            base, X, k, y, dec_rec, groups, n_stages, min_pos=5, min_dec=5, pool=rec, cache=cache
        )
        sensitivity, skipped_all, _ = _audit_folds(
            base, X, k, y, dec_all, groups, n_stages, min_pos=5, min_dec=5, pool=rec, cache=cache
        )
        primary["A1_five_fold_pooled"] = _five_fold_pooled(
            base, X, k, y, dec_rec, groups, n_stages, cache=cache
        )
        wide, _, _ = _audit_folds(
            base,
            X,
            k,
            y,
            dec_rec,
            groups,
            n_stages,
            min_pos=5,
            min_dec=5,
            pool=rec,
            cache=cache,
            betas=WIDE_BETA_GRID,
        )
        primary["A1_wide_beta_grid"] = wide["A1_log_cascade"]
        sensitivity["A1_five_fold_pooled"] = _five_fold_pooled(
            base, X, k, y, dec_all, groups, n_stages, cache=cache
        )
        by_base[name] = {
            "column": column,
            "score_space": "conditional_log_likelihood" if name == "esm2_conditional_ll" else "log_mean_per_residue_probability",
            "recovered_not_up": primary,
            "all_not_up": sensitivity,
            "skipped_groups": {"primary": skipped, "sensitivity": skipped_all},
            "ipw_selection_sensitivity": ipw,
        }
    return {
        "table": "bits_to_binders",
        "n_rows": int(len(y)),
        "n_groups": int(len(pd.unique(groups))),
        "n_positive": int(y.sum()),
        "base_policy": {
            "column": "boltz_autoregwithseq_solublempnn",
            "orientation": (
                "log of the published LigandMPNN mean per-residue probability "
                "(mean_of_probs). This is a log-score proxy: log(mean p) is an "
                "upper bound on the mean log-probability, not a conditional "
                "log-likelihood."
            ),
            "per_residue": False,
            "log_likelihood": False,
        },
        "decoys": {
            "primary": "high-score waste: recovered (leah_12k_detected) but not enriched (fourclass != Up)",
            "sensitivity": "all non-Up rows (mixes in the recovery stage)",
            "n_primary": int(dec_rec.sum()),
            "n_sensitivity": int(dec_all.sum()),
        },
        "fold_thresholds": {
            "primary": {"min_pos": 5, "min_dec": 5},
            "sensitivity": {"min_pos": 5, "min_dec": 5},
        },
        "primary": by_base["solublempnn"]["recovered_not_up"],
        "by_base": by_base,
        "ipw_selection_sensitivity": by_base["solublempnn"]["ipw_selection_sensitivity"],
    }


def _pairwise_gate_value(tables: dict) -> tuple[float | None, dict]:
    """Worst required table's primary A1 relative gain (conservative headline).

    The gate is *not evaluable* if any required table's primary cell is missing;
    silently min-ing over the remaining tables would let a non-evaluable table
    drop out of the worst-case headline.
    """
    gains = {
        name: (block.get("primary") or {}).get("A1_log_cascade", {}).get("relative_gain")
        for name, block in tables.items()
    }
    if any(gains.get(name) is None for name in REQUIRED_TABLES):
        return None, gains
    return float(min(gains[name] for name in REQUIRED_TABLES)), gains


def _merge_with_gate1a(gate1b: dict, gate1a_path: Path, out_path: Path) -> dict:
    merged = json.loads(gate1a_path.read_text(encoding="utf-8"))
    merged["logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min"] = gate1b[
        "logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min"
    ]
    merged["pairwise_winrate_note"] = (
        "WP2-3 / gate_1b offline logged-table audit; CPU-only zero-shot cascade tilt. "
        "This is a proxy audit, not the protocol's fine-tuned alignment head "
        "(see outputs/cascade_gate1b.json)."
    )
    merged["pairwise_loglik_audit"] = {
        "audit_mode": gate1b["audit_mode"],
        "alignment_mechanism": gate1b["alignment_mechanism"],
        "protocol_object_measured": gate1b["protocol_object_measured"],
        "per_table_primary_relative_gain": gate1b["per_table_primary_relative_gain"],
        "gate_value_bootstrap_95ci": gate1b["gate_value_bootstrap_95ci"],
        "tables_audited": sorted(gate1b["tables"]),
        "unavailable": gate1b["unavailable_tables"],
        "gpu_hours_used": gate1b["gpu_hours_used"],
    }
    merged["notes"] = [
        n
        for n in merged.get("notes", [])
        if "pairwise-loglik gate criterion is null" not in n
    ] + [
        "Gate 1b is a CPU-only logged-column proxy audit; the protocol's GPU LoRA/DPO alignment head was not trained, so this is not a measurement of the aligned model.",
        "Overath and MGnify ship no per-sequence conditional log-likelihood or MPNN score column, so they cannot enter this audit.",
    ]
    out_path.write_text(json.dumps(_sanitize(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Gate 1b logged-table likelihood audit.")
    parser.add_argument("--data-dir", default=os.environ.get("AI4S_DATA_DIR", "./data"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--merge-with-gate1a", action="store_true")
    parser.add_argument("--gate1a", default=None)
    args = parser.parse_args()

    out_dir = Path(os.environ.get("AI4S_OUT_DIR", "./outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / "cascade_gate1b.json"

    tables = {
        "garcia": _garcia_audit(args.data_dir),
        "bits_to_binders": _b2b_audit(args.data_dir),
    }
    gate_value, per_table = _pairwise_gate_value(tables)
    gate_ci = _joint_min_bootstrap(
        {
            name: (block.get("primary") or {}).get("A1_log_cascade", {}).get("per_fold", [])
            for name, block in tables.items()
        }
    )

    gate1b = {
        "protocol_version": "3.2.0",
        "gate": "gate_1b",
        "gpu_hours_used": 0.0,
        "deterministic": True,
        "seed": SEED,
        "audit_mode": "offline_logged_columns_only (no new sampling, no model inference)",
        "protocol_object_measured": False,
        "alignment_mechanism": (
            "zero-shot log-cascade tilt log pi_base + beta * S_cas; beta chosen on the "
            "training groups' within-group pairs. GPU LoRA/DPO alignment is out of scope "
            "under the zero-GPU constraint, so this is a proxy, not the aligned model."
        ),
        "beta_grid": list(BETA_GRID),
        "beta_selection": (
            "pair-weighted within-training-group win rate over positive x decoy pairs; "
            "ties in win rate prefer the smaller |beta| (0 first)"
        ),
        "logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min": gate_value,
        "gate_value_bootstrap_95ci": gate_ci,
        "per_table_primary_relative_gain": per_table,
        "tables": tables,
        "unavailable_tables": {
            "overath": "no per-sequence conditional log-likelihood or MPNN score column in the 312-column table",
            "mgnify": "main 2.29M-row table has only sequence + dG; no model scores",
        },
        "metric_definition": (
            "Pairwise win rate = P(positive score > decoy score), ties 1/2, exact rank count. "
            "Headline per table is the pair-weighted within-held-out-group rate with beta fitted "
            "on the other groups' within-group pairs; the five-fold pooled block includes "
            "cross-group pairs and is a sensitivity. Relative gain = (aligned - base) / base. "
            "Inside a fold this win rate is exactly the binary AUROC, so stratified_auc_macro "
            "is its unweighted fold mean. The gate value is the minimum over the required "
            "tables' primary A1 cells and is not evaluable if any of them is missing."
        ),
        "multiplicity_note": (
            "Garcia x 2 decoy sets x 3 policies and B2B x 3 base columns x 2 decoy sets x "
            "3 policies are reported as an exploratory grid (24 scored cells). Only the "
            "pre-registered primary A1 cell per table enters the gate; the other cells are "
            "descriptive and are not multiplicity-adjusted."
        ),
        "notes": [
            "Every policy score is fold-internal: for each held-out group the cascade and "
            "additive models are fitted on the other groups only and then score all rows, so "
            "held-out labels cannot influence the scores used to select beta.",
            "Garcia's MPNN Score is a ProteinMPNN negative log-likelihood (lower = better), so it is negated; it is already per-residue.",
            "Bits to Binders' MPNN columns are LigandMPNN mean_of_probs (a mean per-residue probability), so the base log-score is log(p); log(mean p) is an upper bound on mean log p, not a conditional log-likelihood. ESM-2 is audited separately as a genuine conditional LL.",
            "The B2B stage outcome uses leah_12k_detected as the recovery boundary; DNA-detected-but-never-recovered designs are stage-1 failures, not stage-2 (enrichment) failures.",
            "Garcia's primary decoy set is the protocol's high-score waste set (Predicted Success=True failures); all failures are reported as a stage-mixed sensitivity.",
            "The clipped Hajek IPW block is a sensitivity diagnostic for policy value, not a Gate criterion; ESS, ESS/n and the clipped fraction are reported with every estimate.",
        ],
    }

    out_path.write_text(json.dumps(_sanitize(gate1b), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[WRITE] {out_path}")
    print(f"[GATE] pairwise win-rate gain over base MPNN = {gate_value}")
    print(f"[GATE-CI] joint min bootstrap = {gate_ci}")
    for name, block in tables.items():
        print(f"\n== {name}: n={block['n_rows']} groups={block['n_groups']} pos={block['n_positive']}")
        for policy in POLICY_KEYS:
            row = block["primary"][policy]
            print(
                f"  {policy:28s} base={row['base_win_rate']} tilt={row['tilt_win_rate']} "
                f"rel={row['relative_gain']} folds={row['n_folds']} pairs={row['n_pairs']}"
            )

    if args.merge_with_gate1a:
        gate1a_path = Path(args.gate1a) if args.gate1a else out_dir / "cascade_gate1a.json"
        merged_path = out_dir / "cascade_gate1_full.json"
        _merge_with_gate1a(gate1b, gate1a_path, merged_path)
        print(f"[MERGE] {merged_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
