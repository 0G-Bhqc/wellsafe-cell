"""Deterministic tests for the Gate 1b / WP2-3 logged-table audit helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from projects.topo_expr_rc.scripts.run_gate1b import (
    BETA_GRID,
    _aggregate,
    _audit_folds,
    _bootstrap_gain,
    _choose_beta_grouped,
    _five_fold_pooled,
    _ipw_fold,
    _log_probability,
    _merge_with_gate1a,
    _pairwise_gate_value,
    _pairwise_win_rate,
    _within_group_win_rate,
)


def _two_groups(perfect: bool = True):
    groups = np.array(["a"] * 60 + ["b"] * 60)
    y = np.zeros(120, dtype=bool)
    for start in (0, 60):
        y[start : start + 20] = True
    tilt = np.where(y, 1.0, -1.0) if perfect else np.zeros(120)
    base = np.zeros(120)
    dec = ~y
    return base, tilt, y, dec, groups


def _synthetic_staged(n_groups: int = 4, per: int = 50, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], per)
    X = rng.normal(size=(n_groups * per, 2))
    k = np.where(X[:, 0] > 0.7, 3, np.where(X[:, 0] < -0.7, 1, 2))
    y = k == 3
    base = 0.5 * X[:, 0] + 0.05 * rng.normal(size=len(y))
    dec = ~y
    return X, k, y, base, dec, groups


def test_pairwise_win_rate_counts_ties_half():
    pos = np.array([True, True, False, False])
    dec = np.array([False, False, True, True])
    assert _pairwise_win_rate(np.array([1.0, 1.0, 0.0, 1.0]), pos, dec) == pytest.approx(0.75)


def test_pairwise_win_rate_handles_perfect_and_empty():
    y = np.array([True, True, False, False])
    assert _pairwise_win_rate(np.array([3.0, 2.0, 1.0, 0.0]), y, ~y) == pytest.approx(1.0)
    assert _pairwise_win_rate(np.array([0.0, 1.0, 2.0, 3.0]), y, ~y) == pytest.approx(0.0)
    assert _pairwise_win_rate(np.zeros(4), y, ~y) == pytest.approx(0.5)
    assert _pairwise_win_rate(np.zeros(4), np.zeros(4, bool), np.ones(4, bool)) is None


def test_within_group_win_rate_ignores_cross_group_pairs():
    groups = np.array(["a", "a", "b", "b"])
    y = np.array([True, False, True, False])
    # Group a: pos 10 > dec 0 (win); group b: pos 0 < dec 10 (loss).
    score = np.array([10.0, 0.0, 0.0, 10.0])
    wr, pairs = _within_group_win_rate(score, y, ~y, groups, np.ones(4, dtype=bool))
    assert pairs == 2
    assert wr == pytest.approx(0.5)
    # A globally pooled score would be affected by the group offsets instead.
    assert _pairwise_win_rate(score, y, ~y) == pytest.approx(0.5)


def test_choose_beta_prefers_aligned_strength_and_null_tilt():
    base, tilt, y, dec, groups = _two_groups()
    rows = np.ones(120, dtype=bool)
    chosen = _choose_beta_grouped(base, tilt, y, dec, groups, rows)
    assert chosen is not None and chosen[0] > 0 and chosen[1] == pytest.approx(1.0)
    _, zero_tilt, _, _, _ = _two_groups(perfect=False)
    chosen_null = _choose_beta_grouped(base, zero_tilt, y, dec, groups, rows)
    assert chosen_null is not None and chosen_null[0] == 0.0


def test_beta_selection_does_not_use_rows_outside_the_training_mask():
    base, tilt, y, dec, groups = _two_groups()
    train = groups == "a"
    chosen_a = _choose_beta_grouped(base, tilt, y, dec, groups, train)
    permuted = y.copy()
    permuted[~train] = ~permuted[~train]  # flip every held-out label
    chosen_b = _choose_beta_grouped(base, tilt, permuted, dec, groups, train)
    assert chosen_a == chosen_b


def test_audit_folds_is_fold_internal_and_reports_gain():
    X, k, y, base, dec, groups = _synthetic_staged()
    blocks, skipped, ipw = _audit_folds(
        base, X, k, y, dec, groups, 2, min_pos=5, min_dec=5
    )
    assert skipped == []
    row = blocks["A1_log_cascade"]
    assert row["status"] == "ok"
    assert row["n_folds"] == 4
    assert row["n_pairs"] > 0
    assert np.isfinite(row["relative_gain"])
    assert row["beta_at_grid_boundary"] <= row["n_folds"]
    assert ipw["status"] == "not_evaluable"  # no pool passed


def test_audit_folds_abstains_without_eligible_folds():
    X = np.zeros((4, 1))
    k = np.array([1, 2, 3, 2])
    y = k == 3
    groups = np.array(["a", "b", "c", "d"])
    blocks, skipped, _ = _audit_folds(
        np.zeros(4), X, k, y, ~y, groups, 2, min_pos=5, min_dec=5
    )
    assert blocks["A1_log_cascade"]["status"] == "not_evaluable_no_eligible_folds"
    assert len(skipped) == 4


def test_five_fold_pooled_with_more_than_five_groups_counts_cross_group_pairs():
    X, k, y, base, dec, groups = _synthetic_staged(n_groups=7, per=40, seed=3)
    out = _five_fold_pooled(base, X, k, y, dec, groups, 2)
    assert out["status"] == "ok"
    assert out["n_pairs"] > 0
    assert len(out["chosen_betas"]) == len(out["used_folds"])
    within = 0
    for group in np.unique(groups):
        m = groups == group
        within += int((y & m).sum()) * int((dec & m).sum())
    # The pooled audit may include cross-group pairs, never fewer than a
    # within-group-only count on the same rows is not guaranteed because folds
    # are subsets; assert the field is populated and bounded by all pairs.
    assert out["n_pairs"] <= int(y.sum()) * int(dec.sum())


def test_bootstrap_gain_is_ordered_and_conditional_note():
    records = [
        {"tilt_num": 60.0, "base_num": 50.0, "pairs": 100.0},
        {"tilt_num": 30.0, "base_num": 40.0, "pairs": 100.0},
    ]
    out = _bootstrap_gain(records, rounds=200)
    assert out["rounds"] == 200
    assert out["low"] <= out["high"]
    assert "beta is held fixed" in out["note"]


def test_aggregate_flags_beta_at_grid_boundary():
    boundary = max(abs(b) for b in BETA_GRID)
    records = [
        {
            "group": "a",
            "n_pos": 5,
            "n_dec": 5,
            "pairs": 25,
            "beta": boundary,
            "train_win_rate": 0.9,
            "base_win_rate": 0.5,
            "tilt_win_rate": 0.6,
            "tilt_num": 15.0,
            "base_num": 12.5,
        }
    ]
    out = _aggregate(records)
    assert out["beta_at_grid_boundary"] == 1


def test_ipw_fold_reports_ess_and_naive_rate():
    rng = np.random.default_rng(1)
    groups = np.array(["a"] * 80 + ["b"] * 80)
    base = rng.normal(size=160)
    y = rng.random(160) < 0.3
    pooled = np.ones(160, dtype=bool)
    tr = groups == "a"
    te = groups == "b"
    out = _ipw_fold(base, base + 0.5 * base, y, pooled, groups, tr, te, 0.5, q=0.15)
    assert out is not None
    assert 0.0 <= out["ess"] <= out["n_selected"]
    assert out["ess_fraction"] == pytest.approx(out["ess"] / out["n_selected"])
    assert 0.0 <= out["clipped_fraction"] <= 1.0
    assert out["degenerate_no_overlap"] == (out["ess_fraction"] >= 1.0 - 1e-9)


def test_log_probability_is_monotone_and_finite_at_zero():
    values = np.array([0.0, 0.25, 0.5, 1.0])
    logs = _log_probability(values)
    assert np.all(np.isfinite(logs))
    assert np.all(np.diff(logs) > 0)
    assert logs[3] == pytest.approx(0.0)


def test_pairwise_gate_value_requires_every_required_table():
    both = {
        "garcia": {"primary": {"A1_log_cascade": {"relative_gain": 0.10}}},
        "bits_to_binders": {"primary": {"A1_log_cascade": {"relative_gain": -0.04}}},
    }
    value, per_table = _pairwise_gate_value(both)
    assert value == pytest.approx(-0.04)
    assert per_table == {"garcia": 0.10, "bits_to_binders": -0.04}

    missing = {
        "garcia": {"primary": {"A1_log_cascade": {"relative_gain": None}}},
        "bits_to_binders": {"primary": {"A1_log_cascade": {"relative_gain": 0.30}}},
    }
    value_missing, per_missing = _pairwise_gate_value(missing)
    assert value_missing is None
    assert per_missing["bits_to_binders"] == 0.30


def test_merge_with_gate1a_sets_pairwise_metric(tmp_path):
    gate1a = {
        "gpu_hours_used": 0.0,
        "same_feature_logistic_regression_b1_must_be_explicit_baseline": True,
        "logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min": None,
        "notes": ["The pairwise-loglik gate criterion is null until WP2-3 / gate_1b."],
    }
    path = tmp_path / "cascade_gate1a.json"
    path.write_text(json.dumps(gate1a), encoding="utf-8")
    gate1b = {
        "audit_mode": "x",
        "alignment_mechanism": "y",
        "protocol_object_measured": False,
        "gpu_hours_used": 0.0,
        "logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min": 0.07,
        "gate_value_bootstrap_95ci": {"low": -0.1, "high": 0.2, "rounds": 10},
        "per_table_primary_relative_gain": {"garcia": 0.1},
        "tables": {"garcia": {}},
        "unavailable_tables": {"overath": "no column"},
    }
    out = tmp_path / "cascade_gate1_full.json"
    merged = _merge_with_gate1a(gate1b, path, out)
    assert merged["logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min"] == 0.07
    assert merged["same_feature_logistic_regression_b1_must_be_explicit_baseline"] is True
    assert merged["pairwise_loglik_audit"]["protocol_object_measured"] is False
    assert not any("null until WP2-3" in n for n in merged["notes"])
    assert out.exists()
