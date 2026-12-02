"""Deterministic tests for the coverage-first LTT sweep helpers."""

from __future__ import annotations

import numpy as np
import pytest

from projects.topo_expr_rc.scripts.run_coverage_sweep import (
    _load_overath,
    _oracle_binomial,
    _oracle_coverage,
    _pooled,
    _rank_auc,
    _scan_with_floor,
    _within_pairs,
)


def test_within_pairs_are_disjoint_and_cover_each_large_group():
    groups = np.array(["a"] * 30 + ["b"] * 10)
    pairs = list(_within_pairs(groups))
    assert len(pairs) == 1  # group b is below the 20-row floor
    name, test, cal = pairs[0]
    assert name == "a"
    assert int(test.sum()) == 15 and int(cal.sum()) == 15
    assert not np.any(test & cal)
    assert int((test | cal).sum()) == 30
    # The split is deterministic even/odd by position within the group.
    assert cal[:30][::2].all() and test[:30][1::2].all()


def test_oracle_binomial_finds_a_pure_head():
    groups = np.array(["a"] * 50 + ["b"] * 50)
    # Each group has 20 positives ranked first, 30 negatives after.
    y = np.zeros(100, dtype=bool)
    for start in (0, 50):
        y[start : start + 20] = True
        y[start + 20 : start + 50] = False
    scores = np.zeros(100)
    for start in (0, 50):
        scores[start : start + 20] = np.linspace(10.0, 5.0, 20)
        scores[start + 20 : start + 50] = np.linspace(4.0, 0.0, 30)
    res = _oracle_binomial(scores, y, groups, alpha=0.15)
    assert res["coverage"] == pytest.approx(0.4)
    assert res["n_folds_pass"] == 2


def test_oracle_binomial_rejects_a_signal_free_score():
    groups = np.array(["a"] * 50 + ["b"] * 50)
    y = np.zeros(100, dtype=bool)
    scores = np.linspace(1.0, 0.0, 100)
    res = _oracle_binomial(scores, y, groups, alpha=0.15)
    assert res["coverage"] == 0.0
    assert res["n_folds_pass"] == 0
    assert res["first_prefix_p_value_median"] == pytest.approx(1.0)


def test_oracle_coverage_uses_empirical_fdr_and_min_support():
    groups = np.array(["a"] * 50 + ["b"] * 50)
    y = np.zeros(100, dtype=bool)
    for start in (0, 50):
        y[start : start + 20] = True
    scores = np.zeros(100)
    for start in (0, 50):
        scores[start : start + 20] = np.linspace(10.0, 5.0, 20)
        scores[start + 20 : start + 50] = np.linspace(4.0, 0.0, 30)
    res = _oracle_coverage(scores, y, groups, alpha=0.15)
    # The 20-row pure head can be extended to m=23 (3/23 = 0.130 <= 0.15).
    assert res["coverage"] == pytest.approx(0.46)


def test_load_overath_filters_unlabelled_and_maps_stages(tmp_path):
    import pandas as pd

    rows = pd.DataFrame(
        {
            "binder_id": ["b1", "b2", "b3"],
            "target_id": ["T1", "T1", "T2"],
            "binder": [True, False, None],
            "A_seq": ["WWWW", "YYYY", "PPPP"],
            "B_seq": ["ACDE", "GGGG", "KKKK"],
            "af2_plddt_binder": [80.0, 70.0, 60.0],
            "af2_pae_interaction": [5.0, 10.0, 15.0],
            "boltz1_iptm_avg": [0.8, 0.4, 0.6],
        }
    )
    overath_dir = tmp_path / "raw" / "overath"
    overath_dir.mkdir(parents=True)
    rows.to_csv(overath_dir / "final_dataset.csv", index=False)

    df, X, k, y, groups, n_stages = _load_overath(tmp_path)
    assert len(df) == 2 and n_stages == 1
    assert y.tolist() == [True, False]
    assert k.tolist() == [2, 1]  # 2 = survived, 1 = failed stage 1
    assert groups.tolist() == ["T1", "T1"]
    assert X.shape == (2, 3)


def test_rank_auc_handles_perfect_and_tied_scores():
    y = np.array([True, True, False, False])
    assert _rank_auc(y, np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(1.0)
    assert _rank_auc(y, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.0)
    assert _rank_auc(y, np.zeros(4)) == pytest.approx(0.5)
    assert _rank_auc(np.zeros(4, dtype=bool), np.arange(4.0)) is None


def test_scan_with_floor_respects_the_floor():
    y = np.zeros(200, dtype=bool)
    y[:50] = True
    scores = np.linspace(100.0, 0.0, 200)
    assert _scan_with_floor(scores, y, alpha=0.15, floor=15) is not None
    assert _scan_with_floor(scores, y, alpha=0.15, floor=1000) is None


def test_pooled_handles_zero_selection():
    records = [
        {"n_test": 10, "n_selected": 0, "n_tp": 0,
         "n_beta_selected": 0, "n_nonhel_selected": 0, "fdr": 0.0, "coverage": 0.0},
        {"n_test": 10, "n_selected": 0, "n_tp": 0,
         "n_beta_selected": 0, "n_nonhel_selected": 0, "fdr": 0.0, "coverage": 0.0},
    ]
    out = _pooled(records, beta_n=5, nonhel_n=5, alpha=0.15)
    assert out["coverage"] == 0.0
    assert out["fdr"] is None
    assert out["fold_violation_rate"] is None
    assert out["n_selected"] == 0
