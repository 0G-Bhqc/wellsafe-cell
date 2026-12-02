"""Deterministic tests for the A4 stage-block and cluster-normalisation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from projects.topo_expr_rc.src.a4 import (
    STAGE_FEATURE_BLOCKS_GARCIA,
    fit_staged_cascade_blocks,
    resolve_stage_blocks,
    selected_fraction_by_group,
    top_k_tie_diagnostics,
    within_group_percentile,
    within_group_robust_z,
)


def _synthetic_block_staged(n=600, seed=0):
    """Stage 1 depends on x0, stage 2 on x1; x2 is pure noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    v1 = 1.0 + 1.5 * X[:, 0]
    v2 = 0.5 + 1.5 * X[:, 1]
    p = 1.0 / (1.0 + np.exp(-np.column_stack([v1, v2])))
    u = rng.random((n, 2))
    k = np.where(u[:, 0] > p[:, 0], 1, np.where(u[:, 1] > p[:, 1], 2, 3))
    return X, k


def test_resolve_stage_blocks_maps_names_and_rejects_unknown():
    names = ("a", "b", "c")
    blocks = resolve_stage_blocks(names, (("b",), ("a", "c")))
    assert blocks == ((1,), (0, 2))
    with pytest.raises(ValueError, match="unknown features"):
        resolve_stage_blocks(names, (("z",),))
    with pytest.raises(ValueError, match="at least one feature"):
        resolve_stage_blocks(names, ((),))


def test_frozen_garcia_blocks_reference_known_features_and_are_distinct():
    from projects.topo_expr_rc.src.cascade_model import FEATURE_SPECS_GARCIA

    names = tuple(name for name, _ in FEATURE_SPECS_GARCIA)
    blocks = resolve_stage_blocks(names, STAGE_FEATURE_BLOCKS_GARCIA)
    assert len(blocks) == 4
    assert all(len(block) >= 1 for block in blocks)
    assert len({frozenset(block) for block in blocks}) == 4


def test_resolve_stage_blocks_rejects_duplicate_blocks():
    with pytest.raises(ValueError, match="identical feature block"):
        resolve_stage_blocks(("a", "b"), (("a",), ("a",)))


def test_block_cascade_has_structural_zeros_outside_its_block():
    X, k = _synthetic_block_staged()
    model = fit_staged_cascade_blocks(X, k, ((0,), (1,)))
    Z = model.zero_padded_betas()
    assert Z.shape == (2, 4)
    # Stage 1 may use only feature 0; stage 2 only feature 1.
    assert Z[0, 2] == 0.0 and Z[0, 3] == 0.0
    assert Z[1, 1] == 0.0 and Z[1, 3] == 0.0
    assert abs(Z[0, 1]) > 0.2 and abs(Z[1, 2]) > 0.2


def test_block_cascade_ignores_out_of_block_columns():
    X, k = _synthetic_block_staged()
    model = fit_staged_cascade_blocks(X, k, ((0,), (1,)))
    Xp = X.copy()
    Xp[:, 2] += 10.0  # column 2 is in no stage block
    assert np.allclose(model.stage_logits(X), model.stage_logits(Xp))
    assert np.allclose(model.score(X), model.score(Xp))


def test_block_cascade_orders_survivors_above_early_failures():
    X, k = _synthetic_block_staged()
    model = fit_staged_cascade_blocks(X, k, ((0,), (1,)))
    score = model.score(X)
    assert model.stage_logits(X).shape == (len(X), 2)
    assert score[k == 3].mean() > score[k == 1].mean()
    assert score[k == 2].mean() > score[k == 1].mean()


def test_block_cascade_skips_ambiguous_rows_but_still_scores_them():
    X, k = _synthetic_block_staged(n=300, seed=1)
    k = k.astype(np.int64)
    k[:5] = -1
    model = fit_staged_cascade_blocks(X, k, ((0,), (1,)))
    assert np.isfinite(model.score(X[:5])).all()


def test_within_group_percentile_is_cluster_local_and_tie_aware():
    s = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    g = np.array(["a", "a", "a", "b", "b", "b"])
    u = within_group_percentile(s, g)
    assert np.allclose(u[:3], [1 / 6, 3 / 6, 5 / 6])
    assert np.allclose(u[3:], [1 / 6, 3 / 6, 5 / 6])
    # The best row of each cluster gets the same percentile despite the scale gap.
    assert u[2] == u[5]
    assert np.all((u > 0.0) & (u < 1.0))

    ties = within_group_percentile(np.array([1.0, 1.0, 2.0]), np.array(["a"] * 3))
    assert ties[0] == ties[1] == pytest.approx(1 / 3)
    assert ties[2] == pytest.approx(5 / 6)

    singleton = within_group_percentile(np.array([4.0, 1.0]), np.array(["a", "b"]))
    assert singleton.tolist() == [0.5, 0.5]

    constant = within_group_percentile(np.array([5.0, 5.0]), np.array(["a", "a"]))
    assert np.allclose(constant, 0.5)


def test_within_group_percentile_rejects_unscored_rows():
    with pytest.raises(ValueError, match="finite"):
        within_group_percentile(np.array([1.0, np.nan]), np.array(["a", "a"]))


def test_within_group_robust_z_handles_degenerate_clusters():
    s = np.array([1.0, 2.0, 3.0, 7.0, 7.0, 7.0])
    g = np.array(["a", "a", "a", "b", "b", "b"])
    z = within_group_robust_z(s, g)
    assert np.allclose(z[3:], 0.0)
    assert z[0] < z[1] < z[2]


def test_top_k_tie_diagnostics_reports_boundary_ties():
    s = np.array([3.0, 2.0, 2.0, 1.0])
    d = top_k_tie_diagnostics(s, 2)
    assert d["cutoff"] == 2.0
    assert d["n_above"] == 1 and d["n_equal"] == 2
    assert d["n_tied_from_cutoff"] == 1
    assert top_k_tie_diagnostics(s, 0)["cutoff"] is None


def test_evaluate_dataset_smoke_on_synthetic_table():
    from projects.topo_expr_rc.scripts.run_a4 import _evaluate_dataset

    rng = np.random.default_rng(7)
    n = 400
    X = rng.normal(size=(n, 3))
    v = np.column_stack([1.0 + 1.5 * X[:, 0], 0.5 + 1.5 * X[:, 1]])
    p = 1.0 / (1.0 + np.exp(-v))
    u = rng.random((n, 2))
    k = np.where(u[:, 0] > p[:, 0], 1, np.where(u[:, 1] > p[:, 1], 2, 3))
    y = k == 3
    groups = np.repeat(["g1", "g2", "g3", "g4"], n // 4)
    seqs = np.where(np.arange(n) % 2 == 0, "LLLLIIIIVVVV", "GGGGPPSS")
    plddt = rng.uniform(50.0, 99.0, size=n)

    out = _evaluate_dataset(
        "synthetic",
        X,
        k,
        y,
        groups,
        2,
        seqs,
        plddt,
        ((0,), (1,)),
        bootstrap_rounds=25,
        risk_boot=20,
    )
    assert out["n_rows"] == n
    assert out["excluded_groups"] == []
    assert out["n_rows_dropped_by_platt"] == 0
    assert out["platt_only_excluded_groups"] == []
    assert out["risk_control_second_order_leak"]["A4_block_platt"] is True
    assert out["selected_total"] == int(round(0.15 * n))
    rows = out["rows"]
    for name in (
        "B1_additive_logistic",
        "A1_log_cascade_global_eq",
        "A1_strong_l2_0.05",
        "A2_unlabeled_quantile_match",
        "A3_single_loco_platt",
        "A3_double_cf_platt",
        "A4_block_raw",
        "A4_block_pct",
        "A4_block_platt",
        "A4_global_pct",
        "A4_block_quota",
        "A4_block_robust_z",
    ):
        assert name in rows
        assert 0.0 <= rows[name]["precision"] <= 1.0
    assert rows["A1_log_cascade_global_eq"]["selected"] == out["selected_total"]
    assert rows["A2_unlabeled_quantile_match"]["selected"] == out["selected_total"]
    assert rows["A4_block_quota"]["selected"] == out["selected_total"]
    assert out["bootstrap"]["rounds"] == 25
    assert "A4_block_pct" in out["bootstrap"]["rule_recomputed"]
    assert out["bootstrap"]["fixed_mask_conditional"]["A4_block_pct"] is not None
    assert out["risk_control"]["A4_block_pct"]["status"] in (
        "ok",
        "not_evaluable_zero_coverage",
    )


def test_enumerate_assignments_counts_and_contains_frozen_partition():
    from projects.topo_expr_rc.scripts.run_a4_assignment_null import _enumerate_assignments

    # Garcia: 5 features into blocks of sizes 1,1,2,1 -> 5*4*C(3,2)*1 = 60.
    garcia = _enumerate_assignments(5, (1, 1, 2, 1))
    assert len(garcia) == 60
    assert len(set(garcia)) == 60
    observed = ((0,), (1,), (2, 3), (4,))
    assert observed in garcia
    # Every assignment partitions all features exactly once with the right sizes.
    for assignment in garcia:
        assert tuple(len(block) for block in assignment) == (1, 1, 2, 1)
        flat = [j for block in assignment for j in block]
        assert sorted(flat) == [0, 1, 2, 3, 4]

    # B2B: 6 features into blocks of sizes 2,4 -> C(6,2) = 15.
    b2b = _enumerate_assignments(6, (2, 4))
    assert len(b2b) == 15
    for assignment in b2b:
        flat = [j for block in assignment for j in block]
        assert sorted(flat) == [0, 1, 2, 3, 4, 5]


def test_enumerate_assignments_rejects_malformed_sizes():
    from projects.topo_expr_rc.scripts.run_a4_assignment_null import _enumerate_assignments

    with pytest.raises(ValueError, match="sum to"):
        _enumerate_assignments(5, (1, 1, 2))
    with pytest.raises(ValueError, match="positive"):
        _enumerate_assignments(2, (0, 2))


def test_feasibility_ceiling_arithmetic():
    from projects.topo_expr_rc.scripts.run_a4 import _feasibility_ceiling

    y = np.array([True, False] * 5)
    groups = np.array(["a"] * 5 + ["b"] * 5)
    metric = np.array([True, False, False, False, False, True, False, False, False, False])
    quotas = {"a": 1, "b": 2}
    out = _feasibility_ceiling(
        y, groups, quotas, metric, a1_recall=0.5, participation=0.15
    )
    # min(1, 1) + min(2, 1) = 2 of 2 proxy rows are reachable.
    assert out["rule"] == "equal_rate_quota"
    assert out["attainable_count"] == 2
    assert out["attainable_recall"] == pytest.approx(1.0)
    assert out["required_recall_for_25pct_gain"] == pytest.approx(0.625)
    assert out["feasible"] is True

    # A quota below the proxy count in each cluster caps recall: min(0,1)+min(0,1)=0.
    out_starved = _feasibility_ceiling(
        y, groups, {"a": 0, "b": 0}, metric, a1_recall=0.5, participation=0.15
    )
    assert out_starved["attainable_recall"] == 0.0
    assert out_starved["feasible"] is False

    # The global top-k rule reaches min(k, metric_n) / metric_n.
    out_global = _feasibility_ceiling(
        y, groups, None, metric, a1_recall=0.5, participation=0.15
    )
    assert out_global["rule"] == "global_top_k"
    assert out_global["attainable_count"] == 2
    assert out_global["attainable_recall"] == pytest.approx(1.0)


def test_group_paired_test_reports_clusters_without_both_arms():
    from projects.topo_expr_rc.scripts.run_a4 import _group_paired_test

    groups = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    y = np.array([1, 0, 0, 0] * 3, dtype=bool)
    mask_a = np.array([True, False, False, False] * 3)
    mask_b = np.array([True, False, False, False] * 2 + [False] * 4)  # c never selected
    out = _group_paired_test(y, mask_a, mask_b, groups)
    assert out["n_groups_total"] == 3
    assert out["n_groups"] == 2
    assert out["groups_without_both_arms"] == ["c"]
    assert out["per_group"]["c"] is None


def test_loco_influence_honours_quota_at_baseline():
    from projects.topo_expr_rc.scripts.run_a4 import _loco_influence

    # Global top-k picks the two cluster-a rows (no positives); equal quotas
    # pick one row per cluster, so the quota baseline precision is 0.5.
    groups = np.array(["a"] * 6 + ["b"] * 4)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
    score = np.array([5.0, 4, 3, 2, 1, 0, -1, -2, -3, -4])
    out = _loco_influence(y, score, score, groups, quota_a=True, quota_b=False)
    assert out["base_diff"] == pytest.approx(0.5)


def test_selected_fraction_by_group():
    mask = np.array([True, False, True, False])
    groups = np.array(["a", "a", "b", "b"])
    out = selected_fraction_by_group(mask, groups)
    assert out["per_group"]["a"]["fraction"] == pytest.approx(0.5)
    assert out["per_group"]["b"]["fraction"] == pytest.approx(0.5)
    assert out["fraction_min"] == out["fraction_max"] == pytest.approx(0.5)

    spread = selected_fraction_by_group(np.array([True, False, True, True]), groups)
    assert spread["fraction_max"] == pytest.approx(1.0)
    assert spread["fraction_min"] == pytest.approx(0.5)
