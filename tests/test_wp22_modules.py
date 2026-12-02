"""Deterministic tests for the WP2-2 cascade, calibration, selection and metric modules."""

from __future__ import annotations

import numpy as np
import pytest

from projects.topo_expr_rc.src.calibration import (
    estimate_quantile_precision_curves,
    fit_platt,
    group_quantile_quotas,
    quotas_from_fractions,
    solve_kkt_quotas,
)
from projects.topo_expr_rc.src.cascade_model import (
    build_features,
    fit_additive_logistic,
    fit_staged_cascade,
    worst_rank_score,
)
from projects.topo_expr_rc.src.metrics import (
    average_precision,
    beta_proxy_flags,
    nonhelical_proxy_flags,
    precision,
    relative_gain,
    selective_fdr,
)
from projects.topo_expr_rc.src.selection import (
    build_ltt_arrays,
    ltt_select,
    ltt_threshold,
    quotas_from_global,
    select_with_quotas,
    top_k_global,
)


def _synthetic_staged(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    v = np.column_stack([1.0 + 1.5 * X[:, 0], 0.5 + 1.5 * X[:, 1]])
    p = 1.0 / (1.0 + np.exp(-v))
    u = rng.random((n, 2))
    k = np.where(u[:, 0] > p[:, 0], 1, np.where(u[:, 1] > p[:, 1], 2, 3))
    return X, k


def test_staged_cascade_recovers_ordering_and_shapes():
    X, k = _synthetic_staged()
    model = fit_staged_cascade(X, k, n_stages=2)
    assert model.beta.shape == (2, 3)
    score = model.score(X)
    # Rows that survive both stages must score above rows failing at stage 1.
    assert score[k == 3].mean() > score[k == 1].mean()
    assert model.stage_logits(X).shape == (len(X), 2)


def test_worst_rank_is_worst_stage_and_higher_is_better():
    v = np.array([[5.0, 1.0], [1.0, 5.0], [3.0, 3.0]])
    s = worst_rank_score(v)
    # Row 2 is best on both stages; rows 0/1 tie as worst on one stage.
    assert s[2] > s[0] and s[2] > s[1]
    assert s[0] == s[1]


def test_build_features_imputes_and_standardises():
    import pandas as pd

    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 4.0, 6.0]})
    X, names = build_features(df, (("a", +1.0), ("b", -1.0)))
    assert names == ("a", "b")
    assert np.isfinite(X).all()
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(X.std(axis=0), 1.0, atol=1e-12)


def test_additive_logistic_separates_simple_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    w = fit_additive_logistic(X, y)
    pred = w[0] + X @ w[1:]
    assert np.mean((pred > 0) == (y > 0.5)) > 0.9


def test_group_quotas_sum_to_exact_participation():
    s = np.arange(100, dtype=float)
    groups = np.repeat(["a", "b", "c"], [20, 30, 50])
    quotas = group_quantile_quotas(s, groups, 0.15)
    assert sum(quotas.values()) == 15
    assert all(q <= n for q, n in zip(quotas.values(), [20, 30, 50]))


def test_kkt_quotas_respect_bounds_and_equality():
    q_grid = np.linspace(0.0, 1.0, 101)
    # Group a is strong (high precision), b is weak.
    curves = {
        "a": (q_grid, np.clip(0.8 - 0.5 * q_grid, 0.05, 1.0)),
        "b": (q_grid, np.clip(0.4 - 0.3 * q_grid, 0.05, 1.0)),
    }
    priors = {"a": 0.5, "b": 0.5}
    q = solve_kkt_quotas(curves, priors, participation=0.15, phi_min=0.05)
    assert abs(0.5 * q["a"] + 0.5 * q["b"] - 0.15) < 1e-9
    assert q["a"] >= 0.05 and q["b"] >= 0.05
    assert q["a"] >= q["b"]
    quotas = quotas_from_fractions(q, np.repeat(["a", "b"], [50, 50]))
    assert sum(quotas.values()) == 15


def test_platt_orders_scores():
    s = np.linspace(-2.0, 2.0, 200)
    y = (s > 0).astype(float)
    p = fit_platt(s, y)
    assert p[1] > 0
    from projects.topo_expr_rc.src.calibration import apply_platt

    assert np.all(np.diff(apply_platt(s, p)) > 0)


def test_ltt_abstains_below_min_support():
    s = np.linspace(-1.0, 1.0, 10)
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    res = ltt_threshold(s, y, alpha=0.15, delta=0.10)
    assert res["m_min"] == 15
    assert res["threshold"] is None
    assert not ltt_select(s, res["threshold"]).any()


def test_ltt_nested_arrays_have_monotone_counts():
    s = np.linspace(-2.0, 2.0, 100)
    y = (s > 0).astype(int)
    selected, false_pos, grid = build_ltt_arrays(s, y, n_grid=20)
    assert np.all(np.diff(grid) <= 0)
    assert np.all(np.diff(selected.sum(axis=0)) >= 0)
    assert np.all(false_pos <= selected)


def test_selection_masks_and_quotas():
    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    groups = np.array(["a", "a", "b", "b", "b"])
    assert top_k_global(s, 2).tolist() == [True, True, False, False, False]
    quotas = quotas_from_global(s, groups, 2)
    assert sum(quotas.values()) == 2
    mask = select_with_quotas(s, groups, {"a": 1, "b": 1})
    assert mask.sum() == 2 and mask[0] and mask[2]


def test_ranking_and_composition_metrics():
    y = np.array([1, 1, 1, 0, 0])
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    assert average_precision(y, scores) == 1.0
    assert precision(y, np.array([True, True, False, False, False])) == 1.0
    assert selective_fdr(y, np.array([False, False, True, True, False])) == 0.5
    assert relative_gain(0.3, 0.2) == pytest.approx(0.5)
    assert relative_gain(0.3, 0.0) is None

    seqs = ["LLLLIIIIVVVV", "GGGGPPSS"]
    beta = beta_proxy_flags(seqs)
    assert bool(beta[0]) is True
    assert bool(beta[1]) is False
    assert nonhelical_proxy_flags(["GGGGPPSS"]).tolist() == [True]
