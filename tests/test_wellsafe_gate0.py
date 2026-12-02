"""Unit tests for the WellSafe-Cell Gate 0 harness (docs/14 conventions).

Synthetic-data tests only: no network, no real tables.  They pin the
statistical contracts (fixed-sequence direction, gCRC monotonization, sigma_mu2
plug-in, pooled far-FDP, KMM invariants) so the real run cannot silently drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from projects.regulon_rank_cp.src.gate0_stats import (
    ALPHA_FDP,
    _fdp_curve,
    _fixed_seq_threshold,
    calibrate_unweighted,
    kmm_weights,
    ols_r2,
    pooled_far_fdp,
    sigma_mu2_plugin,
    theorem_1a_drug_record,
    weighted_comparator,
)
from projects.regulon_rank_cp.src.ingest import (
    effective_n_cells,
    load_tahoe_pdex_raw,
    parse_treatment,
    tahoe_replicate_plan,
)
from projects.regulon_rank_cp.src.operators import weighted_variance_components


def test_parse_treatment_strips_and_validates():
    assert parse_treatment("[('Erdafitinib ', 0.05, 'uM')]") == ("Erdafitinib", 0.05)
    with pytest.raises(ValueError):
        parse_treatment("[('A', 0.05, 'uM'), ('B', 0.5, 'uM')]")
    with pytest.raises(ValueError):
        parse_treatment("[('A', 0.05, 'nM')]")


def test_replicate_plan_prefers_max_w_then_lowest_dose():
    import pandas as pd

    design = pd.DataFrame(
        {
            "drug": ["X", "X", "X", "Y", "Y", "DMSO_TF"],
            "dose": [0.05, 0.5, 0.05, 5.0, 5.0, 0.0],
            "plate": ["plate1", "plate2", "plate10", "plate6", "plate14", "plate1"],
            "sample": [f"smp_{i}" for i in range(6)],
        }
    )
    plan = tahoe_replicate_plan(design)
    assert set(plan["drug"]) == {"X", "Y"}
    x = plan.loc[plan["drug"] == "X"].iloc[0]
    assert x["dose"] == 0.05 and x["n_plates"] == 2  # ties -> lowest dose
    y = plan.loc[plan["drug"] == "Y"].iloc[0]
    assert y["n_plates"] == 2


def test_fdp_curve_strict_open():
    scores = np.array([0.9, 0.5, 0.1])
    truth = np.array([True, False, False])
    grid = np.array([0.9, 0.5, 0.1, -np.inf])
    curve = _fdp_curve(scores, truth, grid)
    # lam=0.9: none; lam=0.5: {0.9} TP -> 0; lam=0.1: {0.9,0.5} -> 1/2; -inf: all -> 2/3
    assert curve[0] == 0.0
    assert curve[1] == 0.0
    assert curve[2] == 0.5
    assert curve[3] == pytest.approx(2 / 3)


def test_ltt_fixed_sequence_stops_at_first_failure():
    # two calibration units, DESCENDING grid [3,2,1]: index 0 = tightest
    grid = np.array([3.0, 2.0, 1.0])
    # FDP huge already at the tightest threshold -> abstain (+inf)
    curves = [(grid, np.array([0.9, 0.0, 0.0])), (grid, np.array([0.9, 0.0, 0.0]))]
    assert _fixed_seq_threshold(curves, 0.10, plus_one=True) == float("inf")
    # all pass -> -inf (select all); n=2 gives stat floor 1/3, so alpha=0.4
    curves = [(grid, np.array([0.0, 0.0, 0.0])), (grid, np.array([0.0, 0.0, 0.0]))]
    assert _fixed_seq_threshold(curves, 0.4, plus_one=True) == float("-inf")
    # tightest ok, second fails -> return the tightest grid value (3.0)
    curves = [(grid, np.array([0.0, 0.5, 0.5])), (grid, np.array([0.0, 0.5, 0.5]))]
    lam = _fixed_seq_threshold(curves, 0.4, plus_one=True)
    assert lam == 3.0


def test_gcrc_monotonization_over_tighter():
    # descending grid [3,2,1]; mean FDP non-monotone [0.0, 0.30, 0.05]
    # env over tighter (prefix sup) = [0.0, 0.30, 0.30] -> only the tightest passes
    grid = np.array([3.0, 2.0, 1.0])
    curves = [(grid, np.array([0.0, 0.30, 0.05]))]
    lam = _fixed_seq_threshold(curves, 0.10, plus_one=False)
    assert lam == 3.0


def test_calibrate_unweighted_shapes():
    rng = np.random.default_rng(0)
    scores = rng.random((6, 40))
    truth = scores > 0.8
    out = calibrate_unweighted(scores, truth, alpha=0.10)
    assert out["grid"][0] > out["grid"][-1]
    assert np.isfinite(out["ltt_lambda"]) or np.isinf(out["ltt_lambda"])


def test_pooled_far_fdp():
    scores = np.array([[0.9, 0.8, 0.1], [0.7, 0.2, 0.1]])
    truth = np.array([[True, False, False], [True, False, False]])
    far = np.array([True, False])
    out = pooled_far_fdp(scores, truth, far, lam=0.5)
    assert out["far_n_pert"] == 1
    assert out["n_selected"] == 2 and out["n_false"] == 1
    assert out["fdp"] == 0.5


def test_sigma_mu2_plugin_zero_signal():
    # pure noise, balanced: main-effect energy should be small; clip at 0 allowed
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, size=(4, 3, 50))
    n = np.full((4, 3), 100.0)
    comp = weighted_variance_components(y, n)
    mu2 = sigma_mu2_plugin(y, comp)
    assert mu2 >= 0.0
    # strong shared signal -> mu2 clearly positive
    signal = rng.normal(0, 3, size=50)
    y2 = y + signal[None, None, :]
    comp2 = weighted_variance_components(y2, n)
    mu2_strong = sigma_mu2_plugin(y2, comp2)
    assert mu2_strong > mu2


def test_theorem_1a_record_super_ceiling_direction():
    # simulate the docs/05 regime sigma_u2 > sigma_gamma2 with strong well effect
    rng = np.random.default_rng(42)
    m, w, g = 6, 4, 300
    mu = rng.normal(0, 1.0, size=g)
    gamma = rng.normal(0, np.sqrt(0.3), size=(m, g))
    u = rng.normal(0, np.sqrt(1.5), size=(w, g))
    e = rng.normal(0, np.sqrt(0.2), size=(m, w, g))
    y = mu[None, None, :] + gamma[:, None, :] + u[None, :, :] + e
    n = rng.integers(50, 500, size=(m, w)).astype(float)
    rec = theorem_1a_drug_record(y, n)
    # same-well measured correlation must exceed well-disjoint (well effect leaks)
    assert rec["drop_measured"] > 0
    assert rec["M"] == m and rec["W"] == w
    # predicted drops exist in both regimes
    assert np.isfinite(rec["drop_pred_re"]) and np.isfinite(rec["drop_pred_an"])


def test_ols_r2_perfect_line():
    x = np.linspace(0, 1, 20)
    y = 0.3 + 1.1 * x
    out = ols_r2(x, y)
    assert out["r2"] == pytest.approx(1.0)
    assert out["slope"] == pytest.approx(1.1)
    assert out["intercept"] == pytest.approx(0.3)


def test_kmm_weights_shift_and_ess():
    rng = np.random.default_rng(7)
    cal = np.column_stack([rng.uniform(0, 0.4, 60), rng.normal(0, 1, 60)])
    test = np.column_stack([rng.uniform(0.5, 1.0, 30), rng.normal(0, 1, 30)])
    w, bw, ess = kmm_weights(cal, test)
    assert len(w) == 60 and np.all(w >= 0) and np.all(w <= 10.0)
    assert bw > 0 and ess > 1.0
    # far test points should tilt weights toward far calibration points
    far_w = w[cal[:, 0] > np.median(cal[:, 0])].mean()
    near_w = w[cal[:, 0] <= np.median(cal[:, 0])].mean()
    assert far_w > near_w


def test_weighted_comparator_abstains_on_extreme_shift():
    rng = np.random.default_rng(3)
    cal_scores = rng.random((8, 30))
    cal_truth = cal_scores > 0.7
    w = np.ones(8)
    out = weighted_comparator(
        cal_scores, cal_truth, w,
        test_scores=rng.random((1, 30)),
        test_is_true=np.zeros((1, 30), dtype=bool),
        test_weight=5.0,  # 5/13 > alpha 0.10 -> abstain
        alpha=ALPHA_FDP,
    )
    assert out["abstained"] and out["n_selected"] == 0 and out["fdp"] == 0.0


def test_effective_n_cells_harmonic_mean():
    # docs/14 C1.3 branch 1 (raw pdex supplies treated counts)
    assert effective_n_cells(100.0, 100.0) == pytest.approx(100.0)
    assert effective_n_cells(50.0, 200.0) == pytest.approx(80.0)
    assert np.isnan(effective_n_cells(0.0, 100.0))
    assert np.isnan(effective_n_cells(100.0, 0.0))


def test_load_tahoe_pdex_raw_roundtrip(tmp_path):
    import pandas as pd

    genes = ["gA", "gB", "gC"]
    raw_dir = tmp_path / "raw/tahoe"
    raw_dir.mkdir(parents=True)
    df = pd.DataFrame(
        [{"cell_line": "L1", "drug": "X", "dose": 0.05, "plate": 1,
          "n_genes_rows": 3, "target_cells": 42.0,
          "gA": 1.5, "gB": 0.0, "gC": 2.25}]
    )
    df.to_parquet(raw_dir / "pdex_panel_raw.parquet", index=False)
    out = load_tahoe_pdex_raw(genes, data_dir=tmp_path)
    assert out.loc[0, "gC"] == 2.25 and out.loc[0, "target_cells"] == 42.0
    with pytest.raises(ValueError):
        load_tahoe_pdex_raw(genes + ["gMissing"], data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_tahoe_pdex_raw(genes, data_dir=tmp_path / "nonexistent")


def test_run_theorem_1a_uses_raw_pdex(monkeypatch):
    """run_theorem_1a consumes raw pdex means directly (no control+delta path)."""
    import pandas as pd

    from projects.regulon_rank_cp.scripts import run_gate0 as rg

    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(60)]
    lines = ["L1", "L2", "L3", "L4"]
    # split-plot simulation: per-line gamma_c and per-plate u_w are G-VECTORS
    # (a scalar plate shift would vanish under gene-centering)
    gamma = {l: rng.normal(0, 0.6, len(genes)) for l in lines}
    u = {p: rng.normal(0, 1.2, len(genes)) for p in (1, 2)}
    rows = []
    for plate in (1, 2):
        for line in lines:
            vals = np.abs(2.0 + gamma[line] + u[plate] + rng.normal(0, 0.05, len(genes)))
            rows.append({"cell_line": line, "drug": "DrugA", "dose": 0.05,
                         "plate": plate, "n_genes_rows": len(genes),
                         "target_cells": float(rng.integers(80, 160)),
                         **dict(zip(genes, vals))})
    raw = pd.DataFrame(rows)
    ctrl = pd.DataFrame(
        [{"cell_line": l, "plate": p, "feature": g,
          "ref_mean": 1.0, "ref_n_cells": float(90 + 10 * p + 5 * i)}
         for i, l in enumerate(lines) for p in (1, 2) for g in genes]
    )
    design = pd.DataFrame({"drug": ["DrugA"] * 2, "dose": [0.05] * 2,
                           "plate": ["plate1", "plate2"], "sample": ["s0", "s1"]})
    monkeypatch.setattr(rg, "load_tahoe_design", lambda d: design)
    monkeypatch.setattr(rg, "tahoe_panel_genes", lambda d: genes)
    monkeypatch.setattr(rg, "load_tahoe_pdex_raw", lambda g, data_dir=None: raw)
    monkeypatch.setattr(rg, "load_tahoe_control", lambda g, plates=None, data_dir=None: ctrl)
    out = rg.run_theorem_1a(None)
    assert out["n_drugs_used"] == 1
    assert "pdex" in out["input_source"]
    rec = out["per_drug"][0]
    # counts vary across (line, plate) -> harmonic-mean weights identifiable
    assert rec["weight_identifiable"]
    # strong shared plate effect must show up as positive sigma_u2 and drop
    assert rec["sigma_u2"] > 0
    assert rec["drop_measured"] > 0