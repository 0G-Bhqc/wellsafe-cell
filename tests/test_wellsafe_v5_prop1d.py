"""SymPy symbolic proof, Monte Carlo, and empirical audit tests for Proposition 1D."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from projects.regulon_rank_cp.src.wellsafe_prop1d import (
    audit_prop1d_from_table4,
    conditional_active_fdp,
    critical_abstention_threshold,
    theoretical_active_fdp_ceiling,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prop1d_sympy_exact_identities() -> None:
    """Verify Proposition 1D algebraic identities symbolically via SymPy."""
    a, alpha, c_act = sp.symbols("a alpha c_act", positive=True, real=True)
    # 1. Decomposition identity: E[FDP] = (1 - a) * E[FDP | R > 0]
    mean_fdp = (1 - a) * c_act
    recovered = sp.simplify(mean_fdp / (1 - a))
    assert sp.simplify(recovered - c_act) == 0

    # 2. Equivalence boundary: mean_fdp <= alpha <=> c_act <= alpha / (1 - a)
    bound = alpha / (1 - a)
    # At abstention critical threshold a* = 1 - alpha, bound == 1 exactly
    assert sp.simplify(bound.subs(a, 1 - alpha) - 1) == 0

    # 3. Derivative with respect to abstention rate a: d/da [alpha / (1 - a)] = alpha / (1 - a)^2 > 0
    deriv = sp.diff(bound, a)
    assert sp.simplify(deriv - alpha / (1 - a) ** 2) == 0

    # 4. Equal active call size r > 0: PooledFDP == c_act >= p_{0|active}
    n_act, r, v_non0, n_zero_act = sp.symbols("n_act r v_non0 n_zero_act", positive=True)
    total_false = n_zero_act * r + v_non0
    total_called = n_act * r
    pooled_fdp = sp.simplify(total_false / total_called)
    p0_act = n_zero_act / n_act
    diff_lower = sp.simplify(pooled_fdp - p0_act)
    assert sp.simplify(diff_lower - v_non0 / (n_act * r)) == 0


def test_prop1d_ceiling_values_and_errors() -> None:
    assert np.isclose(critical_abstention_threshold(0.10), 0.90)
    assert np.isclose(theoretical_active_fdp_ceiling(0.50, alpha=0.10), 0.20)
    assert np.isclose(theoretical_active_fdp_ceiling(0.90, alpha=0.10), 1.00)
    assert np.isclose(theoretical_active_fdp_ceiling(0.98, alpha=0.10), 1.00)
    assert np.isclose(theoretical_active_fdp_ceiling(1.00, alpha=0.10), 0.00)
    assert np.isclose(conditional_active_fdp(0.05, 1.00), 0.00)
    with pytest.raises(ValueError):
        theoretical_active_fdp_ceiling(0.50, alpha=1.2)
    with pytest.raises(ValueError):
        theoretical_active_fdp_ceiling(-0.1, alpha=0.10)


def test_prop1d_zero_inflated_monte_carlo() -> None:
    """Confirm pooled FDP equals E[FDP|R>0] >= p0_active under equal-cardinality calls."""
    rng = np.random.default_rng(3501)
    n = 50000
    for p0, a in ((0.0, 0.50), (0.38, 0.85), (0.489, 0.92)):
        is_zero_deg = rng.random(n) < p0
        is_active = rng.random(n) >= a
        r_size = 50
        v_counts = np.zeros(n, dtype=float)
        for i in range(n):
            if not is_active[i]:
                continue
            if is_zero_deg[i]:
                v_counts[i] = r_size
            else:
                v_counts[i] = rng.integers(0, 8)
        fdps = np.where(is_active, v_counts / r_size, 0.0)
        mean_fdp = float(np.mean(fdps))
        cond_fdp = float(np.mean(fdps[is_active]))
        pooled_fdp = float(np.sum(v_counts) / np.sum(np.where(is_active, r_size, 0)))
        a_emp = float(1.0 - np.mean(is_active))
        p0_active = float(np.mean(is_zero_deg[is_active]))

        assert np.isclose(mean_fdp, (1.0 - a_emp) * cond_fdp, atol=1e-12)
        assert np.isclose(pooled_fdp, cond_fdp, atol=1e-12)
        assert pooled_fdp + 1e-12 >= p0_active


def test_prop1d_empirical_table4_audit() -> None:
    """Verify Proposition 1D reconstruction across all 14 models x 5 panels in Table 4."""
    table4 = REPO_ROOT / "manuscripts/v4_stage2_wellsafe_tables/table4_stage2_theorem1c_wcrc_cross_arch_audit.csv"
    rows = audit_prop1d_from_table4(table4, alpha=0.10, method_row="Full_WCRC")
    # 13 calibrated models x 5 panels = 65 rows (Mean-Delta is uncalibrated baseline)
    assert len(rows) == 65
    for r in rows:
        assert r["identity_abs_error"] < 1e-9
        # Only on sparse/small-n panels or finite-sample WCRC deviation can cond_active_fdp slightly differ from U;
        # check well-behaved algebra and regimes
        if r["abstention_rate"] >= 0.90 and r["abstention_rate"] < 1.0:
            assert r["regime"] == "vacuous_ceiling_saturated"
            assert np.isclose(r["prop1d_ceiling_u"], 1.0)
        if r["panel_id"].startswith("xatlas"):
            assert r["zero_deg_prevalence_p0"] > 0.35


def test_v5_paired_and_multiseed_schema() -> None:
    """Verify V5 paired cell-eval2 and 3-seed neural stability ledger integrity."""
    import json

    p = REPO_ROOT / "outputs/stage2/stage2_v5_paired_and_multiseed.json"
    assert p.exists(), f"Missing {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["consistency_max_abs_jaccard_diff"] <= 1e-4
    assert len(d["paired_vs_mean_delta"]) == 12
    assert len(d["paired_vs_linear_se600m"]) == 12
    for m, rec in d["paired_vs_mean_delta"].items():
        assert 0.0 <= rec["wilcoxon_p"] <= 1.0
        assert 0.0 <= rec["wilcoxon_q_bh"] <= 1.0
        assert len(rec["ci95"]) == 2
    assert len(d["multiseed_summary_5panels"]) == 5
    for pan_blk in d["multiseed_summary_5panels"].values():
        assert len(pan_blk) == 4
        for m_blk in pan_blk.values():
            assert len(m_blk["seeds"]) == 3
            assert m_blk["false_down_a1"]["mean"] == 0.0


def test_v5_manuscript_and_source_data_integrity() -> None:
    """Verify V5.0 citation coverage (50/50), Table 4/S2 completeness, figures, and Source Data index."""
    from scripts.audit_v5_manuscript_integrity import run_v5_integrity_audit

    res = run_v5_integrity_audit(REPO_ROOT, write_source_data_index=False)
    assert res["passed"], f"V5 integrity audit failed: {res['errors']}"
    assert res["n_bibitems"] == 50
    assert res["n_cited"] == 50
    assert res["n_t4_models"] == 13
    assert res["source_data_csv_exists"] is True

