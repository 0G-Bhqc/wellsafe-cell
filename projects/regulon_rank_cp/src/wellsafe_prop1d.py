"""Proposition 1D: Structural separation of per-perturbation vs. pooled FDP under zero-inflated DEG regimes."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


ZERO_DEG_PREVALENCE_BY_PANEL: dict[str, float] = {
    "replogle_K562_to_RPE1": 0.0,
    "replogle_RPE1_to_K562": 0.0,
    "xatlas_HCT116_to_HEK293T": 0.489,
    "xatlas_HEK293T_to_HCT116": 0.380,
    "arc_vcc_h1_val": 0.0,
}


def theoretical_active_fdp_ceiling(abstention_rate: float, alpha: float = 0.10) -> float:
    """Return U(alpha, a) = min(1, alpha / (1 - a)), the tight conditional-FDP ceiling."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if abstention_rate < 0.0 or abstention_rate > 1.0:
        raise ValueError(f"abstention_rate must lie in [0, 1], got {abstention_rate}")
    active_frac = 1.0 - abstention_rate
    if active_frac <= 1e-12:
        return 0.0
    return float(min(1.0, alpha / active_frac))


def critical_abstention_threshold(alpha: float = 0.10) -> float:
    """Return a* = 1 - alpha above which U(alpha, a) saturates vacuously at 1.0."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    return float(1.0 - alpha)


def conditional_active_fdp(mean_fdp: float, abstention_rate: float) -> float:
    """Exact algebraic recovery E[FDP | R > 0] = E[FDP] / (1 - a) when a < 1."""
    active_frac = 1.0 - abstention_rate
    if active_frac <= 1e-12:
        return 0.0
    return float(min(1.0, max(0.0, mean_fdp / active_frac)))


def audit_prop1d_from_table4(
    table4_csv: Path,
    *,
    alpha: float = 0.10,
    method_row: str = "Full_WCRC",
) -> list[dict[str, Any]]:
    """Audit Proposition 1D across all models and panels in Stage 2 Table 4 CSV."""
    rows_out: list[dict[str, Any]] = []
    a_star = critical_abstention_threshold(alpha)
    with table4_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("method_row") != method_row:
                continue
            panel_id = str(row["panel_id"])
            mean_fdp = float(row["far_mean_per_perturbation_fdp"])
            pooled_fdp = float(row["far_pooled_fdp"])
            abs_rate = float(row["far_abstention_rate"])
            cond_fdp = conditional_active_fdp(mean_fdp, abs_rate)
            u_ceil = theoretical_active_fdp_ceiling(abs_rate, alpha=alpha)
            reconstructed_mean = (1.0 - abs_rate) * cond_fdp
            if abs_rate >= 1.0 - 1e-12:
                regime = "full_abstention"
            elif abs_rate >= a_star - 1e-12:
                regime = "vacuous_ceiling_saturated"
            else:
                regime = "sub_critical_active"
            rows_out.append(
                {
                    "panel_id": panel_id,
                    "model_key": str(row["model_key"]),
                    "model_label": str(row["model_label"]),
                    "arch_family": str(row["arch_family"]),
                    "alpha": alpha,
                    "critical_abstention_star": a_star,
                    "zero_deg_prevalence_p0": ZERO_DEG_PREVALENCE_BY_PANEL.get(panel_id, 0.0),
                    "abstention_rate": abs_rate,
                    "mean_fdp": mean_fdp,
                    "reconstructed_mean_fdp": reconstructed_mean,
                    "identity_abs_error": abs(mean_fdp - reconstructed_mean),
                    "cond_active_fdp": cond_fdp,
                    "pooled_fdp": pooled_fdp,
                    "prop1d_ceiling_u": u_ceil,
                    "margin_to_ceiling": u_ceil - cond_fdp,
                    "regime": regime,
                }
            )
    return rows_out
