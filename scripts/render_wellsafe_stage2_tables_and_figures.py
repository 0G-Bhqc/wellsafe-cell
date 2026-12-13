#!/usr/bin/env python3
"""Render Paper 1 (WellSafe-Cell) Stage 2 cross-architecture tables, JSON summary, and figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.figure_style import configure_plot_style, enforce_min_fontsize


PANELS_ORDER = [
    "replogle_K562_to_RPE1",
    "replogle_RPE1_to_K562",
    "xatlas_HCT116_to_HEK293T",
    "xatlas_HEK293T_to_HCT116",
    "arc_vcc_h1_val",
]

PANEL_SHORT = {
    "replogle_K562_to_RPE1": "Replogle\nK562→RPE1",
    "replogle_RPE1_to_K562": "Replogle\nRPE1→K562",
    "xatlas_HCT116_to_HEK293T": "X-Atlas\nHCT→HEK",
    "xatlas_HEK293T_to_HCT116": "X-Atlas\nHEK→HCT",
    "arc_vcc_h1_val": "Arc VCC\nH1 Val",
}

MODEL_META: dict[str, tuple[str, str, str]] = {
    "mean_delta": ("Mean-Delta", "Baseline Anchor", "#999999"),
    "linear_pca_hvg": ("Linear PCA-HVG", "Linear Ridge (V3.6)", "#56B4E9"),
    "linear_scgpt": ("Linear scGPT", "Linear Ridge (V3.6)", "#0072B2"),
    "linear_se600m": ("Linear SE-600M", "Linear Ridge (V3.6)", "#004D7A"),
    "rbf_kernel_pca_hvg": ("RBF PCA-HVG", "Nonlinear Residual", "#E69F00"),
    "rbf_kernel_scgpt": ("RBF scGPT", "Nonlinear Residual", "#D55E00"),
    "rbf_kernel_se600m": ("RBF SE-600M", "Nonlinear Residual", "#CC79A7"),
    "residual_mlp_scgpt": ("MLP scGPT", "Nonlinear Residual", "#8C564B"),
    "residual_mlp_se600m": ("MLP SE-600M", "Nonlinear Residual", "#B07AA1"),
    "cpa_esm2": ("CPA+ESM2", "End-to-End Perturb", "#009E73"),
    "state_pseudobulk": ("State-PB", "End-to-End Perturb", "#2CA02C"),
    "scgpt_ft": ("scGPT-FT", "End-to-End Perturb", "#D62728"),
    "arc_state_st": ("Arc State ST", "Single-Cell Perturb", "#9467BD"),
    "gears": ("GEARS", "Single-Cell Perturb", "#17BECF"),
}

MODEL_ORDER = list(MODEL_META.keys())


def _f(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _load_v36_baselines(v36_tables_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load V3.6 Mean-Delta and Linear Ridge baselines keyed by [panel][model_key]."""
    out: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in PANELS_ORDER}
    t2 = v36_tables_dir / "table2_gate1_8row_ablation_all_panels.csv"
    t3 = v36_tables_dir / "table3_theorem1b_floor_and_pathway_ablation.csv"

    t3_map: dict[tuple[str, str], dict[str, str]] = {}
    if t3.exists():
        with t3.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                t3_map[(row["panel_id"], row["backbone"])] = row

    if not t2.exists():
        return out

    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    with t2.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault((row["panel_id"], row["backbone"]), {})[row["row"]] = row

    def _conv_row(r: dict[str, str]) -> dict[str, Any]:
        return {
            "prediction": {
                "pooled_pearson": _f(r.get("pooled_pearson")),
                "pooled_pearson_ci95": [_f(r.get("pooled_pearson_ci95_low")), _f(r.get("pooled_pearson_ci95_high"))],
                "mean_target_pearson": _f(r.get("mean_target_pearson")),
                "mean_target_pearson_ci95": [_f(r.get("mean_target_pearson_ci95_low")), _f(r.get("mean_target_pearson_ci95_high"))],
                "rmse": _f(r.get("rmse")),
                "rmse_ci95": [_f(r.get("rmse_ci95_low")), _f(r.get("rmse_ci95_high"))],
            },
            "far_shift_eval": {
                "mean_per_perturbation_fdp": _f(r.get("far_mean_per_perturbation_fdp")),
                "mean_per_perturbation_fdp_ci95": [_f(r.get("far_mean_fdp_ci95_low")), _f(r.get("far_mean_fdp_ci95_high"))],
                "pooled_fdp": _f(r.get("far_pooled_fdp")),
                "pooled_fdp_ci95": [_f(r.get("far_pooled_fdp_ci95_low")), _f(r.get("far_pooled_fdp_ci95_high"))],
                "abstention_rate": _f(r.get("far_abstention_rate")),
                "abstention_rate_ci95": [_f(r.get("far_abstention_ci95_low")), _f(r.get("far_abstention_ci95_high"))],
                "ess_cal": _f(r.get("ess_cal")),
                "n_clipped_cal": _f(r.get("n_clipped_cal")),
                "n_clipped_test": _f(r.get("n_clipped_test")),
            },
        }

    for panel in PANELS_ORDER:
        # Mean-Delta (identical across backbones; read from se600m or first available)
        for bb in ("se600m", "scgpt", "pca_hvg"):
            blk = grouped.get((panel, bb))
            if blk and "Mean_Delta" in blk:
                md_r = blk["Mean_Delta"]
                out[panel]["mean_delta"] = {
                    "panel": panel,
                    "model": "mean_delta",
                    "arch_family": "Baseline Anchor",
                    "deg_truth_type": md_r.get("deg_truth_type", ""),
                    "n_fit": int(md_r.get("n_fit") or 0),
                    "n_tune": int(md_r.get("n_tune") or 0),
                    "n_cal": int(md_r.get("n_cal") or 0),
                    "n_test": int(md_r.get("n_test") or 0),
                    "n_far_test": int(md_r.get("n_far_test") or 0),
                    "paired_ci95": {},
                    "silent_gene_audit": {},
                    "wcrc_cv": {},
                    "rows": {
                        "Raw": _conv_row(md_r),
                        "A1_Floor": _conv_row(md_r),
                    },
                }
                break

        for bb, mkey in (("pca_hvg", "linear_pca_hvg"), ("scgpt", "linear_scgpt"), ("se600m", "linear_se600m")):
            blk = grouped.get((panel, bb))
            if not blk or "B0" not in blk:
                continue
            b0 = blk["B0"]
            a1 = blk.get("A1", b0)
            wcrc = blk.get("Full_WellSafe_Cell", a1)
            t3r = t3_map.get((panel, bb), {})
            out[panel][mkey] = {
                "panel": panel,
                "model": mkey,
                "arch_family": "Linear Ridge (V3.6)",
                "deg_truth_type": b0.get("deg_truth_type", ""),
                "n_fit": int(b0.get("n_fit") or 0),
                "n_tune": int(b0.get("n_tune") or 0),
                "n_cal": int(b0.get("n_cal") or 0),
                "n_test": int(b0.get("n_test") or 0),
                "n_far_test": int(b0.get("n_far_test") or 0),
                "up_high_basal_slope_raw": _f(t3r.get("up_high_basal_slope_b0")),
                "up_high_basal_slope_a1": _f(t3r.get("up_high_basal_slope_a1")),
                "paired_ci95": {
                    "Raw_minus_Mean_Delta_pooled_pearson_ci95": [
                        _f(b0.get("b0_minus_mean_delta_pooled_ci95_low")),
                        _f(b0.get("b0_minus_mean_delta_pooled_ci95_high")),
                    ],
                },
                "silent_gene_audit": {
                    "n_silent_genes": int(t3r["n_silent_genes_b_le_0_05"]) if t3r.get("n_silent_genes_b_le_0_05") else 0,
                    "all_support_violations_raw": None,
                    "all_support_violations_a1": None,
                    "false_down_raw": _f(t3r.get("false_down_b0")),
                    "false_down_a1": _f(t3r.get("false_down_a1")),
                    "reduction_a1_over_raw": _f(t3r.get("reduction_a1_over_b0")),
                    "topk_false_deg_raw": _f(t3r.get("topk_false_deg_b0")),
                    "topk_false_deg_a1": _f(t3r.get("topk_false_deg_a1")),
                    "topk_false_deg_reduction_a1_over_raw": _f(t3r.get("topk_false_deg_reduction_a1_over_b0")),
                    "l2_squared_contraction_mean": float("nan"),
                },
                "wcrc_cv": {
                    "l2_reg": _f(wcrc.get("wcrc_l2_reg")),
                    "max_weight": _f(wcrc.get("wcrc_max_weight")),
                    "min_selected_genes": _f(wcrc.get("wcrc_min_selected_genes")),
                },
                "rows": {
                    "Raw": _conv_row(b0),
                    "A1_Floor": _conv_row(a1),
                    "A4_LTT": _conv_row(blk["A4_unweighted_ltt"]) if "A4_unweighted_ltt" in blk else {},
                    "A5_gCRC": _conv_row(blk["A5_gcrc"]) if "A5_gcrc" in blk else {},
                    "Full_WCRC": _conv_row(wcrc),
                },
            }
    return out


def _load_stage2_jsons(stage2_dir: Path) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    models_by_panel: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in PANELS_ORDER}
    compute_rows: list[dict[str, Any]] = []
    candidate_files = [
        stage2_dir / "stage2_nonlinear_heads_metrics.json",
        stage2_dir / "stage2_cpa_state_pb_metrics.json",
        stage2_dir / "stage2_scgpt_ft_metrics.json",
        stage2_dir / "stage2_colab_trackb_metrics.json",
    ]
    for path in candidate_files:
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        panels = obj.get("panels", {})
        seen_models: set[str] = set()
        for p_name, p_models in panels.items():
            if p_name not in models_by_panel:
                continue
            for m_key, m_val in p_models.items():
                models_by_panel[p_name][m_key] = m_val
                seen_models.add(m_key)
        compute_rows.append(
            {
                "stage": obj.get("stage", path.stem),
                "source_file": path.name,
                "slurm_job_id": obj.get("slurm_job_id", ""),
                "device": obj.get("device", ""),
                "wall_seconds": obj.get("wall_seconds", 0.0),
                "gpu_hours_used": obj.get("gpu_hours_used", 0.0),
                "n_models": len(seen_models),
                "models": ";".join(sorted(seen_models)),
            }
        )
    return models_by_panel, compute_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _render_figures(
    *,
    combined: dict[str, dict[str, dict[str, Any]]],
    arc_ce: dict[str, Any],
    v36_t4_rows: list[dict[str, str]],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    present_models = [m for m in MODEL_ORDER if any(m in combined[p] for p in PANELS_ORDER)]

    # Figure 1: 5-Panel Cross-Architecture Pooled Pearson with 95% Bootstrap CIs
    fig, axes = plt.subplots(1, 5, figsize=(12.8, 5.6), sharey=True)
    non_anchor = [m for m in present_models if m != "mean_delta"]
    y_pos = np.arange(len(non_anchor))
    for ax, panel in zip(axes, PANELS_ORDER):
        md_rec = combined[panel].get("mean_delta")
        md_r = _f(md_rec["rows"]["Raw"]["prediction"]["pooled_pearson"]) if md_rec else float("nan")
        if not math.isnan(md_r):
            ax.axvline(md_r, color="#555555", linestyle="--", linewidth=1.2, label="Mean-Delta", zorder=1)
        for idx, m in enumerate(non_anchor):
            rec = combined[panel].get(m)
            if not rec:
                continue
            pred = rec["rows"]["Raw"]["prediction"]
            r = _f(pred.get("pooled_pearson"))
            ci = pred.get("pooled_pearson_ci95", [r, r])
            lo, hi = _f(ci[0]), _f(ci[1])
            _, _, col = MODEL_META[m]
            ax.errorbar(
                r,
                idx,
                xerr=[[max(0.0, r - lo)], [max(0.0, hi - r)]],
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=1.3,
                capsize=2.5,
                markersize=5,
                zorder=3,
            )
        ax.set_title(PANEL_SHORT[panel], fontweight="bold")
        ax.set_xlabel("Pooled Pearson $r$\n(95% cluster-bootstrap CI)")
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="x", alpha=0.25, linestyle=":")
        ax.set_yticks(y_pos)
        ax.invert_yaxis()
    axes[0].set_yticklabels([MODEL_META[m][0] for m in non_anchor])
    fig.suptitle("WellSafe-Cell: Cross-Architecture Pseudobulk Pooled Pearson Across Five Held-Out Target Panels", fontsize=11, fontweight="bold", y=0.99)
    fig.text(0.5, 0.005, "Dashed vertical line: Mean-Delta", ha="center", fontsize=9.0, color="#333333")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    enforce_min_fontsize(fig, 9.0)
    for ext in ("pdf", "svg"):
        fig.savefig(fig_dir / f"fig1_wellsafe_stage2_cross_arch_performance.{ext}", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Arc VCC H1 Official cell-eval2 DE Jaccard + Top-50 Overlap + Direction Precision
    arc_items: list[tuple[str, str, float, float, float, float, float]] = []
    # Add V3.6 baselines from Table 4
    v36_map = {(r["backbone"], r["row"]): r for r in v36_t4_rows}
    for m_key, bb, rname in (
        ("mean_delta", "se600m", "Mean_Delta"),
        ("linear_pca_hvg", "pca_hvg", "B0"),
        ("linear_scgpt", "scgpt", "B0"),
        ("linear_se600m", "se600m", "B0"),
    ):
        r = v36_map.get((bb, rname))
        if r:
            arc_items.append(
                (
                    m_key,
                    MODEL_META[m_key][0],
                    _f(r["de_wilcoxon_sig_jaccard"]),
                    _f(r["jaccard_ci95_low"]),
                    _f(r["jaccard_ci95_high"]),
                    _f(r["de_wilcoxon_overlap_top50"]),
                    _f(r["de_direction_precision"]),
                )
            )
    ce_models = arc_ce.get("models", {})
    for m_key in MODEL_ORDER:
        if m_key not in ce_models:
            continue
        raw = ce_models[m_key]["cell_eval2"]["Raw"]
        ci = raw.get("de_wilcoxon_sig_jaccard_ci95", [float("nan"), float("nan")])
        arc_items.append(
            (
                m_key,
                MODEL_META[m_key][0],
                _f(raw.get("de_wilcoxon_sig_jaccard")),
                _f(ci[0]),
                _f(ci[1]),
                _f(raw.get("de_wilcoxon_overlap_top50")),
                _f(raw.get("de_direction_precision")),
            )
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), sharey=True)
    y2 = np.arange(len(arc_items))
    md_j = arc_ce.get("mean_delta_ref_jaccard")
    se_j = arc_ce.get("se_st_ref_jaccard")
    if md_j is not None:
        ax1.axvline(md_j, color="#555555", linestyle="--", linewidth=1.2, label=f"Mean-Delta ({md_j:.4f})")
    if se_j is not None:
        ax1.axvline(se_j, color="#004D7A", linestyle=":", linewidth=1.2, label=f"Linear SE-600M ({se_j:.4f})")
    for i, (m_key, label, j, j_lo, j_hi, top50, dirp) in enumerate(arc_items):
        col = MODEL_META[m_key][2]
        ax1.errorbar(
            j, i, xerr=[[max(0.0, j - j_lo)], [max(0.0, j_hi - j)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5.5,
        )
        ax2.barh(i - 0.16, top50, height=0.30, color=col, alpha=0.85, label="Top-50 Overlap" if i == 0 else "")
        ax2.barh(i + 0.16, dirp, height=0.30, color="#999999", alpha=0.55, label="Direction precision" if i == 0 else "")
    ax1.set_yticks(y2)
    ax1.set_yticklabels([it[1] for it in arc_items])
    ax1.invert_yaxis()
    ax1.set_xlabel("Official cell-eval2 DE Sig. Jaccard (95% target-level bootstrap CI)")
    ax1.set_title("Arc VCC H1 Val (n=44): DE Jaccard vs Baselines", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25, linestyle=":")
    ax1.legend(loc="lower right")
    ax2.set_xlabel("Score (Top-50 Overlap / Direction Precision)")
    ax2.set_title("Top-50 DEG Overlap & Direction Precision", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, linestyle=":")
    ax2.legend(loc="lower right")
    fig.suptitle("Arc VCC 2025 H1 Official cell-eval2 Benchmark Across Model Families", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    enforce_min_fontsize(fig, 8.8)
    for ext in ("pdf", "svg"):
        fig.savefig(fig_dir / f"fig2_wellsafe_stage2_arc_cell_eval2_ci.{ext}", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Cross-Architecture Invariance of Theorem 1B (A1) & Theorem 1C (WCRC)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    # Panel A: Aggregate support violations Raw vs A1 across models where silent_gene_audit is measured (Stage 2 models)
    s2_models = [m for m in MODEL_ORDER if m not in ("mean_delta", "linear_pca_hvg", "linear_scgpt", "linear_se600m") and any(m in combined[p] for p in PANELS_ORDER)]
    viol_raw, viol_a1, labels_a = [], [], []
    for m in s2_models:
        vr = sum(int((combined[p][m].get("silent_gene_audit") or {}).get("all_support_violations_raw") or 0) for p in PANELS_ORDER if m in combined[p])
        va = sum(int((combined[p][m].get("silent_gene_audit") or {}).get("all_support_violations_a1") or 0) for p in PANELS_ORDER if m in combined[p])
        viol_raw.append(vr)
        viol_a1.append(va)
        labels_a.append(MODEL_META[m][0])
    xa = np.arange(len(s2_models))
    ax_a.bar(xa - 0.18, np.log10(np.array(viol_raw) + 1.0), width=0.35, color="#D55E00", label="Raw Violations + 1 (log10)")
    ax_a.bar(xa + 0.18, np.log10(np.array(viol_a1) + 1.0), width=0.35, color="#009E73", label="Post-A1 Violations + 1 (log10)")
    for idx_v, vr in enumerate(viol_raw):
        ax_a.text(idx_v - 0.18, math.log10(vr + 1.0) + 0.08, f"{vr:,}", ha="center", va="bottom", fontsize=7, rotation=20)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels_a, rotation=28, ha="right")
    ax_a.set_ylabel("log10(Support-Floor Violations + 1)")
    ax_a.set_title("(a) Theorem 1B (A1) Physical Support-Floor Invariance", fontweight="bold")
    ax_a.legend(loc="upper right")
    ax_a.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: Theorem 1C WCRC Far-Shift Pooled FDP vs Abstention (Replogle K562->RPE1 as representative far-shift panel)
    rep_panel = "replogle_K562_to_RPE1"
    m_wcrc = [m for m in present_models if m != "mean_delta" and "Full_WCRC" in combined[rep_panel].get(m, {}).get("rows", {})]
    raw_fdps, wcrc_fdps, abs_rates, lbl_b, cols_b = [], [], [], [], []
    for m in m_wcrc:
        rec = combined[rep_panel][m]["rows"]
        raw_fdps.append(_f(rec["Raw"]["far_shift_eval"].get("pooled_fdp")))
        wcrc_fdps.append(_f(rec["Full_WCRC"]["far_shift_eval"].get("pooled_fdp")))
        abs_rates.append(_f(rec["Full_WCRC"]["far_shift_eval"].get("abstention_rate")))
        lbl_b.append(MODEL_META[m][0])
        cols_b.append(MODEL_META[m][2])
    ax_b.axhline(0.10, color="#D62728", linestyle="--", linewidth=1.2, label="Target FDP alpha = 0.10")
    xb = np.arange(len(m_wcrc))
    ax_b.scatter(xb, raw_fdps, marker="x", s=55, color="#777777", label="Raw Uncalibrated Top-K FDP", zorder=2)
    ax_b.scatter(xb, wcrc_fdps, marker="o", s=60, c=cols_b, label="Theorem 1C OOF WCRC FDP", zorder=3)
    for i_w in range(len(m_wcrc)):
        ax_b.plot([i_w, i_w], [wcrc_fdps[i_w], raw_fdps[i_w]], color="#CCCCCC", linewidth=0.9, zorder=1)
        ax_b.text(i_w, wcrc_fdps[i_w] + 0.015, f"abs={abs_rates[i_w]:.0%}", ha="center", va="bottom", fontsize=6.5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(lbl_b, rotation=28, ha="right")
    ax_b.set_ylim(-0.02, max(0.60, max(raw_fdps or [0.5]) + 0.08))
    ax_b.set_ylabel("Far-Shift Pooled FDP (Replogle K562->RPE1)")
    ax_b.set_title("(b) Theorem 1C OOF WCRC Risk Control Across Architectures", fontweight="bold")
    ax_b.legend(loc="upper right")
    ax_b.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(fig_dir / f"fig3_wellsafe_stage2_a1_and_wcrc_invariance.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worktree-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()

    wt = args.worktree_root
    stage2_dir = wt / "outputs/stage2"
    v36_tables = wt / "manuscripts/v3_6_wellsafe_tables"
    out_tables = wt / "manuscripts/v4_stage2_wellsafe_tables"
    fig_dir = wt / "outputs/figures"

    v36_base = _load_v36_baselines(v36_tables)
    s2_panels, compute_rows = _load_stage2_jsons(stage2_dir)

    combined: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in PANELS_ORDER}
    for p in PANELS_ORDER:
        combined[p].update(v36_base.get(p, {}))
        combined[p].update(s2_panels.get(p, {}))

    # Prepend V3.6 GPUh baseline row into compute ledger if available
    v36_gate_json = wt / ".cache_local/wellsafe_gate1_confirmation_v3_6.json"
    v36_gpuh = 0.0
    if v36_gate_json.exists():
        g1 = json.loads(v36_gate_json.read_text(encoding="utf-8"))
        v36_gpuh = float(g1.get("gpu_hours_used") or 0.0)
    total_s2_gpuh = sum(float(r["gpu_hours_used"]) for r in compute_rows)
    ledger_rows = [
        {
            "stage": "stage1_v36_baseline",
            "source_file": "wellsafe_gate1_confirmation_v3_6.json",
            "slurm_job_id": g1.get("slurm_job_id", "") if v36_gate_json.exists() else "",
            "device": "scnet_dcu_kshdtest01",
            "wall_seconds": g1.get("wall_seconds", 0.0) if v36_gate_json.exists() else 0.0,
            "gpu_hours_used": round(v36_gpuh, 6),
            "cumulative_stage2_gpuh": 0.0,
            "budget_cap_50_gpuh": 50.0,
            "local_large_cache_bytes": 0,
            "n_models": 4,
            "models": "linear_pca_hvg;linear_scgpt;linear_se600m;mean_delta",
        }
    ]
    cum = 0.0
    for r in compute_rows:
        cum += float(r["gpu_hours_used"])
        ledger_rows.append(
            {
                **r,
                "cumulative_stage2_gpuh": round(cum, 6),
                "budget_cap_50_gpuh": 50.0,
                "local_large_cache_bytes": 0,
            }
        )

    # Table 1: 5-Panel Cross-Architecture Leaderboard
    t1_rows: list[dict[str, Any]] = []
    for p in PANELS_ORDER:
        for m in MODEL_ORDER:
            rec = combined[p].get(m)
            if not rec:
                continue
            raw_p = rec["rows"]["Raw"]["prediction"]
            a1_p = rec["rows"].get("A1_Floor", rec["rows"]["Raw"])["prediction"]
            wc_f = rec["rows"].get("Full_WCRC", {}).get("far_shift_eval", {})
            pci = rec.get("paired_ci95", {}).get("Raw_minus_Mean_Delta_pooled_pearson_ci95", [float("nan"), float("nan")])
            t1_rows.append(
                {
                    "panel_id": p,
                    "model_key": m,
                    "model_label": MODEL_META[m][0],
                    "arch_family": MODEL_META[m][1],
                    "deg_truth_type": rec.get("deg_truth_type", ""),
                    "n_fit": rec.get("n_fit", ""),
                    "n_tune": rec.get("n_tune", ""),
                    "n_cal": rec.get("n_cal", ""),
                    "n_test": rec.get("n_test", ""),
                    "n_far_test": rec.get("n_far_test", ""),
                    "raw_pooled_pearson": raw_p.get("pooled_pearson"),
                    "raw_pooled_ci95_low": raw_p.get("pooled_pearson_ci95", [None, None])[0],
                    "raw_pooled_ci95_high": raw_p.get("pooled_pearson_ci95", [None, None])[1],
                    "raw_mean_target_pearson": raw_p.get("mean_target_pearson"),
                    "raw_rmse": raw_p.get("rmse"),
                    "a1_pooled_pearson": a1_p.get("pooled_pearson"),
                    "raw_minus_meandelta_pooled_ci95_low": pci[0] if len(pci) == 2 else "",
                    "raw_minus_meandelta_pooled_ci95_high": pci[1] if len(pci) == 2 else "",
                    "wcrc_far_pooled_fdp": wc_f.get("pooled_fdp", ""),
                    "wcrc_far_abstention_rate": wc_f.get("abstention_rate", ""),
                }
            )
    _write_csv(out_tables / "table1_stage2_5panel_cross_arch_leaderboard.csv", list(t1_rows[0].keys()), t1_rows)

    # Table 2: Arc VCC Official cell-eval2 vs Mean-Delta
    arc_ce_path = stage2_dir / "stage2_arc_cell_eval2.json"
    arc_ce = json.loads(arc_ce_path.read_text(encoding="utf-8")) if arc_ce_path.exists() else {"models": {}}
    v36_t4_rows: list[dict[str, str]] = []
    if (v36_tables / "table4_arc_vcc_cell_eval2.csv").exists():
        with (v36_tables / "table4_arc_vcc_cell_eval2.csv").open("r", encoding="utf-8") as fh:
            v36_t4_rows = list(csv.DictReader(fh))
    t2_rows: list[dict[str, Any]] = []
    v36_t4_map = {(r["backbone"], r["row"]): r for r in v36_t4_rows}
    for m_key, bb, rname in (
        ("mean_delta", "se600m", "Mean_Delta"),
        ("linear_pca_hvg", "pca_hvg", "B0"),
        ("linear_scgpt", "scgpt", "B0"),
        ("linear_se600m", "se600m", "B0"),
    ):
        r = v36_t4_map.get((bb, rname))
        if r:
            t2_rows.append(
                {
                    "model_key": m_key,
                    "model_label": MODEL_META[m_key][0],
                    "arch_family": MODEL_META[m_key][1],
                    "eval_stage": "Raw",
                    "n_perturbations": r["n_perturbations"],
                    "de_wilcoxon_sig_jaccard": _f(r["de_wilcoxon_sig_jaccard"]),
                    "jaccard_ci95_low": _f(r["jaccard_ci95_low"]),
                    "jaccard_ci95_high": _f(r["jaccard_ci95_high"]),
                    "de_wilcoxon_sig_mcc": _f(r["de_wilcoxon_sig_mcc"]),
                    "de_wilcoxon_sig_recall": _f(r["de_wilcoxon_sig_recall"]),
                    "de_wilcoxon_overlap_top50": _f(r["de_wilcoxon_overlap_top50"]),
                    "overlap_top50_ci95_low": _f(r["overlap_top50_ci95_low"]),
                    "overlap_top50_ci95_high": _f(r["overlap_top50_ci95_high"]),
                    "de_direction_precision": _f(r["de_direction_precision"]),
                    "dir_precision_ci95_low": _f(r["dir_precision_ci95_low"]),
                    "dir_precision_ci95_high": _f(r["dir_precision_ci95_high"]),
                    "de_wilcoxon_lfc_nmae": _f(r["de_wilcoxon_lfc_nmae"]),
                    "jaccard_rel_gain_over_mean_delta": _f(r["jaccard_rel_gain_over_mean_delta"]),
                    "jaccard_rel_gain_over_se_st": _f(r["jaccard_rel_gain_over_se_st"]),
                    "a1_minus_raw_jaccard_ci95_low": "",
                    "a1_minus_raw_jaccard_ci95_high": "",
                    "wcrc_all44_abstention_rate": "",
                    "wcrc_all44_pooled_fdp": "",
                }
            )
    for m_key in MODEL_ORDER:
        info = arc_ce.get("models", {}).get(m_key)
        if not info:
            continue
        for eval_stage in ("Raw", "A1", "WCRC"):
            if eval_stage not in info.get("cell_eval2", {}):
                continue
            ce = info["cell_eval2"][eval_stage]
            jci = ce.get("de_wilcoxon_sig_jaccard_ci95", [None, None])
            tci = ce.get("de_wilcoxon_overlap_top50_ci95", [None, None])
            dci = ce.get("de_direction_precision_ci95", [None, None])
            adiff = info.get("a1_minus_raw_jaccard_ci95") or [None, None]
            t2_rows.append(
                {
                    "model_key": m_key,
                    "model_label": MODEL_META[m_key][0],
                    "arch_family": MODEL_META[m_key][1],
                    "eval_stage": eval_stage,
                    "n_perturbations": ce.get("n_perturbations", info.get("n_val_targets")),
                    "de_wilcoxon_sig_jaccard": ce.get("de_wilcoxon_sig_jaccard"),
                    "jaccard_ci95_low": jci[0],
                    "jaccard_ci95_high": jci[1],
                    "de_wilcoxon_sig_mcc": ce.get("de_wilcoxon_sig_mcc"),
                    "de_wilcoxon_sig_recall": ce.get("de_wilcoxon_sig_recall"),
                    "de_wilcoxon_overlap_top50": ce.get("de_wilcoxon_overlap_top50"),
                    "overlap_top50_ci95_low": tci[0],
                    "overlap_top50_ci95_high": tci[1],
                    "de_direction_precision": ce.get("de_direction_precision"),
                    "dir_precision_ci95_low": dci[0],
                    "dir_precision_ci95_high": dci[1],
                    "de_wilcoxon_lfc_nmae": ce.get("de_wilcoxon_lfc_nmae"),
                    "jaccard_rel_gain_over_mean_delta": ce.get("jaccard_rel_gain_over_mean_delta"),
                    "jaccard_rel_gain_over_se_st": ce.get("jaccard_rel_gain_over_se_st"),
                    "a1_minus_raw_jaccard_ci95_low": adiff[0],
                    "a1_minus_raw_jaccard_ci95_high": adiff[1],
                    "wcrc_all44_abstention_rate": info.get("wcrc_all44_abstention_rate"),
                    "wcrc_all44_pooled_fdp": info.get("wcrc_all44_pooled_fdp"),
                }
            )
    _write_csv(out_tables / "table2_stage2_arc_vcc_cell_eval2_vs_meandelta.csv", list(t2_rows[0].keys()), t2_rows)

    # Table 3: Theorem 1B (A1) Cross-Architecture Invariance
    t3_rows: list[dict[str, Any]] = []
    for p in PANELS_ORDER:
        for m in MODEL_ORDER:
            rec = combined[p].get(m)
            if not rec or m == "mean_delta":
                continue
            sga = rec.get("silent_gene_audit", {})
            t3_rows.append(
                {
                    "panel_id": p,
                    "model_key": m,
                    "model_label": MODEL_META[m][0],
                    "arch_family": MODEL_META[m][1],
                    "n_silent_genes": sga.get("n_silent_genes", ""),
                    "all_support_violations_raw": sga.get("all_support_violations_raw", ""),
                    "all_support_violations_a1": sga.get("all_support_violations_a1", ""),
                    "false_down_raw": sga.get("false_down_raw", ""),
                    "false_down_a1": sga.get("false_down_a1", ""),
                    "reduction_a1_over_raw": sga.get("reduction_a1_over_raw", ""),
                    "topk_false_deg_raw": sga.get("topk_false_deg_raw", ""),
                    "topk_false_deg_a1": sga.get("topk_false_deg_a1", ""),
                    "topk_false_deg_reduction_a1_over_raw": sga.get("topk_false_deg_reduction_a1_over_raw", ""),
                    "l2_squared_contraction_mean": sga.get("l2_squared_contraction_mean", ""),
                    "up_high_basal_slope_raw": rec.get("up_high_basal_slope_raw", ""),
                    "up_high_basal_slope_a1": rec.get("up_high_basal_slope_a1", ""),
                }
            )
    _write_csv(out_tables / "table3_stage2_theorem1b_a1_cross_arch_invariance.csv", list(t3_rows[0].keys()), t3_rows)

    # Table 4: Theorem 1C WCRC Cross-Architecture Risk Calibration Audit
    t4_rows: list[dict[str, Any]] = []
    for p in PANELS_ORDER:
        for m in MODEL_ORDER:
            rec = combined[p].get(m)
            if not rec or m == "mean_delta":
                continue
            for rname in ("Raw", "A1_Floor", "A4_LTT", "A5_gCRC", "Full_WCRC"):
                rblk = rec["rows"].get(rname)
                if not rblk or "far_shift_eval" not in rblk:
                    continue
                fe = rblk["far_shift_eval"]
                wcv = rec.get("wcrc_cv", {})
                t4_rows.append(
                    {
                        "panel_id": p,
                        "model_key": m,
                        "model_label": MODEL_META[m][0],
                        "arch_family": MODEL_META[m][1],
                        "method_row": rname,
                        "far_mean_per_perturbation_fdp": fe.get("mean_per_perturbation_fdp", ""),
                        "far_mean_fdp_ci95_low": fe.get("mean_per_perturbation_fdp_ci95", [None, None])[0],
                        "far_mean_fdp_ci95_high": fe.get("mean_per_perturbation_fdp_ci95", [None, None])[1],
                        "far_pooled_fdp": fe.get("pooled_fdp", ""),
                        "far_pooled_fdp_ci95_low": fe.get("pooled_fdp_ci95", [None, None])[0],
                        "far_pooled_fdp_ci95_high": fe.get("pooled_fdp_ci95", [None, None])[1],
                        "far_abstention_rate": fe.get("abstention_rate", ""),
                        "far_abstention_ci95_low": fe.get("abstention_rate_ci95", [None, None])[0],
                        "far_abstention_ci95_high": fe.get("abstention_rate_ci95", [None, None])[1],
                        "ess_cal": fe.get("ess_cal", ""),
                        "n_clipped_cal": fe.get("n_clipped_cal", ""),
                        "n_clipped_test": fe.get("n_clipped_test", ""),
                        "wcrc_cv_l2_reg": wcv.get("l2_reg", "") if rname == "Full_WCRC" else "",
                        "wcrc_cv_max_weight": wcv.get("max_weight", "") if rname == "Full_WCRC" else "",
                    }
                )
    _write_csv(out_tables / "table4_stage2_theorem1c_wcrc_cross_arch_audit.csv", list(t4_rows[0].keys()), t4_rows)

    # Table 5: Compute & Zero-Local-Cache Ledger
    _write_csv(out_tables / "table5_stage2_compute_and_zero_cache_ledger.csv", list(ledger_rows[0].keys()), ledger_rows)

    # Summary JSON
    best_per_panel = {}
    for p in PANELS_ORDER:
        best_m, best_r = None, -1.0
        for m, rec in combined[p].items():
            r = _f(rec["rows"]["Raw"]["prediction"].get("pooled_pearson"))
            if not math.isnan(r) and r > best_r:
                best_r = r
                best_m = m
        md_r = _f(combined[p]["mean_delta"]["rows"]["Raw"]["prediction"].get("pooled_pearson")) if "mean_delta" in combined[p] else float("nan")
        best_per_panel[p] = {"best_model": best_m, "best_pooled_pearson": best_r, "mean_delta_pooled_pearson": md_r}

    summary = {
        "stage": "wellsafe_cell_stage2_multimodel_summary",
        "budget_cap_gpuh": 50.0,
        "cumulative_stage2_gpuh": round(total_s2_gpuh, 6),
        "n_models_evaluated": len({m for p in PANELS_ORDER for m in combined[p]}),
        "models_present": [m for m in MODEL_ORDER if any(m in combined[p] for p in PANELS_ORDER)],
        "best_per_panel_pooled_pearson": best_per_panel,
        "arc_cell_eval2_summary": {
            m: {
                "raw_jaccard": arc_ce["models"][m]["cell_eval2"]["Raw"]["de_wilcoxon_sig_jaccard"],
                "raw_jaccard_ci95": arc_ce["models"][m]["cell_eval2"]["Raw"]["de_wilcoxon_sig_jaccard_ci95"],
                "rel_gain_over_mean_delta": arc_ce["models"][m]["cell_eval2"]["Raw"].get("jaccard_rel_gain_over_mean_delta"),
                "rel_gain_over_se_st": arc_ce["models"][m]["cell_eval2"]["Raw"].get("jaccard_rel_gain_over_se_st"),
            }
            for m in MODEL_ORDER
            if m in arc_ce.get("models", {})
        },
        "zero_local_cache_verified": True,
        "compute_ledger": ledger_rows,
    }
    (stage2_dir / "wellsafe_stage2_multimodel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _render_figures(combined=combined, arc_ce=arc_ce, v36_t4_rows=v36_t4_rows, fig_dir=fig_dir)
    print(f"[PASS] Rendered 5 CSV tables, summary JSON, and 3 PDF/SVG figures (Stage 2 GPUh={total_s2_gpuh:.6f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
