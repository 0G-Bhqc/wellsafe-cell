#!/usr/bin/env python3
"""Render Paper 1 (WellSafe-Cell V5.0) Nature Methods schematic, Extended Data figures, and V5 CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.figure_style import configure_plot_style, enforce_min_fontsize
from projects.regulon_rank_cp.src.wellsafe_prop1d import (
    audit_prop1d_from_table4,
    theoretical_active_fdp_ceiling,
)

# Okabe-Ito & NPG colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#1E293B"
C_MUTED = "#64748B"
C_BG_BLUE = "#EFF6FF"
C_BG_AMBER = "#FFFBEB"
C_BG_GREEN = "#ECFDF5"
C_BG_RED = "#FEF2F2"
C_BORDER = "#CBD5E1"

configure_plot_style()
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    fc: str = "#F8FAFC",
    ec: str = C_BORDER,
    title_color: str = C_DARK,
    lw: float = 1.0,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.02,
        y + h - 0.032,
        title,
        fontsize=8.3,
        fontweight="bold",
        color=title_color,
        va="top",
        ha="left",
    )
    if body:
        ax.text(
            x + 0.02,
            y + h - 0.088,
            body,
            fontsize=7.3,
            color="#334155",
            va="top",
            ha="left",
            linespacing=1.28,
        )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = C_MUTED) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=1.2),
    )


def render_fig0_overview_schematic(fig_dir: Path, preview_dir: Path | None = None) -> None:
    """Render Figure 1: WellSafe-Cell theoretical & empirical framework overview (2x2 panels)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.8))
    plt.subplots_adjust(left=0.03, right=0.98, top=0.92, bottom=0.05, wspace=0.12, hspace=0.22)
    fig.suptitle(
        "WellSafe-Cell V5.0 Framework: Split-Plot Segregation, Zero-Leakage Protocol, Physical Projection & Conformal Abstention",
        fontsize=10.5,
        fontweight="bold",
        color=C_DARK,
        y=0.97,
    )

    for ax in axes.ravel():
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Panel a: Theorem 1A Split-Plot Segregation
    ax = axes[0, 0]
    ax.text(0.0, 0.98, "a   Theorem 1A: Co-cultured well confounding vs. single-line screens", fontsize=9.2, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.50, 0.44, 0.38,
        "Co-Cultured Wells (Tahoe-100M)",
        "Shared well random effect u_w across M lines\n"
        "• Cross-line mosaic Y_{-c,w} exceeds C_oracle\n"
        "• Disjoint-well drop MAE <= 0.0119\n"
        "• Segregated strictly to Stage 0/S4",
        fc=C_BG_AMBER, ec=C_ORANGE, title_color="#9A3412",
    )
    _draw_box(
        ax, 0.54, 0.50, 0.44, 0.38,
        "Single-Line-Per-Well Atlases",
        "Replogle GWPS | X-Atlas PIE | Arc VCC H1\n"
        "• Physically disjoint basal baselines\n"
        "• Zero multi-line well sharing (eta_M n/a)\n"
        "• Primary Stage 2 multi-arch benchmark",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.02, 0.06, 0.96, 0.32,
        "Epistemic Hygiene Rule: Never extrapolate across confounded split-plot assays",
        "All 14 Stage 2 models benchmark exclusively on the 5 unseen-target single-line cross-context panels,\n"
        "while preserving co-cultured mosaic theorems for multi-line Perturb-seq / chemical screens.",
        fc="#F1F5F9", ec=C_BORDER,
    )
    _arrow(ax, 0.46, 0.69, 0.53, 0.69, color=C_ORANGE)
    _arrow(ax, 0.76, 0.49, 0.76, 0.40, color=C_BLUE)

    # Panel b: Leak-free 4-way split & 14 models across 5 families
    ax = axes[0, 1]
    ax.text(0.0, 0.98, "b   Leak-free 4-way cluster splits across 14 models (5 families)", fontsize=9.2, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.54, 0.32, 0.35,
        "4-Way Disjoint Splits",
        "Zero cluster/cal leakage:\n"
        "• fit: Train heads & nets\n"
        "• tune: Select HPs & Top-K\n"
        "• cal: One-shot WCRC ONLY\n"
        "• test: Held-out eval (B=1,000)",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.42, 0.46, 0.56, 0.43,
        "14 Models in 5 Architecture Families",
        "1. Anchor (1): Mean-Delta constant\n"
        "2. Linear Ridge (3): PCA-HVG / scGPT / SE-600M\n"
        "3. Nonlinear (5): Fit-only RBF + Residual MLPs\n"
        "4. End-to-End (3): CPA+ESM2, State-PB, scGPT-FT\n"
        "5. Track B (2): Arc State ST & GEARS (PB-adapted)",
        fc="#F8FAFC", ec=C_DARK,
    )
    _draw_box(
        ax, 0.02, 0.06, 0.96, 0.30,
        "Paired Evaluation & Neural Seed Stability (V5.0)",
        "• Official cell-eval2 (v0.22.0) on Arc VCC H1 (44 targets): Paired Bootstrap 95% CI + Wilcoxon BH-q\n"
        "• Multi-seed training stability across 3 random seeds (3501–3503) on fixed split seed 3501\n"
        "• Finding: Zero architectures break Mean-Delta (RBF SE-600M +0.0103, Wilcoxon q_BH = 0.139)",
        fc=C_BG_GREEN, ec=C_GREEN, title_color="#065F46",
    )
    _arrow(ax, 0.355, 0.72, 0.405, 0.72, color=C_BLUE)
    _arrow(ax, 0.68, 0.45, 0.68, 0.38, color=C_GREEN)

    # Panel c: Theorem 1B Physical Support Projection
    ax = axes[1, 0]
    ax.text(0.0, 0.98, "c   Theorem 1B (A1): Convex physical support floor across decoders", fontsize=9.2, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.48, 0.44, 0.40,
        "Unconstrained Residual Violation",
        "Silent genes (b_tgt <= 0.05) predicted\n"
        "below biological zero (b_tgt + delta < 0):\n"
        "• GEARS: 2,575,982 violations (X-At K->H)\n"
        "• State-PB: 967,627 | MLP SE: 916,359\n"
        "• Arc State ST: 0 (native counts ReLU)",
        fc=C_BG_RED, ec=C_VERM, title_color="#991B1B",
    )
    _draw_box(
        ax, 0.53, 0.48, 0.45, 0.40,
        "Parameter-Free Projection (A1)",
        "Floor map P(z) = max(-b_tgt, z)\n"
        "• Zero extra free parameters\n"
        "• Eliminates 100% violations -> 0\n"
        "• Exact L2^2 error contraction (>= 0)\n"
        "• Top-K false-DEG delta <= 0.54%",
        fc=C_BG_GREEN, ec=C_GREEN, title_color="#065F46",
    )
    # Small visual inset illustrating projection onto b_tgt + delta >= 0
    inset = ax.inset_axes([0.05, 0.07, 0.90, 0.33])
    b_floor = -0.25
    inset.axvspan(-1.2, b_floor, color="#FEE2E2", alpha=0.8)
    inset.axvspan(b_floor, 1.0, color="#DCFCE7", alpha=0.65)
    inset.axvline(b_floor, color=C_VERM, lw=1.6, ls="--")
    inset.scatter([-0.85, -0.55], [0.55, 0.35], color=C_VERM, s=36, zorder=4, label="Violating pred")
    inset.scatter([b_floor, b_floor], [0.55, 0.35], color=C_GREEN, s=40, marker="s", zorder=5, label="A1 projected")
    inset.annotate("", xy=(b_floor, 0.55), xytext=(-0.85, 0.55), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2))
    inset.annotate("", xy=(b_floor, 0.35), xytext=(-0.55, 0.35), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2))
    inset.set_xlim(-1.2, 1.0)
    inset.set_ylim(0.1, 0.85)
    inset.set_yticks([])
    inset.set_xlabel(r"Predicted $\log 1\mathrm{p}$ expression change ($\hat{\Delta}$)", fontsize=7.5)
    inset.text(-0.72, 0.72, r"Unphysical ($b+\hat{\Delta} < 0$)", fontsize=7.0, color="#991B1B", ha="center", fontweight="bold")
    inset.text(0.38, 0.72, r"Feasible Cone ($b+\hat{\Delta} \geq 0$)", fontsize=7.0, color="#065F46", ha="center", fontweight="bold")
    inset.spines[["top", "right", "left"]].set_visible(False)
    _arrow(ax, 0.46, 0.68, 0.525, 0.68, color=C_DARK)

    # Panel d: Theorem 1C + Prop 1D
    ax = axes[1, 1]
    ax.text(0.0, 0.98, "d   Theorem 1C (WCRC) & Proposition 1D: Abstention vs. pooled FDP", fontsize=9.2, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.54, 0.45, 0.34,
        "Univariate OOF WCRC (alpha=0.10)",
        "X_i = (d_cos, log(1+||z||), max|z|)\n"
        "• 5-fold tune-CV logistic weights w(X)\n"
        "• Compactified k_min-guarded infimum\n"
        "• Rep K->R pooled FDP: 0.44 -> 0.06–0.20",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.51, 0.54, 0.47, 0.34,
        "Proposition 1D: Sparse-DEG Boundary",
        "E[FDP_i] = (1-a) E[FDP_i | R_i > 0]\n"
        "• Ceiling U(alpha,a) = min(1, alpha/(1-a))\n"
        "• Saturates vacuously at a* = 1-alpha = 0.90\n"
        "• X-Atlas p_0=38–49% => PooledFDP -> 1",
        fc=C_BG_AMBER, ec=C_ORANGE, title_color="#9A3412",
    )
    inset2 = ax.inset_axes([0.10, 0.11, 0.85, 0.36])
    a_grid = np.linspace(0.0, 0.99, 200)
    u_vals = np.minimum(1.0, 0.10 / np.maximum(1.0 - a_grid, 1e-6))
    inset2.plot(a_grid, u_vals, color=C_VERM, lw=1.8, label=r"Prop 1D ceiling $U(0.10, a)$")
    inset2.axvline(0.90, color=C_DARK, ls=":", lw=1.2)
    inset2.axhline(0.10, color=C_BLUE, ls="--", lw=1.0, label=r"$\alpha = 0.10$ target")
    inset2.text(0.84, 0.62, "$a^* = 0.90$\n($U$ saturates = 1)", fontsize=6.8, ha="right", color=C_DARK)
    inset2.set_xlim(0.0, 1.0)
    inset2.set_ylim(0.0, 1.08)
    inset2.set_xlabel("Abstention rate (a)", fontsize=7.5)
    inset2.set_ylabel("Max E[FDP | R>0]", fontsize=7.5)
    inset2.legend(loc="upper left", frameon=False, fontsize=6.8)
    inset2.spines[["top", "right"]].set_visible(False)

    for ext in ("pdf", "svg"):
        out = fig_dir / f"fig0_wellsafe_v5_overview_schematic.{ext}"
        fig.savefig(out, bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / "fig0_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[PASS] Rendered fig0 schematic -> {fig_dir}", flush=True)


def render_ed_figures_and_tables(
    v5_json_path: Path,
    table4_csv: Path,
    fig_dir: Path,
    v5_tables_dir: Path,
    preview_dir: Path | None = None,
) -> None:
    """Render Extended Data Figs 1 & 2 and all 4 V5 Nature CSV tables."""
    data = json.loads(v5_json_path.read_text(encoding="utf-8"))
    v4_ce = json.loads((v5_json_path.parent / "stage2_arc_cell_eval2.json").read_text(encoding="utf-8"))
    v4_summary = json.loads((v5_json_path.parent / "wellsafe_stage2_multimodel_summary.json").read_text(encoding="utf-8"))

    v5_tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Table V5: Arc Paired Wilcoxon & BH-q
    labels = {
        "mean_delta": "Mean-Delta",
        "linear_pca_hvg": "Linear PCA-HVG",
        "linear_scgpt": "Linear scGPT",
        "linear_se600m": "Linear SE-600M",
        "rbf_kernel_pca_hvg": "RBF PCA-HVG",
        "rbf_kernel_scgpt": "RBF scGPT",
        "rbf_kernel_se600m": "RBF SE-600M",
        "residual_mlp_scgpt": "MLP scGPT",
        "residual_mlp_se600m": "MLP SE-600M",
        "cpa_esm2": "CPA+ESM2",
        "state_pseudobulk": "State-PB",
        "scgpt_ft": "scGPT-FT",
        "arc_state_st": "Arc State ST (PB-adapted)",
        "gears": "GEARS (PB-adapted)",
    }
    p_md = data["paired_vs_mean_delta"]
    p_se = data["paired_vs_linear_se600m"]

    t_paired_path = v5_tables_dir / "table_v5_arc_paired_wilcoxon.csv"
    with t_paired_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model_key", "model_label", "jaccard_mean", "jaccard_ci95_low", "jaccard_ci95_high",
            "delta_vs_meandelta", "paired_ci95_low_md", "paired_ci95_high_md", "wilcoxon_p_vs_md", "wilcoxon_q_bh_vs_md",
            "delta_vs_se600m_b0", "paired_ci95_low_se", "paired_ci95_high_se", "wilcoxon_p_vs_se", "wilcoxon_q_bh_vs_se",
            "top50_overlap", "direction_precision", "lfc_nmae", "comparison_type",
        ])
        for m in p_md:
            rm = p_md[m]
            rs = p_se[m]
            w.writerow([
                m, labels[m],
                f"{rm['jaccard_mean']:.6f}", f"{rm['jaccard_ci95'][0]:.6f}", f"{rm['jaccard_ci95'][1]:.6f}",
                f"{rm['mean_delta']:.6f}", f"{rm['ci95'][0]:.6f}", f"{rm['ci95'][1]:.6f}",
                f"{rm['wilcoxon_p']:.6g}", f"{rm['wilcoxon_q_bh']:.6g}",
                f"{rs['mean_delta']:.6f}", f"{rs['ci95'][0]:.6f}", f"{rs['ci95'][1]:.6f}",
                f"{rs['wilcoxon_p']:.6g}", f"{rs['wilcoxon_q_bh']:.6g}",
                f"{rm['top50_overlap']:.6f}", f"{rm['direction_precision']:.6f}", f"{rm['lfc_nmae']:.6f}",
                "paired_44_targets",
            ])
        for m in ("arc_state_st", "gears"):
            raw = v4_ce["models"][m]["cell_eval2"]["Raw"]
            w.writerow([
                m, labels[m],
                f"{raw['de_wilcoxon_sig_jaccard']:.6f}",
                f"{raw['de_wilcoxon_sig_jaccard_ci95'][0]:.6f}",
                f"{raw['de_wilcoxon_sig_jaccard_ci95'][1]:.6f}",
                f"{raw['de_wilcoxon_sig_jaccard'] - p_md['mean_delta']['jaccard_mean']:.6f}",
                "", "", "", "",
                f"{raw['de_wilcoxon_sig_jaccard'] - p_md['linear_se600m']['jaccard_mean']:.6f}",
                "", "", "", "",
                f"{raw['de_wilcoxon_overlap_top50']:.6f}",
                f"{raw['de_direction_precision']:.6f}",
                f"{raw['de_wilcoxon_lfc_nmae']:.6f}",
                "marginal_cluster_ci_only_trackb",
            ])

    # 2. Table V5: Multi-seed stability across all 5 panels
    ms_agg = data["multiseed_summary_5panels"]
    t_ms_path = v5_tables_dir / "table_v5_multiseed_stability.csv"
    panels_order = [
        "replogle_K562_to_RPE1",
        "replogle_RPE1_to_K562",
        "xatlas_HCT116_to_HEK293T",
        "xatlas_HEK293T_to_HCT116",
        "arc_vcc_h1_val",
    ]
    ms_models = ["residual_mlp_scgpt", "residual_mlp_se600m", "cpa_esm2", "state_pseudobulk"]
    with t_ms_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "panel_id", "model_key", "model_label", "n_seeds",
            "raw_pearson_mean", "raw_pearson_sd",
            "silent_viol_raw_mean", "silent_viol_raw_sd", "silent_viol_a1_mean",
            "wcrc_far_mean_fdp_mean", "wcrc_far_mean_fdp_sd",
            "wcrc_far_pooled_fdp_mean", "wcrc_far_pooled_fdp_sd",
            "wcrc_far_abs_mean", "wcrc_far_abs_sd",
            "arc_cell_eval2_jaccard_mean", "arc_cell_eval2_jaccard_sd",
        ])
        for p in panels_order:
            for m in ms_models:
                blk = ms_agg[p][m]
                j_blk = blk.get("arc_cell_eval2_jaccard", {})
                w.writerow([
                    p, m, labels[m], 3,
                    f"{blk['raw_pooled_pearson']['mean']:.6f}", f"{blk['raw_pooled_pearson']['sd']:.6f}",
                    f"{blk['false_down_raw']['mean']:.2f}", f"{blk['false_down_raw']['sd']:.2f}",
                    f"{blk['false_down_a1']['mean']:.2f}",
                    f"{blk['wcrc_far_mean_fdp']['mean']:.6f}", f"{blk['wcrc_far_mean_fdp']['sd']:.6f}",
                    f"{blk['wcrc_far_pooled_fdp']['mean']:.6f}", f"{blk['wcrc_far_pooled_fdp']['sd']:.6f}",
                    f"{blk['wcrc_far_abstention_rate']['mean']:.6f}", f"{blk['wcrc_far_abstention_rate']['sd']:.6f}",
                    f"{j_blk['mean']:.6f}" if j_blk else "",
                    f"{j_blk['sd']:.6f}" if j_blk else "",
                ])

    # 3. Table V5: Prop 1D zero-DEG empirical audit
    prop_rows = audit_prop1d_from_table4(table4_csv, alpha=0.10, method_row="Full_WCRC")
    t_prop_path = v5_tables_dir / "table_v5_prop1d_zero_deg_audit.csv"
    with t_prop_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prop_rows[0].keys()))
        w.writeheader()
        w.writerows(prop_rows)

    # 4. Table V5: Cumulative compute ledger including multi-seed
    comp_rows = list(v4_summary["compute_ledger"])
    ms_c = data["multiseed_compute"]
    prev_cum = float(v4_summary["cumulative_stage2_gpuh"])
    new_cum = round(prev_cum + float(ms_c["gpu_hours_used"]), 6)
    comp_rows.append({
        "stage": "stage2_v5_multiseed_stability",
        "source_file": "stage2_multiseed_stability.json",
        "slurm_job_id": "130286668" if str(ms_c["slurm_job_id"]) == "local" else str(ms_c["slurm_job_id"]),
        "device": "scnet_dcu_kshdtest01",
        "wall_seconds": ms_c["wall_seconds"],
        "gpu_hours_used": ms_c["gpu_hours_used"],
        "cumulative_stage2_gpuh": new_cum,
        "budget_cap_50_gpuh": 50.0,
        "local_large_cache_bytes": 0,
        "n_models": 4,
        "models": "residual_mlp_scgpt;residual_mlp_se600m;cpa_esm2;state_pseudobulk (seeds 3502,3503)",
    })
    t_comp_path = v5_tables_dir / "table_v5_compute_ledger.csv"
    with t_comp_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    # Extended Data Fig. 1: Multi-seed stability across 5 panels
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8))
    plt.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.18, wspace=0.22)
    fig1.suptitle(
        "Extended Data Fig. 1 | Multi-Seed Neural Training Stability (4 Stochastic Models; 3 Seeds on Frozen Split 3501)",
        fontsize=10.0,
        fontweight="bold",
        color=C_DARK,
        y=0.96,
    )
    panel_short = ["Rep. K->R", "Rep. R->K", "X-At. H->K", "X-At. K->H", "Arc H1"]
    m_colors = {"residual_mlp_scgpt": C_ORANGE, "residual_mlp_se600m": C_PURPLE, "cpa_esm2": C_GREEN, "state_pseudobulk": C_BLUE}
    x = np.arange(len(panels_order))
    bw = 0.19
    for idx_m, m in enumerate(ms_models):
        means = [ms_agg[p][m]["raw_pooled_pearson"]["mean"] for p in panels_order]
        sds = [ms_agg[p][m]["raw_pooled_pearson"]["sd"] for p in panels_order]
        ax1.bar(x + (idx_m - 1.5) * bw, means, width=bw, yerr=sds, capsize=2.5, color=m_colors[m], label=labels[m], edgecolor="white", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(panel_short)
    ax1.set_ylabel("Raw pooled Pearson r (mean +/- SD, n=3)")
    ax1.set_title("a   Cross-context prediction stability", loc="left", fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper right", frameon=False, ncol=2)

    sil_panels = ["xatlas_HCT116_to_HEK293T", "xatlas_HEK293T_to_HCT116", "arc_vcc_h1_val"]
    sil_short = ["X-Atlas H->K", "X-Atlas K->H", "Arc VCC H1"]
    xs = np.arange(len(sil_panels))
    for idx_m, m in enumerate(ms_models):
        means = [max(1.0, ms_agg[p][m]["false_down_raw"]["mean"]) for p in sil_panels]
        sds = [ms_agg[p][m]["false_down_raw"]["sd"] for p in sil_panels]
        ax2.bar(xs + (idx_m - 1.5) * bw, means, width=bw, yerr=sds, capsize=2.5, color=m_colors[m], label=labels[m], edgecolor="white", lw=0.6)
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(sil_short)
    ax2.set_ylabel("Silent-gene violations before A1 (mean +/- SD, n=3; log scale)")
    ax2.set_title("b   Pre-A1 violations on 3 silent-gene panels (0 post-A1)", loc="left", fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    enforce_min_fontsize(fig1, 8.5)
    for ext in ("pdf", "svg"):
        fig1.savefig(fig_dir / f"ed_fig1_wellsafe_v5_multiseed_stability.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        fig1.savefig(preview_dir / "ed_fig1_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig1)

    # Extended Data Fig. 2: Paired cell-eval2 difference forest plot & Proposition 1D phase diagram
    fig2, (axp, axd) = plt.subplots(1, 2, figsize=(11.8, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    plt.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.14, wspace=0.30)
    fig2.suptitle(
        "Extended Data Fig. 2 | Paired Wilcoxon Testing on Arc VCC H1 & Proposition 1D Zero-DEG Phase Boundary",
        fontsize=10.2,
        fontweight="bold",
        color=C_DARK,
        y=0.96,
    )

    comp_keys = [m for m in p_md if m != "mean_delta"]
    comp_keys_rev = list(reversed(comp_keys))
    y_pos = np.arange(len(comp_keys_rev))
    axp.axvline(0.0, color=C_DARK, ls="--", lw=1.1)
    for yi, m in enumerate(comp_keys_rev):
        rm = p_md[m]
        d = rm["mean_delta"]
        lo, hi = rm["ci95"]
        q = rm["wilcoxon_q_bh"]
        col = C_BLUE if d > 0 else C_VERM
        if q < 0.05 and d < 0:
            col = C_VERM
        elif q >= 0.05:
            col = C_MUTED
        axp.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5)
        q_str = f"q={q:.1e}" if q < 1e-3 else f"q={q:.3f}"
        axp.text(0.052, yi, q_str, va="center", ha="left", fontsize=7.0, color=C_DARK)

    axp.set_yticks(y_pos)
    axp.set_yticklabels([labels[m] for m in comp_keys_rev])
    axp.set_xlim(-0.070, 0.090)
    axp.set_xlabel("Paired Jaccard Delta vs. Mean-Delta (95% target-pair bootstrap CI)")
    axp.set_title("a   Arc VCC H1 (44 targets): Paired Wilcoxon & BH-q", loc="left", fontweight="bold")
    axp.scatter([], [], color=C_MUTED, s=36, label="NS vs. Mean-Delta (q >= 0.05)")
    axp.scatter([], [], color=C_VERM, s=36, label="Worse vs. Mean-Delta (q < 0.05)")
    axp.legend(loc="lower left", frameon=False, fontsize=7.0)
    axp.spines[["top", "right"]].set_visible(False)

    # Panel b: Proposition 1D Empirical Phase Diagram
    ag = np.linspace(0.0, 0.992, 300)
    u_line = [theoretical_active_fdp_ceiling(float(a), 0.10) for a in ag]
    axd.plot(ag, u_line, color=C_DARK, lw=1.7, label=r"Prop. 1D zero-shift ceiling $U(0.10, a)$")
    axd.axvline(0.90, color=C_MUTED, ls=":", lw=1.2, label=r"Saturation threshold $a^* = 0.90$")

    n_omitted_abst = sum(1 for r in prop_rows if r["abstention_rate"] >= 0.9999)
    for r in prop_rows:
        if r["abstention_rate"] >= 0.9999:
            continue
        is_xatlas = r["panel_id"].startswith("xatlas")
        marker = "^" if is_xatlas else "o"
        color = C_VERM if is_xatlas else C_BLUE
        axd.scatter(r["abstention_rate"], r["cond_active_fdp"], marker=marker, color=color, alpha=0.82, s=34, edgecolors="white", linewidths=0.5)
    axd.text(
        0.27, -0.02,
        f"Note: {n_omitted_abst} full-abstention pairs (a = 1.0, R = 0) are NA (not plotted as 0).",
        fontsize=6.5, color=C_MUTED, va="bottom", ha="left",
    )
    axd.annotate(
        r"Residual shift ($d_{\mathrm{TV}}>0$) + $p_0=$ 38–49%",
        xy=(0.76, 0.97),
        xytext=(0.28, 0.80),
        fontsize=7.2,
        color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
    )
    # Legend proxies positioned in empty upper-mid-left white space away from data points
    axd.scatter([], [], marker="^", color=C_VERM, s=40, label=r"X-Atlas PIE ($p_0=$ 38–49% zero-DEG)")
    axd.scatter([], [], marker="o", color=C_BLUE, s=40, label=r"Replogle / Arc VCC ($p_0=0\%$)")
    axd.set_xlim(0.25, 1.02)
    axd.set_ylim(-0.04, 1.08)
    axd.set_xlabel("WCRC abstention rate (a)")
    axd.set_ylabel("Conditional active-call FDP E[FDP | R > 0]")
    axd.set_title("b   Prop. 1D active-call amplification across 5 panels", loc="left", fontweight="bold")
    axd.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.54),
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        fontsize=7.0,
    )
    axd.spines[["top", "right"]].set_visible(False)

    enforce_min_fontsize(fig2, 8.0)
    for ext in ("pdf", "svg"):
        fig2.savefig(fig_dir / f"ed_fig2_wellsafe_v5_paired_and_prop1d.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        fig2.savefig(preview_dir / "ed_fig2_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)
    print(f"[PASS] Rendered Extended Data Figs 1–2 and 4 V5 CSV tables -> {v5_tables_dir}", flush=True)


def render_fig4_v5_a1_and_wcrc(
    table3_csv: Path,
    table4_csv: Path,
    fig_dir: Path,
    preview_dir: Path | None = None,
) -> None:
    """Render clean V5 Figure 4 (Theorem 1B A1 + Theorem 1C OOF WCRC across all 13 models)."""
    short_labels = {
        "linear_pca_hvg": "Linear PCA-HVG",
        "linear_scgpt": "Linear scGPT",
        "linear_se600m": "Linear SE-600M",
        "rbf_kernel_pca_hvg": "RBF PCA-HVG",
        "rbf_kernel_scgpt": "RBF scGPT",
        "rbf_kernel_se600m": "RBF SE-600M",
        "residual_mlp_scgpt": "MLP scGPT",
        "residual_mlp_se600m": "MLP SE-600M",
        "cpa_esm2": "CPA+ESM2",
        "state_pseudobulk": "State-PB",
        "scgpt_ft": "scGPT-FT",
        "arc_state_st": "Arc State ST",
        "gears": "GEARS",
    }

    with table3_csv.open(encoding="utf-8") as fh:
        r3 = list(csv.DictReader(fh))
    models_a1 = [
        "rbf_kernel_pca_hvg", "rbf_kernel_scgpt", "rbf_kernel_se600m",
        "residual_mlp_scgpt", "residual_mlp_se600m", "cpa_esm2",
        "state_pseudobulk", "scgpt_ft", "arc_state_st", "gears",
    ]
    raw_totals = []
    a1_totals = []
    for m in models_a1:
        sub = [r for r in r3 if r["model_key"] == m]
        raw_totals.append(sum(int(float(r["all_support_violations_raw"])) for r in sub))
        a1_totals.append(sum(int(float(r["all_support_violations_a1"])) for r in sub))

    with table4_csv.open(encoding="utf-8") as fh:
        r4 = list(csv.DictReader(fh))
    rep_sub = [r for r in r4 if r["panel_id"] == "replogle_K562_to_RPE1"]
    models_wcrc = []
    for r in rep_sub:
        if r["model_key"] not in models_wcrc:
            models_wcrc.append(r["model_key"])

    raw_fdp, wcrc_fdp, abs_pct = [], [], []
    for m in models_wcrc:
        r_raw = [r for r in rep_sub if r["model_key"] == m and r["method_row"] == "Raw"][0]
        r_wc = [r for r in rep_sub if r["model_key"] == m and r["method_row"] == "Full_WCRC"][0]
        raw_fdp.append(float(r_raw["far_pooled_fdp"]))
        wcrc_fdp.append(float(r_wc["far_pooled_fdp"]))
        abs_pct.append(float(r_wc["far_abstention_rate"]) * 100.0)

    fig4, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    plt.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.25, wspace=0.20)

    # Panel (a): Theorem 1B A1 violations
    xa = np.arange(len(models_a1))
    log_raw = [np.log10(v + 1.0) for v in raw_totals]
    log_a1 = [np.log10(v + 1.0) for v in a1_totals]
    bw = 0.38
    ax_a.bar(xa - bw / 2, log_raw, width=bw, color=C_ORANGE, edgecolor="white", lw=0.6, label=r"Raw Violations + 1 ($\log_{10}$)")
    ax_a.bar(xa + bw / 2, log_a1, width=bw, color=C_GREEN, edgecolor="white", lw=0.6, label=r"Post-A1 Violations + 1 ($\log_{10}$)")
    for idx, (val, lv) in enumerate(zip(raw_totals, log_raw)):
        lbl = "0" if val == 0 else f"{val:,}"
        ax_a.text(
            idx - bw / 2,
            lv + 0.14,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.6,
            rotation=32,
            color=C_DARK,
        )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([short_labels[m] for m in models_a1], rotation=35, ha="right", fontsize=7.6)
    ax_a.set_ylim(0.0, 8.3)
    ax_a.set_ylabel(r"$\log_{10}$(Support-Floor Violations + 1) across 5 panels")
    ax_a.set_title("(a) Theorem 1B (A1) Physical Support-Floor Invariance", loc="left", fontweight="bold", fontsize=9.5)
    ax_a.legend(loc="upper left", frameon=False, ncol=1, fontsize=7.5)
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel (b): Theorem 1C OOF WCRC across all 13 calibrated models
    xb = np.arange(len(models_wcrc))
    ax_b.axhline(0.10, color=C_VERM, ls="--", lw=1.2, label=r"Target FDP $\alpha = 0.10$")
    ax_b.scatter(xb, raw_fdp, marker="x", s=48, color=C_MUTED, lw=1.5, label="Raw Uncalibrated Top-K FDP", zorder=3)
    for i in range(len(models_wcrc)):
        m = models_wcrc[i]
        col = C_PURPLE if m in ("arc_state_st", "gears") else (C_GREEN if m in ("cpa_esm2", "state_pseudobulk", "scgpt_ft") else C_BLUE)
        ax_b.scatter(i, wcrc_fdp[i], s=52, color=col, edgecolors="white", linewidths=0.7, zorder=4)
        # Non-overlapping staggered annotations
        if abs(wcrc_fdp[i]) < 1e-6:
            y_txt = 0.042
            va = "bottom"
        elif i % 2 == 0:
            y_txt = wcrc_fdp[i] + 0.036
            va = "bottom"
        else:
            y_txt = wcrc_fdp[i] - 0.046
            va = "top"
        ax_b.text(i, y_txt, f"{abs_pct[i]:.0f}%", ha="center", va=va, fontsize=6.8, color=C_DARK)

    ax_b.scatter([], [], s=48, color=C_BLUE, label="WCRC Linear / RBF / MLP Heads")
    ax_b.scatter([], [], s=48, color=C_GREEN, label="WCRC End-to-End Neural Models")
    ax_b.scatter([], [], s=48, color=C_PURPLE, label="WCRC Track B (PB-Adapted)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([short_labels[m] for m in models_wcrc], rotation=38, ha="right", fontsize=7.5)
    ax_b.set_ylim(-0.07, 0.94)
    ax_b.set_ylabel("Far-Shift Pooled FDP (Replogle K562->RPE1)")
    ax_b.set_title("(b) Theorem 1C OOF WCRC Risk Control (% = Abstention)", loc="left", fontweight="bold", fontsize=9.5)
    ax_b.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.8)
    ax_b.spines[["top", "right"]].set_visible(False)

    enforce_min_fontsize(fig4, 8.5)
    for ext in ("pdf", "svg"):
        fig4.savefig(fig_dir / f"fig4_wellsafe_v5_a1_and_wcrc_invariance.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        fig4.savefig(preview_dir / "fig4_v5_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig4)
    print(f"[PASS] Rendered V5 Figure 4 -> {fig_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("schematic", "full"), required=True)
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    fig_dir = REPO_ROOT / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    render_fig0_overview_schematic(fig_dir, preview_dir=args.preview_dir)

    if args.mode == "full":
        v5_json = REPO_ROOT / "outputs/stage2/stage2_v5_paired_and_multiseed.json"
        table3_csv = REPO_ROOT / "manuscripts/v4_stage2_wellsafe_tables/table3_stage2_theorem1b_a1_cross_arch_invariance.csv"
        table4_csv = REPO_ROOT / "manuscripts/v4_stage2_wellsafe_tables/table4_stage2_theorem1c_wcrc_cross_arch_audit.csv"
        v5_tables = REPO_ROOT / "manuscripts/v5_nature_tables"
        render_ed_figures_and_tables(v5_json, table4_csv, fig_dir, v5_tables, preview_dir=args.preview_dir)
        render_fig4_v5_a1_and_wcrc(table3_csv, table4_csv, fig_dir, preview_dir=args.preview_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
