"""Export deterministic V3.6 Paper 1 (WellSafe-Cell) CSV tables and publication-grade figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#7a7770"
GRID = "#e1e0d9"

OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_GRAY = "#6c757d"

BACKBONES = [
    ("pca_hvg", "PCA-HVG"),
    ("scgpt", "scGPT"),
    ("se600m", "SE-600M"),
]

ROWS_ORDER = [
    ("Mean_Delta", "Mean-Delta (mu_y_fit)"),
    ("B0", "B0 (Ridge / SE+ST)"),
    ("A1", "A1 (B0 + Floor Clip)"),
    ("A2", "A2 (A1 + Target Gate)"),
    ("A3", "A3 (A2 + 20-param SVD)"),
    ("A4_unweighted_ltt", "A4 (Unweighted LTT)"),
    ("A5_gcrc", "A5 (Monotonized gCRC)"),
    ("Full_WellSafe_Cell", "Full WellSafe-Cell (Univar. WCRC)"),
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=SECONDARY, labelsize=8.5)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def save_figure(fig: plt.Figure, stem: Path, preview_dir: Path | None = None) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor=SURFACE)
    if preview_dir is not None:
        fig.savefig(
            preview_dir / f"{stem.name}.png",
            dpi=200,
            bbox_inches="tight",
            facecolor=SURFACE,
        )
    plt.close(fig)


def iter_all_panels(gate1: dict[str, Any]) -> list[tuple[str, str, str, dict[str, dict[str, Any]]]]:
    ds = gate1["datasets"]
    return [
        ("replogle_level2_far", "replogle_K562_to_RPE1", "Replogle\nK562→RPE1", ds["replogle_level2_far"]["K562_to_RPE1"]),
        ("replogle_level2_far", "replogle_RPE1_to_K562", "Replogle\nRPE1→K562", ds["replogle_level2_far"]["RPE1_to_K562"]),
        ("xatlas_pie_level2_far", "xatlas_HCT116_to_HEK293T", "X-Atlas\nHCT116\n→HEK293T", ds["xatlas_pie_level2_far"]["HCT116_to_HEK293T"]),
        ("xatlas_pie_level2_far", "xatlas_HEK293T_to_HCT116", "X-Atlas\nHEK293T\n→HCT116", ds["xatlas_pie_level2_far"]["HEK293T_to_HCT116"]),
        ("arc_vcc_h1", "arc_vcc_h1_val", "Arc VCC\nH1→H1_VAL", ds["arc_vcc_h1"]["backbones"]),
    ]


def export_csv_tables(
    table_dir: Path,
    gate1: dict[str, Any],
    gate1_eval: dict[str, Any],
    replogle_l1: dict[str, Any],
    gate0_v34: dict[str, Any],
    gate0_v34_eval: dict[str, Any],
) -> None:
    """Export all five exact V3.6 companion CSV tables."""
    # Table 1: Replogle Level 1 seen-target descriptive linear baseline
    t1_path = table_dir / "table1_replogle_seen_target_baseline.csv"
    with t1_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "direction", "method", "n_fit_targets", "n_calibration_targets", "n_test_targets",
            "n_shared_genes", "pooled_pearson", "mean_target_pearson", "median_target_pearson",
            "rmse", "top50_jaccard", "b3_minus_b0_mean_target_pearson_delta",
            "b3_minus_b0_ci95_low", "b3_minus_b0_ci95_high",
            "b3_minus_b2_mean_target_pearson_delta", "b3_minus_b2_ci95_low", "b3_minus_b2_ci95_high",
            "evidence_tier",
        ])
        for direction in ("K562_to_RPE1", "RPE1_to_K562"):
            dblk = replogle_l1["directions"][direction]
            p_b0 = dblk["paired_comparisons"]["B3_minus_B0_mean_target_pearson"]
            p_b2 = dblk["paired_comparisons"]["B3_minus_B2_mean_target_pearson"]
            for mkey in ("B0_target_mean", "B1_source_direct", "B2_gene_affine", "B3_pca_ridge"):
                m = dblk["metrics"][mkey]
                is_b3 = mkey == "B3_pca_ridge"
                w.writerow([
                    direction, mkey, dblk["n_fit_targets"], dblk["n_calibration_targets"],
                    dblk["n_test_targets"], dblk["n_shared_genes"], m["pooled_pearson"],
                    m["mean_target_pearson"], m["median_target_pearson"], m["rmse"], m["top50_jaccard"],
                    p_b0["mean_target_pearson_delta"] if is_b3 else None,
                    p_b0["ci95"][0] if is_b3 else None, p_b0["ci95"][1] if is_b3 else None,
                    p_b2["mean_target_pearson_delta"] if is_b3 else None,
                    p_b2["ci95"][0] if is_b3 else None, p_b2["ci95"][1] if is_b3 else None,
                    replogle_l1["evidence_tier"],
                ])

    # Table 2: Complete 15-panel x 8-row V3.6 ablation table (120 rows)
    t2_path = table_dir / "table2_gate1_8row_ablation_all_panels.csv"
    panels = iter_all_panels(gate1)
    with t2_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_group", "panel_id", "backbone", "row", "deg_truth_type",
            "n_fit", "n_tune", "n_cal", "n_test", "n_far_test", "n_test_clusters", "n_far_clusters",
            "n_genes", "learnable_scalar_params",
            "pooled_pearson", "pooled_pearson_ci95_low", "pooled_pearson_ci95_high",
            "mean_target_pearson", "mean_target_pearson_ci95_low", "mean_target_pearson_ci95_high",
            "rmse", "rmse_ci95_low", "rmse_ci95_high",
            "b0_minus_mean_delta_pooled_ci95_low", "b0_minus_mean_delta_pooled_ci95_high",
            "a1_minus_mean_delta_pooled_ci95_low", "a1_minus_mean_delta_pooled_ci95_high",
            "far_mean_per_perturbation_fdp", "far_mean_fdp_ci95_low", "far_mean_fdp_ci95_high",
            "far_pooled_fdp", "far_pooled_fdp_ci95_low", "far_pooled_fdp_ci95_high",
            "far_abstention_rate", "far_abstention_ci95_low", "far_abstention_ci95_high",
            "far_n_abstained", "far_total_selected", "far_total_false", "far_mean_selected_genes_active",
            "ess_cal", "n_clipped_cal", "n_clipped_test",
            "topk_k", "unweighted_lambda", "wcrc_l2_reg", "wcrc_max_weight", "wcrc_min_selected_genes",
        ])
        for ds_group, panel_id, _, bb_dict in panels:
            for bb_key, _ in BACKBONES:
                p = bb_dict[bb_key]
                hp = p["hyperparams"]
                wc = hp["wcrc_cv"]
                pci = p["paired_ci95"]
                for r_key, _ in ROWS_ORDER:
                    r = p["rows"][r_key]
                    pr = r["prediction"]
                    fs = r["far_shift_eval"]
                    is_full = r_key == "Full_WellSafe_Cell"
                    w.writerow([
                        ds_group, panel_id, bb_key, r_key, p["deg_truth_type"],
                        p["n_fit"], p["n_tune"], p["n_cal"], p["n_test"], p["n_far_test"],
                        p["n_test_clusters"], p["n_far_clusters"], p["n_genes"], p["learnable_scalar_params"],
                        pr["pooled_pearson"], pr["pooled_pearson_ci95"][0], pr["pooled_pearson_ci95"][1],
                        pr["mean_target_pearson"], pr["mean_target_pearson_ci95"][0], pr["mean_target_pearson_ci95"][1],
                        pr["rmse"], pr["rmse_ci95"][0], pr["rmse_ci95"][1],
                        pci["B0_minus_Mean_Delta_pooled_pearson_ci95"][0] if r_key == "B0" else None,
                        pci["B0_minus_Mean_Delta_pooled_pearson_ci95"][1] if r_key == "B0" else None,
                        pci["A1_minus_Mean_Delta_pooled_pearson_ci95"][0] if r_key == "A1" else None,
                        pci["A1_minus_Mean_Delta_pooled_pearson_ci95"][1] if r_key == "A1" else None,
                        fs["mean_per_perturbation_fdp"], fs["mean_per_perturbation_fdp_ci95"][0], fs["mean_per_perturbation_fdp_ci95"][1],
                        fs["pooled_fdp"], fs["pooled_fdp_ci95"][0], fs["pooled_fdp_ci95"][1],
                        fs["abstention_rate"], fs["abstention_rate_ci95"][0], fs["abstention_rate_ci95"][1],
                        fs.get("n_abstained"), fs.get("total_selected"), fs.get("total_false"),
                        fs.get("mean_selected_genes_active"),
                        fs.get("ess_cal") if is_full else None,
                        fs.get("n_clipped_cal") if is_full else None,
                        fs.get("n_clipped_test") if is_full else None,
                        fs.get("k"), fs.get("lambda"),
                        wc["l2_reg"] if is_full else None,
                        wc["max_weight"] if is_full else None,
                        wc["min_selected_genes"] if is_full else None,
                    ])

    # Table 3: Theorem 1B physical support elimination, Top-K false-DEG delta, & A3 slope CI
    t3_path = table_dir / "table3_theorem1b_floor_and_pathway_ablation.csv"
    with t3_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_group", "panel_id", "backbone", "n_silent_genes_b_le_0_05",
            "false_down_b0", "false_down_a1", "false_down_a2", "false_down_a3",
            "false_down_lt_neg005_b0", "false_down_lt_neg005_a1", "false_down_lt_neg005_a3",
            "reduction_a1_over_b0", "reduction_a3_over_b0",
            "topk_false_deg_b0", "topk_false_deg_a1", "topk_false_deg_reduction_a1_over_b0",
            "cell_eval2_jaccard_delta_a1_vs_b0",
            "up_high_basal_slope_b0", "up_high_basal_slope_a1", "up_high_basal_slope_a2", "up_high_basal_slope_a3",
            "up_high_gain_a3_over_a1_rel", "up_high_gain_ci95_low", "up_high_gain_ci95_high",
            "up_high_deg_mask_slope_a1", "up_high_deg_mask_slope_a3", "up_high_deg_mask_gain_rel",
            "down_low_basal_slope_b0", "down_low_basal_slope_a1", "down_low_basal_slope_a3",
            "learnable_scalar_params",
        ])
        for ds_group, panel_id, _, bb_dict in panels:
            for bb_key, _ in BACKBONES:
                p = bb_dict[bb_key]
                sa = p["silent_gene_audit"]
                fq = p["four_quadrants"]
                fqd = p["four_quadrants_deg_mask"]
                g_ci = p["paired_ci95"]["A3_vs_A1_up_high_basal_slope_gain_ci95"]
                w.writerow([
                    ds_group, panel_id, bb_key, sa["n_silent_genes"],
                    sa["false_down_b0"], sa["false_down_a1"], sa["false_down_a2"], sa["false_down_a3"],
                    sa["false_down_lt_neg005_b0"], sa["false_down_lt_neg005_a1"], sa["false_down_lt_neg005_a3"],
                    sa["reduction_a1_over_b0"], sa["reduction_a3_over_b0"],
                    sa["topk_false_deg_b0"], sa["topk_false_deg_a1"], sa["topk_false_deg_reduction_a1_over_b0"],
                    sa.get("cell_eval2_jaccard_delta_a1_vs_b0"),
                    fq["B0"]["upregulated__high_basal"]["slope"], fq["A1"]["upregulated__high_basal"]["slope"],
                    fq["A2"]["upregulated__high_basal"]["slope"], fq["A3"]["upregulated__high_basal"]["slope"],
                    p["upregulated_deg_residual_slope_gain_over_a1_relative"], g_ci[0], g_ci[1],
                    fqd["A1"]["upregulated__high_basal"]["slope"], fqd["A3"]["upregulated__high_basal"]["slope"],
                    p["upregulated_deg_mask_slope_gain_over_a1_relative"],
                    fq["B0"]["downregulated__low_basal"]["slope"], fq["A1"]["downregulated__low_basal"]["slope"],
                    fq["A3"]["downregulated__low_basal"]["slope"], p["learnable_scalar_params"],
                ])

    # Table 4: Official Arc VCC H1 cell-eval2 benchmark (24 rows including Mean_Delta)
    t4_path = table_dir / "table4_arc_vcc_cell_eval2.csv"
    arc = gate1["datasets"]["arc_vcc_h1"]
    se_st_jacc = arc["se_st_baseline_jaccard"]
    md_jacc = arc["mean_delta_baseline_jaccard"]
    with t4_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "backbone", "row", "n_perturbations", "targets_resolved",
            "de_wilcoxon_sig_jaccard", "jaccard_ci95_low", "jaccard_ci95_high",
            "se_st_baseline_jaccard", "mean_delta_baseline_jaccard",
            "jaccard_rel_gain_over_se_st", "jaccard_rel_gain_over_own_b0", "jaccard_rel_gain_over_mean_delta",
            "b0_minus_mean_delta_jaccard_ci95_low", "b0_minus_mean_delta_jaccard_ci95_high",
            "a1_minus_b0_jaccard_ci95_low", "a1_minus_b0_jaccard_ci95_high",
            "de_wilcoxon_sig_mcc", "mcc_ci95_low", "mcc_ci95_high",
            "de_wilcoxon_sig_recall", "de_wilcoxon_overlap_top50", "overlap_top50_ci95_low", "overlap_top50_ci95_high",
            "de_wilcoxon_lfc_nmae", "de_direction_precision", "dir_precision_ci95_low", "dir_precision_ci95_high",
            "de_direction_reach", "de_direction_fidelity",
        ])
        for bb_key, _ in BACKBONES:
            pci = arc["cell_eval2_paired_ci95"][bb_key]
            for r_key, _ in ROWS_ORDER:
                m = arc["cell_eval2"][bb_key][r_key]
                w.writerow([
                    bb_key, r_key, m["n_perturbations"], m["targets_resolved"],
                    m["de_wilcoxon_sig_jaccard"], m["de_wilcoxon_sig_jaccard_ci95"][0], m["de_wilcoxon_sig_jaccard_ci95"][1],
                    se_st_jacc, md_jacc,
                    m["jaccard_rel_gain_over_se_st"], m["jaccard_rel_gain_over_own_b0"], m["jaccard_rel_gain_over_mean_delta"],
                    pci["B0_minus_Mean_Delta_jaccard_ci95"][0] if r_key == "B0" else None,
                    pci["B0_minus_Mean_Delta_jaccard_ci95"][1] if r_key == "B0" else None,
                    pci["A1_minus_B0_jaccard_ci95"][0] if r_key == "A1" else None,
                    pci["A1_minus_B0_jaccard_ci95"][1] if r_key == "A1" else None,
                    m["de_wilcoxon_sig_mcc"], m["de_wilcoxon_sig_mcc_ci95"][0], m["de_wilcoxon_sig_mcc_ci95"][1],
                    m["de_wilcoxon_sig_recall"],
                    m["de_wilcoxon_overlap_top50"], m["de_wilcoxon_overlap_top50_ci95"][0], m["de_wilcoxon_overlap_top50_ci95"][1],
                    m["de_wilcoxon_lfc_nmae"],
                    m["de_direction_precision"], m["de_direction_precision_ci95"][0], m["de_direction_precision_ci95"][1],
                    m["de_direction_reach"], m["de_direction_fidelity"],
                ])

    # Table 5: V3.6 Gate Verdict + Segregated Historical Gate 0 V3.4
    t5_path = table_dir / "table5_gate_verdict_and_historical_gate0.csv"
    with t5_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "record_source", "protocol_version", "gate", "decision", "passed_count",
            "total_count", "criterion_or_metric", "actual_value", "operator", "threshold", "passed", "notes",
        ])
        for chk in gate1_eval["checks"]:
            w.writerow([
                "phase_d_confirmatory_v3_6", gate1_eval["protocol_version"], gate1_eval["gate"],
                gate1_eval["decision"], gate1_eval["passed_count"], gate1_eval["total_count"],
                chk["criterion"],
                json.dumps(chk["actual"]) if isinstance(chk["actual"], (list, dict)) else chk["actual"],
                chk["operator"],
                json.dumps(chk["threshold"]) if isinstance(chk["threshold"], (list, dict)) else chk["threshold"],
                chk["passed"], chk["description"],
            ])
        for chk in gate0_v34_eval["checks"]:
            w.writerow([
                "historical_gate0_v3_4_audit", gate0_v34_eval["protocol_version"], gate0_v34_eval["gate"],
                gate0_v34_eval["decision"], gate0_v34_eval["passed_count"], gate0_v34_eval["total_count"],
                chk["criterion"], chk["actual"], chk["operator"], chk["threshold"], chk["passed"],
                "Historical V3.4 Gate 0 audit (split-plot Theorem 1A on Tahoe-100M & semi-synthetic Batch72)",
            ])
        g0_wcrc = gate0_v34["real_cell_semisynthetic_audit"]["theorem_1c_shift_crc"]["v34_per_perturbation_weighted_crc"]
        for extra_k in ("mean_per_perturbation_fdp", "pooled_fdp", "abstention_rate", "total_selected", "total_false", "median_ess"):
            w.writerow([
                "historical_gate0_v3_4_wcrc_detail", "3.4.0", "gate_0_v3_4", "GO",
                gate0_v34_eval["passed_count"], gate0_v34_eval["total_count"], f"batch72_wcrc_{extra_k}",
                g0_wcrc[extra_k], "info", None, True,
                "Historical Gate 0 V3.4 semi-synthetic shift WCRC disclosure (77 shifted perturbations, n_abstained=54)",
            ])


def render_figures(
    out_dir: Path,
    preview_dir: Path | None,
    gate1: dict[str, Any],
    replogle_l1: dict[str, Any],
) -> None:
    """Render 3 publication-grade vector figures with 95% cluster-bootstrap CIs."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 8.0,
        "axes.edgecolor": GRID,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    panels = iter_all_panels(gate1)

    # =========================================================================
    # FIGURE 1: Transferability vs Mean-Delta (95% CI) & Support-Violation Audit
    # =========================================================================
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13.2, 4.95), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.32, 1.0]},
    )

    xpos = np.arange(len(panels))
    width = 0.19
    series = [
        ("Mean_Delta", "Mean-Delta (fit mean)", OI_GRAY, "Mean_Delta"),
        ("pca_hvg", "PCA-HVG (A1)", OI_BLUE, "A1"),
        ("scgpt", "scGPT (A1)", OI_ORANGE, "A1"),
        ("se600m", "SE-600M (A1)", OI_GREEN, "A1"),
    ]
    for j, (key, lbl, col, row_k) in enumerate(series):
        vals, lo_e, hi_e = [], [], []
        for _, _, _, bb_dict in panels:
            bb_use = "se600m" if key == "Mean_Delta" else key
            pr = bb_dict[bb_use]["rows"][row_k]["prediction"]
            v = pr["pooled_pearson"]
            ci = pr["pooled_pearson_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - ci[0]))
            hi_e.append(max(0.0, ci[1] - v))
        bars = ax_a.bar(
            xpos + (j - 1.5) * width, vals, width=width - 0.015,
            color=col, label=lbl, linewidth=0, zorder=3,
            yerr=[lo_e, hi_e], error_kw={"elinewidth": 1.0, "ecolor": INK, "capsize": 2.2, "zorder": 4},
        )
        for bar, v, hi in zip(bars, vals, hi_e):
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0, v + hi + 0.013, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.0, color=SECONDARY,
            )

    l1_k2r = replogle_l1["directions"]["K562_to_RPE1"]["metrics"]["B3_pca_ridge"]["pooled_pearson"]
    l1_r2k = replogle_l1["directions"]["RPE1_to_K562"]["metrics"]["B3_pca_ridge"]["pooled_pearson"]
    ax_a.axhline(l1_k2r, color=OI_PURPLE, linestyle="--", linewidth=1.2, zorder=2,
                 label=f"Replogle L1 seen-target B3 K→R ({l1_k2r:.2f})")
    ax_a.axhline(l1_r2k, color=MUTED, linestyle=":", linewidth=1.2, zorder=2,
                 label=f"Replogle L1 seen-target B3 R→K ({l1_r2k:.2f})")

    ax_a.set_xticks(xpos, [lbl for _, _, lbl, _ in panels], fontsize=8.3)
    ax_a.set_ylim(0.0, 0.88)
    ax_a.set_ylabel("Pooled Pearson correlation ($r$)")
    ax_a.set_title("a  Unseen-target transfer vs Mean-Delta baseline (95% cluster CI)", loc="left", pad=11, fontweight="bold")
    ax_a.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.5)
    style_axes(ax_a)

    # Panel b: Physical support violations vs Top-K false-DEG invariance
    silent_specs = [
        ("X-Atlas HCT116→HEK293T\n(10,524 silent)", gate1["datasets"]["xatlas_pie_level2_far"]["HCT116_to_HEK293T"]),
        ("X-Atlas HEK293T→HCT116\n(11,729 silent)", gate1["datasets"]["xatlas_pie_level2_far"]["HEK293T_to_HCT116"]),
        ("Arc VCC H1→H1_VAL\n(1,848 silent)", gate1["datasets"]["arc_vcc_h1"]["backbones"]),
    ]
    bb_colors = [OI_BLUE, OI_ORANGE, OI_GREEN]
    y_pos = np.arange(len(silent_specs))
    bar_h = 0.24
    for j, (bb_key, bb_label) in enumerate(BACKBONES):
        b0_counts = [spec[1][bb_key]["silent_gene_audit"]["false_down_b0"] for spec in silent_specs]
        bars = ax_b.barh(
            y_pos + (j - 1) * bar_h, b0_counts, height=bar_h - 0.02,
            color=bb_colors[j], label=f"{bb_label} (B0 support viol.)", linewidth=0, zorder=3,
        )
        for bar, cnt in zip(bars, b0_counts):
            x_txt = max(cnt, 1.0) * 1.18 if cnt > 0 else 1.15
            txt = f"{cnt:,} → 0" if cnt > 0 else "0 → 0"
            ax_b.text(
                x_txt, bar.get_y() + bar.get_height() / 2.0, txt,
                ha="left", va="center", fontsize=8.0,
                color=INK if cnt > 0 else MUTED, fontweight="bold" if cnt > 0 else "normal",
            )

    ax_b.set_xscale("symlog", linthresh=10.0)
    ax_b.set_xlim(0.0, 400000.0)
    ax_b.set_yticks(y_pos, [s[0] for s in silent_specs], fontsize=8.3)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Sub-threshold physical support violations (b + pred < -1e-6)")
    ax_b.set_title("b  A1 clears support violations (Top-K false-DEG Δ = 0%)", loc="left", pad=11, fontweight="bold")
    ax_b.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.text(
        0.98, 0.33,
        "Severe calls (pred < -0.05): 0\nTop-K false-DEG reduction: 0.0%\ncell-eval2 Jaccard Δ: < 1e-4",
        transform=ax_b.transAxes, ha="right", va="center", fontsize=7.6, color=SECONDARY,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": SURFACE, "edgecolor": GRID, "alpha": 0.95},
        zorder=6,
    )
    ax_b.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.95, fontsize=7.5)
    style_axes(ax_b)

    fig.text(
        0.5, -0.03,
        "Strict 4-way fit/tune/cal/test V3.6 evaluation (zero cal reuse; B = 1,000 cluster bootstrap 95% CIs). "
        "Mean-Delta accounts for most correlation on low-SNR X-Atlas and Arc VCC; A1 fixes physical support without altering Top-K DEGs.",
        ha="center", va="top", fontsize=8.0, color=SECONDARY,
    )
    save_figure(fig, out_dir / "fig1_wellsafe_v3_6_transfer_and_floor", preview_dir)

    # =========================================================================
    # FIGURE 2: A3 Slope Gain (95% CI) & Univariate OOF WCRC Phase Transition
    # =========================================================================
    fig = plt.figure(figsize=(13.2, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.12, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    labels_15, gains_15, lo_15, hi_15, colors_15 = [], [], [], [], []
    for _, _, short_lbl, bb_dict in panels:
        short_one = short_lbl.replace("\n→", "→").replace("\n", " ")
        for bb_key, bb_lbl in BACKBONES:
            p = bb_dict[bb_key]
            g_pct = 100.0 * p["upregulated_deg_residual_slope_gain_over_a1_relative"]
            ci = [100.0 * x for x in p["paired_ci95"]["A3_vs_A1_up_high_basal_slope_gain_ci95"]]
            labels_15.append(f"{short_one} ({bb_lbl})")
            gains_15.append(g_pct)
            lo_15.append(max(0.0, g_pct - ci[0]))
            hi_15.append(max(0.0, ci[1] - g_pct))
            colors_15.append(OI_VERMILION if g_pct < -2.0 else (OI_GREEN if g_pct > 2.0 else OI_BLUE))

    y15 = np.arange(len(labels_15))
    lo_15_plot = [min(l, max(0.0, val + 36.0)) for val, l in zip(gains_15, lo_15)]
    ax_a.barh(
        y15, gains_15, height=0.62, color=colors_15, linewidth=0, zorder=3,
        xerr=[lo_15_plot, hi_15], error_kw={"elinewidth": 1.0, "ecolor": INK, "capsize": 2.0, "zorder": 4},
    )
    ax_a.axvline(0.0, color=MUTED, linewidth=0.9, zorder=2)
    ax_a.axvline(25.0, color=OI_PURPLE, linestyle="--", linewidth=1.35, zorder=2,
                 label="Gate 1 GO threshold (+25.0%)")
    for idx, (val, lo_p, hi, lo_full) in enumerate(zip(gains_15, lo_15_plot, hi_15, lo_15)):
        if val < -2.0:
            if val - lo_full < -36.0:
                ax_a.text(max(val, 0.0) + hi + 1.0, idx, f"{val:+.1f}% (wide CI)", va="center", ha="left", fontsize=7.2, color=SECONDARY)
            else:
                ax_a.text(val - lo_p - 0.8, idx, f"{val:+.1f}%", va="center", ha="right", fontsize=7.4, color=SECONDARY)
        else:
            ax_a.text(val + hi + 0.8, idx, f"{val:+.1f}%", va="center", ha="left", fontsize=7.4, color=SECONDARY)

    ax_a.set_yticks(y15, labels_15, fontsize=7.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-38.0, 32.0)
    ax_a.set_xlabel("Up × High-basal slope gain of A3 over A1 (%, 95% cluster CI)")
    ax_a.set_title("a  22-scalar SVD gate (A3) fails +25% gain across 15 pairs", loc="left", pad=10, fontweight="bold")
    ax_a.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=8.0)
    style_axes(ax_a)

    # Panel b: Phase transition
    ax_b.axhspan(0.0, 12.0, xmin=0.0, xmax=(85.0 + 5.0) / 110.0, color=OI_GREEN, alpha=0.09, zorder=0)
    ax_b.axhline(12.0, color=OI_GREEN, linestyle="--", linewidth=1.0, zorder=1, label="Pooled FDP gate (≤ 12%)")
    ax_b.axvline(85.0, color=OI_PURPLE, linestyle=":", linewidth=1.1, zorder=1, label="Abstention cap (≤ 85%)")

    rng_j = np.random.default_rng(3601)
    for row_key, marker, _ in [
        ("A3", "^", "A3 Top-K"),
        ("A4_unweighted_ltt", "s", "A4 LTT"),
        ("Full_WellSafe_Cell", "o", "Full WCRC"),
    ]:
        xs_hi, ys_hi, xs_lo, ys_lo = [], [], [], []
        for _, pid, _, bb_dict in panels:
            for bb_key, _ in BACKBONES:
                fs = bb_dict[bb_key]["rows"][row_key]["far_shift_eval"]
                x_abs = 100.0 * fs["abstention_rate"]
                y_fdp = 100.0 * fs["pooled_fdp"]
                if pid == "replogle_K562_to_RPE1":
                    xs_hi.append(x_abs)
                    ys_hi.append(y_fdp)
                else:
                    jx = rng_j.uniform(-0.8, 0.5) if x_abs > 97.0 else 0.0
                    jy = rng_j.uniform(-0.8, 1.2) if y_fdp < 1.0 or y_fdp > 98.0 else 0.0
                    xs_lo.append(np.clip(x_abs + jx, -2.0, 102.0))
                    ys_lo.append(np.clip(y_fdp + jy, -2.0, 103.0))
        ax_b.scatter(xs_hi, ys_hi, marker=marker, s=52, color=OI_BLUE, edgecolor=SURFACE,
                     linewidth=0.8, zorder=4, label="High-SNR (Replogle K→R)" if row_key == "Full_WellSafe_Cell" else None)
        ax_b.scatter(xs_lo, ys_lo, marker=marker, s=46, color=OI_VERMILION, alpha=0.85, edgecolor=SURFACE,
                     linewidth=0.7, zorder=3, label="Low-SNR / sparse-DEG" if row_key == "Full_WellSafe_Cell" else None)

    for marker, lbl_row in [("^", "A3 Top-K"), ("s", "A4 LTT"), ("o", "Full Univar. WCRC")]:
        ax_b.scatter([], [], marker=marker, s=46, color=SECONDARY, label=lbl_row)

    ax_b.annotate("High-SNR (Replogle K→R):\npooled FDP 9.7–13.6%,\nabstention 31.4–49.0%",
                  xy=(44.0, 11.0), xytext=(5.0, 26.0), fontsize=7.5, color=OI_BLUE,
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.88},
                  arrowprops={"arrowstyle": "->", "color": OI_BLUE, "linewidth": 0.9})
    ax_b.annotate("Low-SNR / sparse-DEG wall:\n81.4%–100% abstention;\npooled FDP up to 99.2%",
                  xy=(86.0, 88.0), xytext=(28.0, 72.0), fontsize=7.5, color=OI_VERMILION,
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.88},
                  arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "linewidth": 0.9})

    ax_b.set_xlim(-5.0, 105.0)
    ax_b.set_ylim(-6.0, 136.0)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Abstention rate on far perturbations (%)")
    ax_b.set_ylabel("Pooled FDP (%)")
    ax_b.set_title("b  High- vs low-SNR univariate OOF WCRC phase transition", loc="left", pad=10, fontweight="bold")
    ax_b.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", frameon=True, facecolor=SURFACE,
                edgecolor=GRID, framealpha=0.95, fontsize=7.2, ncol=4, columnspacing=0.8, handletextpad=0.4)
    style_axes(ax_b)

    # Panel c: Mean vs Pooled FDP divergence with 95% cluster CIs
    div_cases = [
        ("Replogle K→R\nPCA-HVG\n(31.4% abs)",
         gate1["datasets"]["replogle_level2_far"]["K562_to_RPE1"]["pca_hvg"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("Replogle R→K\nSE-600M\n(86.4% abs)",
         gate1["datasets"]["replogle_level2_far"]["RPE1_to_K562"]["se600m"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("X-Atlas H→K\nscGPT\n(91.6% abs)",
         gate1["datasets"]["xatlas_pie_level2_far"]["HCT116_to_HEK293T"]["scgpt"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("X-Atlas K→H\nscGPT\n(81.4% abs)",
         gate1["datasets"]["xatlas_pie_level2_far"]["HEK293T_to_HCT116"]["scgpt"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("Arc VCC H1\nSE-600M\n(93.9% abs)",
         gate1["datasets"]["arc_vcc_h1"]["backbones"]["se600m"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
    ]
    xc = np.arange(len(div_cases))
    mean_v = [100.0 * c[1]["mean_per_perturbation_fdp"] for c in div_cases]
    mean_lo = [max(0.0, 100.0 * (c[1]["mean_per_perturbation_fdp"] - c[1]["mean_per_perturbation_fdp_ci95"][0])) for c in div_cases]
    mean_hi = [max(0.0, 100.0 * (c[1]["mean_per_perturbation_fdp_ci95"][1] - c[1]["mean_per_perturbation_fdp"])) for c in div_cases]

    pool_v = [100.0 * c[1]["pooled_fdp"] for c in div_cases]
    pool_lo = [max(0.0, 100.0 * (c[1]["pooled_fdp"] - c[1]["pooled_fdp_ci95"][0])) for c in div_cases]
    pool_hi = [max(0.0, 100.0 * (c[1]["pooled_fdp_ci95"][1] - c[1]["pooled_fdp"])) for c in div_cases]

    b1 = ax_c.bar(xc - 0.18, mean_v, width=0.33, color=OI_BLUE, label="Mean FDP (%, 95% CI)", zorder=3,
                  yerr=[mean_lo, mean_hi], error_kw={"elinewidth": 1.0, "ecolor": INK, "capsize": 2.2, "zorder": 4})
    b2 = ax_c.bar(xc + 0.18, pool_v, width=0.33, color=OI_VERMILION, label="Pooled FDP (%, 95% CI)", zorder=3,
                  yerr=[pool_lo, pool_hi], error_kw={"elinewidth": 1.0, "ecolor": INK, "capsize": 2.2, "zorder": 4})
    ax_c.axhline(12.0, color=OI_GREEN, linestyle="--", linewidth=1.0, zorder=2, label="12% gate")

    for bar, v, hi in zip(b1, mean_v, mean_hi):
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + hi + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                  fontsize=7.3, color=OI_BLUE, zorder=5)
    for bar, v, hi in zip(b2, pool_v, pool_hi):
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + hi + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                  fontsize=7.3, color=OI_VERMILION, zorder=5)

    ax_c.set_xticks(xc, [c[0] for c in div_cases], fontsize=7.6)
    ax_c.set_ylim(0.0, 146.0)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Empirical FDP (%)")
    ax_c.set_title("c  Mean vs pooled FDP divergence under 4-way WCRC", loc="left", pad=10, fontweight="bold")
    ax_c.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="upper left", frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.95, fontsize=7.5, ncol=3, columnspacing=0.9)
    style_axes(ax_c)

    fig.text(
        0.5, -0.025,
        "V3.6 Gate 1 disposition: PIVOT (19/24 passed, 0 BLOCKED). Strict tune-only univariate OOF WCRC exposes true mean-FDP shift (up to 18.4%) and pooled-FDP spikes (up to 99.2%) on sparse-DEG panels.",
        ha="center", va="top", fontsize=8.0, color=SECONDARY,
    )
    save_figure(fig, out_dir / "fig2_wellsafe_v3_6_ablation_and_phase_transition", preview_dir)

    # =========================================================================
    # FIGURE 3: Arc VCC H1 cell-eval2 with Mean-Delta & Bootstrap 95% CIs
    # =========================================================================
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.0, 4.9), constrained_layout=True)

    arc_ce = gate1["datasets"]["arc_vcc_h1"]["cell_eval2"]
    arc_bb = gate1["datasets"]["arc_vcc_h1"]["backbones"]
    se_st_base = gate1["datasets"]["arc_vcc_h1"]["se_st_baseline_jaccard"]
    md_base = gate1["datasets"]["arc_vcc_h1"]["mean_delta_baseline_jaccard"]
    md_ci = arc_ce["se600m"]["Mean_Delta"]["de_wilcoxon_sig_jaccard_ci95"]

    row_groups = [
        ("B0", "B0\n(Ridge / SE+ST)"),
        ("A1", "A1\n(+ Floor Clip)"),
        ("A3", "A3\n(+ Target & SVD)"),
        ("Full_WellSafe_Cell", "Full WellSafe\n(Univar. WCRC)"),
    ]
    xr = np.arange(len(row_groups) + 1)
    w3 = 0.27

    # Bar 0: Mean-Delta standalone reference
    ax_l.bar(
        [0.0], [md_base], width=w3 * 1.4, color=OI_GRAY, label="Mean-Delta (mu_y_fit)", zorder=3,
        yerr=[[max(0.0, md_base - md_ci[0])], [max(0.0, md_ci[1] - md_base)]],
        error_kw={"elinewidth": 1.0, "ecolor": INK, "capsize": 2.5, "zorder": 4},
    )
    ax_l.text(0.0, md_ci[1] + 0.005, f"{md_base:.4f}", ha="center", va="bottom", fontsize=7.2, color=INK, fontweight="bold")

    for j, (bb_key, bb_lbl) in enumerate(BACKBONES):
        j_vals = [arc_ce[bb_key][rk]["de_wilcoxon_sig_jaccard"] for rk, _ in row_groups]
        lo_e = [max(0.0, arc_ce[bb_key][rk]["de_wilcoxon_sig_jaccard"] - arc_ce[bb_key][rk]["de_wilcoxon_sig_jaccard_ci95"][0]) for rk, _ in row_groups]
        hi_e = [max(0.0, arc_ce[bb_key][rk]["de_wilcoxon_sig_jaccard_ci95"][1] - arc_ce[bb_key][rk]["de_wilcoxon_sig_jaccard"]) for rk, _ in row_groups]
        bars = ax_l.bar(
            np.arange(1, len(row_groups) + 1) + (j - 1) * w3, j_vals, width=w3 - 0.03,
            color=bb_colors[j], label=bb_lbl, zorder=3,
            yerr=[lo_e, hi_e], error_kw={"elinewidth": 0.9, "ecolor": INK, "capsize": 2.0, "zorder": 4},
        )
        for bar, v, hi in zip(bars, j_vals, hi_e):
            ax_l.text(bar.get_x() + bar.get_width() / 2.0, v + hi + 0.004, f"{v:.3f}",
                      ha="center", va="bottom", fontsize=6.7, color=SECONDARY, zorder=5)

    ax_l.axhline(se_st_base * 1.35, color=OI_PURPLE, linestyle="--", linewidth=1.25, zorder=2,
                 label=f"Gate 1 +35% target ({se_st_base * 1.35:.3f})")
    ax_l.axhline(md_base, color=OI_GRAY, linestyle=":", linewidth=1.15, zorder=2,
                 label=f"Mean-Delta ref ({md_base:.4f})")
    ax_l.set_xticks(xr, ["Mean-\nDelta"] + [lbl for _, lbl in row_groups], fontsize=8.0)
    ax_l.set_ylim(0.0, 0.255)
    ax_l.set_ylabel("cell-eval2 Wilcoxon Sig. Jaccard")
    ax_l.set_title("a  Arc VCC H1 cell-eval2 Jaccard vs Mean-Delta (95% CI)", loc="left", pad=11, fontweight="bold")
    ax_l.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_l.set_axisbelow(True)
    ax_l.legend(loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.95, fontsize=7.3)
    style_axes(ax_l)

    # Panel b: Mean-Delta + 3 backbones comparison on ranking vs FDP & abstention
    x_cats = np.arange(4)
    cat_labels = ["Mean-Delta", "PCA-HVG", "scGPT", "SE-600M"]
    top50 = [arc_ce["se600m"]["Mean_Delta"]["de_wilcoxon_overlap_top50"] * 100.0] + [arc_ce[bb]["B0"]["de_wilcoxon_overlap_top50"] * 100.0 for bb, _ in BACKBONES]
    dirprec = [arc_ce["se600m"]["Mean_Delta"]["de_direction_precision"] * 100.0] + [arc_ce[bb]["B0"]["de_direction_precision"] * 100.0 for bb, _ in BACKBONES]
    farfdp = [arc_bb["se600m"]["rows"]["Mean_Delta"]["far_shift_eval"]["pooled_fdp"] * 100.0] + [arc_bb[bb]["rows"]["B0"]["far_shift_eval"]["pooled_fdp"] * 100.0 for bb, _ in BACKBONES]
    abs_full = [np.nan] + [arc_bb[bb]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"] * 100.0 for bb, _ in BACKBONES]

    w_r = 0.20
    for offset, vals, col, lbl in [
        (-1.5 * w_r, top50, OI_SKY, "Top-50 DEG overlap (%)"),
        (-0.5 * w_r, dirprec, OI_BLUE, "Direction precision (%)"),
        (0.5 * w_r, farfdp, OI_VERMILION, "Top-2000 far-shift FDP (%)"),
        (1.5 * w_r, abs_full, OI_GREEN, "Full WCRC abstention (α=0.10, %)"),
    ]:
        xs_use = [x for x, v in zip(x_cats, vals) if np.isfinite(v)]
        vs_use = [v for v in vals if np.isfinite(v)]
        bars = ax_r.bar(np.array(xs_use) + offset, vs_use, width=w_r - 0.015, color=col, label=lbl, zorder=3)
        for bar, v in zip(bars, vs_use):
            ax_r.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color=SECONDARY)

    ax_r.set_xticks(x_cats, cat_labels, fontsize=8.5)
    ax_r.set_ylim(0.0, 122.0)
    ax_r.set_ylabel("Percentage (%)")
    ax_r.set_title("b  Mean-Delta vs frozen backbones: accuracy, FDP & abstention", loc="left", pad=11, fontweight="bold")
    ax_r.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_r.set_axisbelow(True)
    ax_r.legend(loc="upper left", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.4, ncol=2)
    style_axes(ax_r)

    fig.text(
        0.5, -0.03,
        f"Arc VCC 2025 H1 4-way split (89 fit / 26 tune / 31 cal on ARC_H1 -> 44 val on ARC_H1_VAL). "
        f"Mean-Delta achieves Jaccard {md_base:.4f}, capturing 95.9% of SE-600M B0 ({se_st_base:.4f}; paired delta +0.0060).",
        ha="center", va="top", fontsize=8.0, color=SECONDARY,
    )
    save_figure(fig, out_dir / "fig3_wellsafe_v3_6_arc_cell_eval2", preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--table-dir", type=Path, default=ROOT / "manuscripts" / "v3_6_wellsafe_tables")
    parser.add_argument("--preview-dir", type=Path, default=ROOT / ".cache_local" / "wellsafe_v36_preview")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    gate1 = read_json(ROOT / ".cache_local" / "wellsafe_gate1_confirmation_v3_6.json")
    gate1_eval = read_json(ROOT / ".cache_local" / "wellsafe_gate1_confirmation_v3_6_evaluation.json")
    replogle_l1 = read_json(ROOT / ".cache_local" / "wellsafe_replogle_baseline_v3_5.json")
    gate0_v34 = read_json(ROOT / "outputs" / "wellsafe_gate0_v3_4.json")
    gate0_v34_eval = read_json(ROOT / "outputs" / "wellsafe_gate0_v3_4_evaluation.json")

    export_csv_tables(args.table_dir, gate1, gate1_eval, replogle_l1, gate0_v34, gate0_v34_eval)
    render_figures(args.out_dir, args.preview_dir, gate1, replogle_l1)
    print(f"[OK] Exported 5 exact V3.6 CSV tables to {args.table_dir} and 3 vector figures to {args.out_dir}.")


if __name__ == "__main__":
    main()
