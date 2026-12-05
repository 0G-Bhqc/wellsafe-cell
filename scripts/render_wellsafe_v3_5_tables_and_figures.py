"""Export deterministic V3.5 Paper 1 (WellSafe-Cell) CSV tables and publication-grade figures.

This is a reporting-only utility. It reads frozen JSON results from Phase D,
Level 1 Replogle baseline, and historical Gate 0 V3.4 audits, and performs no
model training, threshold tuning, split modification, or gate reruns.
"""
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

# Match Paper 2 V3.5 visual grammar + Okabe-Ito colorblind-safe palette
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

BACKBONES = [
    ("pca_hvg", "PCA-HVG"),
    ("scgpt", "scGPT"),
    ("se600m", "SE-600M"),
]

ROWS_ORDER = [
    ("B0", "B0 (Ridge / SE+ST)"),
    ("A1", "A1 (B0 + Floor Clip)"),
    ("A2", "A2 (A1 + Target Gate)"),
    ("A3", "A3 (A2 + 20-param SVD)"),
    ("A4_unweighted_ltt", "A4 (Unweighted LTT)"),
    ("A5_gcrc", "A5 (Monotonized gCRC)"),
    ("Full_WellSafe_Cell", "Full WellSafe-Cell (WCRC)"),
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
    """Return ordered list of (dataset_group, panel_id, short_label, backbone_dict)."""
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
    """Export all five exact companion CSV tables directly from frozen JSONs."""
    # Table 1: Replogle Level 1 seen-target descriptive linear baseline
    t1_path = table_dir / "table1_replogle_seen_target_baseline.csv"
    with t1_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "direction",
            "method",
            "n_fit_targets",
            "n_calibration_targets",
            "n_test_targets",
            "n_shared_genes",
            "pooled_pearson",
            "mean_target_pearson",
            "median_target_pearson",
            "rmse",
            "top50_jaccard",
            "b3_minus_b0_mean_target_pearson_delta",
            "b3_minus_b0_ci95_low",
            "b3_minus_b0_ci95_high",
            "b3_minus_b2_mean_target_pearson_delta",
            "b3_minus_b2_ci95_low",
            "b3_minus_b2_ci95_high",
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
                    direction,
                    mkey,
                    dblk["n_fit_targets"],
                    dblk["n_calibration_targets"],
                    dblk["n_test_targets"],
                    dblk["n_shared_genes"],
                    m["pooled_pearson"],
                    m["mean_target_pearson"],
                    m["median_target_pearson"],
                    m["rmse"],
                    m["top50_jaccard"],
                    p_b0["mean_target_pearson_delta"] if is_b3 else None,
                    p_b0["ci95"][0] if is_b3 else None,
                    p_b0["ci95"][1] if is_b3 else None,
                    p_b2["mean_target_pearson_delta"] if is_b3 else None,
                    p_b2["ci95"][0] if is_b3 else None,
                    p_b2["ci95"][1] if is_b3 else None,
                    replogle_l1["evidence_tier"],
                ])

    # Table 2: Complete 15-panel x 7-row Phase D confirmation ablation table (105 rows)
    t2_path = table_dir / "table2_gate1_7row_ablation_all_panels.csv"
    panels = iter_all_panels(gate1)
    with t2_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_group",
            "panel_id",
            "backbone",
            "row",
            "deg_truth_type",
            "n_fit",
            "n_cal",
            "n_test",
            "n_far_test",
            "n_genes",
            "learnable_scalar_params",
            "pooled_pearson",
            "mean_target_pearson",
            "rmse",
            "far_mean_per_perturbation_fdp",
            "far_pooled_fdp",
            "far_abstention_rate",
            "far_n_abstained",
            "far_total_selected",
            "far_total_false",
            "far_mean_selected_genes_active",
            "far_median_ess",
            "topk_k",
            "unweighted_lambda",
            "wcrc_bw_mult",
            "wcrc_max_weight",
            "wcrc_min_selected_genes",
        ])
        for ds_group, panel_id, _, bb_dict in panels:
            for bb_key, _ in BACKBONES:
                p = bb_dict[bb_key]
                hp = p["hyperparams"]
                wc = hp["wcrc_cv"]
                for r_key, _ in ROWS_ORDER:
                    r = p["rows"][r_key]
                    pr = r["prediction"]
                    fs = r["far_shift_eval"]
                    w.writerow([
                        ds_group,
                        panel_id,
                        bb_key,
                        r_key,
                        p["deg_truth_type"],
                        p["n_fit"],
                        p["n_cal"],
                        p["n_test"],
                        p["n_far_test"],
                        p["n_genes"],
                        p["learnable_scalar_params"],
                        pr["pooled_pearson"],
                        pr["mean_target_pearson"],
                        pr["rmse"],
                        fs["mean_per_perturbation_fdp"],
                        fs["pooled_fdp"],
                        fs["abstention_rate"],
                        fs.get("n_abstained"),
                        fs.get("total_selected"),
                        fs.get("total_false"),
                        fs.get("mean_selected_genes_active"),
                        fs.get("median_ess"),
                        fs.get("k"),
                        fs.get("lambda"),
                        wc["bandwidth_mult"] if r_key == "Full_WellSafe_Cell" else None,
                        wc["max_weight"] if r_key == "Full_WellSafe_Cell" else None,
                        wc["min_selected_genes"] if r_key == "Full_WellSafe_Cell" else None,
                    ])

    # Table 3: Theorem 1B physical floor elimination & A3 pathway-gate negative audit
    t3_path = table_dir / "table3_theorem1b_floor_and_pathway_ablation.csv"
    with t3_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_group",
            "panel_id",
            "backbone",
            "n_silent_genes_b_le_0_05",
            "false_down_b0",
            "false_down_a1",
            "false_down_a2",
            "false_down_a3",
            "false_down_lt_neg005_b0",
            "false_down_lt_neg005_a3",
            "reduction_a1_over_b0",
            "reduction_a3_over_b0",
            "up_high_basal_slope_b0",
            "up_high_basal_slope_a1",
            "up_high_basal_slope_a2",
            "up_high_basal_slope_a3",
            "up_high_gain_a3_over_a1_rel",
            "up_high_deg_mask_slope_a1",
            "up_high_deg_mask_slope_a3",
            "up_high_deg_mask_gain_rel",
            "down_low_basal_slope_b0",
            "down_low_basal_slope_a1",
            "down_low_basal_slope_a3",
            "learnable_scalar_params",
        ])
        for ds_group, panel_id, _, bb_dict in panels:
            for bb_key, _ in BACKBONES:
                p = bb_dict[bb_key]
                sa = p["silent_gene_audit"]
                fq = p["four_quadrants"]
                fqd = p["four_quadrants_deg_mask"]
                w.writerow([
                    ds_group,
                    panel_id,
                    bb_key,
                    sa["n_silent_genes"],
                    sa["false_down_b0"],
                    sa["false_down_a1"],
                    sa["false_down_a2"],
                    sa["false_down_a3"],
                    sa["false_down_lt_neg005_b0"],
                    sa["false_down_lt_neg005_a3"],
                    sa["reduction_a1_over_b0"],
                    sa["reduction_a3_over_b0"],
                    fq["B0"]["upregulated__high_basal"]["slope"],
                    fq["A1"]["upregulated__high_basal"]["slope"],
                    fq["A2"]["upregulated__high_basal"]["slope"],
                    fq["A3"]["upregulated__high_basal"]["slope"],
                    p["upregulated_deg_residual_slope_gain_over_a1_relative"],
                    fqd["A1"]["upregulated__high_basal"]["slope"],
                    fqd["A3"]["upregulated__high_basal"]["slope"],
                    p["upregulated_deg_mask_slope_gain_over_a1_relative"],
                    fq["B0"]["downregulated__low_basal"]["slope"],
                    fq["A1"]["downregulated__low_basal"]["slope"],
                    fq["A3"]["downregulated__low_basal"]["slope"],
                    p["learnable_scalar_params"],
                ])

    # Table 4: Official Arc VCC H1 cell-eval2 benchmark (21 rows)
    t4_path = table_dir / "table4_arc_vcc_cell_eval2.csv"
    arc = gate1["datasets"]["arc_vcc_h1"]
    se_st_jacc = arc["se_st_baseline_jaccard"]
    with t4_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "backbone",
            "row",
            "n_perturbations",
            "targets_resolved",
            "de_wilcoxon_sig_jaccard",
            "se_st_baseline_jaccard",
            "jaccard_rel_gain_over_se_st",
            "jaccard_rel_gain_over_own_b0",
            "de_wilcoxon_sig_mcc",
            "de_wilcoxon_sig_recall",
            "de_wilcoxon_overlap_top50",
            "de_wilcoxon_lfc_nmae",
            "de_direction_precision",
            "de_direction_reach",
            "de_direction_fidelity",
        ])
        for bb_key, _ in BACKBONES:
            for r_key, _ in ROWS_ORDER:
                m = arc["cell_eval2"][bb_key][r_key]
                w.writerow([
                    bb_key,
                    r_key,
                    m["n_perturbations"],
                    m["targets_resolved"],
                    m["de_wilcoxon_sig_jaccard"],
                    se_st_jacc,
                    m["jaccard_rel_gain_over_se_st"],
                    m["jaccard_rel_gain_over_own_b0"],
                    m["de_wilcoxon_sig_mcc"],
                    m["de_wilcoxon_sig_recall"],
                    m["de_wilcoxon_overlap_top50"],
                    m["de_wilcoxon_lfc_nmae"],
                    m["de_direction_precision"],
                    m["de_direction_reach"],
                    m["de_direction_fidelity"],
                ])

    # Table 5: Gate 1 V3.5 PIVOT checks + Historical Gate 0 V3.4 reconciliation
    t5_path = table_dir / "table5_gate_verdict_and_historical_gate0.csv"
    with t5_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "record_source",
            "protocol_version",
            "gate",
            "decision",
            "passed_count",
            "total_count",
            "criterion_or_metric",
            "actual_value",
            "operator",
            "threshold",
            "passed",
            "notes",
        ])
        for chk in gate1_eval["checks"]:
            w.writerow([
                "phase_d_confirmatory_v3_5",
                gate1_eval["protocol_version"],
                gate1_eval["gate"],
                gate1_eval["decision"],
                gate1_eval["passed_count"],
                gate1_eval["total_count"],
                chk["criterion"],
                json.dumps(chk["actual"]) if isinstance(chk["actual"], (list, dict)) else chk["actual"],
                chk["operator"],
                json.dumps(chk["threshold"]) if isinstance(chk["threshold"], (list, dict)) else chk["threshold"],
                chk["passed"],
                chk["description"],
            ])
        for chk in gate0_v34_eval["checks"]:
            w.writerow([
                "historical_gate0_v3_4_audit",
                gate0_v34_eval["protocol_version"],
                gate0_v34_eval["gate"],
                gate0_v34_eval["decision"],
                gate0_v34_eval["passed_count"],
                gate0_v34_eval["total_count"],
                chk["criterion"],
                chk["actual"],
                chk["operator"],
                chk["threshold"],
                chk["passed"],
                "Historical V3.4 Gate 0 audit (includes 36 semi-synthetic HEK293T_Batch72 panels & Tahoe-100M 97 drugs; not confirmatory neural evidence)",
            ])
        g0_wcrc = gate0_v34["real_cell_semisynthetic_audit"]["theorem_1c_shift_crc"]["v34_per_perturbation_weighted_crc"]
        for extra_k in ("mean_per_perturbation_fdp", "pooled_fdp", "abstention_rate", "total_selected", "total_false", "median_ess"):
            w.writerow([
                "historical_gate0_v3_4_wcrc_detail",
                "3.4.0",
                "gate_0_v3_4",
                "GO",
                gate0_v34_eval["passed_count"],
                gate0_v34_eval["total_count"],
                f"batch72_wcrc_{extra_k}",
                g0_wcrc[extra_k],
                "info",
                None,
                True,
                "Historical Gate 0 V3.4 semi-synthetic shift WCRC disclosure (77 shifted perturbations, n_abstained=54)",
            ])


def render_figures(
    out_dir: Path,
    preview_dir: Path | None,
    gate1: dict[str, Any],
    replogle_l1: dict[str, Any],
) -> None:
    """Render 3 publication-grade vector figures for Paper 1 V3.5."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 8.2,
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
    # FIGURE 1: Cross-Context Transferability & Theorem 1B Physical Floor Clip
    # =========================================================================
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12.4, 4.75), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )

    xpos = np.arange(len(panels))
    width = 0.24
    bb_colors = [OI_BLUE, OI_ORANGE, OI_GREEN]

    for j, (bb_key, bb_label) in enumerate(BACKBONES):
        vals = [bb_dict[bb_key]["rows"]["A1"]["prediction"]["pooled_pearson"] for _, _, _, bb_dict in panels]
        bars = ax_a.bar(
            xpos + (j - 1) * width, vals, width=width - 0.02,
            color=bb_colors[j], label=bb_label, linewidth=0, zorder=3,
        )
        for bar, v in zip(bars, vals):
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0, v + 0.013, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.6, color=SECONDARY,
            )

    l1_k2r = replogle_l1["directions"]["K562_to_RPE1"]["metrics"]["B3_pca_ridge"]["pooled_pearson"]
    l1_r2k = replogle_l1["directions"]["RPE1_to_K562"]["metrics"]["B3_pca_ridge"]["pooled_pearson"]
    ax_a.axhline(l1_k2r, color=OI_PURPLE, linestyle="--", linewidth=1.25, zorder=2,
                 label=f"Replogle seen-target B3 K562→RPE1 ({l1_k2r:.2f})")
    ax_a.axhline(l1_r2k, color=MUTED, linestyle=":", linewidth=1.25, zorder=2,
                 label=f"Replogle seen-target B3 RPE1→K562 ({l1_r2k:.2f})")

    ax_a.set_xticks(xpos, [lbl for _, _, lbl, _ in panels], fontsize=8.3)
    ax_a.set_ylim(0.0, 0.84)
    ax_a.set_ylabel("Pooled Pearson correlation ($r$)")
    ax_a.set_title("a  Unseen-target cross-context transfer (A1 floor-clipped)", loc="left", pad=11, fontweight="bold")
    ax_a.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.8)
    style_axes(ax_a)

    # Panel b: Theorem 1B physical floor violations (b + pred < -1e-6 on silent genes b <= 0.05)
    silent_specs = [
        ("X-Atlas HCT116→HEK293T\n(10,524 silent)", gate1["datasets"]["xatlas_pie_level2_far"]["HCT116_to_HEK293T"]),
        ("X-Atlas HEK293T→HCT116\n(11,729 silent)", gate1["datasets"]["xatlas_pie_level2_far"]["HEK293T_to_HCT116"]),
        ("Arc VCC H1→H1_VAL\n(1,848 silent)", gate1["datasets"]["arc_vcc_h1"]["backbones"]),
    ]
    y_pos = np.arange(len(silent_specs))
    bar_h = 0.24
    for j, (bb_key, bb_label) in enumerate(BACKBONES):
        b0_counts = [spec[1][bb_key]["silent_gene_audit"]["false_down_b0"] for spec in silent_specs]
        bars = ax_b.barh(
            y_pos + (j - 1) * bar_h, b0_counts, height=bar_h - 0.02,
            color=bb_colors[j], label=f"{bb_label} (B0 unclipped)", linewidth=0, zorder=3,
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
    ax_b.set_xlim(0.0, 70000.0)
    ax_b.set_yticks(y_pos, [s[0] for s in silent_specs], fontsize=8.3)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Silent-gene lower-bound violations (B0 count, log scale; A1/A3 = 0)")
    ax_b.set_title("b  Theorem 1B floor projection clears 100% of violations", loc="left", pad=11, fontweight="bold")
    ax_b.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.8)
    style_axes(ax_b)

    fig.text(
        0.5, -0.03,
        "Measured across frozen PCA-HVG, scGPT (job 130149296), and SE-600M (job 130149007) representations (0.78387 GPUh). "
        "Replogle L2 basal vectors have 0 genes with b <= 0.05 (min b = 0.071 / 0.089); X-Atlas & Arc silent violations drop 100% to 0 under zero-parameter A1.",
        ha="center", va="top", fontsize=8.0, color=SECONDARY,
    )
    save_figure(fig, out_dir / "fig1_wellsafe_v3_5_transfer_and_floor", preview_dir)

    # =========================================================================
    # FIGURE 2: 7-Row Anti-Strawman Diagnostic & Theorem 1C Abstention Transition
    # =========================================================================
    fig = plt.figure(figsize=(13.0, 6.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.18], height_ratios=[1.12, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel a: A3 22-scalar pathway gate relative slope gain over A1 (%) across all 15 panels
    labels_15 = []
    gains_15 = []
    colors_15 = []
    for _, pid, short_lbl, bb_dict in panels:
        short_one = short_lbl.replace("\n→", "→").replace("\n", " ")
        for j, (bb_key, bb_lbl) in enumerate(BACKBONES):
            g_pct = 100.0 * bb_dict[bb_key]["upregulated_deg_residual_slope_gain_over_a1_relative"]
            labels_15.append(f"{short_one} ({bb_lbl})")
            gains_15.append(g_pct)
            colors_15.append(OI_VERMILION if g_pct < -5.0 else (OI_GREEN if g_pct > 0 else OI_BLUE))

    y15 = np.arange(len(labels_15))
    ax_a.barh(y15, gains_15, height=0.64, color=colors_15, linewidth=0, zorder=3)
    ax_a.axvline(0.0, color=MUTED, linewidth=0.9, zorder=2)
    ax_a.axvline(25.0, color=OI_PURPLE, linestyle="--", linewidth=1.35, zorder=2,
                 label="Gate 1 GO threshold (+25.0%)")
    for idx, val in enumerate(gains_15):
        if val < -2.0:
            ax_a.text(val - 0.8, idx, f"{val:+.1f}%", va="center", ha="right", fontsize=7.6, color=SECONDARY)
        else:
            ax_a.text(max(val, 0.0) + 0.8, idx, f"{val:+.1f}%", va="center", ha="left", fontsize=7.6, color=SECONDARY)

    ax_a.set_yticks(y15, labels_15, fontsize=7.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-35.5, 31.0)
    ax_a.set_xlabel("Up × High-basal slope gain of A3 over A1 (%)")
    ax_a.set_title("a  22-scalar SVD gate (A3) fails +25% gain on real data", loc="left", pad=10, fontweight="bold")
    ax_a.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=8.0)
    style_axes(ax_a)

    # Panel b: Phase transition in Conformal Risk Control (Abstention Rate vs Pooled FDP)
    # Shaded passing gate box: Pooled FDP <= 12%, Abstention <= 85%
    ax_b.axhspan(0.0, 12.0, xmin=0.0, xmax=(85.0 + 5.0) / 110.0, color=OI_GREEN, alpha=0.09, zorder=0)
    ax_b.axhline(12.0, color=OI_GREEN, linestyle="--", linewidth=1.0, zorder=1, label="Pooled FDP gate (≤ 12%)")
    ax_b.axvline(85.0, color=OI_PURPLE, linestyle=":", linewidth=1.1, zorder=1, label="Abstention cap (≤ 85%)")

    rng_j = np.random.default_rng(3501)
    for row_key, marker, lbl_row in [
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
                    jx = rng_j.uniform(-0.9, 0.5) if x_abs > 98.0 else 0.0
                    jy = rng_j.uniform(-1.0, 1.5) if y_fdp < 1.0 or y_fdp > 98.0 else 0.0
                    xs_lo.append(np.clip(x_abs + jx, -2.0, 102.0))
                    ys_lo.append(np.clip(y_fdp + jy, -2.0, 103.0))
        ax_b.scatter(xs_hi, ys_hi, marker=marker, s=52, color=OI_BLUE, edgecolor=SURFACE,
                     linewidth=0.8, zorder=4, label="High-SNR (Replogle K→R)" if row_key == "Full_WellSafe_Cell" else None)
        ax_b.scatter(xs_lo, ys_lo, marker=marker, s=46, color=OI_VERMILION, alpha=0.85, edgecolor=SURFACE,
                     linewidth=0.7, zorder=3, label="Low-SNR / sparse-DEG" if row_key == "Full_WellSafe_Cell" else None)

    for marker, lbl_row in [("^", "A3 Top-K"), ("s", "A4 LTT"), ("o", "Full WCRC")]:
        ax_b.scatter([], [], marker=marker, s=46, color=SECONDARY, label=lbl_row)

    ax_b.annotate("High-SNR pass zone (K562→RPE1):\npooled FDP 9.7–11.2%, abstention 39.8–54.6%",
                  xy=(48.0, 10.5), xytext=(8.0, 24.5), fontsize=7.6, color=OI_BLUE,
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85},
                  arrowprops={"arrowstyle": "->", "color": OI_BLUE, "linewidth": 0.9})
    ax_b.annotate("Low-SNR / sparse-DEG wall:\n97.2%–100% abstention;\ntiny active denom → 50–100% pooled FDP",
                  xy=(99.0, 75.0), xytext=(36.0, 68.0), fontsize=7.6, color=OI_VERMILION,
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85},
                  arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "linewidth": 0.9})

    ax_b.set_xlim(-5.0, 105.0)
    ax_b.set_ylim(-6.0, 136.0)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Abstention rate on far perturbations (%)")
    ax_b.set_ylabel("Pooled FDP (%)")
    ax_b.set_title("b  High- vs low-SNR conformal abstention phase transition", loc="left", pad=10, fontweight="bold")
    ax_b.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", frameon=True, facecolor=SURFACE,
                edgecolor=GRID, framealpha=0.95, fontsize=7.3, ncol=4, columnspacing=0.9, handletextpad=0.4)
    style_axes(ax_b)

    # Panel c: Mean per-perturbation FDP vs Pooled FDP divergence on non-empty low-SNR WCRC cases
    div_cases = [
        ("Replogle K→R\nPCA-HVG\n(39.8% abs)",
         gate1["datasets"]["replogle_level2_far"]["K562_to_RPE1"]["pca_hvg"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("Replogle R→K\nPCA-HVG\n(99.7% abs)",
         gate1["datasets"]["replogle_level2_far"]["RPE1_to_K562"]["pca_hvg"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("Replogle R→K\nscGPT\n(99.7% abs)",
         gate1["datasets"]["replogle_level2_far"]["RPE1_to_K562"]["scgpt"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("Replogle R→K\nSE-600M\n(98.6% abs)",
         gate1["datasets"]["replogle_level2_far"]["RPE1_to_K562"]["se600m"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
        ("X-Atlas H→K\nPCA-HVG\n(99.8% abs)",
         gate1["datasets"]["xatlas_pie_level2_far"]["HCT116_to_HEK293T"]["pca_hvg"]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]),
    ]
    xc = np.arange(len(div_cases))
    mean_vals = [100.0 * c[1]["mean_per_perturbation_fdp"] for c in div_cases]
    pool_vals = [100.0 * c[1]["pooled_fdp"] for c in div_cases]
    sel_strs = [f"{c[1]['total_false']}/{c[1]['total_selected']}" for c in div_cases]

    b1 = ax_c.bar(xc - 0.18, mean_vals, width=0.33, color=OI_BLUE, label="Mean per-perturbation FDP (%)", zorder=3)
    b2 = ax_c.bar(xc + 0.18, pool_vals, width=0.33, color=OI_VERMILION, label="Pooled FDP (%) [false/sel]", zorder=3)
    ax_c.axhline(12.0, color=OI_GREEN, linestyle="--", linewidth=1.0, zorder=2, label="12% gate")

    for bar, v in zip(b1, mean_vals):
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + 2.2, f"{v:.1f}%", ha="center", va="bottom",
                  fontsize=7.6, color=OI_BLUE, zorder=5,
                  bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.4, "alpha": 0.88})
    for bar, v, ss in zip(b2, pool_vals, sel_strs):
        y_off = v + 2.2
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, y_off, f"{v:.1f}%\n({ss})", ha="center", va="bottom",
                  fontsize=7.2, color=OI_VERMILION, zorder=5,
                  bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.4, "alpha": 0.88})

    ax_c.set_xticks(xc, [c[0] for c in div_cases], fontsize=7.6)
    ax_c.set_ylim(0.0, 146.0)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Empirical FDP (%)")
    ax_c.set_title("c  Mean vs pooled FDP divergence under high abstention", loc="left", pad=10, fontweight="bold")
    ax_c.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="upper left", frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.95, fontsize=7.6, ncol=3, columnspacing=0.9)
    style_axes(ax_c)

    fig.text(
        0.5, -0.025,
        "Gate 1 disposition: PIVOT (20/24 checks passed, 0 BLOCKED). Mean FDP can appear < 1% under > 98% abstention even when the 1–4 active perturbations yield 58%–100% pooled FDP.",
        ha="center", va="top", fontsize=8.0, color=SECONDARY,
    )
    save_figure(fig, out_dir / "fig2_wellsafe_v3_5_ablation_and_phase_transition", preview_dir)

    # =========================================================================
    # FIGURE 3: Official Arc VCC H1 cell-eval2 Benchmark (44/44 Unseen Targets)
    # =========================================================================
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 4.75), constrained_layout=True)

    arc_ce = gate1["datasets"]["arc_vcc_h1"]["cell_eval2"]
    arc_bb = gate1["datasets"]["arc_vcc_h1"]["backbones"]
    se_st_base = gate1["datasets"]["arc_vcc_h1"]["se_st_baseline_jaccard"]

    row_groups = [
        ("B0", "B0 (Ridge / SE+ST)"),
        ("A1", "A1 (+ Floor Clip)"),
        ("A3", "A3 (+ Target & SVD)"),
        ("Full_WellSafe_Cell", "Full WellSafe (WCRC)"),
    ]
    xr = np.arange(len(row_groups))
    w3 = 0.27
    for j, (bb_key, bb_lbl) in enumerate(BACKBONES):
        j_vals = [arc_ce[bb_key][rk]["de_wilcoxon_sig_jaccard"] for rk, _ in row_groups]
        bars = ax_l.bar(xr + (j - 1) * w3, j_vals, width=w3 - 0.03, color=bb_colors[j], label=bb_lbl, zorder=3)
        for bar, v in zip(bars, j_vals):
            if v >= 0.05:
                ax_l.text(bar.get_x() + bar.get_width() / 2.0, v - 0.013, f"{v:.3f}", ha="center", va="top",
                          fontsize=6.9, color=SURFACE, fontweight="bold", zorder=5)
            else:
                ax_l.text(bar.get_x() + bar.get_width() / 2.0, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                          fontsize=6.9, color=SECONDARY, zorder=5)

    ax_l.axhline(se_st_base * 1.35, color=OI_PURPLE, linestyle="--", linewidth=1.25, zorder=2,
                 label=f"Gate 1 +35% over SE+ST ({se_st_base * 1.35:.3f})")
    ax_l.axhline(se_st_base, color=MUTED, linestyle=":", linewidth=1.1, zorder=2,
                 label=f"SE-600M B0 reference ({se_st_base:.3f})")
    ax_l.set_xticks(xr, [lbl for _, lbl in row_groups], fontsize=8.2)
    ax_l.set_ylim(0.0, 0.265)
    ax_l.set_ylabel("cell-eval2 Wilcoxon Sig. Jaccard")
    ax_l.set_title("a  Official cell-eval2 DEG Jaccard (44/44 targets)", loc="left", pad=11, fontweight="bold")
    ax_l.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_l.set_axisbelow(True)
    ax_l.legend(loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.95, fontsize=7.7)
    style_axes(ax_l)

    # Panel b: Direction precision vs Far-Shift FDP / Abstention across rows on Arc VCC H1
    x_bb = np.arange(len(BACKBONES))
    w_r = 0.20
    top50_b0 = [arc_ce[bb]["B0"]["de_wilcoxon_overlap_top50"] * 100.0 for bb, _ in BACKBONES]
    dirprec_b0 = [arc_ce[bb]["B0"]["de_direction_precision"] * 100.0 for bb, _ in BACKBONES]
    farfdp_b0 = [arc_bb[bb]["rows"]["B0"]["far_shift_eval"]["pooled_fdp"] * 100.0 for bb, _ in BACKBONES]
    abs_full = [arc_bb[bb]["rows"]["Full_WellSafe_Cell"]["far_shift_eval"]["abstention_rate"] * 100.0 for bb, _ in BACKBONES]

    for offset, vals, col, lbl in [
        (-1.5 * w_r, top50_b0, OI_SKY, "B0 Top-50 DEG overlap (%)"),
        (-0.5 * w_r, dirprec_b0, OI_BLUE, "B0 Direction precision (%)"),
        (0.5 * w_r, farfdp_b0, OI_VERMILION, "B0 Top-2000 far-shift FDP (%)"),
        (1.5 * w_r, abs_full, OI_GREEN, "Full WCRC abstention (α=0.10, %)"),
    ]:
        bars = ax_r.bar(x_bb + offset, vals, width=w_r - 0.015, color=col, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax_r.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=SECONDARY)

    ax_r.set_xticks(x_bb, [lbl for _, lbl in BACKBONES], fontsize=8.8)
    ax_r.set_ylim(0.0, 122.0)
    ax_r.set_ylabel("Percentage (%)")
    ax_r.set_title("b  Ranking accuracy vs uncertified FDP & abstention", loc="left", pad=11, fontweight="bold")
    ax_r.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax_r.set_axisbelow(True)
    ax_r.legend(loc="upper left", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.6, ncol=2)
    style_axes(ax_r)

    fig.text(
        0.5, -0.03,
        "Arc VCC 2025 H1 unseen-target split (118 fit / 28 cal on ARC_H1 -> 44 val on ARC_H1_VAL; zero target leakage). "
        "SE-600M leads raw ranking (Jaccard 0.1465), but 68.8%–70.0% Top-2000 FDP + n_cal=28 forces 100% WCRC abstention (Jaccard 0.0000).",
        ha="center", va="top", fontsize=8.0, color=SECONDARY,
    )
    save_figure(fig, out_dir / "fig3_wellsafe_v3_5_arc_cell_eval2", preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--table-dir", type=Path, default=ROOT / "manuscripts" / "v3_5_wellsafe_tables")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional PNG preview directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    gate1 = read_json(ROOT / ".cache_local" / "wellsafe_gate1_confirmation_v3_5.json")
    gate1_eval = read_json(ROOT / ".cache_local" / "wellsafe_gate1_confirmation_v3_5_evaluation.json")
    replogle_l1 = read_json(ROOT / ".cache_local" / "wellsafe_replogle_baseline_v3_5.json")
    gate0_v34 = read_json(ROOT / "outputs" / "wellsafe_gate0_v3_4.json")
    gate0_v34_eval = read_json(ROOT / "outputs" / "wellsafe_gate0_v3_4_evaluation.json")

    export_csv_tables(args.table_dir, gate1, gate1_eval, replogle_l1, gate0_v34, gate0_v34_eval)
    render_figures(args.out_dir, args.preview_dir, gate1, replogle_l1)
    print(f"[OK] Exported 5 exact CSV tables to {args.table_dir} and 3 vector figures to {args.out_dir}.")


if __name__ == "__main__":
    main()
