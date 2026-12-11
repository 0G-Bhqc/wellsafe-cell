#!/usr/bin/env python3
"""Render Paper 1 (WellSafe-Cell V6.0) Nature Methods tables and publication vector figures."""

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

from projects.regulon_rank_cp.src.wellsafe_cawcrc import predictable_kelly_log_wealth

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

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

SHORT_MODEL = {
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
}

SHORT_PANEL = {
    "replogle_K562_to_RPE1": "Rep K->R",
    "replogle_RPE1_to_K562": "Rep R->K",
    "xatlas_HCT116_to_HEK293T": "X-At H->K",
    "xatlas_HEK293T_to_HCT116": "X-At K->H",
    "arc_vcc_h1_val": "Arc VCC H1",
}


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
            y + h - 0.090,
            body,
            fontsize=7.25,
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


def render_fig0_v6_overview(fig_dir: Path, preview_dir: Path | None = None) -> None:
    """Render V6 Figure 1: Four-stage WellSafe-Cell architecture (Thms 1A-1D + Native State Audit)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0))
    plt.subplots_adjust(left=0.03, right=0.98, top=0.92, bottom=0.05, wspace=0.12, hspace=0.22)
    fig.suptitle(
        "WellSafe-Cell V6.0: Split-Plot Hygiene, Physical Projection, Conformal Risk Control & PrPl-Kelly Active-Call Certification",
        fontsize=10.3,
        fontweight="bold",
        color=C_DARK,
        y=0.97,
    )

    for ax in axes.ravel():
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Panel a: Theorem 1A + Multi-context evaluation scope
    ax = axes[0, 0]
    ax.text(0.0, 0.98, "a   Theorem 1A & Dual-Regime Scope: Pseudobulk (14) + Official Native SC (11,518 evals)", fontsize=8.8, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.50, 0.45, 0.38,
        "Co-Cultured Wells Segregated",
        "Tahoe-100M shared well u_w (Thm 1A):\n"
        "• Cross-line mosaic Y_{-c,w} > C_oracle\n"
        "• Disjoint-well drop MAE <= 0.0119\n"
        "• Quarantined strictly to Stage 0/S4",
        fc=C_BG_AMBER, ec=C_ORANGE, title_color="#9A3412",
    )
    _draw_box(
        ax, 0.53, 0.50, 0.45, 0.38,
        "Single-Line Atlases + Native SC",
        "14 PB models (5 panels, 3 splits)\n"
        "+ Official Arc State ST-SE & ST-HVG:\n"
        "• 4 human lines (K562, RPE1, HepG2, Jurkat)\n"
        "• 5,759 perts x 2 = 11,518 SC evals",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.02, 0.06, 0.96, 0.33,
        "Strict Zero-Leakage 4-Way Cluster-Disjoint Protocol (fit / tune / cal / test)",
        "• fit: Train predictors | tune: HPs, Top-K, OOF density ratio, Stage 1 Gate & Kelly priors\n"
        "• cal: Single-use finite-sample WCRC / CA-WCRC | test: Blind evaluation (B=1,000 CIs & Wilcoxon BH-q)",
        fc="#F1F5F9", ec=C_BORDER,
    )
    _arrow(ax, 0.47, 0.69, 0.525, 0.69, color=C_ORANGE)
    _arrow(ax, 0.75, 0.49, 0.75, 0.40, color=C_BLUE)

    # Panel b: Official Native Single-Cell State Audit Findings
    ax = axes[0, 1]
    ax.text(0.0, 0.98, "b   Official Native Single-Cell State Audit (Zero-Shot Across 4 Cell Lines)", fontsize=8.8, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.50, 0.46, 0.38,
        "ST-SE-Replogle (SE-600M + SC)",
        "• Beats Mean-Delta on 3/4 cell lines:\n"
        "  K562 (q=2.3e-6), HepG2 (1.1e-7), Jurkat (4.3e-3)\n"
        "• Still loses RPE1 (0.3767 vs 0.4610, q=3.4e-5)\n"
        "• Native DE Pooled FDP: 35.7% – 55.4%",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.52, 0.50, 0.46, 0.38,
        "ST-HVG-Replogle (No SE-600M)",
        "• Fails to beat Mean-Delta on ALL 4 lines:\n"
        "  RPE1 (0.1451 vs 0.4610, q=4.9e-29)\n"
        "• Isolates foundation representation as key\n"
        "• Native DE Pooled FDP: 61.6% – 72.8%",
        fc=C_BG_RED, ec=C_VERM, title_color="#991B1B",
    )
    _draw_box(
        ax, 0.02, 0.06, 0.96, 0.33,
        "Convergent Scientific Conclusion Across Pseudobulk & Official Native Single-Cell Models",
        "1. Zero physical violations in ST-SE/ST-HVG (native counts ReLU) validates Theorem 1B's structural claim.\n"
        "2. Even flagship ST-SE leaks 35.7%–55.4% raw DE FDP and 17.4%–35.4% Full_WCRC Pooled FDP.",
        fc=C_BG_GREEN, ec=C_GREEN, title_color="#065F46",
    )
    _arrow(ax, 0.25, 0.49, 0.25, 0.40, color=C_BLUE)
    _arrow(ax, 0.75, 0.49, 0.75, 0.40, color=C_VERM)

    # Panel c: Theorem 1B Physical Support Projection
    ax = axes[1, 0]
    ax.text(0.0, 0.98, "c   Theorem 1B (A1): Convex physical support floor across decoders", fontsize=8.8, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.48, 0.45, 0.40,
        "Additive Residual Violations",
        "Silent genes (b_tgt <= 0.05) pushed\n"
        "negative (b_tgt + delta < 0):\n"
        "• GEARS: 2,575,982 | State-PB: 967,627\n"
        "• ST-SE / ST-HVG (counts): 0",
        fc=C_BG_RED, ec=C_VERM, title_color="#991B1B",
    )
    _draw_box(
        ax, 0.52, 0.48, 0.46, 0.40,
        "Zero-Param Projection (A1)",
        "P(z) = max(-b_tgt, z)\n"
        "• 100% violations -> 0 (all splits/seeds)\n"
        "• Guaranteed L2^2 error contraction\n"
        "• Top-K false-DEG delta <= 0.54%",
        fc=C_BG_GREEN, ec=C_GREEN, title_color="#065F46",
    )
    inset = ax.inset_axes([0.05, 0.07, 0.90, 0.32])
    b_floor = -0.25
    inset.axvspan(-1.2, b_floor, color="#FEE2E2", alpha=0.8)
    inset.axvspan(b_floor, 1.0, color="#DCFCE7", alpha=0.65)
    inset.axvline(b_floor, color=C_VERM, lw=1.6, ls="--")
    inset.scatter([-0.85, -0.55], [0.55, 0.35], color=C_VERM, s=36, zorder=4)
    inset.scatter([b_floor, b_floor], [0.55, 0.35], color=C_GREEN, s=40, marker="s", zorder=5)
    inset.annotate("", xy=(b_floor, 0.55), xytext=(-0.85, 0.55), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2))
    inset.annotate("", xy=(b_floor, 0.35), xytext=(-0.55, 0.35), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2))
    inset.set_xlim(-1.2, 1.0)
    inset.set_ylim(0.1, 0.85)
    inset.set_yticks([])
    inset.set_xlabel(r"Predicted $\log 1\mathrm{p}$ expression change ($\hat{\Delta}$)", fontsize=7.4)
    inset.text(-0.72, 0.72, r"Unphysical ($b+\hat{\Delta} < 0$)", fontsize=6.9, color="#991B1B", ha="center", fontweight="bold")
    inset.text(0.38, 0.72, r"Feasible Cone ($b+\hat{\Delta} \geq 0$)", fontsize=6.9, color="#065F46", ha="center", fontweight="bold")
    inset.spines[["top", "right", "left"]].set_visible(False)
    _arrow(ax, 0.47, 0.68, 0.515, 0.68, color=C_DARK)

    # Panel d: Theorem 1D CA-WCRC vs Proposition 1D
    ax = axes[1, 1]
    ax.text(0.0, 0.98, "d   Proposition 1D Dilution vs. Theorem 1D (CA-WCRC PrPl-Kelly)", fontsize=8.8, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.52, 0.45, 0.36,
        "Prop. 1D Marginal Saturation",
        "WCRC: E[FDP] = (1-a) E[FDP | R>0]\n"
        "• Ceiling U(alpha,a) hits 1.0 at a>=0.90\n"
        "• High abstention masks >0.50 active FDP\n"
        "• Zero-DEG screens collapse PooledFDP",
        fc=C_BG_AMBER, ec=C_ORANGE, title_color="#9A3412",
    )
    _draw_box(
        ax, 0.52, 0.52, 0.46, 0.36,
        "Theorem 1D: CA-WCRC (PrPl-Kelly)",
        "1. Stage 1 Gate pi(X) -> E_tau (AUC 0.79–0.91)\n"
        "2. Zero-dilution Z_i: abstained = 1 - lam*0 = 1\n"
        "3. Fixed-Sequence PrPl-Kelly E-process on cal\n"
        "4. Finite-sample FWER <= delta (exact)",
        fc=C_BG_GREEN, ec=C_GREEN, title_color="#065F46",
    )
    inset2 = ax.inset_axes([0.10, 0.10, 0.85, 0.35])
    a_grid = np.linspace(0.0, 0.99, 200)
    u_vals = np.minimum(1.0, 0.10 / np.maximum(1.0 - a_grid, 1e-6))
    inset2.plot(a_grid, u_vals, color=C_VERM, lw=1.8, label=r"Standard WCRC ceiling $U(0.10, a)$")
    inset2.axhline(0.10, color=C_BLUE, ls="--", lw=1.3, label=r"CA-WCRC target ($\mathrm{CondActiveFDP}\leq\alpha$, exact FWER$\leq\delta$)")
    inset2.axvline(0.90, color=C_MUTED, ls=":", lw=1.1)
    inset2.annotate(
        "$a^*=0.90$\n($U=1$)",
        xy=(0.90, 0.96),
        xytext=(0.66, 0.56),
        fontsize=6.7,
        ha="center",
        color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
    )
    inset2.set_xlim(0.0, 1.0)
    inset2.set_ylim(0.0, 1.08)
    inset2.set_xlabel("Abstention rate (a)", fontsize=7.4)
    inset2.set_ylabel("Max E[FDP | R>0]", fontsize=7.4)
    inset2.legend(loc="upper left", frameon=False, fontsize=6.5)
    inset2.spines[["top", "right"]].set_visible(False)
    _arrow(ax, 0.47, 0.70, 0.515, 0.70, color=C_GREEN)

    for ext in ("pdf", "svg"):
        fig.savefig(fig_dir / f"fig0_wellsafe_v6_overview_schematic.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / "fig0_v6_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[PASS] Rendered V6 Figure 0 schematic -> {fig_dir}", flush=True)


def write_native_state_csv(native_json: Path, tables_dir: Path) -> list[dict[str, Any]]:
    """Export table_v6_official_native_state_audit.csv from stage2_v6_official_native_state_audit.json."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(native_json.read_text(encoding="utf-8"))
    recs = data["records"]
    out_csv = tables_dir / "table_v6_official_native_state_audit.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model_label", "repo", "cell_line", "n_targets", "n_genes",
            "n_fit", "n_tune", "n_cal", "n_test",
            "st_pooled_pearson", "md_pooled_pearson",
            "st_mean_target_pearson", "st_r_tgt_ci95_lo", "st_r_tgt_ci95_hi",
            "md_mean_target_pearson", "paired_delta_r_tgt", "wilcoxon_p_vs_md", "wilcoxon_q_bh_vs_md",
            "native_de_jaccard", "native_de_pooled_fdp", "native_de_mean_fdp",
            "full_wcrc_all_cond_fdp", "full_wcrc_all_pooled_fdp", "full_wcrc_all_abstention",
            "full_wcrc_far_cond_fdp", "full_wcrc_far_pooled_fdp", "full_wcrc_far_abstention",
            "gate_tune_auc", "k_gate",
            "cawcrc_all_a10_cert", "cawcrc_all_a10_p_bet", "cawcrc_all_a10_pooled_fdp", "cawcrc_all_a10_abs",
            "cawcrc_all_a20_cert", "cawcrc_all_a20_p_bet", "cawcrc_all_a20_pooled_fdp", "cawcrc_all_a20_abs",
            "cawcrc_far_a10_cert", "cawcrc_far_a10_p_bet",
            "cawcrc_far_a20_cert", "cawcrc_far_a20_p_bet",
            "neg_target_mean_all", "neg_target_mean_silent",
        ])
        for r in recs:
            w_all = r["full_wcrc_all"]
            w_far = r["full_wcrc_far"]
            c10 = r["ca_wcrc_all"]
            c20 = r["ca_wcrc_all_a20"]
            f10 = r["ca_wcrc_far"]
            f20 = r["ca_wcrc_far_a20"]
            sp = r["splits"]
            ps = r["physical_support"]
            w.writerow([
                r["model_label"], r["repo"], r["cell_line"], r["n_targets"], r["n_genes"],
                sp["fit"], sp["tune"], sp["cal"], sp["test"],
                f"{r['native_st_pooled_pearson']:.6f}", f"{r['meandelta_pooled_pearson']:.6f}",
                f"{r['native_st_mean_target_pearson']:.6f}",
                f"{r['native_st_mean_target_pearson_ci95'][0]:.6f}",
                f"{r['native_st_mean_target_pearson_ci95'][1]:.6f}",
                f"{r['meandelta_mean_target_pearson']:.6f}",
                f"{r['paired_delta_pearson_vs_md']:.6f}",
                f"{r['wilcoxon_p_vs_md']:.4e}",
                f"{r['wilcoxon_q_bh_vs_md']:.4e}",
                f"{r['native_de_jaccard']:.6f}",
                f"{r['native_de_pooled_fdp']:.6f}",
                f"{r['native_de_mean_fdp']:.6f}",
                f"{w_all['cond_active_fdp']:.6f}", f"{w_all['pooled_fdp']:.6f}", f"{w_all['abstention_rate']:.6f}",
                f"{w_far['cond_active_fdp']:.6f}", f"{w_far['pooled_fdp']:.6f}", f"{w_far['abstention_rate']:.6f}",
                f"{c10['gate_tune_auc']:.6f}", c10["k_gate"],
                int(c10["certified_active"]), f"{c10['selected_p_bet']:.4e}", f"{c10['pooled_fdp']:.6f}", f"{c10['abstention_rate']:.6f}",
                int(c20["certified_active"]), f"{c20['selected_p_bet']:.4e}", f"{c20['pooled_fdp']:.6f}", f"{c20['abstention_rate']:.6f}",
                int(f10["certified_active"]), f"{f10['selected_p_bet']:.4e}",
                int(f20["certified_active"]), f"{f20['selected_p_bet']:.4e}",
                ps["neg_target_mean_all"], ps["neg_target_mean_silent"],
            ])
    print(f"[PASS] Wrote {out_csv} ({len(recs)} rows)", flush=True)
    return recs


def sync_supplementary_table_s4(repo_root: Path) -> Path:
    """Deterministically rewrite Table S4 rows in supplementary_wellsafe_v6_0.tex from V6 CSV & JSON."""
    csv_path = repo_root / "manuscripts/v6_nature_tables/table_v6_official_native_state_audit.csv"
    json_path = repo_root / "outputs/stage2/stage2_v6_official_native_state_audit.json"
    tex_path = repo_root / "manuscripts/supplementary_wellsafe_v6_0.tex"

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    native_json = json.loads(json_path.read_text(encoding="utf-8"))
    json_lookup = {(r["model_label"], r["cell_line"]): r for r in native_json["records"]}
    if len(csv_rows) != 8 or len(json_lookup) != 8:
        raise RuntimeError(f"Expected 8 native State audit rows, got csv={len(csv_rows)}, json={len(json_lookup)}")

    cell_disp = {"k562": "K562", "rpe1": "RPE1", "hepg2": "HepG2", "jurkat": "Jurkat"}
    tex_lines: list[str] = []
    for idx, r in enumerate(csv_rows):
        jr = json_lookup[(r["model_label"], r["cell_line"])]
        assert jr["splits"]["fit"] == int(r["n_fit"])
        assert jr["splits"]["tune"] == int(r["n_tune"])
        assert jr["splits"]["cal"] == int(r["n_cal"])
        assert jr["splits"]["test"] == int(r["n_test"])
        assert abs(jr["native_de_jaccard"] - float(r["native_de_jaccard"])) < 1e-5

        short_mod = "ST-SE" if "ST-SE" in r["model_label"] else "ST-HVG"
        c_lbl = cell_disp[r["cell_line"]]
        splits_str = f"({r['n_fit']}/{r['n_tune']}/{r['n_cal']}/{r['n_test']})"
        jacc_str = f"{float(r['native_de_jaccard']):.4f}"
        wcrc_all_cond = f"{float(r['full_wcrc_all_cond_fdp']):.4f}"
        wcrc_far_cond = f"{float(r['full_wcrc_far_cond_fdp']):.4f}"
        wcrc_far_pl = f"{float(r['full_wcrc_far_pooled_fdp']):.4f}"
        far_abs = f"{float(r['full_wcrc_far_abstention']) * 100.0:.1f}\\%"
        k_gate = str(int(r["k_gate"]))
        ca10_all_p = f"{float(r['cawcrc_all_a10_p_bet']):.4f}"
        ca20_far_p = f"{float(r['cawcrc_far_a20_p_bet']):.4f}"
        row_end = "\\\\\\midrule" if idx == 3 else "\\\\"
        tex_lines.append(
            f"\\texttt{{{short_mod}}} & \\texttt{{{c_lbl}}} {splits_str} & {jacc_str} & {wcrc_all_cond} & "
            f"{wcrc_far_cond} / {wcrc_far_pl} & {far_abs} & {k_gate} & {ca10_all_p} & {ca20_far_p}{row_end}"
        )

    tex = tex_path.read_text(encoding="utf-8")
    begin_tok = "% BEGIN AUTO-GENERATED TABLE S4"
    end_tok = "% END AUTO-GENERATED TABLE S4"
    b_idx = tex.find(begin_tok)
    e_idx = tex.find(end_tok)
    if b_idx < 0 or e_idx < 0 or e_idx <= b_idx:
        raise RuntimeError("Missing AUTO-GENERATED TABLE S4 markers in supplementary_wellsafe_v6_0.tex")
    new_block = begin_tok + "\n" + "\n".join(tex_lines) + "\n"
    updated = tex[:b_idx] + new_block + tex[e_idx:]
    tex_path.write_text(updated, encoding="utf-8")
    print(f"[PASS] Synced Table S4 (8 rows) -> {tex_path}", flush=True)
    return tex_path


def render_scnet_tables_and_figures(
    native_recs: list[dict[str, Any]],
    scnet_json: Path,
    v5_ledger_csv: Path,
    tables_dir: Path,
    fig_dir: Path,
    preview_dir: Path | None = None,
) -> None:
    """Export SCNet V6 tables and render Fig. 6 (fig5_wellsafe_v6_native_state_and_cawcrc) + ED Fig. 3."""
    sc = json.loads(scnet_json.read_text(encoding="utf-8"))
    part_a = sc["part_a_cawcrc_vs_wcrc_5panels"]
    ms_sum = sc["part_b_multisplit_summary"]

    # 1. table_v6_cawcrc_vs_wcrc_5panels.csv
    t_ca_path = tables_dir / "table_v6_cawcrc_vs_wcrc_5panels.csv"
    with t_ca_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "panel_id", "model_key", "raw_pooled_pearson", "silent_viol_raw", "silent_viol_a1",
            "raw_topk_pooled_fdp", "full_wcrc_mean_fdp", "full_wcrc_cond_active_fdp",
            "full_wcrc_pooled_fdp", "full_wcrc_abstention", "full_wcrc_n_active",
            "cawcrc_a10_certified", "cawcrc_a10_p_bet", "cawcrc_a10_cond_active_fdp",
            "cawcrc_a10_pooled_fdp", "cawcrc_a10_abstention", "cawcrc_a10_total_tp", "cawcrc_a10_gate_auc",
            "cawcrc_a20_certified", "cawcrc_a20_p_bet", "cawcrc_a20_cond_active_fdp",
            "cawcrc_a20_pooled_fdp", "cawcrc_a20_abstention", "cawcrc_a20_total_tp",
        ])
        for p_name, mdict in part_a.items():
            for m_key, r in mdict.items():
                c10 = r["ca_wcrc_far"]
                c20 = r["ca_wcrc_far_a20"]
                w.writerow([
                    p_name, m_key, f"{r['raw_pooled_pearson']:.6f}", r["silent_viol_raw"], r["silent_viol_a1"],
                    f"{r['raw_topk_pooled_fdp']:.6f}", f"{r['full_wcrc_mean_fdp']:.6f}",
                    f"{r['full_wcrc_cond_active_fdp']:.6f}", f"{r['full_wcrc_pooled_fdp']:.6f}",
                    f"{r['full_wcrc_abstention']:.6f}", r["full_wcrc_n_active"],
                    int(c10["certified_active"]), f"{c10['selected_p_bet']:.4e}", f"{c10['cond_active_fdp']:.6f}",
                    f"{c10['pooled_fdp']:.6f}", f"{c10['abstention_rate']:.6f}", c10["total_true_positives"],
                    f"{c10['gate_tune_auc']:.6f}",
                    int(c20["certified_active"]), f"{c20['selected_p_bet']:.4e}", f"{c20['cond_active_fdp']:.6f}",
                    f"{c20['pooled_fdp']:.6f}", f"{c20['abstention_rate']:.6f}", c20["total_true_positives"],
                ])

    # 2. table_v6_multisplit_robustness.csv
    t_ms_path = tables_dir / "table_v6_multisplit_robustness.csv"
    with t_ms_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "panel_id", "model_key", "n_splits",
            "raw_pooled_pearson_mean", "raw_pooled_pearson_sd",
            "silent_viol_raw_mean", "silent_viol_raw_sd", "silent_viol_a1_max",
            "wcrc_pooled_fdp_mean", "wcrc_pooled_fdp_sd",
            "ca_wcrc_a10_n_certified", "ca_wcrc_a10_certified_pooled_fdp_mean",
            "ca_wcrc_a20_n_certified", "ca_wcrc_a20_certified_pooled_fdp_mean",
        ])
        for p_name, mdict in ms_sum.items():
            for m_key, s in mdict.items():
                w.writerow([
                    p_name, m_key, s["n_splits"],
                    f"{s['raw_pooled_pearson']['mean']:.6f}", f"{s['raw_pooled_pearson']['sd']:.6f}",
                    f"{s['silent_viol_raw']['mean']:.2f}", f"{s['silent_viol_raw']['sd']:.2f}", s["silent_viol_a1_max"],
                    f"{s['wcrc_pooled_fdp']['mean']:.6f}", f"{s['wcrc_pooled_fdp']['sd']:.6f}",
                    s["ca_wcrc_n_certified"], f"{s['ca_wcrc_certified_pooled_fdp_mean']:.6f}",
                    s.get("ca_wcrc_a20_n_certified", 0), f"{s.get('ca_wcrc_a20_certified_pooled_fdp_mean', 0.0):.6f}",
                ])

    # 3. table_v6_compute_ledger.csv (append aborted 130456825, timed-out 130459880, and 3 completed V6 split jobs honestly)
    ledger_rows = list(csv.DictReader(v5_ledger_csv.open(encoding="utf-8")))
    cum = float(ledger_rows[-1]["cumulative_stage2_gpuh"])
    aborted_wall = 359.0
    aborted_gpuh = round(aborted_wall / 3600.0, 6)
    cum = round(cum + aborted_gpuh, 6)
    ledger_rows.append({
        "stage": "stage2_v6_cawcrc_ms_aborted_r1",
        "source_file": "scnet_job_130456825_failed",
        "slurm_job_id": "130456825",
        "device": "scnet_dcu_kshdtest01",
        "wall_seconds": f"{aborted_wall:.3f}",
        "gpu_hours_used": f"{aborted_gpuh:.6f}",
        "cumulative_stage2_gpuh": f"{cum:.6f}",
        "budget_cap_50_gpuh": "50.0",
        "local_large_cache_bytes": "0",
        "n_models": "0",
        "models": "aborted_typeerror_prior_to_r2",
    })
    timeout_wall = 7228.0
    timeout_gpuh = round(timeout_wall / 3600.0, 6)
    cum = round(cum + timeout_gpuh, 6)
    ledger_rows.append({
        "stage": "stage2_v6_cawcrc_ms_timeout_r2",
        "source_file": "scnet_job_130459880_walltime",
        "slurm_job_id": "130459880",
        "device": "scnet_dcu_kshdtest01",
        "wall_seconds": f"{timeout_wall:.3f}",
        "gpu_hours_used": f"{timeout_gpuh:.6f}",
        "cumulative_stage2_gpuh": f"{cum:.6f}",
        "budget_cap_50_gpuh": "50.0",
        "local_large_cache_bytes": "0",
        "n_models": "0",
        "models": "partial_123of140_hit_2h_walltime",
    })
    slurm_map = {"3501": "130500083", "3502": "130500104", "3503": "130500121"}
    split_jobs = sc.get("split_jobs", {})
    for sp_key in ("3501", "3502", "3503"):
        sj = split_jobs[sp_key]
        sp_wall = float(sj["wall_seconds"])
        sp_gpuh = float(sj["gpu_hours_used"])
        cum = round(cum + sp_gpuh, 6)
        n_mod = "11" if sp_key == "3501" else "9"
        mod_desc = "PartA_10_models_plus_MeanDelta_split_3501" if sp_key == "3501" else f"PartB_9_models_split_{sp_key}"
        ledger_rows.append({
            "stage": f"stage2_v6_parallel_split_{sp_key}",
            "source_file": "stage2_v6_cawcrc_and_multisplit.json",
            "slurm_job_id": slurm_map[sp_key],
            "device": f"scnet_dcu_{sj['device']}",
            "wall_seconds": f"{sp_wall:.3f}",
            "gpu_hours_used": f"{sp_gpuh:.6f}",
            "cumulative_stage2_gpuh": f"{cum:.6f}",
            "budget_cap_50_gpuh": "50.0",
            "local_large_cache_bytes": "0",
            "n_models": n_mod,
            "models": mod_desc,
        })
    t_led_path = tables_dir / "table_v6_compute_ledger.csv"
    with t_led_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ledger_rows[0].keys()))
        w.writeheader()
        w.writerows(ledger_rows)
    print(f"[PASS] Wrote V6 CSV tables -> {tables_dir} (cum={cum:.6f} GPUh)", flush=True)

    # 4. Figure 6 / V6 Fig. 5 (outputs/figures/fig5_wellsafe_v6_native_state_and_cawcrc.{pdf,svg})
    fig5, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.11, wspace=0.24, hspace=0.38)
    fig5.suptitle(
        "Official Native Single-Cell State Audit (11,518 Zero-Shot Evaluations) & Theorem 1D CA-WCRC Analysis",
        fontsize=10.5,
        fontweight="bold",
        color=C_DARK,
        y=0.97,
    )

    # Panel (a): Native State vs Mean-Delta per-target Pearson r across 4 cell lines
    ax_a = axes[0, 0]
    cells = ["k562", "rpe1", "hepg2", "jurkat"]
    cell_lbl = ["K562\n(n=1,383)", "RPE1\n(n=1,499)", "HepG2\n(n=1,340)", "Jurkat\n(n=1,537)"]
    se_recs = {r["cell_line"]: r for r in native_recs if "ST-SE" in r["model_label"]}
    hvg_recs = {r["cell_line"]: r for r in native_recs if "ST-HVG" in r["model_label"]}
    x = np.arange(len(cells))
    bw = 0.25
    md_vals = [se_recs[c]["meandelta_mean_target_pearson"] for c in cells]
    se_vals = [se_recs[c]["native_st_mean_target_pearson"] for c in cells]
    hvg_vals = [hvg_recs[c]["native_st_mean_target_pearson"] for c in cells]
    se_err = [[se_recs[c]["native_st_mean_target_pearson"] - se_recs[c]["native_st_mean_target_pearson_ci95"][0] for c in cells],
              [se_recs[c]["native_st_mean_target_pearson_ci95"][1] - se_recs[c]["native_st_mean_target_pearson"] for c in cells]]
    hvg_err = [[hvg_recs[c]["native_st_mean_target_pearson"] - hvg_recs[c]["native_st_mean_target_pearson_ci95"][0] for c in cells],
               [hvg_recs[c]["native_st_mean_target_pearson_ci95"][1] - hvg_recs[c]["native_st_mean_target_pearson"] for c in cells]]
    ax_a.bar(x - bw, md_vals, width=bw, color=C_MUTED, label="Mean-Delta (fit-only)")
    ax_a.bar(x, se_vals, width=bw, yerr=se_err, capsize=2.5, color=C_BLUE, label="Arc ST-SE (Official SC)")
    ax_a.bar(x + bw, hvg_vals, width=bw, yerr=hvg_err, capsize=2.5, color=C_VERM, label="Arc ST-HVG (Official SC)")
    for i, c in enumerate(cells):
        q_se = se_recs[c]["wilcoxon_q_bh_vs_md"]
        tag = f"q={q_se:.1e}" if se_vals[i] > md_vals[i] else f"MD+{md_vals[i]-se_vals[i]:.2f}"
        ax_a.text(i, max(se_vals[i], md_vals[i]) + 0.048, tag, ha="center", va="bottom", fontsize=6.8, color=C_DARK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cell_lbl)
    ax_a.set_ylim(0, 0.59)
    ax_a.set_ylabel("Per-target Pearson r (95% bootstrap CI)")
    ax_a.set_title("a   Official Native SC State vs. Mean-Delta (4 human lines)", loc="left", fontweight="bold")
    ax_a.legend(loc="upper left", frameon=False, fontsize=7.0)
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel (b): Raw DE vs Full_WCRC Pooled FDP & Prop 1D Abstention on Native State
    ax_b = axes[0, 1]
    nat_se = [se_recs[c]["native_de_pooled_fdp"] for c in cells]
    nat_hvg = [hvg_recs[c]["native_de_pooled_fdp"] for c in cells]
    wc_se = [se_recs[c]["full_wcrc_all"]["pooled_fdp"] for c in cells]
    wc_hvg = [hvg_recs[c]["full_wcrc_all"]["pooled_fdp"] for c in cells]
    w2 = 0.20
    ax_b.axhline(0.10, color=C_GREEN, ls="--", lw=1.2, label=r"Target $\alpha = 0.10$")
    ax_b.bar(x - 1.5 * w2, nat_se, width=w2, color=C_SKY, label="ST-SE Native DE (fdr<0.05)")
    ax_b.bar(x - 0.5 * w2, wc_se, width=w2, color=C_BLUE, label="ST-SE Full_WCRC (abs 64–74%)")
    ax_b.bar(x + 0.5 * w2, nat_hvg, width=w2, color=C_ORANGE, label="ST-HVG Native DE (fdr<0.05)")
    ax_b.bar(x + 1.5 * w2, wc_hvg, width=w2, color=C_VERM, label="ST-HVG Full_WCRC (abs 73–80%)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["K562", "RPE1", "HepG2", "Jurkat"])
    ax_b.set_ylim(0, 0.92)
    ax_b.set_ylabel("Pooled False Discovery Proportion (All Test)")
    ax_b.set_title("b   Native State FDP Leakage Under Standard Calibration", loc="left", fontweight="bold")
    ax_b.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.6)
    ax_b.spines[["top", "right"]].set_visible(False)

    # Panel (c): SCNet Replogle K->R: Full_WCRC vs CA-WCRC (alpha=0.20 certified TP & honest abstention)
    ax_c = axes[1, 0]
    rep_kr = part_a["replogle_K562_to_RPE1"]
    m_order = [
        "linear_pca_hvg", "linear_scgpt", "linear_se600m",
        "rbf_kernel_pca_hvg", "rbf_kernel_scgpt", "rbf_kernel_se600m",
        "residual_mlp_scgpt", "residual_mlp_se600m", "cpa_esm2", "state_pseudobulk",
    ]
    xm = np.arange(len(m_order))
    wc_cond = [rep_kr[m]["full_wcrc_cond_active_fdp"] for m in m_order]
    ax_c.axhline(0.10, color=C_BLUE, ls="--", lw=1.0, label=r"Strict $\alpha=0.10$ (honest 0/10 abst.)")
    ax_c.axhline(0.20, color=C_GREEN, ls=":", lw=1.2, label=r"Discovery target $\alpha=0.20$")
    ax_c.scatter(xm, wc_cond, marker="s", s=44, color=C_ORANGE, zorder=4, label=r"Full_WCRC CondActive FDP ($\alpha=0.10$)")
    for idx_m, m in enumerate(m_order):
        c20 = rep_kr[m]["ca_wcrc_far_a20"]
        if c20["certified_active"]:
            val = c20["cond_active_fdp"]
            ax_c.scatter(idx_m, val, marker="^", s=62, color=C_GREEN, edgecolors=C_DARK, linewidths=0.5, zorder=5)
            tp_k = c20["total_true_positives"] / 1000.0
            # Place TP label cleanly away from the horizontal dashed lines and square markers
            top_pt = max(val, wc_cond[idx_m])
            ax_c.text(idx_m, top_pt + 0.011, f"{tp_k:.1f}k TP", ha="center", va="bottom", fontsize=6.3, color="#065F46", fontweight="bold")
        else:
            ax_c.scatter(idx_m, 0.0, marker="v", s=42, facecolors="none", edgecolors=C_MUTED, linewidths=1.1, zorder=4)
            ax_c.text(idx_m, 0.014, "Abst", ha="center", va="bottom", fontsize=6.2, color=C_MUTED)
    ax_c.scatter([], [], marker="^", s=54, color=C_GREEN, edgecolors=C_DARK, linewidths=0.5, label=r"CA-WCRC certified ($\alpha=0.20$, 6/10)")
    ax_c.scatter([], [], marker="v", s=42, facecolors="none", edgecolors=C_MUTED, linewidths=1.1, label="CA-WCRC honest abstention (4/10)")
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels([SHORT_MODEL[m] for m in m_order], rotation=34, ha="right", fontsize=7.0)
    ax_c.set_ylim(-0.025, 0.275)
    ax_c.set_ylabel("Conditional Active-Call FDP (Replogle K->R)")
    ax_c.set_title("c   Theorem 1D CA-WCRC Certifications & True Discoveries", loc="left", fontweight="bold")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.4)
    ax_c.spines[["top", "right"]].set_visible(False)

    # Panel (d): Five-Panel Prop 1D Leakage Guard: Full_WCRC vs CA-WCRC
    ax_d = axes[1, 1]
    panels_list = list(part_a.keys())
    xp = np.arange(len(panels_list))
    wc_leak = []
    ca_leak = []
    ca_badge = []
    for p in panels_list:
        act_wc = [part_a[p][m]["full_wcrc_pooled_fdp"] for m in m_order if part_a[p][m]["full_wcrc_abstention"] < 0.9999]
        wc_leak.append(float(np.mean(act_wc)) if act_wc else 0.0)
        act_ca20 = [part_a[p][m]["ca_wcrc_far_a20"]["pooled_fdp"] for m in m_order if part_a[p][m]["ca_wcrc_far_a20"]["certified_active"]]
        ca_leak.append(float(np.mean(act_ca20)) if act_ca20 else 0.0)
        ca_badge.append(f"{len(act_ca20)}/10" if act_ca20 else "0/10\nabst.")
    ax_d.axhline(0.20, color=C_GREEN, ls=":", lw=1.2, label=r"CA-WCRC target $\alpha=0.20$")
    ax_d.bar(xp - 0.20, wc_leak, width=0.35, color=C_VERM, label="Full_WCRC active-caller Pooled FDP")
    ax_d.bar(xp + 0.20, ca_leak, width=0.35, color=C_BLUE, label="CA-WCRC certified Pooled FDP")
    for i in range(len(panels_list)):
        if 0.12 <= wc_leak[i] <= 0.19:
            ax_d.text(i - 0.20, wc_leak[i] * 0.5, f"{wc_leak[i]:.2f}", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
        else:
            ax_d.text(i - 0.20, wc_leak[i] + 0.022, f"{wc_leak[i]:.2f}", ha="center", va="bottom", fontsize=6.7, color=C_DARK)
        ax_d.text(i + 0.20, ca_leak[i] + 0.018, ca_badge[i], ha="center", va="bottom", fontsize=6.2, color=C_BLUE if ca_leak[i] > 0 else C_MUTED, fontweight="bold" if ca_leak[i] > 0 else "normal")
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([SHORT_PANEL[p] for p in panels_list])
    ax_d.set_ylim(0, 1.24)
    ax_d.set_ylabel("Mean Active-Caller Pooled FDP (Far-Shift)")
    ax_d.set_title("d   Zero-Dilution Safeguard Rejects Prop. 1D False Discovery", loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", fontsize=6.7)
    ax_d.spines[["top", "right"]].set_visible(False)

    for ext in ("pdf", "svg"):
        fig5.savefig(fig_dir / f"fig5_wellsafe_v6_native_state_and_cawcrc.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig5.savefig(preview_dir / "fig5_v6_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig5)

    # 5. Extended Data Fig. 3 (ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.{pdf,svg})
    ed3, (axe1, axe2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.22, wspace=0.26)
    ed3.suptitle(
        "Extended Data Fig. 3 | Three-Split Cluster-Disjoint Robustness (Seeds 3501–3503) & PrPl-Kelly Finite-Sample Verification",
        fontsize=10.2,
        fontweight="bold",
        color=C_DARK,
        y=0.96,
    )

    rep_panels = ["replogle_K562_to_RPE1", "replogle_RPE1_to_K562", "xatlas_HCT116_to_HEK293T", "arc_vcc_h1_val"]
    ms_models = ["mean_delta", "linear_se600m", "rbf_kernel_se600m", "residual_mlp_se600m", "cpa_esm2", "state_pseudobulk"]
    m_cols = {
        "mean_delta": C_MUTED,
        "linear_se600m": C_SKY,
        "rbf_kernel_se600m": C_BLUE,
        "residual_mlp_se600m": C_ORANGE,
        "cpa_esm2": C_GREEN,
        "state_pseudobulk": C_VERM,
    }
    x1 = np.arange(len(rep_panels))
    bw3 = 0.13
    for idx_m, m in enumerate(ms_models):
        means = [ms_sum[p][m]["raw_pooled_pearson"]["mean"] for p in rep_panels]
        sds = [ms_sum[p][m]["raw_pooled_pearson"]["sd"] for p in rep_panels]
        axe1.bar(x1 + (idx_m - 2.5) * bw3, means, width=bw3, yerr=sds, capsize=2, color=m_cols[m], label=SHORT_MODEL[m], edgecolor="white", lw=0.5)
    axe1.set_xticks(x1)
    axe1.set_xticklabels([SHORT_PANEL[p] for p in rep_panels])
    axe1.set_ylim(0, 0.88)
    axe1.set_ylabel("Raw pooled Pearson r (mean +/- SD, 3 cluster splits)")
    axe1.set_title("a   3-split cluster-disjoint stability (0 A1 violations all splits)", loc="left", fontweight="bold")
    axe1.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.7)
    axe1.spines[["top", "right"]].set_visible(False)

    # Panel (b): Deterministic Monte Carlo PrPl-Kelly power vs Null FWER curve across n_cal_active
    rng = np.random.default_rng(3501)
    ns = [20, 30, 50, 80, 120]
    alt_pow, null_fwer = [], []
    alpha_mc = 0.20
    mu_alt, sd_alt = 0.086, 0.11
    a_b = max(0.2, mu_alt * (mu_alt * (1 - mu_alt) / (sd_alt**2) - 1))
    b_b = max(0.5, (1 - mu_alt) * (mu_alt * (1 - mu_alt) / (sd_alt**2) - 1))
    for n_act in ns:
        c_alt, c_null = 0, 0
        n_trials = 250
        for _ in range(n_trials):
            zt = rng.beta(a_b, b_b, size=n_act) - alpha_mc
            zc = rng.beta(a_b, b_b, size=n_act) - alpha_mc
            lk, _ = predictable_kelly_log_wealth(zc, zt, m_max=1.0, alpha=alpha_mc, c_max=0.85, var_floor=0.005)
            if float(np.exp(-lk)) <= 0.05:
                c_alt += 1
            z0t = rng.beta(1.5, 6.0, size=n_act) - alpha_mc
            z0c = rng.beta(1.5, 6.0, size=n_act) - alpha_mc
            lk0, _ = predictable_kelly_log_wealth(z0c, z0t, m_max=1.0, alpha=alpha_mc, c_max=0.85, var_floor=0.005)
            if float(np.exp(-lk0)) <= 0.05:
                c_null += 1
        alt_pow.append(c_alt / n_trials)
        null_fwer.append(c_null / n_trials)

    axe2.axhline(0.05, color=C_VERM, ls="--", lw=1.2, label=r"FWER bound $\delta = 0.05$")
    axe2.plot(ns, alt_pow, marker="o", lw=2.0, color=C_BLUE, label=r"$H_1$ Power ($\mu_{\mathrm{act}}=0.086 < \alpha=0.20$)")
    axe2.plot(ns, null_fwer, marker="s", lw=2.0, color=C_GREEN, label=r"$H_0$ Empirical FWER ($\mu_{\mathrm{act}}=\alpha=0.20$)")
    axe2.set_ylim(-0.04, 1.06)
    axe2.set_xlabel(r"Active perturbations in calibration set ($n_{\mathrm{cal,act}}$)")
    axe2.set_ylabel("Rejection probability at level delta = 0.05")
    axe2.set_title("b   Theorem 1D PrPl-Kelly finite-sample FWER & active power", loc="left", fontweight="bold")
    axe2.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.0)
    axe2.spines[["top", "right"]].set_visible(False)

    for ext in ("pdf", "svg"):
        ed3.savefig(fig_dir / f"ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        ed3.savefig(preview_dir / "ed_fig3_v6_preview.png", dpi=200, bbox_inches="tight")
    plt.close(ed3)
    print(f"[PASS] Rendered V6 Figure 5 & ED Fig 3 -> {fig_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("pre_scnet", "full", "sync_table_s4"), required=True)
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "sync_table_s4":
        sync_supplementary_table_s4(REPO_ROOT)
        return 0

    fig_dir = REPO_ROOT / "outputs/figures"
    tables_dir = REPO_ROOT / "manuscripts/v6_nature_tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    render_fig0_v6_overview(fig_dir, preview_dir=args.preview_dir)
    native_recs = write_native_state_csv(
        REPO_ROOT / "outputs/stage2/stage2_v6_official_native_state_audit.json",
        tables_dir,
    )
    if args.mode == "full":
        render_scnet_tables_and_figures(
            native_recs,
            REPO_ROOT / "outputs/stage2/stage2_v6_cawcrc_and_multisplit.json",
            REPO_ROOT / "manuscripts/v5_nature_tables/table_v5_compute_ledger.csv",
            tables_dir,
            fig_dir,
            preview_dir=args.preview_dir,
        )
    sync_supplementary_table_s4(REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
