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


def _fmt_opt(val: float | None, fmt: str = ".6f") -> str:
    return "NA" if val is None else format(float(val), fmt)


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * float(np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n))
    return max(0.0, center - half), min(1.0, center + half)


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
    ax.text(0.0, 0.98, "a   Theorem 1A & Dual-Regime Scope: Pseudobulk (14) + Native SC (2,914 test / 11,518 total)", fontsize=8.4, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.50, 0.45, 0.38,
        "Co-Cultured Wells Segregated",
        "Tahoe-100M shared well u_w (Thm 1A):\n"
        "• Conditional RE mechanism:\n"
        "  rho(Y_{-c,w}, Y_{c,w}) > C_oracle\n"
        "• Quarantined strictly to Stage 0/S4",
        fc=C_BG_AMBER, ec=C_ORANGE, title_color="#9A3412",
    )
    _draw_box(
        ax, 0.53, 0.50, 0.45, 0.38,
        "Single-Line Atlases + Native SC",
        "14 PB models (5 panels; Arc holdout)\n"
        "+ Official Arc State ST-SE & ST-HVG:\n"
        "• 4 human lines (K562, RPE1, HepG2, Jurkat)\n"
        "• 2,914 blind test (11,518 total) SC evals",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.02, 0.06, 0.96, 0.33,
        "4-Way Cluster-Disjoint Protocol (fit / tune / cal / test; Arc uses official holdout)",
        "• fit: Train predictors | tune: HPs, Top-K, OOF density ratio, Stage 1 Gate & Kelly priors\n"
        "• cal: Single-use finite-sample WCRC / CA-WCRC | test: Blind evaluation (B=1,000 CIs & Wilcoxon BH-q)",
        fc="#F1F5F9", ec=C_BORDER,
    )
    _arrow(ax, 0.47, 0.69, 0.525, 0.69, color=C_ORANGE)
    _arrow(ax, 0.75, 0.49, 0.75, 0.40, color=C_BLUE)

    # Panel b: Official Native Single-Cell State Audit Findings
    ax = axes[0, 1]
    ax.text(0.0, 0.98, "b   Official Native Single-Cell State Audit (No Target-Line Fine-Tuning)", fontsize=8.6, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.50, 0.46, 0.38,
        "ST-SE-Replogle (SE-600M + SC)",
        "• Beats Mean-Delta on 3/4 cell lines:\n"
        "  K562, HepG2, Jurkat (q <= 4.3e-3)\n"
        "• Trails RPE1 (0.3767 vs 0.4610, q=3.4e-5)\n"
        "• Native DE Pooled FDP: 35.7% – 55.4%",
        fc=C_BG_BLUE, ec=C_BLUE, title_color=C_BLUE,
    )
    _draw_box(
        ax, 0.52, 0.50, 0.46, 0.38,
        "ST-HVG-Replogle (HVG Checkpoint)",
        "• Lower point est. on 4/4 lines vs MD;\n"
        "  significant on 3/4 (K562 NS, q=0.312)\n"
        "• Observational bundle comparison\n"
        "• Native DE Pooled FDP: 61.6% – 72.8%",
        fc=C_BG_RED, ec=C_VERM, title_color="#991B1B",
    )
    _draw_box(
        ax, 0.02, 0.06, 0.96, 0.33,
        "Descriptive Findings Across Pseudobulk & Official Native Single-Cell Checkpoints",
        "1. Native counts ReLU in ST-SE/ST-HVG yields 0 negative predictions (consistent with Thm 1B support).\n"
        "2. Flagship ST-SE leaks 35.7%–55.4% raw DE FDP and 17.4%–35.3% Full_WCRC Pooled FDP (alpha=0.10).",
        fc=C_BG_GREEN, ec=C_GREEN, title_color="#065F46",
    )
    _arrow(ax, 0.25, 0.49, 0.25, 0.40, color=C_BLUE)
    _arrow(ax, 0.75, 0.49, 0.75, 0.40, color=C_VERM)

    # Panel c: Theorem 1B Physical Support Projection
    ax = axes[1, 0]
    ax.text(0.0, 0.98, "c   Theorem 1B (A1): Convex non-negative support projection", fontsize=8.8, fontweight="bold", color=C_DARK, va="top")
    _draw_box(
        ax, 0.02, 0.48, 0.45, 0.40,
        "Additive Residual Violations",
        "Silent genes (b_tgt <= 0.05) pushed\n"
        "negative (b_tgt + delta < 0) on 3 panels:\n"
        "• GEARS: 2,575,982 | State-PB: 967,627\n"
        "• ST-SE / ST-HVG (counts): 0",
        fc=C_BG_RED, ec=C_VERM, title_color="#991B1B",
    )
    _draw_box(
        ax, 0.52, 0.48, 0.46, 0.40,
        "Zero-Param Projection (A1)",
        "P(z) = max(-b_tgt, z)\n"
        "• Deterministic 0 violations post-A1\n"
        "• L2^2 contraction when truth >= -b_tgt\n"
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
        ax, 0.51, 0.52, 0.47, 0.36,
        "Theorem 1D: CA-WCRC (PrPl-Kelly)",
        "1. Stage 1 Gate pi(X) → E_tau (AUC 0.79–0.91)\n"
        "2. Zero-dilution Z_i: abstained = 1 - lam*0 = 1\n"
        "3. Fixed-Seq. PrPl-Kelly E-process on cal\n"
        "4. Exact FWER<=delta (iid); approx. (OOF weights)",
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
            "model_label", "repo", "hf_revision", "cell_line", "n_targets", "n_genes",
            "n_fit", "n_tune", "n_cal", "n_test",
            "pred_de_csv_sha256", "real_de_csv_sha256",
            "st_pooled_pearson", "md_pooled_pearson",
            "st_mean_target_pearson", "st_r_tgt_ci95_lo", "st_r_tgt_ci95_hi",
            "md_mean_target_pearson", "paired_delta_r_tgt", "wilcoxon_p_vs_md", "wilcoxon_q_bh_vs_md",
            "native_de_jaccard", "native_de_pooled_fdp", "native_de_mean_fdp",
            "full_wcrc_all_a10_n_active", "full_wcrc_all_cond_fdp", "full_wcrc_all_pooled_fdp", "full_wcrc_all_abstention",
            "full_wcrc_all_a20_n_active", "full_wcrc_all_a20_cond_fdp", "full_wcrc_all_a20_pooled_fdp", "full_wcrc_all_a20_abstention",
            "full_wcrc_far_cond_fdp", "full_wcrc_far_pooled_fdp", "full_wcrc_far_abstention",
            "gate_tune_auc", "k_gate",
            "cawcrc_all_a10_cert", "cawcrc_all_a10_p_bet", "cawcrc_all_a10_cond_fdp", "cawcrc_all_a10_pooled_fdp", "cawcrc_all_a10_abs",
            "cawcrc_all_a20_cert", "cawcrc_all_a20_p_bet", "cawcrc_all_a20_cond_fdp", "cawcrc_all_a20_pooled_fdp", "cawcrc_all_a20_abs",
            "cawcrc_far_a10_cert", "cawcrc_far_a10_p_bet",
            "cawcrc_far_a20_cert", "cawcrc_far_a20_p_bet",
            "neg_target_mean_test", "neg_target_mean_all", "neg_target_mean_silent",
        ])
        for r in recs:
            w_all = r["full_wcrc_all"]
            w_all20 = r.get("full_wcrc_all_a20", {})
            w_far = r["full_wcrc_far"]
            c10 = r["ca_wcrc_all"]
            c20 = r["ca_wcrc_all_a20"]
            f10 = r["ca_wcrc_far"]
            f20 = r["ca_wcrc_far_a20"]
            sp = r["splits"]
            ps = r["physical_support"]
            shas = r.get("input_csv_sha256", {})
            w.writerow([
                r["model_label"], r["repo"], r.get("hf_revision", ""), r["cell_line"], r["n_targets"], r["n_genes"],
                sp["fit"], sp["tune"], sp["cal"], sp["test"],
                shas.get("pred_de_csv", ""), shas.get("real_de_csv", ""),
                f"{r['native_st_pooled_pearson']:.6f}", f"{r['meandelta_pooled_pearson']:.6f}",
                f"{r['native_st_mean_target_pearson']:.6f}",
                f"{r['native_st_mean_target_pearson_ci95'][0]:.6f}",
                f"{r['native_st_mean_target_pearson_ci95'][1]:.6f}",
                f"{r['meandelta_mean_target_pearson']:.6f}",
                f"{r['paired_delta_pearson_vs_md']:.6f}",
                f"{r['wilcoxon_p_vs_md']:.4e}",
                f"{r['wilcoxon_q_bh_vs_md']:.4e}",
                f"{r['native_de_jaccard']:.6f}",
                _fmt_opt(r.get("native_de_pooled_fdp")),
                f"{r['native_de_mean_fdp']:.6f}",
                w_all.get("n_active_test", 0), _fmt_opt(w_all.get("cond_active_fdp")), _fmt_opt(w_all.get("pooled_fdp")), f"{w_all['abstention_rate']:.6f}",
                w_all20.get("n_active_test", 0), _fmt_opt(w_all20.get("cond_active_fdp")), _fmt_opt(w_all20.get("pooled_fdp")), _fmt_opt(w_all20.get("abstention_rate")),
                _fmt_opt(w_far.get("cond_active_fdp")), _fmt_opt(w_far.get("pooled_fdp")), f"{w_far['abstention_rate']:.6f}",
                f"{c10['gate_tune_auc']:.6f}", c10["k_gate"],
                int(c10["certified_active"]), f"{c10['selected_p_bet']:.4e}", _fmt_opt(c10.get("cond_active_fdp")), _fmt_opt(c10.get("pooled_fdp")), f"{c10['abstention_rate']:.6f}",
                int(c20["certified_active"]), f"{c20['selected_p_bet']:.4e}", _fmt_opt(c20.get("cond_active_fdp")), _fmt_opt(c20.get("pooled_fdp")), f"{c20['abstention_rate']:.6f}",
                int(f10["certified_active"]), f"{f10['selected_p_bet']:.4e}",
                int(f20["certified_active"]), f"{f20['selected_p_bet']:.4e}",
                ps.get("neg_target_mean_test", ps["neg_target_mean_all"]), ps["neg_target_mean_all"], ps["neg_target_mean_silent"],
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
            "raw_topk_pooled_fdp",
            "full_wcrc_a10_mean_fdp", "full_wcrc_a10_cond_active_fdp", "full_wcrc_a10_pooled_fdp",
            "full_wcrc_a10_abstention", "full_wcrc_a10_n_active", "full_wcrc_a10_total_tp",
            "full_wcrc_a20_mean_fdp", "full_wcrc_a20_cond_active_fdp", "full_wcrc_a20_pooled_fdp",
            "full_wcrc_a20_abstention", "full_wcrc_a20_n_active", "full_wcrc_a20_total_tp",
            "cawcrc_a10_certified", "cawcrc_a10_p_bet", "cawcrc_a10_n_cal_active",
            "cawcrc_a10_fst_steps_tested", "cawcrc_a10_fst_steps_certified",
            "cawcrc_a10_mean_fdp", "cawcrc_a10_cond_active_fdp", "cawcrc_a10_pooled_fdp",
            "cawcrc_a10_abstention", "cawcrc_a10_n_active", "cawcrc_a10_total_tp", "cawcrc_a10_gate_auc",
            "cawcrc_a20_certified", "cawcrc_a20_p_bet", "cawcrc_a20_n_cal_active",
            "cawcrc_a20_fst_steps_tested", "cawcrc_a20_fst_steps_certified",
            "cawcrc_a20_mean_fdp", "cawcrc_a20_cond_active_fdp", "cawcrc_a20_pooled_fdp",
            "cawcrc_a20_abstention", "cawcrc_a20_n_active", "cawcrc_a20_total_tp",
            "cawcrc_a20_total_fp", "cawcrc_a20_calls_median", "cawcrc_a20_calls_iqr",
        ])
        for p_name, mdict in part_a.items():
            for m_key, r in mdict.items():
                w10 = r.get("full_wcrc_a10", {})
                w20 = r.get("full_wcrc_a20", {})
                c10 = r["ca_wcrc_far"]
                c20 = r["ca_wcrc_far_a20"]
                iqr20 = c20.get("active_calls_iqr")
                iqr20_str = f"[{iqr20[0]:.1f},{iqr20[1]:.1f}]" if iqr20 is not None else "NA"
                w.writerow([
                    p_name, m_key, f"{r['raw_pooled_pearson']:.6f}", r["silent_viol_raw"], r["silent_viol_a1"],
                    f"{r['raw_topk_pooled_fdp']:.6f}",
                    f"{r['full_wcrc_mean_fdp']:.6f}", _fmt_opt(r.get("full_wcrc_cond_active_fdp")), _fmt_opt(r.get("full_wcrc_pooled_fdp")),
                    f"{r['full_wcrc_abstention']:.6f}", r["full_wcrc_n_active"], w10.get("total_true_positives", 0),
                    _fmt_opt(w20.get("mean_per_perturbation_fdp")), _fmt_opt(w20.get("cond_active_fdp")), _fmt_opt(w20.get("pooled_fdp")),
                    _fmt_opt(w20.get("abstention_rate")), w20.get("n_active", 0), w20.get("total_true_positives", 0),
                    int(c10["certified_active"]), f"{c10['selected_p_bet']:.4e}", c10.get("n_cal_active_at_selected", 0),
                    c10.get("fst_steps_tested", 0), c10.get("fst_steps_certified", 0),
                    f"{c10['mean_per_perturbation_fdp']:.6f}", _fmt_opt(c10.get("cond_active_fdp")), _fmt_opt(c10.get("pooled_fdp")),
                    f"{c10['abstention_rate']:.6f}", c10.get("n_active_test", 0), c10["total_true_positives"], f"{c10['gate_tune_auc']:.6f}",
                    int(c20["certified_active"]), f"{c20['selected_p_bet']:.4e}", c20.get("n_cal_active_at_selected", 0),
                    c20.get("fst_steps_tested", 0), c20.get("fst_steps_certified", 0),
                    f"{c20['mean_per_perturbation_fdp']:.6f}", _fmt_opt(c20.get("cond_active_fdp")), _fmt_opt(c20.get("pooled_fdp")),
                    f"{c20['abstention_rate']:.6f}", c20.get("n_active_test", 0), c20["total_true_positives"],
                    c20.get("total_false", 0), _fmt_opt(c20.get("active_calls_median"), ".1f"), iqr20_str,
                ])

    # 2. table_v6_multisplit_robustness.csv
    t_ms_path = tables_dir / "table_v6_multisplit_robustness.csv"
    with t_ms_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "panel_id", "model_key", "n_splits",
            "raw_pooled_pearson_mean", "raw_pooled_pearson_sd",
            "silent_viol_raw_mean", "silent_viol_raw_sd", "silent_viol_a1_max",
            "wcrc_a10_pooled_fdp_mean", "wcrc_a10_pooled_fdp_sd",
            "wcrc_a20_pooled_fdp_mean", "wcrc_a20_pooled_fdp_sd",
            "ca_wcrc_a10_n_certified", "ca_wcrc_a10_certified_pooled_fdp_mean",
            "ca_wcrc_a20_n_certified", "ca_wcrc_a20_certified_pooled_fdp_mean",
        ])
        for p_name, mdict in ms_sum.items():
            for m_key, s in mdict.items():
                w20s = s.get("wcrc_a20_pooled_fdp", {})
                w.writerow([
                    p_name, m_key, s["n_splits"],
                    f"{s['raw_pooled_pearson']['mean']:.6f}", f"{s['raw_pooled_pearson']['sd']:.6f}",
                    f"{s['silent_viol_raw']['mean']:.2f}", f"{s['silent_viol_raw']['sd']:.2f}", s["silent_viol_a1_max"],
                    _fmt_opt(s["wcrc_pooled_fdp"].get("mean")), _fmt_opt(s["wcrc_pooled_fdp"].get("sd")),
                    _fmt_opt(w20s.get("mean")), _fmt_opt(w20s.get("sd")),
                    s["ca_wcrc_n_certified"], _fmt_opt(s.get("ca_wcrc_certified_pooled_fdp_mean")),
                    s.get("ca_wcrc_a20_n_certified", 0), _fmt_opt(s.get("ca_wcrc_a20_certified_pooled_fdp_mean")),
                ])

    # 2b. table_v7_cawcrc_multisplit_matrix.csv (full model x panel x split decision matrix)
    from scipy.stats import beta as _beta_dist

    def _cp_lower(k: int, n: int, delta: float = 0.05) -> float:
        if n <= 0 or k <= 0:
            return 0.0
        if k >= n:
            return float(delta ** (1.0 / n))
        return float(_beta_dist.ppf(delta, float(k), float(n - k + 1)))

    cal_total_fallback = {
        "replogle_K562_to_RPE1": 502,
        "replogle_RPE1_to_K562": 448,
        "xatlas_HCT116_to_HEK293T": 634,
        "xatlas_HEK293T_to_HCT116": 635,
        "arc_vcc_h1_val": 31,
    }
    part_b_raw = sc.get("part_b_multisplit_raw", {})
    t_mat_path = tables_dir / "table_v7_cawcrc_multisplit_matrix.csv"
    with t_mat_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "split_seed", "panel_id", "model_key", "raw_pooled_pearson",
            "silent_viol_raw", "silent_viol_a1",
            "wcrc_a20_n_active", "wcrc_a20_cond_active_fdp", "wcrc_a20_pooled_fdp", "wcrc_a20_abstention",
            "ca20_certified", "ca20_p_bet", "ca20_n_cal_active", "ca20_n_cal_total",
            "ca20_p_a_hat", "ca20_p_a_lower_95",
            "ca20_global_bonf_50_certified", "ca20_global_bonf_150_certified",
            "ca20_fst_steps_tested", "ca20_fst_steps_certified",
            "ca20_n_active_test", "ca20_mean_fdp", "ca20_cond_active_fdp", "ca20_pooled_fdp",
            "ca20_abstention", "ca20_total_tp", "ca20_total_fp",
        ])
        for sp_seed in ("3501", "3502", "3503"):
            for p_name, mdict in part_b_raw.get(sp_seed, {}).items():
                for m_key, r in mdict.items():
                    w20 = r.get("full_wcrc_a20", {})
                    c20 = r["ca_wcrc_far_a20"]
                    n_cal_act = int(c20.get("n_cal_active_at_selected", 0))
                    n_cal_tot = int(c20.get("n_cal_total") or cal_total_fallback.get(p_name, 0))
                    p_a_hat = (n_cal_act / n_cal_tot) if n_cal_tot > 0 else 0.0
                    p_a_lo = _cp_lower(n_cal_act, n_cal_tot, 0.05)
                    p_bet_val = float(c20["selected_p_bet"])
                    bonf_50 = int(m_key != "mean_delta" and p_bet_val <= (0.05 / 50.0))
                    bonf_150 = int(m_key != "mean_delta" and p_bet_val <= (0.05 / 150.0))
                    w.writerow([
                        sp_seed, p_name, m_key, f"{r['raw_pooled_pearson']:.6f}",
                        r["silent_viol_raw"], r["silent_viol_a1"],
                        w20.get("n_active", 0), _fmt_opt(w20.get("cond_active_fdp")), _fmt_opt(w20.get("pooled_fdp")), _fmt_opt(w20.get("abstention_rate")),
                        int(c20["certified_active"]), f"{p_bet_val:.4e}", n_cal_act, n_cal_tot,
                        f"{p_a_hat:.4f}", f"{p_a_lo:.4f}",
                        bonf_50, bonf_150,
                        c20.get("fst_steps_tested", 0), c20.get("fst_steps_certified", 0),
                        c20.get("n_active_test", 0), f"{c20['mean_per_perturbation_fdp']:.6f}",
                        _fmt_opt(c20.get("cond_active_fdp")), _fmt_opt(c20.get("pooled_fdp")),
                        f"{c20['abstention_rate']:.6f}", c20["total_true_positives"], c20.get("total_false", 0),
                    ])

    # 2c. table_v7_split_and_usage_audit.csv (per-panel & per-cell-line counts + fold access)
    t_sp_path = tables_dir / "table_v7_split_and_usage_audit.csv"
    with t_sp_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "regime", "panel_or_line", "canonical_id", "split_strategy", "hash_formula",
            "n_fit", "n_tune", "n_cal", "n_test", "n_total",
            "mean_delta_reads", "pb_models_read", "wcrc_cawcrc_read", "test_fold_stats",
        ])
        pb_rows = [
            ("Pseudobulk", "replogle_K562_to_RPE1", "Ensembl_ID_to_Symbol", "80-cluster Ward cosine + 80/20 cluster fit/tune", "sha256(seed:cluster:c)%20 (<11/14/17/20)", 915, 291, 502, 475, 2183),
            ("Pseudobulk", "replogle_RPE1_to_K562", "Ensembl_ID_to_Symbol", "80-cluster Ward cosine + 80/20 cluster fit/tune", "sha256(seed:cluster:c)%20 (<11/14/17/20)", 939, 281, 448, 515, 2183),
            ("Pseudobulk", "xatlas_HCT116_to_HEK293T", "HGNC_symbol", "80-cluster Ward cosine + 80/20 cluster fit/tune", "sha256(seed:cluster:c)%20 (<11/14/17/20)", 1721, 374, 634, 548, 3277),
            ("Pseudobulk", "xatlas_HEK293T_to_HCT116", "HGNC_symbol", "80-cluster Ward cosine + 80/20 cluster fit/tune", "sha256(seed:cluster:c)%20 (<11/14/17/20)", 1667, 440, 635, 535, 3277),
            ("Pseudobulk", "arc_vcc_h1_val", "HGNC_symbol", "Official ARC_H1_VAL holdout + train fit/tune/cal", "sha256(seed:arc_4way:t)%20 (<13/16/20)", 89, 26, 31, 44, 190),
        ]
        for reg, p_id, cid, strat, hf, nf, ntu, nca, nte, ntot in pb_rows:
            w.writerow([reg, p_id, cid, strat, hf, nf, ntu, nca, nte, ntot, "fit_only", "fit+tune", "tune+cal (unlabeled X_test)", "test_only (far_mask for WCRC/CA)"])
        for r in native_recs:
            sp = r["splits"]
            w.writerow([
                f"Native_SC ({r['model_label']})", r["cell_line"], "target_symbol",
                "40/15/20/25 deterministic target-hash", "sha256(seed::target)/2^64 (<.40/.55/.75)",
                sp["fit"], sp["tune"], sp["cal"], sp["test"], r["n_targets"],
                "fit_only", "none (unfinetuned HF ckpt)", "tune+cal (unlabeled X_test)", "test_only (all_test & far_mask)",
            ])

    # 3. table_v6_compute_ledger.csv (exact DCU_s / 3600 = GPUh; Stage 1 DCU=2821.931s, CPU=192.261s)
    ledger_rows = list(csv.DictReader(v5_ledger_csv.open(encoding="utf-8")))
    ledger_rows[0]["wall_seconds"] = "2821.931"
    ledger_rows[0]["gpu_hours_used"] = "0.783870"
    ledger_rows[0]["models"] = "linear_pca_hvg;linear_scgpt;linear_se600m;mean_delta (DCU 2821.931s + CPU 192.261s = 3014.192s)"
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
    scnet_dcu_jobs = {
        "3501": ("130500083", "scnet_dcu_j10r2n00", 2896.585, 0.804607, "PartA_10_models_plus_MeanDelta_split_3501 (V7 local CPU rerun 11m: 16813.252s, 0.000000 GPUh)"),
        "3502": ("130500104", "scnet_dcu_j09r2n14", 2736.630, 0.760175, "PartB_9_models_split_3502 (V7 local CPU rerun 11m: 16851.012s, 0.000000 GPUh)"),
        "3503": ("130500121", "scnet_dcu_j09r3n17", 2904.721, 0.806867, "PartB_9_models_split_3503 (V7 local CPU rerun 11m: 17372.064s, 0.000000 GPUh)"),
    }
    split_jobs = sc.get("split_jobs", {})
    for sp_key in ("3501", "3502", "3503"):
        sj = split_jobs[sp_key]
        job_id, dev_name, dcu_wall, dcu_gpuh, mod_desc = scnet_dcu_jobs[sp_key]
        if str(sj.get("device", "")).lower() != "cpu":
            dcu_wall = float(sj["wall_seconds"])
            dcu_gpuh = float(sj["gpu_hours_used"])
            dev_name = f"scnet_dcu_{sj['device']}"
        cum = round(cum + dcu_gpuh, 6)
        n_mod = "11"
        ledger_rows.append({
            "stage": f"stage2_v6_parallel_split_{sp_key}",
            "source_file": "stage2_v6_cawcrc_and_multisplit.json",
            "slurm_job_id": job_id,
            "device": dev_name,
            "wall_seconds": f"{dcu_wall:.3f}",
            "gpu_hours_used": f"{dcu_gpuh:.6f}",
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
        "Official Native Single-Cell State Audit (2,914 Blind Test / 11,518 Unfinetuned Evaluations) & CA-WCRC Analysis",
        fontsize=10.5,
        fontweight="bold",
        color=C_DARK,
        y=0.97,
    )

    # Panel (a): Native State vs Mean-Delta per-target Pearson r across 4 cell lines (blind test fold)
    ax_a = axes[0, 0]
    cells = ["k562", "rpe1", "hepg2", "jurkat"]
    se_recs = {r["cell_line"]: r for r in native_recs if "ST-SE" in r["model_label"]}
    hvg_recs = {r["cell_line"]: r for r in native_recs if "ST-HVG" in r["model_label"]}
    cell_lbl = [f"{c.upper()}\n(n_test={se_recs[c]['splits']['test']})" for c in cells]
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
        q_hvg = hvg_recs[c]["wilcoxon_q_bh_vs_md"]
        tag = f"SE q={q_se:.1e}" if se_vals[i] > md_vals[i] else f"MD+{md_vals[i]-se_vals[i]:.2f}"
        if c == "k562":
            tag += f"\n(HVG NS q={q_hvg:.2f})"
        ax_a.text(i, max(se_vals[i], md_vals[i]) + 0.048, tag, ha="center", va="bottom", fontsize=6.4, color=C_DARK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cell_lbl)
    ax_a.set_ylim(0, 0.62)
    ax_a.set_ylabel("Per-target Pearson r (blind test, 95% CI)")
    ax_a.set_title("a   Official Native SC State vs. Mean-Delta (4 human lines)", loc="left", fontweight="bold")
    ax_a.legend(loc="upper left", frameon=False, fontsize=6.9)
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel (b): Raw DE vs Full_WCRC (alpha=0.10 & alpha=0.20) Pooled FDP on Native State
    ax_b = axes[0, 1]
    nat_se = [se_recs[c]["native_de_pooled_fdp"] or 0.0 for c in cells]
    wc_se10 = [se_recs[c]["full_wcrc_all"]["pooled_fdp"] or 0.0 for c in cells]
    wc_se20 = [se_recs[c].get("full_wcrc_all_a20", se_recs[c]["full_wcrc_all"])["pooled_fdp"] or 0.0 for c in cells]
    nat_hvg = [hvg_recs[c]["native_de_pooled_fdp"] or 0.0 for c in cells]
    wc_hvg10 = [hvg_recs[c]["full_wcrc_all"]["pooled_fdp"] or 0.0 for c in cells]
    w2 = 0.16
    ax_b.axhline(0.10, color=C_GREEN, ls="--", lw=1.1, label=r"$\alpha = 0.10$")
    ax_b.axhline(0.20, color=C_BLUE, ls=":", lw=1.1, label=r"$\alpha = 0.20$")
    ax_b.bar(x - 2.0 * w2, nat_se, width=w2, color=C_SKY, label="ST-SE Native DE")
    ax_b.bar(x - 1.0 * w2, wc_se10, width=w2, color=C_BLUE, label="ST-SE WCRC (0.10)")
    ax_b.bar(x + 0.0 * w2, wc_se20, width=w2, color=C_PURPLE, label="ST-SE WCRC (0.20)")
    ax_b.bar(x + 1.0 * w2, nat_hvg, width=w2, color=C_ORANGE, label="ST-HVG Native DE")
    ax_b.bar(x + 2.0 * w2, wc_hvg10, width=w2, color=C_VERM, label="ST-HVG WCRC (0.10)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["K562", "RPE1", "HepG2", "Jurkat"])
    ax_b.set_ylim(0, 0.96)
    ax_b.set_ylabel("Pooled FDP (Blind Test; CA-WCRC 0/4 cert.)")
    ax_b.set_title("b   Native State FDP Under Matched Standard Calibration", loc="left", fontweight="bold")
    ax_b.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.3)
    ax_b.spines[["top", "right"]].set_visible(False)

    # Panel (c): SCNet Replogle K->R: Full_WCRC (alpha=0.20) vs CA-WCRC (alpha=0.20) matched comparison
    ax_c = axes[1, 0]
    rep_kr = part_a["replogle_K562_to_RPE1"]
    m_order = [
        "linear_pca_hvg", "linear_scgpt", "linear_se600m",
        "rbf_kernel_pca_hvg", "rbf_kernel_scgpt", "rbf_kernel_se600m",
        "residual_mlp_scgpt", "residual_mlp_se600m", "cpa_esm2", "state_pseudobulk",
    ]
    xm = np.arange(len(m_order))
    ax_c.axhspan(-0.055, -0.015, color="#F1F5F9", zorder=0)
    ax_c.axhline(0.0, color=C_BORDER, lw=0.8)
    ax_c.axhline(0.20, color=C_GREEN, ls=":", lw=1.2, label=r"Matched target $\alpha=0.20$")
    for idx_m, m in enumerate(m_order):
        w20 = rep_kr[m].get("full_wcrc_a20", {})
        wc_val = w20.get("cond_active_fdp", rep_kr[m]["full_wcrc_cond_active_fdp"])
        if wc_val is not None:
            ax_c.scatter(idx_m, wc_val, marker="s", s=44, color=C_ORANGE, zorder=4)
        else:
            ax_c.scatter(idx_m, -0.035, marker="s", s=34, facecolors="none", edgecolors=C_ORANGE, zorder=4)
        c20 = rep_kr[m]["ca_wcrc_far_a20"]
        if c20["certified_active"] and c20["cond_active_fdp"] is not None:
            val = c20["cond_active_fdp"]
            ax_c.scatter(idx_m, val, marker="^", s=62, color=C_GREEN, edgecolors=C_DARK, linewidths=0.5, zorder=5)
            tp_k = c20["total_true_positives"] / 1000.0
            top_pt = max(val, wc_val if wc_val is not None else 0.0)
            ax_c.text(idx_m, top_pt + 0.011, f"{tp_k:.1f}k TP", ha="center", va="bottom", fontsize=6.2, color="#065F46", fontweight="bold")
        else:
            ax_c.scatter(idx_m, -0.035, marker="v", s=42, facecolors="none", edgecolors=C_MUTED, linewidths=1.1, zorder=4)
            ax_c.text(idx_m, -0.014, "NA", ha="center", va="bottom", fontsize=5.9, color=C_MUTED)
    ax_c.scatter([], [], marker="s", s=44, color=C_ORANGE, label=r"Full_WCRC CondActive FDP ($\alpha=0.20$)")
    ax_c.scatter([], [], marker="^", s=54, color=C_GREEN, edgecolors=C_DARK, linewidths=0.5, label=r"CA-WCRC certified ($\alpha=0.20$, 5/10)")
    ax_c.scatter([], [], marker="v", s=42, facecolors="none", edgecolors=C_MUTED, linewidths=1.1, label="NA (full abstention, 4/10)")
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels([SHORT_MODEL[m] for m in m_order], rotation=34, ha="right", fontsize=7.0)
    ax_c.set_ylim(-0.055, 0.285)
    ax_c.set_ylabel("Conditional Active-Call FDP (Replogle K->R)")
    ax_c.set_title("c   Matched alpha=0.20: Full_WCRC vs. CA-WCRC (Split 3501)", loc="left", fontweight="bold")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.3)
    ax_c.spines[["top", "right"]].set_visible(False)

    # Panel (d): Five-Panel Prop 1D Leakage Guard: Full_WCRC (alpha=0.20) vs CA-WCRC (alpha=0.20) on IDENTICAL 10 models
    ax_d = axes[1, 1]
    panels_list = list(part_a.keys())
    xp = np.arange(len(panels_list))
    wc_leak = []
    ca_leak = []
    wc_badge = []
    ca_badge = []
    for p in panels_list:
        act_wc = [
            part_a[p][m]["full_wcrc_a20"]["pooled_fdp"]
            for m in m_order
            if part_a[p][m].get("full_wcrc_a20", {}).get("pooled_fdp") is not None
        ]
        wc_leak.append(float(np.mean(act_wc)) if act_wc else None)
        wc_badge.append(f"{float(np.mean(act_wc)):.2f}\n({len(act_wc)}/10)" if act_wc else "NA\n(0/10)")
        act_ca20 = [
            part_a[p][m]["ca_wcrc_far_a20"]["pooled_fdp"]
            for m in m_order
            if part_a[p][m]["ca_wcrc_far_a20"]["certified_active"] and part_a[p][m]["ca_wcrc_far_a20"]["pooled_fdp"] is not None
        ]
        ca_leak.append(float(np.mean(act_ca20)) if act_ca20 else None)
        ca_badge.append(f"{float(np.mean(act_ca20)):.2f}\n({len(act_ca20)}/10)" if act_ca20 else "NA\n(0/10)")
    ax_d.axhline(0.20, color=C_GREEN, ls=":", lw=1.2, label=r"Matched target $\alpha=0.20$")
    ax_d.bar([i - 0.20 for i, v in enumerate(wc_leak) if v is not None], [v for v in wc_leak if v is not None], width=0.35, color=C_VERM, label=r"Full_WCRC active (10 models)")
    ax_d.bar([i + 0.20 for i, v in enumerate(ca_leak) if v is not None], [v for v in ca_leak if v is not None], width=0.35, color=C_BLUE, label=r"CA-WCRC certified (10 models)")
    for i in range(len(panels_list)):
        wv = wc_leak[i]
        cv = ca_leak[i]
        ax_d.text(i - 0.20, (wv if wv is not None else 0.0) + 0.02, wc_badge[i], ha="center", va="bottom", fontsize=6.2, color=C_DARK if wv is not None else C_MUTED)
        ax_d.text(i + 0.20, (cv if cv is not None else 0.0) + 0.02, ca_badge[i], ha="center", va="bottom", fontsize=6.2, color=C_BLUE if cv is not None else C_MUTED, fontweight="bold" if cv is not None else "normal")
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([SHORT_PANEL[p] for p in panels_list])
    ax_d.set_ylim(0, 1.48)
    ax_d.set_ylabel("Mean Active-Caller Pooled FDP (Far-Shift)")
    ax_d.set_title("d   Matched alpha=0.20 Across Identical 10-Model Set (NA = 0/10 Active)", loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.2)
    ax_d.spines[["top", "right"]].set_visible(False)

    for ext in ("pdf", "svg"):
        fig5.savefig(fig_dir / f"fig5_wellsafe_v6_native_state_and_cawcrc.{ext}", bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig5.savefig(preview_dir / "fig5_v6_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig5)

    # 5. Extended Data Fig. 3 (ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.{pdf,svg})
    ed3, (axe1, axe2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    plt.subplots_adjust(left=0.06, right=0.98, top=0.85, bottom=0.22, wspace=0.24)
    ed3.suptitle(
        "Extended Data Fig. 3 | Three-Split Cluster-Disjoint Stability (All 5 Panels) & PrPl-Kelly Simulation Illustration",
        fontsize=10.1,
        fontweight="bold",
        color=C_DARK,
        y=0.96,
    )

    rep_panels = ["replogle_K562_to_RPE1", "replogle_RPE1_to_K562", "xatlas_HCT116_to_HEK293T", "xatlas_HEK293T_to_HCT116", "arc_vcc_h1_val"]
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
        xpos = x1 + (idx_m - 2.5) * bw3
        axe1.bar(xpos, means, width=bw3, yerr=sds, capsize=1.8, color=m_cols[m], label=SHORT_MODEL[m], edgecolor="white", lw=0.5, alpha=0.85)
        for p_i, p in enumerate(rep_panels):
            vals = ms_sum[p][m]["raw_pooled_pearson"]["values"]
            axe1.scatter([xpos[p_i]] * len(vals), vals, s=10, color=C_DARK, zorder=5, alpha=0.75)
    axe1.set_xticks(x1)
    axe1.set_xticklabels([SHORT_PANEL[p] for p in rep_panels], fontsize=7.6)
    axe1.set_ylim(0, 0.88)
    axe1.set_ylabel("Raw pooled Pearson r (mean +/- SD + 3 split points)")
    axe1.set_title("a   3-split stability across all 5 panels (0 post-A1 violations)", loc="left", fontweight="bold")
    axe1.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.6)
    axe1.spines[["top", "right"]].set_visible(False)

    # Panel (b): R=1000 Monte Carlo PrPl-Kelly simulation illustration with Wilson 95% CIs across 4 regimes
    rng = np.random.default_rng(3501)
    ns = [20, 30, 50, 80, 120]
    n_trials = 1000
    alpha_mc = 0.20

    def _beta_ab(mu_v: float, sd_v: float) -> tuple[float, float]:
        k_v = mu_v * (1.0 - mu_v) / (sd_v**2) - 1.0
        return max(0.2, mu_v * k_v), max(0.5, (1.0 - mu_v) * k_v)

    a_alt, b_alt = _beta_ab(0.086, 0.11)
    a_int, b_int = _beta_ab(0.28, 0.12)
    regimes = [
        ("alt", r"$H_1$ Alt. ($\mu=0.086 < \alpha$)", C_BLUE, "o", "-"),
        ("bnd", r"$H_0$ Boundary ($\mu=\alpha=0.20$)", C_GREEN, "s", "-"),
        ("int", r"$H_0$ Interior ($\mu=0.28 > \alpha$)", C_ORANGE, "^", "--"),
        ("shf", r"$H_0$ Clipped Shift ($M_{\max}=1.5$)", C_PURPLE, "D", ":"),
    ]
    curves: dict[str, tuple[list[float], list[float], list[float]]] = {k: ([], [], []) for k, *_ in regimes}

    for n_act in ns:
        cnts = {k: 0 for k, *_ in regimes}
        for _ in range(n_trials):
            zt = rng.beta(a_alt, b_alt, size=n_act) - alpha_mc
            zc = rng.beta(a_alt, b_alt, size=n_act) - alpha_mc
            lk, _ = predictable_kelly_log_wealth(zc, zt, m_max=1.0, alpha=alpha_mc, c_max=0.85, var_floor=0.005)
            if float(np.exp(-lk)) <= 0.05:
                cnts["alt"] += 1
            z0t = rng.beta(1.5, 6.0, size=n_act) - alpha_mc
            z0c = rng.beta(1.5, 6.0, size=n_act) - alpha_mc
            lk0, _ = predictable_kelly_log_wealth(z0c, z0t, m_max=1.0, alpha=alpha_mc, c_max=0.85, var_floor=0.005)
            if float(np.exp(-lk0)) <= 0.05:
                cnts["bnd"] += 1
            zit = rng.beta(a_int, b_int, size=n_act) - alpha_mc
            zic = rng.beta(a_int, b_int, size=n_act) - alpha_mc
            lki, _ = predictable_kelly_log_wealth(zic, zit, m_max=1.0, alpha=alpha_mc, c_max=0.85, var_floor=0.005)
            if float(np.exp(-lki)) <= 0.05:
                cnts["int"] += 1
            wt_raw = np.exp(rng.normal(0.0, 0.35, size=n_act))
            wc_raw = np.exp(rng.normal(0.0, 0.35, size=n_act))
            wt = np.clip(wt_raw / np.mean(wt_raw), 0.05, 1.5)
            wc = np.clip(wc_raw / np.mean(wt_raw), 0.05, 1.5)
            zst = wt * (rng.beta(1.5, 6.0, size=n_act) - alpha_mc)
            zsc = wc * (rng.beta(1.5, 6.0, size=n_act) - alpha_mc)
            lks, _ = predictable_kelly_log_wealth(zsc, zst, m_max=1.5, alpha=alpha_mc, c_max=0.85, var_floor=0.005)
            if float(np.exp(-lks)) <= 0.05:
                cnts["shf"] += 1

        for k in cnts:
            p_hat = cnts[k] / n_trials
            lo, hi = _wilson_ci(cnts[k], n_trials)
            curves[k][0].append(p_hat)
            curves[k][1].append(max(0.0, p_hat - lo))
            curves[k][2].append(max(0.0, hi - p_hat))

    axe2.axhline(0.05, color=C_VERM, ls="--", lw=1.2, label=r"Nominal bound $\delta = 0.05$")
    for k, lbl, col, mk, ls in regimes:
        ys, e_lo, e_hi = curves[k]
        axe2.errorbar(ns, ys, yerr=[e_lo, e_hi], marker=mk, ls=ls, lw=1.8, capsize=2.5, color=col, label=lbl)
    axe2.set_ylim(-0.04, 1.06)
    axe2.set_xlabel(r"Active perturbations in calibration set ($n_{\mathrm{cal,act}}$)")
    axe2.set_ylabel(f"Rejection rate (R={n_trials} trials, Wilson 95% CI)")
    axe2.set_title("b   PrPl-Kelly simulation illustration (4 regimes, alpha=0.20)", loc="left", fontweight="bold")
    axe2.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.5)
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
