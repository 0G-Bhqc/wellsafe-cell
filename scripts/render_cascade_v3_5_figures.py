"""Render V3.5 discriminative/budget-only figures and their numerical tables.

This is a reporting utility. It reads frozen result JSON files and does not fit
models, tune parameters, run threshold scans, or modify historical figures.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"

METHODS = [
    ("B1_additive_logistic", "B1 additive"),
    ("A1_log_cascade_global_eq", "A1 global"),
    ("A2_unlabeled_quantile_match", "A2 equal quota"),
    ("A4_block_pct", "A4 block percentile"),
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axes(ax: plt.Axes, *, show_right: bool = False) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(show_right)
    if show_right:
        ax.spines["right"].set_color(GRID)
        ax.spines["right"].set_linewidth(0.7)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(colors=SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(SECONDARY)
    ax.yaxis.label.set_color(SECONDARY)
    ax.title.set_color(INK)


def save(fig: plt.Figure, stem: Path, preview_dir: Path | None = None) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor=SURFACE)
    if preview_dir is not None:
        fig.savefig(preview_dir / (stem.name + ".png"), dpi=160,
                    bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--table-dir", type=Path, default=ROOT / "manuscripts" / "v3_5_tables")
    parser.add_argument("--preview-dir", type=Path, default=None,
                        help="Optional PNG previews for local visual inspection.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    a4 = read_json(ROOT / "outputs" / "cascade_a4.json")
    gate = read_json(ROOT / ".cache_local" / "cascade_gate1a_v3_5.json")
    boot = read_json(ROOT / "outputs" / "bootstrap_ci_v3_4.json")["cascade_crc"]
    pbs = boot["garcia_pareto_frontier_500x"]

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "axes.edgecolor": GRID,
        "text.color": INK, "figure.facecolor": SURFACE,
        "axes.grid": False, "svg.fonttype": "none",
    })

    # Figure 1: magnitude comparisons, with a separate Pareto x-y panel.
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.55), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.12, 1]})
    datasets = [("garcia", "Garcia"), ("overath", "Overath"), ("bits_to_binders", "Bits to Binders")]
    width = 0.19
    xpos = np.arange(len(datasets))
    for j, (key, label) in enumerate(METHODS):
        vals = [100 * a4["datasets"][d]["rows"][key]["precision"] for d, _ in datasets]
        bars = ax[0].bar(xpos + (j - 1.5) * width, vals, width=width - 0.018,
                         color=[BLUE, ORANGE, AQUA, BLUE][j], label=label,
                         hatch=[None, None, None, "//"][j], linewidth=0)
        for bar, val in zip(bars, vals):
            ax[0].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}",
                       ha="center", va="bottom", fontsize=7.3, color=SECONDARY)
    ax[0].set_xticks(xpos, [label for _, label in datasets])
    ax[0].set_ylim(0, 71)
    ax[0].set_yticks(np.arange(0, 71, 10))
    ax[0].set_ylabel("Precision at fixed 15% budget (%)")
    ax[0].set_title("a  Fixed-budget precision; descriptive OOF pooling", loc="left", pad=12)
    ax[0].grid(axis="y", color=GRID, linewidth=0.7)
    ax[0].set_axisbelow(True)
    ax[0].legend(loc="upper left", frameon=False, ncol=2, columnspacing=1.1)
    style_axes(ax[0])

    frontier = gate["track_2b_budget_garcia_pareto"]
    phis = np.array([r["phi_min_beta"] for r in frontier["pareto_frontier"]])
    for prefix, label, color, marker, msize, z in [
        ("observed_beta_recall", "Beta-composition proxy (left)", BLUE, "o", 7.8, 4),
        ("observed_nonhelical_recall", "Non-helical proxy (left)", ORANGE, "s", 4.6, 5),
    ]:
        vals = np.array([100 * pbs[f"phi_{p:.2f}"][prefix] for p in phis])
        ci_key = "beta_recall_ci" if prefix.endswith("beta_recall") else "nonhelical_recall_ci"
        lo = np.array([100 * pbs[f"phi_{p:.2f}"][ci_key]["ci_low"] for p in phis])
        hi = np.array([100 * pbs[f"phi_{p:.2f}"][ci_key]["ci_high"] for p in phis])
        ax[1].fill_between(phis * 100, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=1)
        ax[1].plot(phis * 100, vals, color=color, linewidth=1.8,
                   marker=marker, markersize=msize, markeredgecolor=SURFACE,
                   markeredgewidth=1.0, label=label, zorder=z)

    ax1_r = ax[1].twinx()
    style_axes(ax1_r, show_right=True)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["bottom"].set_visible(False)
    pvals = np.array([100 * pbs[f"phi_{p:.2f}"]["observed_precision"] for p in phis])
    plo = np.array([100 * pbs[f"phi_{p:.2f}"]["precision_ci"]["ci_low"] for p in phis])
    phi_hi = np.array([100 * pbs[f"phi_{p:.2f}"]["precision_ci"]["ci_high"] for p in phis])
    ax1_r.fill_between(phis * 100, plo, phi_hi, color=AQUA, alpha=0.07, linewidth=0, zorder=1)
    ax1_r.plot(phis * 100, pvals, color=AQUA, linewidth=1.8, linestyle="--",
               marker="^", markersize=5.4, markeredgecolor=SURFACE,
               markeredgewidth=0.9, label="Precision at 15% budget (right)", zorder=4)
    ax1_r.set_ylim(42, 74)
    ax1_r.set_ylabel("Precision at 15% budget (%)", color=AQUA)
    ax1_r.tick_params(axis="y", colors=AQUA, labelsize=8)

    ax[1].axvline(20, color=MUTED, linewidth=1, linestyle=(0, (3, 2)), zorder=2)
    ax[1].annotate("Historical operating point: 20%\nPrecision 54.7%; beta proxy 21.7%",
                   xy=(20, 21.739), xytext=(17.5, 4.2), ha="right", fontsize=7.8, color=SECONDARY,
                   arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax[1].set_xlim(-0.8, 25.8)
    ax[1].set_ylim(0, 44)
    ax[1].set_xlabel(r"Requested sequential proxy-retention target $\phi_{\min}$ (%)")
    ax[1].set_ylabel("Retained composition proxies (%)")
    ax[1].set_title("b  Garcia proxy retention and precision trade-off", loc="left", pad=12)
    ax[1].grid(axis="y", color=GRID, linewidth=0.7)
    ax[1].set_axisbelow(True)
    style_axes(ax[1])
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=7.6)
    fig.text(0.5, -0.035, "All selections use saved out-of-fold scores. Ribbons: historical 500-fold within-study row-resampling percentiles; models held fixed. These are not paired superiority intervals or cross-cluster risk guarantees.",
             ha="center", va="top", fontsize=8, color=SECONDARY)
    save(fig, args.out_dir / "fig1_cascade_v3_5_discrimination_budget", args.preview_dir)

    # Figure 2: 3-panel layout with quota ceilings, Overath LOCO, and Garcia LOCO (showing Dou_2018 sign flip).
    fig = plt.figure(figsize=(12.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.18], height_ratios=[1.25, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    legs = [("garcia", "nonhelical", "Garcia\nnon-helical"),
            ("bits_to_binders", "beta", "Bits to Binders\nbeta proxy"),
            ("bits_to_binders", "nonhelical", "Bits to Binders\nnon-helical")]
    ceiling = [100 * a4["datasets"][d]["feasibility_ceiling"]["A2_equal_rate"][p]["attainable_recall"] for d, p, _ in legs]
    target = [100 * a4["datasets"][d]["feasibility_ceiling"]["A2_equal_rate"][p]["required_recall_for_25pct_gain"] for d, p, _ in legs]
    y = np.arange(len(legs))
    # Plot orange target on top (y - 0.18) first so legend order matches top-to-bottom bar order after invert_yaxis().
    ax_a.barh(y - 0.18, target, height=0.29, color=ORANGE, label=r"$1.25R_{A1}$: illustrative target", linewidth=0)
    ax_a.barh(y + 0.18, ceiling, height=0.29, color=BLUE, label=r"$R_{\max}$: equal-quota ceiling", linewidth=0)
    for i, (v, t) in enumerate(zip(ceiling, target)):
        ax_a.text(t + 0.7, i - 0.18, f"{t:.1f}%", va="center", fontsize=8, color=SECONDARY)
        ax_a.text(v + 0.7, i + 0.18, f"{v:.1f}%", va="center", fontsize=8, color=SECONDARY)
    ax_a.set_yticks(y, [label for _, _, label in legs])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 49)
    ax_a.set_xlabel("Composition-proxy retention (%)")
    ax_a.set_title("a  Three tested legs cannot attain the illustrative +25% target", loc="left", pad=12)
    ax_a.grid(axis="x", color=GRID, linewidth=0.7)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92)
    style_axes(ax_a)

    infl_ov = a4["datasets"]["overath"]["leave_one_cluster_out_influence"]["A2_vs_A1"]
    items_ov = sorted(infl_ov["without_group"].items(), key=lambda kv: kv[1])
    vals_ov = np.array([100 * v for _, v in items_ov])
    ax_b.barh(np.arange(len(items_ov)), vals_ov, height=0.60, color=BLUE, linewidth=0)
    ax_b.axvline(100 * infl_ov["base_diff"], color=ORANGE, linewidth=1.6, label="Full-table contrast: +8.91 pp")
    ax_b.axvline(0, color=MUTED, linewidth=0.8)
    ax_b.set_yticks(np.arange(len(items_ov)), [name for name, _ in items_ov], fontsize=7.0)
    ax_b.set_xlim(-5.8, 15.2)
    ax_b.set_xlabel("A2 minus A1 precision after dropping target (pp)")
    ax_b.set_title("b  Overath leave-one-target-out influence; models not refitted", loc="left", pad=10)
    ax_b.grid(axis="x", color=GRID, linewidth=0.7)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.8)
    style_axes(ax_b)

    infl_ga = a4["datasets"]["garcia"]["leave_one_cluster_out_influence"]["A2_vs_A1"]
    items_ga = sorted(infl_ga["without_group"].items(), key=lambda kv: kv[1])
    vals_ga = np.array([100 * v for _, v in items_ga])
    colors_ga = [ORANGE if v < 0 else BLUE for v in vals_ga]
    ax_c.barh(np.arange(len(items_ga)), vals_ga, height=0.60, color=colors_ga, linewidth=0)
    ax_c.axvline(100 * infl_ga["base_diff"], color=AQUA, linewidth=1.6, linestyle="--", label="Full-table contrast: +6.98 pp")
    ax_c.axvline(0, color=MUTED, linewidth=0.9)
    for idx, (name, v) in enumerate(items_ga):
        if v < 0:
            ax_c.text(100 * v - 0.3, idx, f"{100 * v:.2f}", va="center", ha="right", fontsize=7.2, color=ORANGE, fontweight="bold")
    ax_c.set_yticks(np.arange(len(items_ga)), [name for name, _ in items_ga], fontsize=7.0)
    ax_c.set_xlim(-5.8, 15.2)
    ax_c.set_xlabel("A2 minus A1 precision after dropping study (pp)")
    ax_c.set_title("c  Garcia leave-one-study-out influence (Dou_2018 reverses sign)", loc="left", pad=10)
    ax_c.grid(axis="x", color=GRID, linewidth=0.7)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92, fontsize=7.8)
    style_axes(ax_c)

    fig.text(0.5, -0.025, "The ceiling is exact for fixed cluster quotas and any within-cluster ordering. Influence values recompute selection on saved scores; they are not independent validation folds. The +25% target is descriptive, not a clinically or experimentally established requirement.",
             ha="center", va="top", fontsize=8, color=SECONDARY)
    save(fig, args.out_dir / "fig2_cascade_v3_5_quota_influence", args.preview_dir)

    # Every displayed value is also available without reading the figure.
    with (args.table_dir / "table1_discrimination_budget.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "method", "selection_precision_at_15pct", "reported_score_basis", "reported_score_ap", "reported_score_auc", "selection_equivalent_percentile_score_ap", "selection_equivalent_percentile_score_auc", "beta_proxy_retention", "nonhelical_proxy_retention", "interpretation"])
        for d, _ in datasets:
            ds = a4["datasets"][d]
            r = ds["rows"]["A4_global_pct"]
            for key, label in METHODS:
                row = ds["rows"][key]
                is_a2 = key == "A2_unlabeled_quantile_match"
                basis = "global_A1_score" if is_a2 else "row_named_score"
                writer.writerow([d, label, row["precision"], basis, row["average_precision_tie_aware"], row["auc"], r["average_precision_tie_aware"] if is_a2 else None, r["auc"] if is_a2 else None, row["beta_proxy_recall"], row["nonhelical_proxy_recall"], "A2 precision/proxies use equal-quota selection; global-A1 AP/AUC are kept separate from selection-equivalent percentile rank metrics" if is_a2 else "cross-fitted pooled descriptive; AP/AUC use the row's named score"])
    with (args.table_dir / "table2_garcia_pareto.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phi_min", "precision", "precision_ci_low_fixed_scores", "precision_ci_high_fixed_scores", "beta_proxy_retention", "beta_ci_low_fixed_scores", "beta_ci_high_fixed_scores", "nonhelical_proxy_retention", "nonhelical_ci_low_fixed_scores", "nonhelical_ci_high_fixed_scores"])
        for r in frontier["pareto_frontier"]:
            p = r["phi_min_beta"]
            b = pbs[f"phi_{p:.2f}"]
            writer.writerow([p, b["observed_precision"], b["precision_ci"]["ci_low"], b["precision_ci"]["ci_high"], b["observed_beta_recall"], b["beta_recall_ci"]["ci_low"], b["beta_recall_ci"]["ci_high"], b["observed_nonhelical_recall"], b["nonhelical_recall_ci"]["ci_low"], b["nonhelical_recall_ci"]["ci_high"]])
    with (args.table_dir / "table3_quota_and_influence.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_type", "dataset", "proxy_or_target", "value", "definition"])
        for d, p, label in legs:
            rec = a4["datasets"][d]["feasibility_ceiling"]["A2_equal_rate"][p]
            writer.writerow(["equal_quota_ceiling", d, p, rec["attainable_recall"], "sum_g min(q_g,n_T,g)/n_T"])
            writer.writerow(["illustrative_25pct_target", d, p, rec["required_recall_for_25pct_gain"], "1.25 times A1 proxy retention"])
        for name, value in infl_ov["without_group"].items():
            writer.writerow(["drop_one_target_influence", "overath", name, value, "A2-A1 precision; saved scores; no model refitting"])
        for name, value in infl_ga["without_group"].items():
            writer.writerow(["drop_one_study_influence", "garcia", name, value, "A2-A1 precision; saved scores; no model refitting"])
    print("[OK] V3.5 discriminative-only figures and table views written; no models or gates rerun.")


if __name__ == "__main__":
    main()
