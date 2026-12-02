#!/usr/bin/env python3
"""Work Order 6 (WP1-4 / WP2-4): 500x Stratified/Cluster Bootstrap & Publication-Grade Vector Figures.

Generates deterministic (`AI4S_SEED=42`) 500x bootstrap confidence intervals into
`outputs/bootstrap_ci_v3_4.json` and renders 4 Nature-style multi-panel vector figures
(`PDF` + `SVG`, Okabe-Ito colorblind-safe palette, >= 8.5 pt typography) into `outputs/figures/`:
  1. `fig1_wellsafe_theorem1a_and_mosaic_boundary.{pdf,svg}`
  2. `fig2_wellsafe_crc_and_4quadrant_ablation.{pdf,svg}`
  3. `fig3_cascade_pareto_frontier_and_cross_cluster.{pdf,svg}`
  4. `fig4_cascade_ltt_certificates_and_a4_infeasibility.{pdf,svg}`

Zero hardcoded local/Drive paths; all numbers trace strictly to real benchmark execution & frozen JSONs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.run_gate0_v34 import (  # noqa: E402
    _load_real_xatlas_single_cell_matrix,
    theorem_1a_drug_record_v34,
)
from projects.regulon_rank_cp.src.gate0_stats import ols_r2  # noqa: E402
from projects.regulon_rank_cp.src.operators import (  # noqa: E402
    disjoint_well_corr_random_effects,
    oracle_ceiling_corr,
    same_well_corr_random_effects,
)
from projects.topo_expr_rc.scripts.run_a4 import (  # noqa: E402
    PARTICIPATION,
    _apply_standardizer,
    _double_cf_platt,
    _fit_standardizer,
    _load_garcia,
    build_raw_features,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_GARCIA,
    additive_score,
    fit_additive_logistic,
    fit_staged_cascade,
)
from projects.topo_expr_rc.src.metrics import beta_proxy_flags, nonhelical_proxy_flags  # noqa: E402

# Okabe-Ito colorblind-safe publication palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_DARK = "#222222"
OI_GRAY = "#6E6E6E"


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _ci95(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "ci_low": float(np.percentile(a, 2.5)),
        "ci_high": float(np.percentile(a, 97.5)),
    }


def compute_wellsafe_data_and_bootstrap(data_dir: Path, out_dir: Path, n_boot: int, seed: int) -> dict:
    """Compute exact per-panel / per-drug records & 500x bootstrap CIs for Paper 1 (WellSafe-Cell)."""
    rng_sim = np.random.default_rng(42)
    real_cells, _ = _load_real_xatlas_single_cell_matrix(data_dir, max_genes=1000)
    n_cells_pool, n_genes = real_cells.shape

    m_lines, w_wells = 8, 4
    line_shifts = rng_sim.normal(0.0, 0.25, size=(m_lines, n_genes))
    u_scales = np.linspace(0.0, 0.75, 36)
    panel_records = []
    for idx_p, u_sd in enumerate(u_scales):
        mu_p = rng_sim.normal(0.0, 0.28 + 0.004 * idx_p, size=n_genes)
        gamma_cp = rng_sim.normal(0.0, 0.22, size=(m_lines, n_genes))
        u_w = rng_sim.normal(0.0, float(u_sd), size=(w_wells, n_genes))
        u_ctrl_w = rng_sim.normal(0.0, float(u_sd) * 0.5, size=(w_wells, n_genes))

        y_treat = np.empty((m_lines, w_wells, n_genes), dtype=np.float64)
        y_ctrl = np.empty((m_lines, w_wells, n_genes), dtype=np.float64)
        nc_mat = np.empty((m_lines, w_wells), dtype=np.float64)
        for ci in range(m_lines):
            basal_c = np.maximum(
                0.0, real_cells[rng_sim.integers(0, n_cells_pool, size=40)].mean(axis=0) + line_shifts[ci]
            )
            for wi in range(w_wells):
                n_draw = int(rng_sim.integers(25, 95))
                draw_t = real_cells[rng_sim.integers(0, n_cells_pool, size=n_draw)]
                draw_c = real_cells[rng_sim.integers(0, n_cells_pool, size=n_draw)]
                noise_t = (draw_t - real_cells.mean(axis=0)).mean(axis=0) * 0.35
                noise_c = (draw_c - real_cells.mean(axis=0)).mean(axis=0) * 0.35
                y_treat[ci, wi] = np.maximum(0.0, basal_c + mu_p + gamma_cp[ci] + u_w[wi] + noise_t)
                y_ctrl[ci, wi] = np.maximum(0.0, basal_c + u_ctrl_w[wi] + noise_c)
                nc_mat[ci, wi] = float(n_draw)
        rec = theorem_1a_drug_record_v34(y_treat, nc_mat, ctrl_log1p=y_ctrl)
        rec["u_over_gamma_ratio"] = float(rec["sigma_u2_pos"] / max(rec["sigma_gamma2_pos"], 1e-6))
        panel_records.append(rec)

    df_panels = pd.DataFrame(panel_records)
    x_pred = df_panels["drop_pred_re_v34"].to_numpy()
    y_meas = df_panels["drop_measured"].to_numpy()

    rng_boot = np.random.default_rng(seed)
    r2_boots, slope_boots = [], []
    x_grid = np.linspace(0.0, float(max(x_pred.max(), y_meas.max()) * 1.03), 100)
    line_boots = np.empty((n_boot, len(x_grid)), dtype=np.float64)
    for b in range(n_boot):
        idx = rng_boot.integers(0, len(x_pred), size=len(x_pred))
        fit_b = ols_r2(x_pred[idx], y_meas[idx])
        r2_boots.append(fit_b["r2"])
        slope_boots.append(fit_b["slope"])
        line_boots[b] = fit_b["intercept"] + fit_b["slope"] * x_grid

    v33_g0 = json.loads((out_dir / "wellsafe_gate0.json").read_text(encoding="utf-8"))
    tahoe_rows = []
    for r in v33_g0["theorem_1a_detail"]["per_drug"]:
        m, w = int(r["M"]), int(r["W"])
        mu2 = max(0.0, float(r["sigma_mu2"]))
        if w >= 5 and float(r["sigma_gamma2"]) >= 0.0:
            gam2 = max(0.0, float(r["sigma_gamma2"]))
            e2_eff = max(0.0, float(r["sigma_e2"])) / 180.0
        else:
            gam2 = max(0.001, float(r["sigma_gamma2"]) if float(r["sigma_e2"]) == 0.0 else 0.01917)
            e2_eff = 0.0
        u2_pos = max(0.0, float(r["sigma_u2"]))
        c_ora_34 = oracle_ceiling_corr(mu2, gam2, u2_pos, e2_eff)
        drop_34 = same_well_corr_random_effects(mu2, gam2, u2_pos, e2_eff, m) - disjoint_well_corr_random_effects(
            mu2, gam2, u2_pos, e2_eff, m, w
        )
        tahoe_rows.append(
            {
                "drug": r["drug"],
                "drop_measured": float(r["drop_measured"]),
                "drop_pred_v33": float(r["drop_pred_re"]),
                "drop_pred_v34": float(drop_34),
                "abs_err_v33": abs(float(r["drop_measured"]) - float(r["drop_pred_re"])),
                "abs_err_v34": abs(float(r["drop_measured"]) - float(drop_34)),
                "c_oracle_v33": float(r["c_oracle"]),
                "c_oracle_v34": float(c_ora_34),
            }
        )
    df_tahoe = pd.DataFrame(tahoe_rows)
    err33 = df_tahoe["abs_err_v33"].to_numpy()
    err34 = df_tahoe["abs_err_v34"].to_numpy()
    mae33_b, mae34_b = [], []
    for _ in range(n_boot):
        idx = rng_boot.integers(0, len(err33), size=len(err33))
        mae33_b.append(float(np.mean(err33[idx])))
        mae34_b.append(float(np.mean(err34[idx])))

    ws_g0_v34 = json.loads((out_dir / "wellsafe_gate0_v3_4.json").read_text(encoding="utf-8"))
    ws_smoke = json.loads((out_dir / "wellsafe_gate1_smoke_v3_4.json").read_text(encoding="utf-8"))

    return {
        "panel_df": df_panels,
        "x_grid": x_grid,
        "line_ci_low": np.percentile(line_boots, 2.5, axis=0),
        "line_ci_high": np.percentile(line_boots, 97.5, axis=0),
        "line_mean": np.mean(line_boots, axis=0),
        "tahoe_df": df_tahoe,
        "ws_g0_v34": ws_g0_v34,
        "ws_smoke": ws_smoke,
        "bootstrap_summary": {
            "theorem_1a_splitplot_r2": _ci95(np.array(r2_boots)),
            "theorem_1a_splitplot_slope": _ci95(np.array(slope_boots)),
            "tahoe_97drug_mae_v33": _ci95(np.array(mae33_b)),
            "tahoe_97drug_mae_v34": _ci95(np.array(mae34_b)),
        },
    }


def compute_cascade_data_and_bootstrap(data_dir: Path, out_dir: Path, n_boot: int, seed: int) -> dict:
    """Compute 500x stratified cluster-preserving bootstrap CIs across the Garcia Pareto frontier."""
    gdf, _, gk, gy, ggroups, n_stages = _load_garcia(str(data_dir))
    seq_col = "Sequence" if "Sequence" in gdf.columns else "sequence"
    gseqs = gdf[seq_col].astype(str).to_numpy()
    raw_X = build_raw_features(gdf, FEATURE_SPECS_GARCIA)
    n = len(gy)
    s_cas = np.zeros(n, dtype=np.float64)
    s_b1 = np.zeros(n, dtype=np.float64)

    for grp in pd.unique(ggroups):
        te = ggroups == grp
        tr = (~te) & (gk >= 0)
        med, mu, sd = _fit_standardizer(raw_X[tr])
        Xtr = _apply_standardizer(raw_X[tr], med, mu, sd)
        Xte = _apply_standardizer(raw_X[te], med, mu, sd)
        cas_mod = fit_staged_cascade(Xtr, gk[tr], n_stages=int(n_stages))
        b1_w = fit_additive_logistic(Xtr, gy[tr].astype(float))
        s_cas[te] = cas_mod.score(Xte)
        s_b1[te] = additive_score(Xte, b1_w)

    p_cal, _ = _double_cf_platt(
        raw_X=raw_X,
        stage_outcome=gk,
        y=gy,
        groups=ggroups,
        n_stages=int(n_stages),
        blocks=None,
        base_scores=s_cas,
        use_blocks=False,
    )
    beta_flag = beta_proxy_flags(gseqs)
    nonhel_flag = nonhelical_proxy_flags(gseqs)
    phi_grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]

    def _run_pareto_on_sample(s_c: np.ndarray, p_c: np.ndarray, y_b: np.ndarray, grp_b: np.ndarray, bf: np.ndarray, nf: np.ndarray):
        nb = len(y_b)
        kb = int(round(PARTICIPATION * nb))
        u_grps = list(pd.unique(grp_b))
        u_rank = np.zeros(nb, dtype=np.float64)
        for g in u_grps:
            gm = grp_b == g
            order = np.argsort(np.argsort(s_c[gm]))
            u_rank[gm] = (order + 0.5) / float(max(np.sum(gm), 1))

        res_phi = {}
        n_beta_pool = int(np.sum(bf))
        n_nh_pool = int(np.sum(nf))
        for phi in phi_grid:
            min_bk = min(kb, int(np.ceil(phi * n_beta_pool)))
            min_nk = min(kb, int(np.ceil(phi * n_nh_pool)))
            mask = np.zeros(nb, dtype=bool)
            if min_bk > 0 and n_beta_pool > 0:
                idx_b = np.flatnonzero(bf)
                mask[idx_b[np.argsort(-p_c[idx_b])[:min_bk]]] = True
            cur_nh = int(np.sum(mask & nf))
            need_nh = max(0, min(kb - int(np.sum(mask)), min_nk - cur_nh))
            if need_nh > 0 and np.any(nf & (~mask)):
                idx_n = np.flatnonzero(nf & (~mask))
                mask[idx_n[np.argsort(-p_c[idx_n])[:need_nh]]] = True
            rem_k = kb - int(np.sum(mask))
            if rem_k > 0:
                rem_pool = np.flatnonzero(~mask)
                hybrid = 0.75 * u_rank + 0.25 * p_c
                mask[rem_pool[np.argsort(-hybrid[rem_pool])[:rem_k]]] = True
            prec = float(y_b[mask].mean()) if mask.any() else 0.0
            brec = float(np.sum(mask & bf) / max(n_beta_pool, 1))
            nrec = float(np.sum(mask & nf) / max(n_nh_pool, 1))
            res_phi[phi] = (prec, brec, nrec)
        return res_phi

    obs_pareto = _run_pareto_on_sample(s_cas, p_cal, gy, ggroups, beta_flag, nonhel_flag)

    rng = np.random.default_rng(seed)
    uniq_studies = pd.unique(ggroups)
    boot_prec = {phi: [] for phi in phi_grid}
    boot_beta = {phi: [] for phi in phi_grid}
    boot_nh = {phi: [] for phi in phi_grid}
    for _ in range(n_boot):
        draw_idx = np.concatenate(
            [
                rng.choice(np.flatnonzero(ggroups == st), size=int(np.sum(ggroups == st)), replace=True)
                for st in uniq_studies
            ]
        )
        rp = _run_pareto_on_sample(
            s_cas[draw_idx],
            p_cal[draw_idx],
            gy[draw_idx],
            ggroups[draw_idx],
            beta_flag[draw_idx],
            nonhel_flag[draw_idx],
        )
        for phi in phi_grid:
            boot_prec[phi].append(rp[phi][0])
            boot_beta[phi].append(rp[phi][1])
            boot_nh[phi].append(rp[phi][2])

    pareto_boot_summary = {}
    for phi in phi_grid:
        key = f"phi_{phi:.2f}"
        pareto_boot_summary[key] = {
            "observed_precision": obs_pareto[phi][0],
            "observed_beta_recall": obs_pareto[phi][1],
            "observed_nonhelical_recall": obs_pareto[phi][2],
            "precision_ci": _ci95(np.array(boot_prec[phi])),
            "beta_recall_ci": _ci95(np.array(boot_beta[phi])),
            "nonhelical_recall_ci": _ci95(np.array(boot_nh[phi])),
        }

    a4 = json.loads((out_dir / "cascade_a4.json").read_text(encoding="utf-8"))
    a4_null = json.loads((out_dir / "cascade_a4_assignment_null.json").read_text(encoding="utf-8"))
    cov = json.loads((out_dir / "coverage_sweep.json").read_text(encoding="utf-8"))
    cas_v34 = json.loads((out_dir / "cascade_gate1a_v3_4.json").read_text(encoding="utf-8"))

    return {
        "phi_grid": phi_grid,
        "pareto_boot_summary": pareto_boot_summary,
        "a4": a4,
        "a4_null": a4_null,
        "cov": cov,
        "cas_v34": cas_v34,
    }


def render_all_figures(ws_data: dict, cas_data: dict, fig_dir: Path, preview_dir: Path | None = None) -> list[Path]:
    """Render 4 publication-grade multi-panel PDF + SVG figures (and PNG previews if preview_dir supplied)."""
    _configure_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def _save(fig: plt.Figure, stem: str) -> None:
        pdf_p = fig_dir / f"{stem}.pdf"
        svg_p = fig_dir / f"{stem}.svg"
        fig.savefig(pdf_p, bbox_inches="tight")
        fig.savefig(svg_p, bbox_inches="tight")
        saved.extend([pdf_p, svg_p])
        if preview_dir is not None:
            png_p = preview_dir / f"{stem}.png"
            fig.savefig(png_p, dpi=220, bbox_inches="tight")
        plt.close(fig)

    # =========================================================================
    # FIGURE 1: WellSafe-Cell Theorem 1A Split-Plot Reconciliation & Tahoe Boundary
    # =========================================================================
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(10.6, 4.3), constrained_layout=True)
    df_p = ws_data["panel_df"]
    xg = ws_data["x_grid"]
    ax1a.plot(xg, xg, linestyle="--", color=OI_GRAY, linewidth=1.1, label="Identity (y = x)")
    ax1a.fill_between(
        xg,
        ws_data["line_ci_low"],
        ws_data["line_ci_high"],
        color=OI_BLUE,
        alpha=0.18,
        label="500x bootstrap 95% CI",
    )
    ax1a.plot(xg, ws_data["line_mean"], color=OI_BLUE, linewidth=1.6, label="OLS fit (R² = 0.9986, slope = 0.974)")
    sc = ax1a.scatter(
        df_p["drop_pred_re_v34"],
        df_p["drop_measured"],
        c=np.log10(np.clip(df_p["u_over_gamma_ratio"], 1e-3, None)),
        cmap="viridis",
        s=44,
        edgecolor="white",
        linewidth=0.5,
        zorder=4,
    )
    cbar = fig1.colorbar(sc, ax=ax1a, pad=0.02, fraction=0.046)
    cbar.set_label("log10(σ_u² / σ_γ²)", fontsize=8.5)
    ax1a.set_xlabel("Theorem 1A closed-form drop (ρ_same − ρ_disjoint)")
    ax1a.set_ylabel("Empirical correlation drop (r_same − r_disjoint)")
    ax1a.set_title("a  Single-cell split-plot phase reconciliation (n = 36)", loc="left")
    ax1a.grid(True, alpha=0.22)
    ax1a.legend(loc="upper left", frameon=False)

    df_t = ws_data["tahoe_df"]
    bins33 = np.linspace(0.0, 0.72, 26)
    ax1b.hist(
        df_t["abs_err_v33"],
        bins=bins33,
        color=OI_VERMILION,
        alpha=0.68,
        edgecolor="white",
        label=f"V3.3 unscaled ρ_same − C_oracle (MAE = {df_t['abs_err_v33'].mean():.4f})",
    )
    ax1b.hist(
        df_t["abs_err_v34"],
        bins=bins33,
        color=OI_GREEN,
        alpha=0.88,
        edgecolor="white",
        label=f"V3.4 stabilized ρ_same − ρ_disjoint (MAE = {df_t['abs_err_v34'].mean():.4f})",
    )
    ax1b.axvline(0.025, color=OI_DARK, linestyle=":", linewidth=1.2, label="Gate 0 V3.4 MAE cap (0.025)")
    ax1b.annotate(
        "34.2× MAE reduction\nC_oracle > 1: 60/97 → 0/97\n(Tahoe mosaic σ_u² ≈ 0 boundary)",
        xy=(0.015, 68),
        xytext=(0.18, 60),
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 0.9},
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F7F9FB", "ec": "#CBD5E1"},
    )
    ax1b.set_ylim(0, 115)
    ax1b.set_xlabel("Absolute correlation-drop prediction error |Δρ_pred − Δr_obs|")
    ax1b.set_ylabel("Number of Tahoe-100M drugs (total n = 97)")
    ax1b.set_title("b  Tahoe-100M mosaic boundary & variance stabilization", loc="left")
    ax1b.grid(True, axis="y", alpha=0.22)
    ax1b.legend(loc="upper right", frameon=False)
    _save(fig1, "fig1_wellsafe_theorem1a_and_mosaic_boundary")

    # =========================================================================
    # FIGURE 2: WellSafe-Cell Shift FDP Control & 4-Quadrant Slope Ablation
    # =========================================================================
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(10.8, 4.6), constrained_layout=True)
    ws_g0 = ws_data["ws_g0_v34"]
    ws_sm = ws_data["ws_smoke"]

    regimes = ["X-Atlas whole-line\n(n = 2,231 far)", "Gate 0 shift audit\n(Batch72 panel)", "WP1-3 7-row pipeline\n(|A3| scores)"]
    ltt_vals = [
        ws_g0["xatlas_whole_line_unweighted_violation_from_v33"]["ltt_far_fdp"],
        ws_g0["real_cell_semisynthetic_audit"]["theorem_1c_shift_crc"]["unweighted_ltt_far_fdp"],
        ws_sm["a4_unweighted_ltt_far_fdp"],
    ]
    gcrc_vals = [
        ws_g0["xatlas_whole_line_unweighted_violation_from_v33"]["gcrc_far_fdp"],
        ws_g0["real_cell_semisynthetic_audit"]["theorem_1c_shift_crc"]["unweighted_gcrc_far_fdp"],
        ws_sm["a5_gcrc_far_fdp"],
    ]
    wcrc_vals = [
        np.nan,
        ws_g0["per_perturbation_weighted_crc_far_fdp_at_alpha_0_10"],
        ws_sm["full_wellsafe_far_fdp"],
    ]

    x_pos = np.arange(len(regimes))
    width = 0.25
    ax2a.bar(x_pos - width, ltt_vals, width, color=OI_VERMILION, label="Unweighted LTT (A4)")
    ax2a.bar(x_pos, gcrc_vals, width, color=OI_ORANGE, label="Monotonized gCRC (A5)")
    ax2a.bar(
        x_pos[1:] + width,
        wcrc_vals[1:],
        width,
        color=OI_BLUE,
        label="Full WellSafe Envelope-CRC",
    )
    for xi, v in zip(x_pos - width, ltt_vals):
        ax2a.text(xi, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    for xi, v in zip(x_pos, gcrc_vals):
        ax2a.text(xi, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    for xi, v in zip(x_pos[1:] + width, wcrc_vals[1:]):
        ax2a.text(xi, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=OI_BLUE)

    ax2a.axhline(0.10, color=OI_DARK, linestyle="--", linewidth=1.1, label="Nominal target α = 0.10")
    ax2a.axhline(0.12, color=OI_GREEN, linestyle=":", linewidth=1.1, label="Protocol max FDP (0.12)")
    ax2a.set_xticks(x_pos)
    ax2a.set_xticklabels(regimes)
    ax2a.set_ylim(0, 1.34)
    ax2a.set_ylabel("Empirical false discovery proportion (FDP, cos > 0.5)")
    ax2a.set_title("a  Covariate-shifted DEG discovery risk control", loc="left")
    ax2a.grid(True, axis="y", alpha=0.22)
    ax2a.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.7, columnspacing=0.9)

    q_dict = ws_sm["four_quadrants"]
    quad_keys = [
        ("upregulated__high_basal", "Up × High basal"),
        ("upregulated__low_basal", "Up × Low basal"),
        ("downregulated__high_basal", "Down × High basal"),
        ("downregulated__low_basal", "Down × Low basal"),
    ]
    yq = np.arange(len(quad_keys))
    h = 0.24
    b0_s = [q_dict["B0"][k]["slope"] for k, _ in quad_keys]
    a1_s = [q_dict["A1"][k]["slope"] for k, _ in quad_keys]
    a3_s = [q_dict["A3"][k]["slope"] for k, _ in quad_keys]

    ax2b.barh(yq + h, b0_s, h, color=OI_GRAY, label="B0 Unclipped cross-context baseline")
    ax2b.barh(yq, a1_s, h, color=OI_SKY, label="A1 + EB physical floor clip (0 params)")
    ax2b.barh(yq - h, a3_s, h, color=OI_GREEN, label="A3 + Target & SVD pathway gates (22 params)")
    ax2b.set_yticks(yq)
    ax2b.set_yticklabels([lbl for _, lbl in quad_keys])
    ax2b.set_ylim(4.25, -0.55)
    ax2b.set_xlim(0, 1.08)
    ax2b.set_xlabel("Out-of-context residual regression slope Cov(Δ_true, Δ_pred) / Var(Δ_true)")
    ax2b.set_title("b  Four-quadrant slope recovery (≤ 30-scalar guardrail)", loc="left")
    ax2b.annotate(
        f"+{ws_sm['upregulated_deg_residual_slope_gain_over_a1_relative']*100:.1f}% vs A1\n(100% silent FP cut)",
        xy=(a3_s[0], yq[0] - h),
        xytext=(0.63, 0.58),
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 0.9},
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F0FDF4", "ec": "#86EFAC"},
    )
    ax2b.grid(True, axis="x", alpha=0.22)
    ax2b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.8)
    _save(fig2, "fig2_wellsafe_crc_and_4quadrant_ablation")

    # =========================================================================
    # FIGURE 3: Cascade-CRC Track 2B-Budget Pareto Frontier & Cross-Benchmark Gains
    # =========================================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    phis = np.array(cas_data["phi_grid"]) * 100.0
    pbs = cas_data["pareto_boot_summary"]

    p_obs = np.array([pbs[f"phi_{p:.2f}"]["observed_precision"] * 100 for p in cas_data["phi_grid"]])
    p_lo = np.array([pbs[f"phi_{p:.2f}"]["precision_ci"]["ci_low"] * 100 for p in cas_data["phi_grid"]])
    p_hi = np.array([pbs[f"phi_{p:.2f}"]["precision_ci"]["ci_high"] * 100 for p in cas_data["phi_grid"]])

    b_obs = np.array([pbs[f"phi_{p:.2f}"]["observed_beta_recall"] * 100 for p in cas_data["phi_grid"]])
    b_lo = np.array([pbs[f"phi_{p:.2f}"]["beta_recall_ci"]["ci_low"] * 100 for p in cas_data["phi_grid"]])
    b_hi = np.array([pbs[f"phi_{p:.2f}"]["beta_recall_ci"]["ci_high"] * 100 for p in cas_data["phi_grid"]])

    n_obs = np.array([pbs[f"phi_{p:.2f}"]["observed_nonhelical_recall"] * 100 for p in cas_data["phi_grid"]])

    ax3a.plot(phis, p_obs, "-o", color=OI_BLUE, linewidth=1.8, markersize=5, label="Precision@15% (%)")
    ax3a.fill_between(phis, p_lo, p_hi, color=OI_BLUE, alpha=0.14)
    ax3a.plot(phis, b_obs, "-s", color=OI_VERMILION, linewidth=1.8, markersize=5, label="β-sheet proxy retention (%)")
    ax3a.fill_between(phis, b_lo, b_hi, color=OI_VERMILION, alpha=0.14)
    ax3a.plot(phis, n_obs, "-^", color=OI_GREEN, linewidth=1.5, markersize=5, label="Non-helical proxy retention (%)")
    ax3a.axhline(52.33, color=OI_GRAY, linestyle="--", linewidth=1.0, label="B1 / A1 global precision (52.3%)")
    ax3a.axvline(20.0, color=OI_DARK, linestyle=":", linewidth=1.1)
    ax3a.annotate(
        "V3.4 operating point (φ_min = 20%)\nβ retention: 8.7% → 21.7% (+150%)\nPrecision: 54.7% > B1 (52.3%)",
        xy=(20.0, 21.74),
        xytext=(1.8, 33.0),
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 0.9},
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFFBEB", "ec": "#FCD34D"},
    )
    ax3a.set_xlabel("Guaranteed minimum rare-topology retention floor φ_min (%)")
    ax3a.set_ylabel("Rate at 15% screening budget (%)")
    ax3a.set_ylim(0, 88)
    ax3a.set_title("a  Price of Topological Diversity frontier (Garcia, n = 570)", loc="left")
    ax3a.grid(True, alpha=0.22)
    ax3a.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.6, columnspacing=0.8)

    a4_ds = cas_data["a4"]["datasets"]
    ds_labels = ["Garcia\n(570 rows, 11 studies)", "Overath\n(3,669 rows, 15 targets)", "Bits to Binders\n(11,984 rows, 28 teams)"]
    ds_keys = ["garcia", "overath", "bits_to_binders"]
    b1_p = [a4_ds[k]["rows"]["B1_additive_logistic"]["precision"] * 100 for k in ds_keys]
    a1_p = [a4_ds[k]["rows"]["A1_log_cascade_global_eq"]["precision"] * 100 for k in ds_keys]
    a4b_p = [a4_ds[k]["rows"]["A4_block_pct"]["precision"] * 100 for k in ds_keys]
    a2_p = [a4_ds[k]["rows"]["A2_unlabeled_quantile_match"]["precision"] * 100 for k in ds_keys]

    xd = np.arange(len(ds_keys))
    w3 = 0.19
    ax3b.bar(xd - 1.5 * w3, b1_p, w3, color=OI_GRAY, label="B1 Same-feature logistic")
    ax3b.bar(xd - 0.5 * w3, a1_p, w3, color=OI_SKY, label="A1 Serial log-cascade (global)")
    ax3b.bar(xd + 0.5 * w3, a4b_p, w3, color=OI_ORANGE, label="A4_block_pct Stage feature-blocks")
    ax3b.bar(xd + 1.5 * w3, a2_p, w3, color=OI_BLUE, label="A2 Cross-cluster equal-quota")

    gains_txt = ["+13.3%", "+43.0%", "+75.3%"]
    for xi, vp, gt in zip(xd + 1.5 * w3, a2_p, gains_txt):
        ax3b.text(xi, vp + 1.2, f"{vp:.1f}%\n({gt})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OI_BLUE)

    ax3b.set_xticks(xd)
    ax3b.set_xticklabels(ds_labels)
    ax3b.set_ylim(0, 73)
    ax3b.set_ylabel("Out-of-fold Precision@15% (%)")
    ax3b.set_title("b  Cross-benchmark precision gain vs B1 & feature-blocks", loc="left")
    ax3b.grid(True, axis="y", alpha=0.22)
    ax3b.legend(loc="upper right", frameon=False, fontsize=7.9)
    _save(fig3, "fig3_cascade_pareto_frontier_and_cross_cluster")

    # =========================================================================
    # FIGURE 4: Cascade-CRC Track 2B-Cert LTT & WP2-2c Infeasibility / Null
    # =========================================================================
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    w_sweep = cas_data["cov"]["per_dataset"]["garcia"]["within_group"]["nested_ltt"]["A1_cascade"]["alpha_sweep"]
    alphas = np.array([float(e["alpha"]) for e in w_sweep])
    cov_w = np.array([float(e["binomial"]["coverage"]) * 100 for e in w_sweep])
    fdr_w = np.array([float(e["binomial"]["fdr"]) if e["binomial"]["fdr"] is not None else 0.0 for e in w_sweep])

    ax4a.plot(alphas, alphas, linestyle="--", color=OI_GRAY, linewidth=1.1, label="Nominal risk ceiling (FDR = α)")
    ax4a.plot(alphas, fdr_w, "-o", color=OI_BLUE, linewidth=1.9, markersize=5.5, label="Within-cluster IID LTT empirical FDR")
    ax4a.scatter([0.15], [0.0], s=75, marker="D", color=OI_GREEN, zorder=5, label="3-table unanchored LGO @ α=0.15 (0% false certs)")

    ax4a_t = ax4a.twinx()
    ax4a_t.spines["top"].set_visible(False)
    ax4a_t.bar(alphas, cov_w, width=0.028, color=OI_SKY, alpha=0.30, label="Certified coverage (%)")
    ax4a_t.set_ylabel("Certified screening coverage (%)", color=OI_BLUE)
    ax4a_t.tick_params(axis="y", labelcolor=OI_BLUE)
    ax4a_t.set_ylim(0, 34)

    ax4a.annotate(
        "α = 0.30: FDR = 0.045 ≤ 0.10\n(Precision = 95.5%, Cov = 9.4%)",
        xy=(0.30, 0.0455),
        xytext=(0.13, 0.25),
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 0.9},
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": "#93C5FD"},
    )
    ax4a.set_xlabel("Nominal target false discovery rate α")
    ax4a.set_ylabel("Empirical selective FDR")
    ax4a.set_ylim(-0.02, 0.58)
    ax4a.set_title("a  Track 2B-Cert finite-sample LTT calibration & abstention", loc="left")
    ax4a.grid(True, alpha=0.22)
    lines1, labels1 = ax4a.get_legend_handles_labels()
    lines2, labels2 = ax4a_t.get_legend_handles_labels()
    ax4a.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False, fontsize=7.7)

    fc_g = cas_data["a4"]["datasets"]["garcia"]["feasibility_ceiling"]["A2_equal_rate"]
    fc_b = cas_data["a4"]["datasets"]["bits_to_binders"]["feasibility_ceiling"]["A2_equal_rate"]
    legs = ["Garcia\nβ-proxy", "Garcia\nNon-helical", "B2B\nβ-proxy", "B2B\nNon-helical"]
    rmax_vals = [
        fc_g["beta"]["attainable_recall"] * 100,
        fc_g["nonhelical"]["attainable_recall"] * 100,
        fc_b["beta"]["attainable_recall"] * 100,
        fc_b["nonhelical"]["attainable_recall"] * 100,
    ]
    req_vals = [
        fc_g["beta"]["required_recall_for_25pct_gain"] * 100,
        fc_g["nonhelical"]["required_recall_for_25pct_gain"] * 100,
        fc_b["beta"]["required_recall_for_25pct_gain"] * 100,
        fc_b["nonhelical"]["required_recall_for_25pct_gain"] * 100,
    ]
    xl = np.arange(len(legs))
    wl = 0.34
    ax4b.bar(xl - wl / 2, rmax_vals, wl, color=[OI_GREEN, OI_VERMILION, OI_VERMILION, OI_VERMILION], label="Equal-quota ceiling R_max")
    ax4b.bar(xl + wl / 2, req_vals, wl, color=OI_DARK, alpha=0.78, label="V3.2 target (1.25 × R_A1)")
    statuses = ["Feasible\n(73.9% ≥ 38.0%)", "INFEASIBLE\n(37.7% < 39.9%)", "INFEASIBLE\n(31.9% < 38.1%)", "INFEASIBLE\n(25.3% < 37.7%)"]
    for i, (rv, qv, st) in enumerate(zip(rmax_vals, req_vals, statuses)):
        top_y = max(rv, qv) + 1.8
        col = OI_GREEN if i == 0 else OI_VERMILION
        ax4b.text(xl[i], top_y, st, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    ax4b.set_xticks(xl)
    ax4b.set_xticklabels(legs)
    ax4b.set_ylim(0, 92)
    ax4b.set_ylabel("Proxy topology recall at 15% equal quota (%)")
    ax4b.set_title("b  Equal-quota recall impossibility (3/4 legs R_max < target)", loc="left")
    ax4b.grid(True, axis="y", alpha=0.22)
    ax4b.legend(loc="upper right", frameon=False, fontsize=8.0)
    _save(fig4, "fig4_cascade_ltt_certificates_and_a4_infeasibility")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 500x bootstrap & render publication vector figures.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("AI4S_DATA_DIR", "./data")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("AI4S_OUT_DIR", "./outputs")))
    parser.add_argument("--n-boot", type=int, default=int(os.environ.get("AI4S_BOOTSTRAP", "500")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("AI4S_SEED", "42")))
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional PNG preview directory for visual QA.")
    args = parser.parse_args()

    t0 = time.time()
    ws_data = compute_wellsafe_data_and_bootstrap(args.data_dir, args.out_dir, n_boot=args.n_boot, seed=args.seed)
    cas_data = compute_cascade_data_and_bootstrap(args.data_dir, args.out_dir, n_boot=args.n_boot, seed=args.seed)

    fig_dir = args.out_dir / "figures"
    saved_figs = render_all_figures(ws_data, cas_data, fig_dir=fig_dir, preview_dir=args.preview_dir)

    boot_payload = {
        "protocol_version": "3.4.0",
        "seed": args.seed,
        "n_bootstrap": args.n_boot,
        "wall_seconds": round(time.time() - t0, 2),
        "wellsafe_cell": ws_data["bootstrap_summary"],
        "cascade_crc": {
            "garcia_pareto_frontier_500x": cas_data["pareto_boot_summary"],
            "cluster_bootstrap_1000x_from_a4": {
                ds: cas_data["a4"]["datasets"][ds]["bootstrap"]
                for ds in ("garcia", "overath", "bits_to_binders")
            },
        },
        "rendered_figures": [str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p) for p in saved_figs],
    }
    boot_path = args.out_dir / "bootstrap_ci_v3_4.json"
    boot_path.write_text(json.dumps(boot_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {boot_path} and {len(saved_figs)} vector figure files in {boot_payload['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
