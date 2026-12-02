#!/usr/bin/env python3
"""WellSafe-Cell Gate 0: Theorem 1A reconciliation + unweighted-shift FDP violation.

Implements exactly the pre-registered conventions of
``docs/14_V3.3_WP1-2_预注册_WellSafe_Gate0统计约定_20261130.md``:

* C1  balanced per-drug subpanels on same-dose replicate plates; log1p treated
      pseudobulk; A.6 moment components + pre-registered sigma_mu2 plug-in.
* C2  measured same-well vs well-disjoint correlation drop vs both Theorem 1A
      closed forms; ``theorem_1a_r2 = min(R2_RE, R2_ANOVA)`` (OLS w/ intercept).
* C3  X-Atlas HCT116 (cal) vs HEK293T (test) whole-line holdout; unweighted
      fixed-sequence LTT AND monotonized gCRC must BOTH show pooled far-bin
      (d_cos > 0.5) FDP > alpha=0.10 with >= 10 far perturbations.
* C4  frozen dual-axis KMM + envelope-weighted CRC comparator (detail only).

Deterministic, pure CPU, no network.  Run::

    python -m projects.regulon_rank_cp.scripts.run_gate0
    python scripts/evaluate_gate.py --project wellsafe_cell --gate gate_0 \
        --metrics outputs/wellsafe_gate0.json --out outputs/wellsafe_gate0_evaluation.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.src.gate0_stats import (  # noqa: E402
    ALPHA_FDP,
    COS_SENSITIVITY,
    DEG_MIN_ABS,
    DEG_TOP_FRAC,
    FAR_COS,
    MIN_FAR_PERT,
    calibrate_unweighted,
    kmm_weights,
    ols_r2,
    pooled_far_fdp,
    theorem_1a_drug_record,
    weighted_comparator,
)
from projects.regulon_rank_cp.src.hygiene import assert_well_disjoint  # noqa: E402
from projects.regulon_rank_cp.src.ingest import (  # noqa: E402
    effective_n_cells,
    load_tahoe_control,
    load_tahoe_design,
    load_tahoe_pdex_raw,
    tahoe_panel_genes,
    tahoe_replicate_plan,
    x_atlas_pseudobulk,
)

CACHE_SUBDIR = ".cache_local/xatlas"


def _load_xatlas_cached(batch: str, data_dir: Path, repo_root: Path):
    """Load per-batch pseudobulk from the local cache, or aggregate and cache."""
    cache = repo_root / CACHE_SUBDIR
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{batch}_pb.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        pb = pd.DataFrame(z["counts"], index=pd.Index(z["targets"], name="gene_target"), columns=list(z["symbols"]))
        cc = pd.DataFrame({"gene_target": z["targets"], "n_cells": z["n_cells"]})
        return pb, cc, list(z["symbols"])
    pb, cc, symbols = x_atlas_pseudobulk(batch, data_dir=data_dir)
    np.savez_compressed(
        f,
        counts=pb.to_numpy(),
        targets=pb.index.to_numpy(dtype=str),
        symbols=np.array(symbols, dtype=str),
        n_cells=cc.set_index("gene_target").loc[pb.index, "n_cells"].to_numpy(),
    )
    return pb, cc, symbols


def run_theorem_1a(data_dir: Path) -> dict:
    """C1+C2: per-drug reconciliation across same-dose replicate plates.

    Input (docs/14 §8 addendum): RAW treated pseudobulk ``target_mean`` from
    the pdex companion table -- the cell_eval deltas are control-subtracted
    and remove the shared well effect u_w by construction, so they cannot
    test Theorem 1A.  n_cells = harmonic mean of control ``ref_n_cells`` and
    treated ``target_membership`` (C1.3 branch 1, now identifiable).
    """
    design = load_tahoe_design(data_dir)
    plan = tahoe_replicate_plan(design)
    genes = tahoe_panel_genes(data_dir)
    raw = load_tahoe_pdex_raw(genes, data_dir=data_dir)
    plates_needed = sorted({int(p.removeprefix("plate")) for ps in plan["plates"] for p in ps})
    ctrl = load_tahoe_control(genes, plates=tuple(plates_needed), data_dir=data_dir)
    ctrl_n = (
        ctrl.groupby(["cell_line", "plate"])["ref_n_cells"].median().sort_index()
    )

    raw_idx = raw.set_index(["drug", "dose", "plate", "cell_line"]).sort_index()
    records, skipped = [], []
    for row in plan.itertuples(index=False):
        plate_nums = [int(p.removeprefix("plate")) for p in row.plates]
        subs = []
        for pn in plate_nums:
            try:
                sub = raw_idx.loc[(row.drug, row.dose, pn)]
            except KeyError:
                sub = raw_idx.iloc[0:0]
            subs.append(sub)
        common = set(subs[0].index) if len(subs[0]) else set()
        for s in subs[1:]:
            common &= set(s.index)
        lines = sorted(common)
        m, w = len(lines), len(subs)
        if m < 3 or w < 2:
            skipped.append({"drug": row.drug, "M": m, "W": w, "reason": "M<3 or W<2"})
            continue
        y = np.empty((m, w, len(genes)))
        n_cells = np.empty((m, w))
        ok = True
        for ci, line in enumerate(lines):
            for wi, pn in enumerate(plate_nums):
                r = subs[wi].loc[line]
                vals = r[genes].to_numpy(dtype=np.float64)
                if not np.all(np.isfinite(vals)) or int(r["n_genes_rows"]) != len(genes):
                    ok = False
                    break
                try:
                    nc_ctrl = float(ctrl_n.loc[(line, pn)])
                except KeyError:
                    ok = False
                    break
                # docs/14 C1.1: physical clip at 0 then log1p (raw pdex means
                # are nonnegative by construction; clip kept as a guard).
                y[ci, wi] = np.log1p(np.maximum(0.0, vals))
                # docs/14 C1.3 branch 1: harmonic mean of control and treated
                # counts (treated = target_membership from pdex).
                n_cells[ci, wi] = effective_n_cells(nc_ctrl, float(r["target_cells"]))
            if not ok:
                break
        if not ok or not np.all(np.isfinite(n_cells)) or np.any(n_cells <= 1):
            skipped.append({"drug": row.drug, "M": m, "W": w, "reason": "pdex/control join / n_cells"})
            continue
        rec = theorem_1a_drug_record(y, n_cells)
        rec["drug"] = row.drug
        rec["dose"] = row.dose
        records.append(rec)

    df = pd.DataFrame(records)
    out: dict = {
        "n_drugs_plan": int(len(plan)),
        "n_drugs_used": int(len(df)),
        "n_drugs_skipped": len(skipped),
        "skipped": skipped,
        "input_source": "pdex target_mean (raw treated pseudobulk; docs/14 §8 addendum)",
        "n_cells_rule": "harmonic mean(ref_n_cells control, target_membership treated) — docs/14 C1.3",
    }
    if len(df) >= 3:
        fit_re = ols_r2(df["drop_pred_re"].to_numpy(), df["drop_measured"].to_numpy())
        fit_an = ols_r2(df["drop_pred_an"].to_numpy(), df["drop_measured"].to_numpy())
        out["fit_random_effects"] = fit_re
        out["fit_centered_anova"] = fit_an
        out["theorem_1a_r2"] = float(min(fit_re["r2"], fit_an["r2"]))
        out["pearson_r_re"] = float(np.corrcoef(df["drop_pred_re"], df["drop_measured"])[0, 1])
        out["pearson_r_an"] = float(np.corrcoef(df["drop_pred_an"], df["drop_measured"])[0, 1])
    else:
        out["theorem_1a_r2"] = None
    out["per_drug"] = df.to_dict(orient="records")
    # sensitivity (detail only): naive components direction check
    if len(df):
        out["frac_super_ceiling_measured"] = float((df["drop_measured"] > 0).mean())
        out["frac_sigma_u2_gt_gamma2"] = float((df["sigma_u2"] > df["sigma_gamma2"]).mean())
    return out


def _cp10k_log(pb_counts: np.ndarray) -> np.ndarray:
    lib = pb_counts.sum(axis=1, keepdims=True)
    lib = np.where(lib > 0, lib, 1.0)
    return np.log1p(pb_counts / lib * 1e4)


def _batch_delta(pb: pd.DataFrame, cc: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-target log-CP10k delta vs same-batch NTC; drop NTC row."""
    logpb = _cp10k_log(pb.to_numpy(dtype=np.float64))
    ntc = logpb[pb.index.get_loc("Non-Targeting")]
    delta = logpb - ntc[None, :]
    keep = pb.index != "Non-Targeting"
    return pd.DataFrame(delta[keep], index=pb.index[keep], columns=pb.columns), cc.set_index("gene_target").loc[pb.index[keep], "n_cells"].to_numpy()


def run_fdp_violation(data_dir: Path, repo_root: Path) -> dict:
    """C3+C4: X-Atlas whole-line holdout, unweighted LTT & gCRC far-bin FDP."""
    cal_batches = ("HCT116_Batch106", "HCT116_Batch8")
    test_batches = ("HEK293T_Batch30", "HEK293T_Batch74")
    assert_well_disjoint(cal_batches, (), test_batches)

    deltas, ncs, groups = [], [], []
    symbols = None
    for batch in cal_batches + test_batches:
        pb, cc, sym = _load_xatlas_cached(batch, data_dir, repo_root)
        symbols = sym if symbols is None else symbols
        d, nc = _batch_delta(pb, cc)
        deltas.append(d)
        ncs.append(nc)
        groups.append(np.full(len(d), batch))
    # merge batches per line by target mean (docs/14 C3: two batches pooled per line)
    cal = pd.concat(deltas[:2])
    cal_nc = np.concatenate(ncs[:2])
    cal_grp = np.concatenate(groups[:2])
    test = pd.concat(deltas[2:])
    test_nc = np.concatenate(ncs[2:])
    test_grp = np.concatenate(groups[2:])
    cal = cal.groupby(level=0).mean()
    test = test.groupby(level=0).mean()
    # keep targets present with >= 2 cells in at least one batch (sparsity guard,
    # pre-registered as part of C3 aggregation; recorded counts below)
    cal_cells = pd.Series(cal_nc, index=pd.concat(deltas[:2]).index).groupby(level=0).max()
    test_cells = pd.Series(test_nc, index=pd.concat(deltas[2:]).index).groupby(level=0).max()
    cal = cal.loc[cal_cells.loc[cal.index] >= 2]
    test = test.loc[test_cells.loc[test.index] >= 2]

    common_genes = cal.columns.intersection(test.columns)
    x_cal = cal[common_genes].to_numpy()
    x_test = test[common_genes].to_numpy()

    # descriptive proxy truth (docs/14 C3.1); scores s = |delta| (same section)
    def truth_of(x: np.ndarray) -> np.ndarray:
        a = np.abs(x)
        thr = np.quantile(a, 1.0 - DEG_TOP_FRAC, axis=1, keepdims=True)
        return (a >= thr) & (a >= DEG_MIN_ABS)

    t_cal = truth_of(x_cal)
    t_test = truth_of(x_test)
    s_cal = np.abs(x_cal)
    s_test = np.abs(x_test)

    # cosine distance of each test perturbation to the calibration set
    xn_cal = x_cal / np.maximum(np.linalg.norm(x_cal, axis=1, keepdims=True), 1e-12)
    xn_test = x_test / np.maximum(np.linalg.norm(x_test, axis=1, keepdims=True), 1e-12)
    d_cos = 1.0 - (xn_test @ xn_cal.T).max(axis=1)
    far = d_cos > FAR_COS

    calib = calibrate_unweighted(s_cal, t_cal, alpha=ALPHA_FDP)
    ltt = pooled_far_fdp(s_test, t_test, far, calib["ltt_lambda"])
    gcrc = pooled_far_fdp(s_test, t_test, far, calib["gcrc_lambda"])
    violation = bool(
        ltt["far_n_pert"] >= MIN_FAR_PERT
        and ltt["fdp"] > ALPHA_FDP
        and gcrc["fdp"] > ALPHA_FDP
    )

    out = {
        "alpha": ALPHA_FDP,
        "far_cos_threshold": FAR_COS,
        "n_cal_pert": int(len(cal)),
        "n_test_pert": int(len(test)),
        "n_genes_common": int(len(common_genes)),
        "ltt_lambda": calib["ltt_lambda"],
        "gcrc_lambda": calib["gcrc_lambda"],
        "ltt_far": ltt,
        "gcrc_far": gcrc,
        "unweighted_shift_fdp_violation_observed": violation,
        "d_cos_test_quantiles": {
            q: float(np.quantile(d_cos, float(q))) for q in ("0.1", "0.5", "0.9")
        } if len(d_cos) else {},
    }

    # sensitivity grid (detail only)
    sens = []
    for thr in COS_SENSITIVITY:
        f = d_cos > thr
        sens.append(
            {
                "cos_threshold": thr,
                "ltt": pooled_far_fdp(s_test, t_test, f, calib["ltt_lambda"]),
                "gcrc": pooled_far_fdp(s_test, t_test, f, calib["gcrc_lambda"]),
            }
        )
    out["cos_sensitivity"] = sens
    near = ~far
    out["near_bin"] = {
        "ltt": pooled_far_fdp(s_test, t_test, near, calib["ltt_lambda"]),
        "gcrc": pooled_far_fdp(s_test, t_test, near, calib["gcrc_lambda"]),
    }

    # C4 weighted comparator on far test points (one aggregate test weight)
    cal_basal = np.log1p(np.abs(x_cal).mean(axis=1))
    test_basal = np.log1p(np.abs(x_test).mean(axis=1))
    # leave-one-out cosine distance within calibration (exclude self-match)
    sim_cal = xn_cal @ xn_cal.T
    np.fill_diagonal(sim_cal, -np.inf)
    cal_far_dist = 1.0 - sim_cal.max(axis=1)
    feat_cal = np.column_stack([cal_far_dist, cal_basal])
    feat_test_far = np.column_stack([d_cos[far], test_basal[far]])
    if len(feat_test_far):
        w, bw, ess = kmm_weights(feat_cal, feat_test_far)
        out["kmm"] = {
            "bandwidth": bw,
            "ess": ess,
            "max_weight": float(w.max()),
            "n_cal_subsample": int(len(w)),
        }
        # comparator on the SAME deterministic subsample the QP used
        n_full = len(feat_cal)
        if n_full > len(w):
            idx = np.unique(np.linspace(0, n_full - 1, len(w)).astype(int))
        else:
            idx = np.arange(n_full)
        comp = weighted_comparator(
            s_cal[idx], t_cal[idx], w,
            test_scores=s_test[far].mean(axis=0),
            test_is_true=t_test[far].mean(axis=0) >= 0.5,
            test_weight=float(w.mean()),
            alpha=ALPHA_FDP,
        )
        out["weighted_comparator_far"] = comp
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="WellSafe-Cell Gate 0 (docs/14 pre-registered).")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("AI4S_DATA_DIR", "./data")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("AI4S_OUT_DIR", "./outputs")) / "wellsafe_gate0.json")
    args = parser.parse_args()

    t0 = time.time()
    tahoe_bytes = sum(f.stat().st_size for f in (args.data_dir / "raw/tahoe").rglob("*") if f.is_file())

    print("[INFO] Theorem 1A reconciliation (C1+C2)...", flush=True)
    th1a = run_theorem_1a(args.data_dir)
    print(f"[INFO]   drugs used: {th1a['n_drugs_used']}/{th1a['n_drugs_plan']}, R2={th1a['theorem_1a_r2']}", flush=True)

    print("[INFO] FDP violation reproduction (C3+C4)...", flush=True)
    fdp = run_fdp_violation(args.data_dir, REPO_ROOT)
    print(
        f"[INFO]   LTT far FDP={fdp['ltt_far']['fdp']:.4f}, gCRC far FDP={fdp['gcrc_far']['fdp']:.4f}, "
        f"violation={fdp['unweighted_shift_fdp_violation_observed']}",
        flush=True,
    )

    metrics = {
        "theorem_1a_r2": th1a["theorem_1a_r2"],
        "tahoe_disk_gb": tahoe_bytes / 1e9,
        "unweighted_shift_fdp_violation_observed": fdp["unweighted_shift_fdp_violation_observed"],
        "gpu_hours_used": 0.0,
        "wall_seconds": round(time.time() - t0, 1),
        "preregistration": "docs/14_V3.3_WP1-2_预注册_WellSafe_Gate0统计约定_20261130.md",
        "theorem_1a_detail": th1a,
        "fdp_detail": fdp,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[OK] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())