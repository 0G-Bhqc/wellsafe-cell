"""V3.5 public-table dual-track rerun, with hashed inputs and coverage disclosure."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from projects.topo_expr_rc.scripts.run_gate1_v34 import compute_garcia_pareto_diversity_frontier
from scripts.record_run_provenance import ROOT, manifest_for_inputs, run_provenance, sha256

TIER = "real_data_descriptive_baseline"
DEFAULT_PINS = ROOT / "data_manifests" / "cascade_v35_upstream_pins.json"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--coverage-sweep", type=Path, required=True)
    p.add_argument("--a4-json", type=Path, required=True)
    p.add_argument("--pins", type=Path, default=DEFAULT_PINS)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    t0 = time.time()
    g = compute_garcia_pareto_diversity_frontier(args.data_dir)
    cov = json.loads(args.coverage_sweep.read_text(encoding="utf-8"))
    a4 = json.loads(args.a4_json.read_text(encoding="utf-8"))
    pins = json.loads(args.pins.read_text(encoding="utf-8"))
    pin_mismatches = []
    for relative, expected in (pins.get("files") or {}).items():
        pin_path = ROOT / relative
        actual = sha256(pin_path) if pin_path.is_file() else None
        if actual != expected:
            pin_mismatches.append({"path": relative, "expected": expected, "actual": actual})
    raw_pins_ok = not any(
        item["path"] in (pins.get("raw_public_table_files") or []) for item in pin_mismatches
    )
    upstream_pins_ok = not any(
        item["path"] in (pins.get("upstream_result_files") or []) for item in pin_mismatches
    )
    # The Garcia frontier is recomputed directly.  Overath and the LTT sweeps
    # come from authenticated frozen upstream outputs; their raw public tables
    # are hashed as inputs too, but this invocation does not claim to have rerun
    # them.  The distinction is explicit in measurement_mode.
    paths = [
        args.data_dir / "raw/garcia/PRO-35-e70453-s002.csv",
        args.data_dir / "raw/overath/final_dataset.csv",
        args.data_dir / "raw/bits_to_binders/12k_all_metrics.csv",
        args.data_dir / "raw/bits_to_binders/12k_all_results.csv",
        args.a4_json,
        args.coverage_sweep,
        args.pins,
    ]
    # Fail rather than assume a differently named public table has been read.
    ov = a4["datasets"]["overath"]["rows"]
    ov_b1 = float(ov["B1_additive_logistic"]["precision"])
    ov_a2 = float(ov["A2_unlabeled_quantile_match"]["precision"])
    garcia_sweep = cov["per_dataset"]["garcia"]["within_group"]["nested_ltt"]["A1_cascade"]["alpha_sweep"]
    a30 = next(e for e in garcia_sweep if float(e["alpha"]) == 0.30)["binomial"]
    lgo = {}
    for dataset in ("garcia", "overath", "bits_to_binders"):
        entries = cov["per_dataset"][dataset]["leave_group_out"]["nested_ltt"]["A1_cascade"]["alpha_sweep"]
        lgo[dataset] = next(e for e in entries if float(e["alpha"]) == 0.15)["binomial"]
    n_holdout = len(lgo)
    n_nonempty = sum(float(x.get("coverage") or 0.0) > 0 for x in lgo.values())
    n_false = sum(float(x.get("coverage") or 0.0) > 0 and float(x.get("fdr") or 0.0) > 0.15 for x in lgo.values())
    pooled = sum(float(x.get("fdr") or 0.0) * float(x.get("n_selected") or 0.0) for x in lgo.values())
    pooled_selected = sum(float(x.get("n_selected") or 0.0) for x in lgo.values())
    pooled_test = sum(float(x.get("n_test") or 0.0) for x in lgo.values())
    pooled_fdp = pooled / pooled_selected if pooled_selected > 0 else None
    coverage_fraction = n_nonempty / n_holdout
    row_coverage_fraction = pooled_selected / pooled_test if pooled_test > 0 else 0.0
    # Within-cluster coverage is reported separately: it is an in-cluster
    # diagnostic and cannot substitute for cross-cluster risk control.
    within_cluster = cov["per_dataset"]["garcia"]["within_group"]["nested_ltt"]["A1_cascade"]["alpha_sweep"]
    wc_alpha_0_30 = next(e for e in within_cluster if float(e["alpha"]) == 0.30)["binomial"]
    within_cluster_selected = int(wc_alpha_0_30["n_selected"])
    within_cluster_test = int(wc_alpha_0_30["n_test"])
    within_cluster_coverage = wc_alpha_0_30["coverage"]
    payload = {
        "protocol_version": "3.5.0", "project": "cascade_crc", "gate": "gate_1a_v3_5_cpu_dual_track",
        "evidence_tier": TIER,
        "measurement_mode": "direct_garcia_rerun_plus_authenticated_upstream_overath_and_ltt_metrics",
        "garcia_direct_rerun_measured": True,
        "raw_public_table_inputs_authenticated": bool(raw_pins_ok),
        "upstream_results_authenticated": bool(upstream_pins_ok),
        "pin_mismatches": pin_mismatches,
        "pins_file": str(args.pins),
        "full_original_tables_rerun_claimed": False,
        "gpu_hours_used": 0.0, "wall_seconds": round(time.time() - t0, 2),
        "same_feature_logistic_regression_b1_must_be_explicit_baseline": True,
        "garcia_15pct_equal_quota_precision_gain_over_b1_min_relative": g["a2_precision_gain_over_b1_relative"],
        "overath_15pct_equal_quota_precision_gain_over_b1_min_relative": (ov_a2 - ov_b1) / max(ov_b1, 1e-9),
        "garcia_pareto_diversity_phi_0_20_beta_recall_gain_over_a2_min_relative": g["phi_0_20_beta_recall_gain_over_a2_relative"],
        "within_cluster_iid_ltt_empirical_fdr_max_at_alpha_0_30": float(a30["fdr"]),
        "unanchored_holdout_false_certificate_rate_at_alpha_0_15_max": (n_false / max(n_holdout, 1)) if n_nonempty else None,
        "holdout_certificate_coverage_fraction": coverage_fraction,
        "holdout_row_coverage_fraction": row_coverage_fraction,
        "holdout_total_selected": int(pooled_selected),
        "holdout_pooled_fdp_estimate": pooled_fdp,
        "holdout_risk_control_evaluable": bool(pooled_selected >= 5 and n_nonempty >= 1 and pooled_fdp is not None),
        "track_2b_budget_garcia_pareto": g,
        "track_2b_cert_adaptive_ltt": {
            "garcia_within_cluster_alpha_0_30": a30, "unanchored_holdout_alpha_0_15_by_dataset": lgo,
            "n_holdout_datasets": n_holdout,
            "n_nonempty_holdout_certificate_datasets": n_nonempty,
            "n_false_certificate_datasets": n_false,
            "coverage_fraction": coverage_fraction,
            "row_coverage_fraction": row_coverage_fraction,
            "total_selected": int(pooled_selected),
            "pooled_fdp_estimate": pooled_fdp,
            "within_cluster_garcia_alpha_0_30": {
                "n_selected": within_cluster_selected,
                "n_test": within_cluster_test,
                "coverage": within_cluster_coverage,
            },
            "coverage_caveat": "Zero false certificates among zero-coverage/abstained datasets is not evidence of useful coverage.",
        },
        "upstream_result_inputs": [str(args.a4_json), str(args.coverage_sweep)],
        "raw_public_table_inputs": [str(path) for path in paths[:4]],
        **manifest_for_inputs(paths, TIER),
        **run_provenance(
            seed=42,
            code_files=[Path(__file__), Path(__file__).with_name("run_gate1_v34.py"), Path(__file__).with_name("run_a4.py")],
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] V3.5 public-table descriptive result: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
