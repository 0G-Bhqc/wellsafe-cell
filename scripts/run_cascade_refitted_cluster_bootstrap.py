#!/usr/bin/env python3
"""Standalone refitted standard cluster bootstrap for Cascade Track 2a / Track 2b-Budget.

Unlike the historical V3.4 fixed-score cluster resampling (which kept OOF scores
fixed and retained original cluster identifiers when copies were drawn, merging
them inside quota/percentile steps), this diagnostic:
  1. Samples whole clusters with replacement;
  2. Assigns distinct synthetic cluster IDs ``0..G-1`` to drawn copies so equal
     quotas never merge repeated copies; and
  3. Refits fold-internal preprocessing (median imputation, centering, scaling),
     ``B1`` additive logistic regression, and ``A1`` staged log-cascade on
     out-of-original-cluster training rows in every bootstrap draw.

Does not modify frozen V3.5 protocols, point estimates, or HOLD 16/22 status.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.scripts.run_a4 import (  # noqa: E402
    MIN_TRAIN_ROWS,
    _apply_standardizer,
    _fit_standardizer,
    build_raw_features,
)
from projects.topo_expr_rc.scripts.run_coverage_sweep import _load_overath  # noqa: E402
from projects.topo_expr_rc.scripts.run_gate1a import (  # noqa: E402
    PARTICIPATION,
    _load_b2b,
    _load_garcia,
)
from projects.topo_expr_rc.src.calibration import group_quantile_quotas  # noqa: E402
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_B2B,
    FEATURE_SPECS_GARCIA,
    FEATURE_SPECS_OVERATH,
    additive_score,
    fit_additive_logistic,
    fit_staged_cascade,
)
from projects.topo_expr_rc.src.selection import select_with_quotas, top_k_global  # noqa: E402

_WORKER_STATE: dict[str, object] = {}


def _init_worker(
    cluster_X: list[np.ndarray],
    cluster_k: list[np.ndarray],
    cluster_y: list[np.ndarray],
    n_stages: int,
) -> None:
    _WORKER_STATE["X"] = cluster_X
    _WORKER_STATE["k"] = cluster_k
    _WORKER_STATE["y"] = cluster_y
    _WORKER_STATE["n_stages"] = n_stages


def _score_cluster_multiset(
    drawn_orig_ids: np.ndarray,
    cluster_X: list[np.ndarray],
    cluster_k: list[np.ndarray],
    cluster_y: list[np.ndarray],
    n_stages: int,
) -> tuple[dict[str, float], int]:
    """Fit out-of-original-cluster B1 & A1 models and evaluate B1, A1, A2 at 15%."""
    uniq_orig = np.unique(drawn_orig_ids)
    model_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]] = {}
    excluded_orig: set[int] = set()

    for orig_g in uniq_orig:
        tr_indices = [int(c) for c in drawn_orig_ids if int(c) != int(orig_g)]
        if not tr_indices:
            excluded_orig.add(int(orig_g))
            continue
        X_tr_raw = np.vstack([cluster_X[c] for c in tr_indices])
        k_tr_all = np.concatenate([cluster_k[c] for c in tr_indices])
        y_tr_all = np.concatenate([cluster_y[c] for c in tr_indices])
        keep = k_tr_all >= 0
        if int(keep.sum()) < MIN_TRAIN_ROWS:
            excluded_orig.add(int(orig_g))
            continue
        k_tr = k_tr_all[keep]
        y_tr = y_tr_all[keep]
        if len(np.unique(k_tr)) < 2 or len(np.unique(y_tr)) < 2:
            excluded_orig.add(int(orig_g))
            continue
        med, mu, sd = _fit_standardizer(X_tr_raw[keep])
        X_tr = _apply_standardizer(X_tr_raw[keep], med, mu, sd)
        b1_w = fit_additive_logistic(X_tr, y_tr.astype(float), l2=1e-3)
        a1_mod = fit_staged_cascade(X_tr, k_tr, n_stages, l2=1e-3)
        model_cache[int(orig_g)] = (med, mu, sd, b1_w, a1_mod)

    s_b1_parts: list[np.ndarray] = []
    s_a1_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    syn_g_parts: list[np.ndarray] = []
    n_excluded_copies = 0

    for syn_id, orig_g in enumerate(drawn_orig_ids):
        og = int(orig_g)
        if og in excluded_orig:
            n_excluded_copies += 1
            continue
        med, mu, sd, b1_w, a1_mod = model_cache[og]
        X_te = _apply_standardizer(cluster_X[og], med, mu, sd)
        s_b1_parts.append(additive_score(X_te, b1_w))
        s_a1_parts.append(a1_mod.score(X_te))
        y_parts.append(cluster_y[og])
        syn_g_parts.append(np.full(len(cluster_y[og]), syn_id, dtype=np.int64))

    s_b1 = np.concatenate(s_b1_parts)
    s_a1 = np.concatenate(s_a1_parts)
    yy = np.concatenate(y_parts).astype(bool)
    syn_g = np.concatenate(syn_g_parts)

    k_budget = int(round(PARTICIPATION * len(yy)))
    m_b1 = top_k_global(s_b1, k_budget)
    m_a1 = top_k_global(s_a1, k_budget)
    quotas = group_quantile_quotas(s_a1, syn_g, PARTICIPATION)
    m_a2 = select_with_quotas(s_a1, syn_g, quotas)

    p_b1 = float(yy[m_b1].mean())
    p_a1 = float(yy[m_a1].mean())
    p_a2 = float(yy[m_a2].mean())
    return {
        "B1": p_b1,
        "A1": p_a1,
        "A2": p_a2,
        "A2_minus_A1": p_a2 - p_a1,
        "A1_minus_B1": p_a1 - p_b1,
        "A2_minus_B1": p_a2 - p_b1,
    }, n_excluded_copies


def _run_draw_task(drawn_orig_ids: np.ndarray) -> tuple[dict[str, float], int]:
    return _score_cluster_multiset(
        drawn_orig_ids,
        _WORKER_STATE["X"],  # type: ignore[arg-type]
        _WORKER_STATE["k"],  # type: ignore[arg-type]
        _WORKER_STATE["y"],  # type: ignore[arg-type]
        _WORKER_STATE["n_stages"],  # type: ignore[arg-type]
    )


def _load_dataset_clusters(
    name: str, data_dir: str
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str], int]:
    if name == "garcia":
        df, _, k, y, groups, n_stages = _load_garcia(data_dir)
        raw_X = build_raw_features(df, FEATURE_SPECS_GARCIA)
    elif name == "overath":
        df, _, k, y, groups, n_stages = _load_overath(data_dir)
        raw_X = build_raw_features(df, FEATURE_SPECS_OVERATH)
    elif name == "bits_to_binders":
        df, _, k, y, groups, n_stages = _load_b2b(data_dir)
        raw_X = build_raw_features(df, FEATURE_SPECS_B2B)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    uniq_names = list(pd.unique(groups))
    groups_arr = np.asarray(groups)
    cluster_X = [raw_X[groups_arr == g] for g in uniq_names]
    cluster_k = [np.asarray(k, dtype=np.int64)[groups_arr == g] for g in uniq_names]
    cluster_y = [np.asarray(y, dtype=bool)[groups_arr == g] for g in uniq_names]
    return cluster_X, cluster_k, cluster_y, [str(g) for g in uniq_names], int(n_stages)


def _summarize_contrast(values: list[float], point_contrast: float) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "point_contrast": float(point_contrast),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95_low": float(np.percentile(arr, 2.5)),
        "ci95_high": float(np.percentile(arr, 97.5)),
        "prob_positive": float((arr > 0.0).mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--a4-json", type=Path, default=Path("outputs/cascade_a4.json"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(".cache_local/cascade_refitted_cluster_bootstrap_v3_5.json"),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("manuscripts/v3_5_tables/table4_refitted_cluster_bootstrap.csv"),
    )
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    a4 = json.loads(args.a4_json.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.seed)
    results: dict[str, object] = {
        "analysis": "Refitted standard cluster bootstrap (out-of-original-cluster fits; distinct synthetic cluster IDs)",
        "rounds_target": int(args.rounds),
        "seed": int(args.seed),
        "participation": PARTICIPATION,
        "datasets": {},
    }
    csv_rows: list[list[object]] = []

    for ds_name in ("garcia", "overath", "bits_to_binders"):
        t0 = time.time()
        cX, ck, cy, cnames, n_stages = _load_dataset_clusters(ds_name, str(args.data_dir))
        n_clusters = len(cnames)

        # Exact unresampled parity check against outputs/cascade_a4.json.
        base_metrics, base_excl = _score_cluster_multiset(
            np.arange(n_clusters, dtype=np.int64), cX, ck, cy, n_stages
        )
        assert base_excl == 0, f"{ds_name} excluded {base_excl} baseline clusters"
        a4_rows = a4["datasets"][ds_name]["rows"]
        assert abs(base_metrics["B1"] - a4_rows["B1_additive_logistic"]["precision"]) < 1e-12
        assert abs(base_metrics["A1"] - a4_rows["A1_log_cascade_global_eq"]["precision"]) < 1e-12
        assert abs(base_metrics["A2"] - a4_rows["A2_unlabeled_quantile_match"]["precision"]) < 1e-12

        valid_draws: list[np.ndarray] = []
        n_skipped_degenerate = 0
        while len(valid_draws) < args.rounds:
            draw = rng.integers(0, n_clusters, size=n_clusters, dtype=np.int64)
            if len(np.unique(draw)) < 2:
                n_skipped_degenerate += 1
                continue
            valid_draws.append(draw)

        if args.workers > 1:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(cX, ck, cy, n_stages),
            ) as pool:
                draw_outputs = list(pool.map(_run_draw_task, valid_draws))
        else:
            _init_worker(cX, ck, cy, n_stages)
            draw_outputs = [_run_draw_task(d) for d in valid_draws]

        contrasts = ("A2_minus_A1", "A1_minus_B1", "A2_minus_B1")
        summary: dict[str, dict[str, float]] = {}
        for cname in contrasts:
            vals = [item[0][cname] for item in draw_outputs]
            summary[cname] = _summarize_contrast(vals, base_metrics[cname])
            s = summary[cname]
            csv_rows.append(
                [
                    ds_name,
                    cname,
                    args.rounds,
                    s["point_contrast"],
                    s["mean"],
                    s["sd"],
                    s["ci95_low"],
                    s["ci95_high"],
                    s["prob_positive"],
                ]
            )

        n_draws_with_excl = sum(1 for _, ex in draw_outputs if ex > 0)
        elapsed = round(time.time() - t0, 2)
        results["datasets"][ds_name] = {  # type: ignore[index]
            "n_clusters": n_clusters,
            "n_valid_draws": len(draw_outputs),
            "n_skipped_degenerate": n_skipped_degenerate,
            "n_draws_with_excluded_folds": n_draws_with_excl,
            "wall_seconds": elapsed,
            "baseline_precision": {
                "B1": base_metrics["B1"],
                "A1": base_metrics["A1"],
                "A2": base_metrics["A2"],
            },
            "contrasts": summary,
        }
        print(
            f"[OK] {ds_name}: rounds={len(draw_outputs)}, excl_draws={n_draws_with_excl}, "
            f"wall={elapsed}s | A2-A1={summary['A2_minus_A1']['ci95_low']:.4f}..{summary['A2_minus_A1']['ci95_high']:.4f} "
            f"| A1-B1={summary['A1_minus_B1']['ci95_low']:.4f}..{summary['A1_minus_B1']['ci95_high']:.4f}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "contrast",
                "n_draws",
                "point_contrast",
                "bootstrap_mean",
                "bootstrap_sd",
                "ci95_low",
                "ci95_high",
                "prob_positive",
            ]
        )
        writer.writerows(csv_rows)
    print(f"[DONE] Wrote {args.out_json} and {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
