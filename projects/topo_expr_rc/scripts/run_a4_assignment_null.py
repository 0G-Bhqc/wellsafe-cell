#!/usr/bin/env python3
"""Assignment null for the A4-block stage partition.

The A4-block result depends on *which* features are assigned to *which* stage.
Given block sizes, there are only 60 admissible Garcia assignments and 15 B2B
assignments, so this script enumerates the full family (no sampling) and reports
where the frozen domain assignment sits in the null distribution of

* global top-15% precision,
* macro within-cluster AUC (equal weight per evaluable cluster),
* tie-aware AP.

Every assignment is refitted with the same fold-internal preprocessing and
strict leave-one-cluster-out protocol as ``run_a4.py``.

Run from the repo root::

    py -m projects.topo_expr_rc.scripts.run_a4_assignment_null
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.scripts.run_a4 import (  # noqa: E402
    MIN_TRAIN_ROWS,
    PARTICIPATION,
    _apply_standardizer,
    _fit_standardizer,
    _load_b2b,
    _load_garcia,
    _rank_auc,
    _sanitize,
    average_precision_tie_aware,
    build_raw_features,
)
from projects.topo_expr_rc.src.a4 import (  # noqa: E402
    STAGE_FEATURE_BLOCKS_B2B,
    STAGE_FEATURE_BLOCKS_GARCIA,
    fit_staged_cascade_blocks,
    resolve_stage_blocks,
)
from projects.topo_expr_rc.src.cascade_model import (  # noqa: E402
    FEATURE_SPECS_B2B,
    FEATURE_SPECS_GARCIA,
)
from projects.topo_expr_rc.src.selection import top_k_global  # noqa: E402


def _enumerate_assignments(n_features: int, sizes: tuple[int, ...]):
    """All distinct ordered partitions of features into blocks of ``sizes``."""
    if any(size <= 0 for size in sizes):
        raise ValueError("Block sizes must be positive.")
    if sum(sizes) != n_features:
        raise ValueError(
            f"Block sizes sum to {sum(sizes)} but there are {n_features} features; "
            "the partition would omit or duplicate a feature."
        )
    seen = set()
    out = []
    for perm in itertools.permutations(range(n_features)):
        blocks = []
        pos = 0
        for size in sizes:
            blocks.append(tuple(sorted(perm[pos : pos + size])))
            pos += size
        key = tuple(blocks)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _block_scores(raw_X, stage_outcome, groups, blocks):
    n = len(groups)
    score = np.full(n, np.nan)
    for group in pd.unique(groups):
        test = groups == group
        train = (~test) & (stage_outcome >= 0)
        if train.sum() < MIN_TRAIN_ROWS or len(np.unique(stage_outcome[train])) < 2:
            continue
        med, mu, sd = _fit_standardizer(raw_X[train])
        Xtr = _apply_standardizer(raw_X[train], med, mu, sd)
        Xte = _apply_standardizer(raw_X[test], med, mu, sd)
        model = fit_staged_cascade_blocks(Xtr, stage_outcome[train], blocks)
        score[test] = model.score(Xte)
    return score


def _macro_auc(y, score, groups):
    aucs = []
    for group in np.unique(groups):
        m = groups == group
        yy = np.asarray(y, dtype=bool)[m]
        if m.sum() < 10 or yy.sum() == 0 or yy.sum() == len(yy):
            continue
        aucs.append(_rank_auc(yy, score[m]))
    return float(np.mean(aucs)) if aucs else None


def _summarise(y, score, groups):
    """Metrics on scored rows only; excluded groups stay NaN in ``score``."""
    scored = np.isfinite(score)
    yy = np.asarray(y, dtype=bool)[scored]
    ss = np.asarray(score, dtype=np.float64)[scored]
    gg = np.asarray(groups)[scored]
    k = int(round(PARTICIPATION * len(yy)))
    mask = top_k_global(ss, k)
    return {
        "n_scored": int(len(yy)),
        "precision_at_15pct": float(yy[mask].mean()) if mask.any() else 0.0,
        "macro_within_cluster_auc": _macro_auc(yy, ss, gg),
        "average_precision_tie_aware": average_precision_tie_aware(yy, ss),
    }


def _run_table(name, raw_X, stage_outcome, y, groups, blocks):
    sizes = tuple(len(block) for block in blocks)
    assignments = _enumerate_assignments(raw_X.shape[1], sizes)
    observed = tuple(tuple(sorted(block)) for block in blocks)
    observed_score = _block_scores(raw_X, stage_outcome, groups, blocks)
    observed_metrics = _summarise(y, observed_score, groups)

    rows = []
    for assignment in assignments:
        score = _block_scores(raw_X, stage_outcome, groups, assignment)
        metrics = _summarise(y, score, groups)
        metrics["assignment"] = [list(block) for block in assignment]
        metrics["is_observed"] = assignment == observed
        rows.append(metrics)

    out = {
        "dataset": name,
        "n_features": int(raw_X.shape[1]),
        "block_sizes": list(sizes),
        "n_assignments": len(assignments),
        "observed_assignment": [list(block) for block in observed],
        "observed": observed_metrics,
        "null": {},
        "note": (
            "All admissible assignments enumerated exactly; null includes the observed "
            "assignment. Refits use the same strict fold-internal protocol as run_a4."
        ),
    }
    for key in ("precision_at_15pct", "macro_within_cluster_auc", "average_precision_tie_aware"):
        vals = np.asarray(
            [r[key] for r in rows if r[key] is not None], dtype=np.float64
        )
        obs = observed_metrics[key]
        out["null"][key] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "q95": float(np.percentile(vals, 95)),
            "observed_percentile": (
                None if obs is None else float((vals <= obs).mean())
            ),
            "one_sided_p_ge_observed": (
                None if obs is None else float((vals >= obs).mean())
            ),
        }
    out["assignments"] = rows
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Enumerate the A4-block assignment null.")
    parser.add_argument("--data-dir", default=os.environ.get("AI4S_DATA_DIR", "./data"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_dir = Path(os.environ.get("AI4S_OUT_DIR", "./outputs"))
    out_path = Path(args.out) if args.out else out_dir / "cascade_a4_assignment_null.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gdf, _, gk, gy, gg, _ = _load_garcia(args.data_dir)
    gblocks = resolve_stage_blocks(
        tuple(name for name, _ in FEATURE_SPECS_GARCIA), STAGE_FEATURE_BLOCKS_GARCIA
    )
    garcia = _run_table(
        "garcia",
        build_raw_features(gdf, FEATURE_SPECS_GARCIA),
        gk,
        gy,
        gg,
        gblocks,
    )

    bdf, _, bk, by, bg, _ = _load_b2b(args.data_dir)
    bblocks = resolve_stage_blocks(
        tuple(name for name, _ in FEATURE_SPECS_B2B), STAGE_FEATURE_BLOCKS_B2B
    )
    b2b = _run_table(
        "bits_to_binders",
        build_raw_features(bdf, FEATURE_SPECS_B2B),
        bk,
        by,
        bg,
        bblocks,
    )

    payload = {
        "analysis": "A4-block stage-assignment null (post-hoc diagnostic)",
        "participation": PARTICIPATION,
        "gpu_hours_used": 0.0,
        "per_dataset": {"garcia": garcia, "bits_to_binders": b2b},
        "notes": [
            "The full admissible assignment family is enumerated, not sampled.",
            "The frozen domain assignment is one point in this family; a high percentile means the exact assignment matters, a middling percentile means it does not.",
            "B2B's partition is semantically forced by column names; its null narrows the set of plausible alternatives.",
        ],
    }
    out_path.write_text(json.dumps(_sanitize(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[WRITE] {out_path}")
    for ds in (garcia, b2b):
        n = ds["null"]
        print(
            f"== {ds['dataset']}: assignments={ds['n_assignments']} "
            f"obs P={ds['observed']['precision_at_15pct']:.3f} "
            f"(pct {n['precision_at_15pct']['observed_percentile']:.3f}), "
            f"obs AUC={ds['observed']['macro_within_cluster_auc']:.3f} "
            f"(pct {n['macro_within_cluster_auc']['observed_percentile']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
