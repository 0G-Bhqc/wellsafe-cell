"""Real Replogle K562 <-> RPE1 seen-target cross-lineage baseline (descriptive).

The source H5AD X matrices contain signed, normalized pseudobulk effects. They
are not raw nonnegative expression, and obs fold_expr is scalar metadata rather
than per-gene DEG truth. Consequently this module does not claim Theorem 1B
physical-floor validity, cell-eval2, SE+ST performance, or neural-backbone
execution.

The task is deliberately **seen-target cross-lineage transfer**, not unseen-
target generalization: the same canonical target is measured in both lineages,
but every target-level truth row held out for testing is excluded from model
fitting, calibration and hyper-parameter selection.  Guide rows are aggregated
to one canonical Ensembl target before splitting, so no target group can leak
across folds through a second guide.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from projects.regulon_rank_cp.src.ingest import load_replogle
from scripts.record_run_provenance import manifest_for_inputs, run_provenance

TARGET_RE = re.compile(r"^\d+_(?P<symbol>[^_]+)_(?P<middle>.*)_(?P<ensg>ENSG\d+)$")
MIN_CELLS_FILTERED = 20
NON_TARGETING = "non-targeting"
SPLIT_SEED = 3501
SPLIT_FOLDS = (("train", 6), ("calibration", 2), ("test", 2))  # 60/20/20 target-level split


def canonical_target_id(obs_name: str) -> str | None:
    """Return the canonical Ensembl target id, or None for controls/unmapped rows.

    Replogle obs_names contain either a guide token (``P1P2``) or a transcript
    token (``ENST...``) between the target symbol and the target Ensembl id.
    The final Ensembl id is the stable target grouping key; symbols are not
    unique and must not be used for aggregation.
    """
    if NON_TARGETING in obs_name:
        return None
    match = TARGET_RE.match(obs_name)
    return match.group("ensg") if match is not None else None


def read_real_context(lineage: str, data_dir: Path) -> dict[str, object]:
    """Read actual X, reject non-finite/control rows, and aggregate by target.

    The aggregation is an unweighted mean over retained guide rows for the same
    canonical target.  Cell counts are retained for QC but are not used to
    reweight the effect; that choice is explicit rather than silently tuned.
    """
    ad = load_replogle(lineage, data_dir)
    x = np.asarray(ad.X, dtype=np.float64)
    genes = ad.var_names.astype(str).to_numpy()
    if len(set(genes.tolist())) != len(genes):
        raise ValueError(f"{lineage}: Ensembl var_names must be unique; refusing arbitrary symbol aggregation.")
    n_input_columns = len(genes)
    nonfinite = ~np.isfinite(x)
    n_nonfinite_entries = int(nonfinite.sum())
    # Replogle's normalized signed pseudobulk contains a small number of +inf
    # gene columns.  Dropping a whole perturbation row for any inf entry would
    # silently delete thousands of otherwise measured targets, so drop the
    # affected gene columns explicitly and report the count.
    nonfinite_columns = nonfinite.any(axis=0)
    x = x[:, ~nonfinite_columns]
    genes = genes[~nonfinite_columns]
    if x.shape[1] < 100:
        raise ValueError(f"{lineage}: too few finite gene columns after inf-column removal.")
    obs_names = ad.obs_names.astype(str).to_numpy()
    target_ids = np.array([canonical_target_id(name) for name in obs_names], dtype=object)
    controls = np.array([NON_TARGETING in name for name in obs_names], dtype=bool)
    mapped = np.array([target is not None for target in target_ids], dtype=bool)
    counts = pd.to_numeric(ad.obs["num_cells_filtered"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(x).all(axis=1)
    counts_ok = np.isfinite(counts) & (counts >= MIN_CELLS_FILTERED)
    control_rows = finite & controls
    unmapped_rows = finite & ~controls & ~mapped
    count_qc_rows = finite & ~controls & mapped & ~counts_ok
    keep = finite & ~controls & mapped & counts_ok
    if int(keep.sum()) < 100:
        raise ValueError(f"{lineage}: insufficient real target rows after finite/control/QC filtering.")
    retained_targets = np.asarray(target_ids[keep], dtype=str)
    retained_x = x[keep]
    unique_targets, inverse = np.unique(retained_targets, return_inverse=True)
    sums = np.zeros((len(unique_targets), retained_x.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, retained_x)
    guide_counts = np.bincount(inverse, minlength=len(unique_targets)).astype(np.int64)
    if np.any(guide_counts <= 0):
        raise ValueError(f"{lineage}: empty target group after aggregation.")
    matrix = sums / guide_counts[:, None]
    cells_per_target = np.bincount(inverse, weights=counts[keep], minlength=len(unique_targets))
    accounted = (
        int((~finite).sum()) + int(control_rows.sum()) + int(unmapped_rows.sum()) + int(count_qc_rows.sum()) + int(keep.sum())
    )
    if accounted != len(x):
        raise ValueError(f"{lineage}: QC categories do not reconcile to input rows ({accounted} != {len(x)}).")
    return {
        "matrix": matrix,
        "genes": genes,
        "target_ids": unique_targets.astype(str),
        "guide_counts": guide_counts,
        "n_input_rows": len(x),
        "n_input_columns": int(n_input_columns),
        "n_nonfinite_entries_removed": n_nonfinite_entries,
        "n_nonfinite_gene_columns_removed": int(nonfinite_columns.sum()),
        "n_nonfinite_rows_removed": int((~finite).sum()),
        "n_control_rows_removed": int(control_rows.sum()),
        "n_unmapped_target_rows_removed": int(unmapped_rows.sum()),
        "n_count_qc_rows_removed": int(count_qc_rows.sum()),
        "n_rows_retained": int(keep.sum()),
        "n_genes_retained": int(len(genes)),
        "n_targets": int(len(unique_targets)),
        "n_duplicate_target_groups": int((guide_counts > 1).sum()),
        "max_guide_rows_per_target": int(guide_counts.max()),
        "median_cells_per_target": float(np.median(cells_per_target)),
        "aggregation": "unweighted_mean_over_retained_guide_rows",
        "nonfinite_handling": "drop_nonfinite_gene_columns_then_row_finite_check",
    }


def align_real_contexts(source: dict[str, object], target: dict[str, object]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align both contexts on the unique shared Ensembl gene ids."""
    genes = sorted(set(source["genes"]) & set(target["genes"]))
    if len(genes) < 100:
        raise ValueError("Insufficient shared real named genes.")
    si = pd.Index(source["genes"]).get_indexer(genes)
    ti = pd.Index(target["genes"]).get_indexer(genes)
    return np.asarray(source["matrix"])[:, si], np.asarray(target["matrix"])[:, ti], genes


def _target_fold(target_id: str, seed: int) -> str:
    value = int(hashlib.sha256(f"{seed}:{target_id}".encode()).hexdigest()[:8], 16) % 10
    if value < 6:
        return "train"
    if value < 8:
        return "calibration"
    return "test"


def split_target_ids(target_ids: list[str], seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    """Stable target-level 60/20/20 split; no guide row can cross a fold."""
    folds = {target_id: _target_fold(target_id, seed) for target_id in target_ids}
    out = {"train": [], "calibration": [], "test": []}
    for target_id in sorted(target_ids):
        out[folds[target_id]].append(target_id)
    return out


def _split_digest(target_ids: list[str], seed: int = SPLIT_SEED) -> str:
    folds = {target_id: _target_fold(target_id, seed) for target_id in target_ids}
    body = "\n".join(f"{folds[target_id]}\t{target_id}" for target_id in sorted(target_ids))
    return hashlib.sha256(body.encode()).hexdigest()


def _target_index_map(target_ids: np.ndarray) -> dict[str, int]:
    return {str(target): index for index, target in enumerate(target_ids)}


def _target_correlations(pred: np.ndarray, reference: np.ndarray) -> np.ndarray:
    out = np.full(pred.shape[0], np.nan, dtype=np.float64)
    for i in range(pred.shape[0]):
        if np.std(pred[i]) > 1e-12 and np.std(reference[i]) > 1e-12:
            out[i] = float(np.corrcoef(pred[i], reference[i])[0, 1])
    return out


def _metrics(pred: np.ndarray, reference: np.ndarray) -> dict[str, object]:
    if pred.shape != reference.shape:
        raise ValueError("Prediction/reference shape mismatch.")
    if not np.isfinite(pred).all() or not np.isfinite(reference).all():
        raise ValueError("Non-finite prediction or reference; refusing a metric.")
    residual = pred - reference
    pooled = float(np.corrcoef(pred.ravel(), reference.ravel())[0, 1]) if np.std(pred) > 0 and np.std(reference) > 0 else None
    per_target = _target_correlations(pred, reference)
    finite_profiles = per_target[np.isfinite(per_target)]
    k = min(50, pred.shape[1])
    p_top = np.argsort(-np.abs(pred), axis=1, kind="stable")[:, :k]
    t_top = np.argsort(-np.abs(reference), axis=1, kind="stable")[:, :k]
    jaccard = [
        len(set(a) & set(b)) / len(set(a) | set(b))
        for a, b in zip(p_top, t_top)
    ]
    return {
        "n_test_targets": int(pred.shape[0]),
        "pooled_pearson": pooled,
        "mean_target_pearson": float(finite_profiles.mean()) if finite_profiles.size else None,
        "median_target_pearson": float(np.median(finite_profiles)) if finite_profiles.size else None,
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "top50_jaccard": float(np.mean(jaccard)),
        "n_targets_with_defined_correlation": int(finite_profiles.size),
    }


def _bootstrap_mean_ci(values: np.ndarray, seed: int, rounds: int = 1000) -> list[float] | None:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.choice(finite, size=(rounds, finite.size), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def _randomized_svd(matrix: np.ndarray, rank: int, seed: int, n_iter: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rank = min(rank, matrix.shape[0], matrix.shape[1])
    if rank <= 0:
        raise ValueError("Requested rank must be positive.")
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(matrix @ rng.normal(size=(matrix.shape[1], rank)))
    for _ in range(n_iter):
        q, _ = np.linalg.qr(matrix @ (matrix.T @ q))
    small = q.T @ matrix
    u, singular, vt = np.linalg.svd(small, full_matrices=False)
    return q @ u[:, :rank], singular[:rank], vt[:rank]


def _fit_pca_ridge(
    source_train: np.ndarray,
    target_train: np.ndarray,
    rank: int,
    lam: float,
    seed: int,
) -> dict[str, object]:
    """Fit a fixed-rank source -> target linear transfer on training targets only."""
    source_mean = source_train.mean(axis=0)
    source_scale = np.maximum(source_train.std(axis=0), 0.05)
    target_mean = target_train.mean(axis=0)
    z = (source_train - source_mean) / source_scale
    _, _, vt = _randomized_svd(z, rank, seed)
    scores = z @ vt.T
    target_residual = target_train - target_mean
    coef = np.linalg.solve(scores.T @ scores + lam * np.eye(rank), scores.T @ target_residual)
    return {
        "source_mean": source_mean,
        "source_scale": source_scale,
        "target_mean": target_mean,
        "vt": vt,
        "coef": coef,
    }


def _predict_pca_ridge(model: dict[str, object], source: np.ndarray) -> np.ndarray:
    return ((source - model["source_mean"]) / model["source_scale"]) @ model["vt"].T @ model["coef"] + model["target_mean"]


def _fit_gene_affine(source_train: np.ndarray, target_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene affine source-effect calibration, fitted on training targets."""
    source_mean = source_train.mean(axis=0)
    target_mean = target_train.mean(axis=0)
    source_centered = source_train - source_mean
    target_centered = target_train - target_mean
    variance = np.mean(source_centered ** 2, axis=0)
    covariance = np.mean(source_centered * target_centered, axis=0)
    positive = variance[variance > 0]
    ridge = 0.05 * float(np.median(positive)) if positive.size else 1.0
    slope = covariance / (variance + ridge)
    intercept = target_mean - slope * source_mean
    return slope, intercept


def _select_pca_hyperparameters(
    source_fit: np.ndarray,
    target_fit: np.ndarray,
    source_cal: np.ndarray,
    target_cal: np.ndarray,
    seed: int,
) -> dict[str, object]:
    """Select rank/ridge on calibration targets only, never on held-out targets."""
    best: dict[str, object] | None = None
    for rank in (5, 10, 20):
        for lam in (1.0, 10.0, 100.0, 1000.0):
            model = _fit_pca_ridge(source_fit, target_fit, rank, lam, seed)
            predicted = _predict_pca_ridge(model, source_cal)
            score = _metrics(predicted, target_cal)["mean_target_pearson"]
            if score is None or not np.isfinite(score):
                continue
            candidate = {
                "rank": rank,
                "ridge_lambda": lam,
                "selection_metric": "calibration_mean_target_pearson",
                "calibration_mean_target_pearson": float(score),
            }
            if best is None or float(score) > float(best["calibration_mean_target_pearson"]):
                best = candidate
    if best is None:
        raise ValueError("No finite PCA-ridge calibration score; refusing to select a model.")
    return best


def _paired_delta(first: np.ndarray, second: np.ndarray, seed: int) -> dict[str, object]:
    mask = np.isfinite(first) & np.isfinite(second)
    if int(mask.sum()) < 2:
        return {"mean_target_pearson_delta": None, "ci95": None}
    delta = first[mask] - second[mask]
    return {
        "mean_target_pearson_delta": float(delta.mean()),
        "ci95": _bootstrap_mean_ci(delta, seed),
    }


def real_direction(source: dict[str, object], target: dict[str, object], seed: int) -> dict[str, object]:
    """Evaluate seen-target cross-lineage transfer with target-held-out truth."""
    source_x, target_x, genes = align_real_contexts(source, target)
    source_ids = np.asarray(source["target_ids"], dtype=str)
    target_ids = np.asarray(target["target_ids"], dtype=str)
    source_index = _target_index_map(source_ids)
    target_index = _target_index_map(target_ids)
    shared = sorted(set(source_index) & set(target_index))
    if len(shared) < 60:
        raise ValueError("Insufficient shared canonical targets for target-level cross-lineage evaluation.")
    source_rows = np.array([source_index[target] for target in shared], dtype=int)
    target_rows = np.array([target_index[target] for target in shared], dtype=int)
    source_shared = source_x[source_rows]
    target_shared = target_x[target_rows]

    splits = split_target_ids(shared, seed=SPLIT_SEED)
    train_ids = splits["train"] + splits["calibration"]
    test_ids = splits["test"]
    if not test_ids:
        raise ValueError("Target-level split produced no held-out targets.")
    train_rows = np.array([shared.index(target) for target in train_ids], dtype=int)
    fit_rows = np.array([shared.index(target) for target in splits["train"]], dtype=int)
    cal_rows = np.array([shared.index(target) for target in splits["calibration"]], dtype=int)
    test_rows = np.array([shared.index(target) for target in test_ids], dtype=int)
    if set(test_ids) & set(train_ids) or set(test_ids) & set(splits["calibration"]):
        raise ValueError("Target-level split leaked held-out targets into fit/calibration.")
    if set(splits["train"]) & set(splits["calibration"]):
        raise ValueError("Target-level split leaks train targets into calibration.")

    source_train = source_shared[train_rows]
    target_train = target_shared[train_rows]
    source_test = source_shared[test_rows]
    target_test = target_shared[test_rows]
    source_mean = source_train.mean(axis=0)
    target_mean = target_train.mean(axis=0)

    b0 = np.broadcast_to(target_mean, target_test.shape)
    b1 = source_test
    slope, intercept = _fit_gene_affine(source_train, target_train)
    b2 = source_test * slope + intercept
    selection = _select_pca_hyperparameters(
        source_shared[fit_rows],
        target_shared[fit_rows],
        source_shared[cal_rows],
        target_shared[cal_rows],
        seed,
    )
    b3_model = _fit_pca_ridge(
        source_train,
        target_train,
        int(selection["rank"]),
        float(selection["ridge_lambda"]),
        seed,
    )
    b3 = _predict_pca_ridge(b3_model, source_test)

    predictions = {
        "B0_target_mean": b0,
        "B1_source_direct": b1,
        "B2_gene_affine": b2,
        "B3_pca_ridge": b3,
    }
    metrics = {name: _metrics(prediction, target_test) for name, prediction in predictions.items()}
    profiles = {name: _target_correlations(prediction, target_test) for name, prediction in predictions.items()}
    b0_delta = _paired_delta(profiles["B3_pca_ridge"], profiles["B0_target_mean"], seed)
    b2_delta = _paired_delta(profiles["B3_pca_ridge"], profiles["B2_gene_affine"], seed)
    measured_genes = set(genes)
    target_gene_measured = sum(target in measured_genes for target in shared)
    return {
        "task": "seen_target_cross_lineage_transfer",
        "n_shared_targets": len(shared),
        "n_fit_targets": len(splits["train"]),
        "n_calibration_targets": len(splits["calibration"]),
        "n_test_targets": len(test_ids),
        "split_seed": SPLIT_SEED,
        "split_manifest_sha256": _split_digest(shared, SPLIT_SEED),
        "test_target_ids": test_ids,
        "all_test_targets_disjoint_from_fit_and_calibration": True,
        "target_test_truth_used_for_fit_or_selection": False,
        "source_target_pairs_are_same_canonical_target": True,
        "n_shared_genes": len(genes),
        "n_target_genes_measured_in_both": int(target_gene_measured),
        "model_selection": selection,
        "target_effect_scale": "source H5AD signed normalized pseudobulk; not raw expression",
        "metrics": metrics,
        "paired_comparisons": {
            "B3_minus_B0_mean_target_pearson": b0_delta,
            "B3_minus_B2_mean_target_pearson": b2_delta,
        },
        "proxy_truth": "observed real normalized expression delta; not independent DEG experimental truth",
        "cell_eval2_claimed": False,
        "neural_model_claimed": False,
        "raw_nonnegative_basal_floor_valid": False,
        "target_gene_identity_used_as_model_feature": False,
        "note": (
            "Seen-target cross-lineage descriptive transfer only.  Target-level truth is held out; "
            "same target measured in both contexts is allowed and is not called unseen-target generalization."
        ),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rows", type=int, default=None, help="Debug cap; disables baseline GO.")
    args = p.parse_args()
    t0 = time.time()
    paths = [
        args.data_dir / "raw/replogle/K562_gwps_normalized_bulk_01.h5ad",
        args.data_dir / "raw/replogle/rpe1_normalized_bulk_01.h5ad",
    ]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("Both real Replogle K562 and RPE1 H5AD files are required.")
    contexts = {name: read_real_context(name.lower(), args.data_dir) for name in ("K562", "RPE1")}
    if args.max_rows is not None:
        for context in contexts.values():
            context["matrix"] = context["matrix"][: args.max_rows]
            context["target_ids"] = context["target_ids"][: args.max_rows]
            context["guide_counts"] = context["guide_counts"][: args.max_rows]
            context["n_targets"] = len(context["target_ids"])
    directions = {
        f"{source}_to_{target}": real_direction(contexts[source], contexts[target], args.seed + index)
        for index, (source, target) in enumerate((("K562", "RPE1"), ("RPE1", "K562")))
    }
    tier = "real_data_descriptive_baseline" if args.max_rows is None else "debug_subset"
    direction_values = list(directions.values())
    payload = {
        "protocol_version": "3.5.0",
        "project": "wellsafe_cell",
        "gate": "gate_1_real_replogle_baseline_v3_5",
        "evidence_tier": tier,
        "task": "seen_target_cross_lineage_transfer",
        "real_replogle_bidirectional_evaluated": True,
        "observed_contexts": ["K562", "RPE1"],
        "input_semantics": "signed normalized pseudobulk effect; not verified raw expression or independent DEG truth",
        "perturbation_grouping_unit": "canonical_target_ensembl",
        "all_directions_target_level_split": all(direction["task"] == "seen_target_cross_lineage_transfer" for direction in direction_values),
        "all_directions_test_targets_disjoint_from_fit": all(direction["all_test_targets_disjoint_from_fit_and_calibration"] for direction in direction_values),
        "all_directions_target_test_truth_excluded_from_fit": all(not direction["target_test_truth_used_for_fit_or_selection"] for direction in direction_values),
        "all_directions_source_target_ids_paired": all(direction["source_target_pairs_are_same_canonical_target"] for direction in direction_values),
        "real_data_qc": {
            name: {
                key: context[key]
                for key in (
                    "n_input_rows",
                    "n_input_columns",
                    "n_nonfinite_entries_removed",
                    "n_nonfinite_gene_columns_removed",
                    "n_nonfinite_rows_removed",
                    "n_control_rows_removed",
                    "n_unmapped_target_rows_removed",
                    "n_count_qc_rows_removed",
                    "n_rows_retained",
                    "n_genes_retained",
                    "n_targets",
                    "n_duplicate_target_groups",
                    "max_guide_rows_per_target",
                    "median_cells_per_target",
                    "aggregation",
                    "nonfinite_handling",
                )
            }
            for name, context in contexts.items()
        },
        "cell_eval2_claimed": False,
        "neural_model_claimed": False,
        "full_multilineage_measured": False,
        "gpu_hours_used": 0.0,
        "wall_seconds": round(time.time() - t0, 2),
        "min_heldout_targets_per_direction": min(direction["n_test_targets"] for direction in direction_values),
        "min_fit_targets_per_direction": min(direction["n_fit_targets"] for direction in direction_values),
        "model_family": "descriptive_linear_baselines",
        "target_gene_identity_used_as_model_feature": False,
        "target_gene_identity_used_by_gate": False,
        "directions": directions,
        "split_seed": SPLIT_SEED,
        **manifest_for_inputs(paths, tier),
        **run_provenance(seed=args.seed, code_files=[Path(__file__)]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] real Replogle seen-target descriptive baseline: {args.out}")
    for name, direction in directions.items():
        metric = direction["metrics"]["B3_pca_ridge"]
        print(f"[SUMMARY] {name}: n_test={direction['n_test_targets']} B3 mean target Pearson={metric['mean_target_pearson']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
