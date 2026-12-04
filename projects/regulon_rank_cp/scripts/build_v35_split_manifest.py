#!/usr/bin/env python3
"""Build the deterministic, leak-free multi-level V3.5 split manifest for Paper 1 (Phase C1).

Covers:
  1. Replogle (K562 <-> RPE1): Level 1 seen-target + Level 2 unseen-target / far-pathway cluster (cos > 0.5)
  2. X-Atlas PIE (HCT116 <-> HEK293T): cross-line seen-target + unseen-target / far-pathway cluster (cos > 0.5)
  3. Arc VCC 2025 H1 (ARC_H1 -> ARC_H1_VAL): official 146/44 holdout split verification

Outputs `data_manifests/wellsafe_v35_split_manifest.json` with verified SHA256s and zero raw matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 import (  # noqa: E402
    read_real_context,
    split_target_ids,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cluster_disjoint_split(
    target_ids: list[str],
    source_matrix: np.ndarray,
    n_clusters: int = 80,
    far_cos_threshold: float = 0.5,
) -> dict:
    """Cluster perturbations by source cosine distance and assign whole clusters 60/20/20."""
    n = len(target_ids)
    if source_matrix.shape[0] != n:
        raise ValueError("target_ids and source_matrix row count mismatch")

    norms = np.linalg.norm(source_matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, source_matrix / np.maximum(norms, 1e-12), 0.0)
    # Fast exact cosine distance via BLAS matmul on L2-normalized rows -> Ward linkage on unit sphere
    cos_mat = np.clip(1.0 - (safe @ safe.T), 0.0, 2.0)
    np.fill_diagonal(cos_mat, 0.0)
    cos_mat = np.nan_to_num(cos_mat, nan=1.0, posinf=2.0, neginf=0.0)
    euclid = squareform(np.sqrt(2.0 * cos_mat), checks=False)
    z = linkage(euclid, method="ward")
    labels = fcluster(z, t=min(n_clusters, max(6, n // 5)), criterion="maxclust")

    # Group targets by cluster id, hash cluster signature deterministically for 60/20/20 assignment
    clusters: dict[int, list[int]] = {}
    for idx, cid in enumerate(labels):
        clusters.setdefault(int(cid), []).append(idx)

    ranked = sorted(
        clusters.items(),
        key=lambda kv: hashlib.sha256(",".join(sorted(target_ids[i] for i in kv[1])).encode("utf-8")).hexdigest(),
    )
    train_idx, cal_idx, test_idx = [], [], []
    train_c, cal_c, test_c = [], [], []
    for pos, (cid, members) in enumerate(ranked):
        bucket = pos % 10
        if bucket < 6:
            train_idx.extend(members)
            train_c.append(cid)
        elif bucket < 8:
            cal_idx.extend(members)
            cal_c.append(cid)
        else:
            test_idx.extend(members)
            test_c.append(cid)

    if set(train_idx) & set(cal_idx) or set(train_idx) & set(test_idx) or set(cal_idx) & set(test_idx):
        raise AssertionError("Cluster split leakage detected")
    if set(train_c) & set(cal_c) or set(train_c) & set(test_c) or set(cal_c) & set(test_c):
        raise AssertionError("Cluster ID leakage detected")

    # Cosine distances from each test target to nearest calibration target & nearest fit (train+cal) target
    d_cal = cos_mat[np.ix_(test_idx, cal_idx)]
    min_cos_cal = d_cal.min(axis=1)

    d_fit = cos_mat[np.ix_(test_idx, train_idx + cal_idx)]
    min_cos_fit = d_fit.min(axis=1)

    far_mask = min_cos_cal > far_cos_threshold
    far_targets = sorted(target_ids[test_idx[k]] for k in range(len(test_idx)) if far_mask[k])

    return {
        "n_clusters_total": len(clusters),
        "n_train_clusters": len(train_c),
        "n_calibration_clusters": len(cal_c),
        "n_test_clusters": len(test_c),
        "train_targets": sorted(target_ids[i] for i in train_idx),
        "calibration_targets": sorted(target_ids[i] for i in cal_idx),
        "test_targets": sorted(target_ids[i] for i in test_idx),
        "far_shift_cos_threshold": far_cos_threshold,
        "far_shift_test_targets": far_targets,
        "n_far_shift_test_targets": len(far_targets),
        "n_far_shift_also_gt_threshold_to_fit": int(np.sum(far_mask & (min_cos_fit > far_cos_threshold))),
        "test_min_cos_to_cal_quantiles": {
            "min": float(np.min(min_cos_cal)),
            "p25": float(np.quantile(min_cos_cal, 0.25)),
            "median": float(np.median(min_cos_cal)),
            "p75": float(np.quantile(min_cos_cal, 0.75)),
            "max": float(np.max(min_cos_cal)),
        },
        "target_to_cluster": {target_ids[i]: int(labels[i]) for i in range(n)},
    }


def _build_replogle_section() -> tuple[dict, list[Path]]:
    data_dir = REPO_ROOT / "data"
    k562 = read_real_context("K562", data_dir)
    rpe1 = read_real_context("RPE1", data_dir)

    shared_genes = sorted(set(k562["genes"].tolist()) & set(rpe1["genes"].tolist()))
    k_gmap = {g: i for i, g in enumerate(k562["genes"].tolist())}
    r_gmap = {g: i for i, g in enumerate(rpe1["genes"].tolist())}
    k_gidx = [k_gmap[g] for g in shared_genes]
    r_gidx = [r_gmap[g] for g in shared_genes]

    shared_targets = sorted(set(k562["target_ids"].tolist()) & set(rpe1["target_ids"].tolist()))
    k_tmap = {t: i for i, t in enumerate(k562["target_ids"].tolist())}
    r_tmap = {t: i for i, t in enumerate(rpe1["target_ids"].tolist())}

    k_mat = k562["matrix"][[k_tmap[t] for t in shared_targets]][:, k_gidx]
    r_mat = rpe1["matrix"][[r_tmap[t] for t in shared_targets]][:, r_gidx]

    seen_split = split_target_ids(shared_targets)
    far_k2r = _cluster_disjoint_split(shared_targets, k_mat, n_clusters=80, far_cos_threshold=0.5)
    far_r2k = _cluster_disjoint_split(shared_targets, r_mat, n_clusters=80, far_cos_threshold=0.5)

    assert far_k2r["n_far_shift_test_targets"] >= 50, f"K562->RPE1 far test < 50: {far_k2r['n_far_shift_test_targets']}"
    assert far_r2k["n_far_shift_test_targets"] >= 50, f"RPE1->K562 far test < 50: {far_r2k['n_far_shift_test_targets']}"

    section = {
        "n_k562_targets": int(k562["n_targets"]),
        "n_rpe1_targets": int(rpe1["n_targets"]),
        "n_shared_targets": len(shared_targets),
        "n_shared_finite_genes": len(shared_genes),
        "level1_seen_target_cross_lineage": {
            "n_train": len(seen_split["train"]),
            "n_calibration": len(seen_split["calibration"]),
            "n_test": len(seen_split["test"]),
            "train_targets": seen_split["train"],
            "calibration_targets": seen_split["calibration"],
            "test_targets": seen_split["test"],
        },
        "level2_unseen_target_far_pathway_cluster": {
            "K562_to_RPE1": far_k2r,
            "RPE1_to_K562": far_r2k,
        },
    }
    files = [
        REPO_ROOT / "data/raw/replogle/K562_gwps_normalized_bulk_01.h5ad",
        REPO_ROOT / "data/raw/replogle/rpe1_normalized_bulk_01.h5ad",
    ]
    return section, files


def _build_xatlas_section() -> tuple[dict, list[Path]]:
    pre = REPO_ROOT / "data/raw/x_atlas_pie/preprocessed"
    meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    delta_p = np.load(pre / "delta_p.npy", mmap_mode="r")
    tested = np.load(pre / "tested.npy", mmap_mode="r")
    fdr = np.load(pre / "fdr.npy", mmap_mode="r")

    id_to_pert = {int(v): k for k, v in meta["pert_to_id"].items()}
    hct_cid = int(meta["context_to_id"]["hct116"])
    hek_cid = int(meta["context_to_id"]["hek293t"])

    hct_rows = np.where(ctx_ids == hct_cid)[0]
    hek_rows = np.where(ctx_ids == hek_cid)[0]
    hct_pmap = {id_to_pert[int(pert_ids[r])]: int(r) for r in hct_rows}
    hek_pmap = {id_to_pert[int(pert_ids[r])]: int(r) for r in hek_rows}

    hct_set = set(hct_pmap.keys())
    hek_set = set(hek_pmap.keys())
    shared = sorted(hct_set & hek_set)
    seen_split = split_target_ids(shared)

    hct_idx = [hct_pmap[t] for t in shared]
    hek_idx = [hek_pmap[t] for t in shared]

    # Restrict similarity clustering to genes tested across >= 90% of shared perturbations for stability
    hct_tested = np.asarray(tested[hct_idx], dtype=bool)
    hek_tested = np.asarray(tested[hek_idx], dtype=bool)
    common_gene_mask = (hct_tested.mean(axis=0) >= 0.90) & (hek_tested.mean(axis=0) >= 0.90)

    hct_mat = np.where(hct_tested[:, common_gene_mask], np.asarray(delta_p[hct_idx][:, common_gene_mask], dtype=np.float64), 0.0)
    hek_mat = np.where(hek_tested[:, common_gene_mask], np.asarray(delta_p[hek_idx][:, common_gene_mask], dtype=np.float64), 0.0)

    far_hct2hek = _cluster_disjoint_split(shared, hct_mat, n_clusters=100, far_cos_threshold=0.5)
    far_hek2hct = _cluster_disjoint_split(shared, hek_mat, n_clusters=100, far_cos_threshold=0.5)

    assert far_hct2hek["n_far_shift_test_targets"] >= 100, f"HCT116->HEK293T far < 100: {far_hct2hek['n_far_shift_test_targets']}"
    assert far_hek2hct["n_far_shift_test_targets"] >= 100, f"HEK293T->HCT116 far < 100: {far_hek2hct['n_far_shift_test_targets']}"

    hct_sig_per_pert = (np.asarray(fdr[hct_rows]) < 0.05) & np.asarray(tested[hct_rows], dtype=bool)
    hek_sig_per_pert = (np.asarray(fdr[hek_rows]) < 0.05) & np.asarray(tested[hek_rows], dtype=bool)

    rev = json.loads((REPO_ROOT / "data/raw/x_atlas_pie/pie_x_atlas_orion.revision.json").read_text(encoding="utf-8"))

    section = {
        "source_dataset": "arcinstitute/PIE_x_atlas_orion",
        "source_commit": rev["sha"],
        "n_genes": int(meta["num_genes"]),
        "n_genes_common_tested_90pct": int(common_gene_mask.sum()),
        "n_hct116_targets": len(hct_set),
        "n_hek293t_targets": len(hek_set),
        "n_shared_targets": len(shared),
        "n_hct116_only_targets": len(hct_set - hek_set),
        "n_hek293t_only_targets": len(hek_set - hct_set),
        "deg_fdr_lt_0_05_median_per_pert": {
            "hct116": float(np.median(hct_sig_per_pert.sum(axis=1))),
            "hek293t": float(np.median(hek_sig_per_pert.sum(axis=1))),
        },
        "level1_seen_target_cross_cell_line": {
            "n_train": len(seen_split["train"]),
            "n_calibration": len(seen_split["calibration"]),
            "n_test": len(seen_split["test"]),
            "train_targets": seen_split["train"],
            "calibration_targets": seen_split["calibration"],
            "test_targets": seen_split["test"],
        },
        "level2_unseen_target_far_pathway_cluster": {
            "HCT116_to_HEK293T": far_hct2hek,
            "HEK293T_to_HCT116": far_hek2hct,
        },
        "local_single_cell_batches_present": [
            "data/raw/x_atlas/HCT116_Batch106.parquet",
            "data/raw/x_atlas/HCT116_Batch8.parquet",
            "data/raw/x_atlas/HEK293T_Batch30.parquet",
            "data/raw/x_atlas/HEK293T_Batch72.parquet",
            "data/raw/x_atlas/HEK293T_Batch74.parquet",
        ],
    }
    files = [
        pre / "meta.json",
        pre / "contexts.yaml",
        pre / "ctrl_means.npy",
        pre / "ctx_ids.npy",
        pre / "pert_ids.npy",
        pre / "tested.npy",
        pre / "delta_p.npy",
        pre / "fdr.npy",
    ]
    return section, files


def _build_arc_vcc_section(replogle_shared: list[str], xatlas_hct: list[str]) -> tuple[dict, list[Path]]:
    arc_root = REPO_ROOT / "data/raw/arc_vcc"
    pre = arc_root / "preprocessed"
    meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    delta_p = np.load(pre / "delta_p.npy")
    tested = np.load(pre / "tested.npy")
    fdr = np.load(pre / "fdr.npy")

    id_to_pert = {int(v): k for k, v in meta["pert_to_id"].items()}
    tr_cid = int(meta["context_to_id"]["ARC_H1"])
    va_cid = int(meta["context_to_id"]["ARC_H1_VAL"])

    tr_rows = np.where(ctx_ids == tr_cid)[0]
    va_rows = np.where(ctx_ids == va_cid)[0]
    tr_targets = sorted(id_to_pert[int(pert_ids[r])] for r in tr_rows)
    va_targets = sorted(id_to_pert[int(pert_ids[r])] for r in va_rows)

    overlap = set(tr_targets) & set(va_targets)
    assert len(overlap) == 0, f"ARC_H1 and ARC_H1_VAL overlap: {overlap}"

    # Verify parquet DE targets match preprocessed exactly
    tr_pq = pq.read_table(arc_root / "de/competition_train.parquet", columns=["target"]).to_pandas()
    va_pq = pq.read_table(arc_root / "de/competition_val.parquet", columns=["target"]).to_pandas()
    assert sorted(tr_pq["target"].unique()) == tr_targets
    assert sorted(va_pq["target"].unique()) == va_targets

    common_mask = tested[tr_rows].all(axis=0) & tested[va_rows].all(axis=0)
    tr_vecs = delta_p[tr_rows][:, common_mask].astype(np.float64)
    va_vecs = delta_p[va_rows][:, common_mask].astype(np.float64)
    dmat = np.clip(cdist(va_vecs, tr_vecs, metric="cosine"), 0.0, 2.0)
    min_cos = np.nan_to_num(dmat.min(axis=1), nan=1.0)

    rev = json.loads((arc_root / "pie_arc_vcc_25.revision.json").read_text(encoding="utf-8"))
    section = {
        "source_dataset": "arcinstitute/PIE_arc_vcc_25",
        "source_commit": rev["sha"],
        "n_genes": int(meta["num_genes"]),
        "n_common_tested_genes": int(common_mask.sum()),
        "n_train_targets_arc_h1": len(tr_targets),
        "n_val_targets_arc_h1_val": len(va_targets),
        "train_val_overlap_count": 0,
        "train_targets": tr_targets,
        "val_targets": va_targets,
        "val_far_shift_gt_0_5_count": int(np.sum(min_cos > 0.5)),
        "val_min_cos_to_train_quantiles": {
            "min": float(np.min(min_cos)),
            "median": float(np.median(min_cos)),
            "max": float(np.max(min_cos)),
        },
        "deg_fdr_lt_0_05_median_per_pert": {
            "ARC_H1": float(np.median(((fdr[tr_rows] < 0.05) & tested[tr_rows]).sum(axis=1))),
            "ARC_H1_VAL": float(np.median(((fdr[va_rows] < 0.05) & tested[va_rows]).sum(axis=1))),
        },
        "cross_dataset_target_overlap": {
            "val_targets_in_replogle_shared": len(set(va_targets) & set(replogle_shared)),
            "val_targets_in_xatlas_hct116": len(set(va_targets) & set(xatlas_hct)),
        },
    }
    files = [
        arc_root / "de/competition_train.parquet",
        arc_root / "de/competition_val.parquet",
        arc_root / "H1-VCC-2025-training.h5ad",
        pre / "meta.json",
        pre / "contexts.yaml",
        pre / "ctrl_means.npy",
        pre / "ctx_ids.npy",
        pre / "pert_ids.npy",
        pre / "tested.npy",
        pre / "delta_p.npy",
        pre / "fdr.npy",
    ]
    return section, files


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data_manifests/wellsafe_v35_split_manifest.json")
    args = p.parse_args()

    replogle_sec, replogle_files = _build_replogle_section()
    xatlas_sec, xatlas_files = _build_xatlas_section()

    # Load all X-Atlas HCT116 target names for cross-dataset overlap reporting
    xatlas_hct_targets = sorted(
        set(xatlas_sec["level1_seen_target_cross_cell_line"]["train_targets"])
        | set(xatlas_sec["level1_seen_target_cross_cell_line"]["calibration_targets"])
        | set(xatlas_sec["level1_seen_target_cross_cell_line"]["test_targets"])
    )
    replogle_shared = sorted(
        set(replogle_sec["level1_seen_target_cross_lineage"]["train_targets"])
        | set(replogle_sec["level1_seen_target_cross_lineage"]["calibration_targets"])
        | set(replogle_sec["level1_seen_target_cross_lineage"]["test_targets"])
    )
    arc_sec, arc_files = _build_arc_vcc_section(replogle_shared, xatlas_hct_targets)

    all_files = replogle_files + xatlas_files + arc_files
    input_records = [
        {
            "path": str(f.relative_to(REPO_ROOT)),
            "bytes": int(f.stat().st_size),
            "sha256": _sha256_file(f),
        }
        for f in all_files
    ]

    split_core = {
        "replogle": replogle_sec,
        "x_atlas_pie": xatlas_sec,
        "arc_vcc_h1": arc_sec,
    }
    manifest = {
        "manifest_version": "3.5.0",
        "project_id": "wellsafe_cell",
        "status": "PHASE_C1_AUDITED_SPLIT_MANIFEST",
        "split_manifest_sha256": _canonical_sha256(split_core),
        "splits": split_core,
        "input_files": input_records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote leak-free split manifest to {args.out} (split_manifest_sha256={manifest['split_manifest_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
