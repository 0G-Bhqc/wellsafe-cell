#!/usr/bin/env python3
"""Pack verified non-negative log1p expression profiles for Paper 1 V3.5 neural extraction.

Reads raw datasets pinned by `data_manifests/wellsafe_v35_split_manifest.json` and writes
three NPZ input packs plus `pack_manifest.json` into `--out-dir` (default: `.cache_local/wellsafe_v35_inputs`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 import read_real_context  # noqa: E402
from scripts.record_run_provenance import manifest_for_inputs  # noqa: E402


def _group_manifest_sha256(paths: list[Path]) -> str:
    m = manifest_for_inputs(paths, "confirmatory_real_model")
    return str(m["input_manifest_sha256"])


def _disambiguate_ensembl_to_symbol(ensg_ids: list[str], ad_k562: ad.AnnData) -> tuple[list[int], np.ndarray]:
    """Keep max var['std'] per duplicate symbol (ties broken lexicographically by Ensembl ID)."""
    var = ad_k562.var
    best: dict[str, tuple[float, str, int]] = {}
    for col_pos, ensg in enumerate(ensg_ids):
        sym = str(var.loc[ensg, "gene_name"])
        if not sym or sym == "nan":
            continue
        std_val = float(var.loc[ensg, "std"]) if "std" in var.columns else 0.0
        cur = best.get(sym)
        if cur is None or std_val > cur[0] or (std_val == cur[0] and ensg < cur[1]):
            best[sym] = (std_val, ensg, col_pos)
    chosen = sorted(best.items(), key=lambda kv: kv[1][2])
    col_indices = [v[2] for _, v in chosen]
    symbols = np.asarray([k for k, _ in chosen], dtype=str)
    return col_indices, symbols


def _pack_replogle(manifest: dict, out_dir: Path) -> dict:
    data_dir = REPO_ROOT / "data"
    rep_meta = manifest["splits"]["replogle"]
    shared_targets = sorted(
        set(rep_meta["level1_seen_target_cross_lineage"]["train_targets"])
        | set(rep_meta["level1_seen_target_cross_lineage"]["calibration_targets"])
        | set(rep_meta["level1_seen_target_cross_lineage"]["test_targets"])
    )

    k_ctx = read_real_context("K562", data_dir)
    r_ctx = read_real_context("RPE1", data_dir)
    shared_ensg = sorted(set(k_ctx["genes"].tolist()) & set(r_ctx["genes"].tolist()))

    k_ad = ad.read_h5ad(REPO_ROOT / "data/raw/replogle/K562_gwps_normalized_bulk_01.h5ad", backed="r")
    r_ad = ad.read_h5ad(REPO_ROOT / "data/raw/replogle/rpe1_normalized_bulk_01.h5ad", backed="r")
    try:
        col_sel, symbols = _disambiguate_ensembl_to_symbol(shared_ensg, k_ad)
        kept_ensg = [shared_ensg[i] for i in col_sel]

        k_var_pos = pd.Index(k_ad.var_names.astype(str)).get_indexer(kept_ensg)
        r_var_pos = pd.Index(r_ad.var_names.astype(str)).get_indexer(kept_ensg)
        k_cm = k_ad.var["clean_mean"].to_numpy(dtype=np.float64)[k_var_pos]
        k_cs = k_ad.var["clean_std"].to_numpy(dtype=np.float64)[k_var_pos]
        r_cm = r_ad.var["clean_mean"].to_numpy(dtype=np.float64)[r_var_pos]
        r_cs = r_ad.var["clean_std"].to_numpy(dtype=np.float64)[r_var_pos]
    finally:
        k_ad.file.close()
        r_ad.file.close()

    k_gmap = {g: i for i, g in enumerate(k_ctx["genes"].tolist())}
    r_gmap = {g: i for i, g in enumerate(r_ctx["genes"].tolist())}
    k_gidx = [k_gmap[g] for g in kept_ensg]
    r_gidx = [r_gmap[g] for g in kept_ensg]

    k_tmap = {t: i for i, t in enumerate(k_ctx["target_ids"].tolist())}
    r_tmap = {t: i for i, t in enumerate(r_ctx["target_ids"].tolist())}

    k_z = k_ctx["matrix"][[k_tmap[t] for t in shared_targets]][:, k_gidx]
    r_z = r_ctx["matrix"][[r_tmap[t] for t in shared_targets]][:, r_gidx]

    # Reconstruct non-negative log1p normalized expression from clean_mean + z * clean_std
    k_expr = np.log1p(np.maximum(0.0, k_cm[None, :] + k_z * k_cs[None, :])).astype(np.float32)
    r_expr = np.log1p(np.maximum(0.0, r_cm[None, :] + r_z * r_cs[None, :])).astype(np.float32)
    k_ctrl = np.log1p(np.maximum(0.0, k_cm))[None, :].astype(np.float32)
    r_ctrl = np.log1p(np.maximum(0.0, r_cm))[None, :].astype(np.float32)

    matrix = np.vstack([k_expr, k_ctrl, r_expr, r_ctrl]).astype(np.float32)
    rows = np.asarray(
        [f"K562::{t}" for t in shared_targets]
        + ["K562::CONTROL"]
        + [f"RPE1::{t}" for t in shared_targets]
        + ["RPE1::CONTROL"],
        dtype=str,
    )

    raw_paths = [
        REPO_ROOT / "data/raw/replogle/K562_gwps_normalized_bulk_01.h5ad",
        REPO_ROOT / "data/raw/replogle/rpe1_normalized_bulk_01.h5ad",
    ]
    input_sha256 = _group_manifest_sha256(raw_paths)
    out_path = out_dir / "replogle_profiles.npz"
    np.savez(
        out_path,
        matrix=matrix,
        rows=rows,
        genes=symbols,
        input_sha256=np.asarray(input_sha256, dtype=str),
    )
    return {"path": str(out_path.name), "shape": list(matrix.shape), "input_sha256": input_sha256}


def _pack_xatlas(manifest: dict, out_dir: Path) -> dict:
    pre = REPO_ROOT / "data/raw/x_atlas_pie/preprocessed"
    meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    ctrl_means = np.load(pre / "ctrl_means.npy")
    delta_p = np.load(pre / "delta_p.npy", mmap_mode="r")
    tested = np.load(pre / "tested.npy", mmap_mode="r")

    id_to_pert = {int(v): k for k, v in meta["pert_to_id"].items()}
    hct_cid = int(meta["context_to_id"]["hct116"])
    hek_cid = int(meta["context_to_id"]["hek293t"])

    hct_pmap = {id_to_pert[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == hct_cid)[0]}
    hek_pmap = {id_to_pert[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == hek_cid)[0]}

    x_sec = manifest["splits"]["x_atlas_pie"]["level1_seen_target_cross_cell_line"]
    shared_targets = sorted(set(x_sec["train_targets"]) | set(x_sec["calibration_targets"]) | set(x_sec["test_targets"]))

    hct_idx = [hct_pmap[t] for t in shared_targets]
    hek_idx = [hek_pmap[t] for t in shared_targets]

    hct_expr = np.maximum(
        0.0,
        ctrl_means[hct_cid][None, :] + np.where(np.asarray(tested[hct_idx], dtype=bool), np.asarray(delta_p[hct_idx], dtype=np.float32), 0.0),
    ).astype(np.float16)
    hek_expr = np.maximum(
        0.0,
        ctrl_means[hek_cid][None, :] + np.where(np.asarray(tested[hek_idx], dtype=bool), np.asarray(delta_p[hek_idx], dtype=np.float32), 0.0),
    ).astype(np.float16)
    hct_ctrl = np.maximum(0.0, ctrl_means[hct_cid])[None, :].astype(np.float16)
    hek_ctrl = np.maximum(0.0, ctrl_means[hek_cid])[None, :].astype(np.float16)

    matrix = np.vstack([hct_expr, hct_ctrl, hek_expr, hek_ctrl]).astype(np.float16)
    rows = np.asarray(
        [f"hct116::{t}" for t in shared_targets]
        + ["hct116::CONTROL"]
        + [f"hek293t::{t}" for t in shared_targets]
        + ["hek293t::CONTROL"],
        dtype=str,
    )
    genes = np.asarray(meta["genes"], dtype=str)

    raw_paths = [
        pre / "meta.json",
        pre / "contexts.yaml",
        pre / "ctrl_means.npy",
        pre / "ctx_ids.npy",
        pre / "pert_ids.npy",
        pre / "tested.npy",
        pre / "delta_p.npy",
        pre / "fdr.npy",
    ]
    input_sha256 = _group_manifest_sha256(raw_paths)
    out_path = out_dir / "xatlas_profiles.npz"
    np.savez(
        out_path,
        matrix=matrix,
        rows=rows,
        genes=genes,
        input_sha256=np.asarray(input_sha256, dtype=str),
    )
    return {"path": str(out_path.name), "shape": list(matrix.shape), "input_sha256": input_sha256}


def _pack_arc_vcc(manifest: dict, out_dir: Path) -> dict:
    arc_root = REPO_ROOT / "data/raw/arc_vcc"
    pre = arc_root / "preprocessed"
    meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    ctrl_means = np.load(pre / "ctrl_means.npy")
    delta_p = np.load(pre / "delta_p.npy")
    tested = np.load(pre / "tested.npy")

    id_to_pert = {int(v): k for k, v in meta["pert_to_id"].items()}
    tr_cid = int(meta["context_to_id"]["ARC_H1"])
    va_cid = int(meta["context_to_id"]["ARC_H1_VAL"])

    tr_pmap = {id_to_pert[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == tr_cid)[0]}
    va_pmap = {id_to_pert[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == va_cid)[0]}

    tr_targets = sorted(tr_pmap.keys())
    va_targets = sorted(va_pmap.keys())
    tr_idx = [tr_pmap[t] for t in tr_targets]
    va_idx = [va_pmap[t] for t in va_targets]

    tr_expr = np.maximum(
        0.0, ctrl_means[tr_cid][None, :] + np.where(tested[tr_idx].astype(bool), delta_p[tr_idx], 0.0)
    ).astype(np.float32)
    va_expr = np.maximum(
        0.0, ctrl_means[va_cid][None, :] + np.where(tested[va_idx].astype(bool), delta_p[va_idx], 0.0)
    ).astype(np.float32)
    tr_ctrl = np.maximum(0.0, ctrl_means[tr_cid])[None, :].astype(np.float32)
    va_ctrl = np.maximum(0.0, ctrl_means[va_cid])[None, :].astype(np.float32)

    matrix = np.vstack([tr_expr, tr_ctrl, va_expr, va_ctrl]).astype(np.float32)
    rows = np.asarray(
        [f"ARC_H1::{t}" for t in tr_targets]
        + ["ARC_H1::CONTROL"]
        + [f"ARC_H1_VAL::{t}" for t in va_targets]
        + ["ARC_H1_VAL::CONTROL"],
        dtype=str,
    )
    genes = np.asarray(meta["genes"], dtype=str)

    raw_paths = [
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
    input_sha256 = _group_manifest_sha256(raw_paths)
    out_path = out_dir / "arc_vcc_profiles.npz"
    np.savez(
        out_path,
        matrix=matrix,
        rows=rows,
        genes=genes,
        input_sha256=np.asarray(input_sha256, dtype=str),
    )
    return {"path": str(out_path.name), "shape": list(matrix.shape), "input_sha256": input_sha256}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=REPO_ROOT / "data_manifests/wellsafe_v35_split_manifest.json")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".cache_local/wellsafe_v35_inputs")
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rep_info = _pack_replogle(manifest, args.out_dir)
    xat_info = _pack_xatlas(manifest, args.out_dir)
    arc_info = _pack_arc_vcc(manifest, args.out_dir)

    all_raw = [REPO_ROOT / item["path"] for item in manifest["input_files"]]
    all_inputs_manifest = manifest_for_inputs(all_raw, "confirmatory_real_model")

    pack_manifest = {
        "schema_version": "1.0",
        "split_manifest_sha256": manifest["split_manifest_sha256"],
        "all_inputs_manifest_sha256": all_inputs_manifest["input_manifest_sha256"],
        "n_raw_input_files": len(all_raw),
        "packs": {
            "replogle": rep_info,
            "xatlas": xat_info,
            "arc_vcc": arc_info,
        },
    }
    (args.out_dir / "pack_manifest.json").write_text(json.dumps(pack_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Packed inputs to {args.out_dir} (all_inputs_manifest_sha256={all_inputs_manifest['input_manifest_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
