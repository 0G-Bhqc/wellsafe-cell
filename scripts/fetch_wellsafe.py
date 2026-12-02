#!/usr/bin/env python3
"""Fetch the WellSafe-Cell (Paper 1) Gate 0 public static subsets with resume + integrity checks.

Strict dry-lab protocol: only already-published static tables / pseudobulk matrices.
No raw 429 GB expression shards, no model weights, no wet-lab data.

Pre-registered subset: docs/14_V3.3_WP1-2_预注册_WellSafe_Gate0统计约定_20261130.md (§1).
Byte sizes below were verified anonymously on 2026-11-30 (HTTP 200/206).

Target directory: --data-dir or AI4S_DATA_DIR (default ./data). No hardcoded paths.

Usage:
    python scripts/fetch_wellsafe.py
    python scripts/fetch_wellsafe.py --only tahoe,x_atlas
    python scripts/fetch_wellsafe.py --verify-only
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts.fetch_benchmarks import _download_resumable, _verify_files

_HF_TAHOE = "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main"
_HF_TAHOE_DE = "https://huggingface.co/datasets/tahoebio/tahoe-de-rhaister/resolve/main"
_HF_XATLAS = "https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion/resolve/main"

WELLSAFE_BENCHMARKS: dict[str, list[dict[str, object]]] = {
    "tahoe": [
        {
            "url": f"{_HF_TAHOE}/metadata/sample_metadata.parquet",
            "relpath": "raw/tahoe/sample_metadata.parquet",
            "size": 65_636,
        },
        {
            "url": f"{_HF_TAHOE}/metadata/drug_metadata.parquet",
            "relpath": "raw/tahoe/drug_metadata.parquet",
            "size": 40_475,
        },
        {
            "url": f"{_HF_TAHOE}/metadata/cell_line_metadata.parquet",
            "relpath": "raw/tahoe/cell_line_metadata.parquet",
            "size": 19_040,
        },
        {
            "url": f"{_HF_TAHOE}/metadata/gene_metadata.parquet",
            "relpath": "raw/tahoe/gene_metadata.parquet",
            "size": 1_326_799,
        },
        # Design audit 2026-11-30 (sample_metadata): each drug is titrated
        # 0.05/0.5/5.0 uM across a plate TRIPLET; same-dose replicate plates
        # (the well-disjoint unit for Theorem 1A) only exist for 97 drugs and
        # require plates 1-12 + 14.  plates 1-3 alone yield a single usable
        # drug (Adagrasib).  All 13 non-corrupted plates are therefore fetched
        # (~909 MB, still far below the 5 GB cap).  plate13 stays excluded.
        *[
            {
                "url": f"{_HF_TAHOE_DE}/cell_eval/plate_plate{n}.parquet",
                "relpath": f"raw/tahoe/plate_plate{n}.parquet",
                "size": size,
            }
            for n, size in (
                (1, 65_704_666), (2, 70_313_022), (3, 66_588_511),
                (4, 72_844_295), (5, 72_112_073), (6, 73_519_099),
                (7, 68_418_845), (8, 73_050_604), (9, 69_790_921),
                (10, 72_063_194), (11, 71_395_018), (12, 74_671_209),
                (14, 72_091_642),
            )
        ],
        {
            "url": f"{_HF_TAHOE_DE}/zeroshot/control_expression.parquet",
            "relpath": "raw/tahoe/control_expression.parquet",
            "size": 186_370_730,
        },
    ],
    "x_atlas": [
        {
            "url": f"{_HF_XATLAS}/metadata/gene_metadata.parquet",
            "relpath": "raw/x_atlas/gene_metadata.parquet",
            "size": 881_915,
        },
        {
            "url": f"{_HF_XATLAS}/data/HCT116_Batch106.parquet",
            "relpath": "raw/x_atlas/HCT116_Batch106.parquet",
            "size": 224_743_692,
        },
        {
            "url": f"{_HF_XATLAS}/data/HCT116_Batch8.parquet",
            "relpath": "raw/x_atlas/HCT116_Batch8.parquet",
            "size": 251_129_066,
        },
        {
            "url": f"{_HF_XATLAS}/data/HEK293T_Batch30.parquet",
            "relpath": "raw/x_atlas/HEK293T_Batch30.parquet",
            "size": 150_030_414,
        },
        {
            "url": f"{_HF_XATLAS}/data/HEK293T_Batch74.parquet",
            "relpath": "raw/x_atlas/HEK293T_Batch74.parquet",
            "size": 74_557_163,
        },
        {
            "url": f"{_HF_XATLAS}/data/HEK293T_Batch72.parquet",
            "relpath": "raw/x_atlas/HEK293T_Batch72.parquet",
            "size": 6_031_551,
        },
        {
            "url": "https://ndownloader.figshare.com/files/57368587",
            "relpath": "raw/x_atlas/guide_library.csv",
            "size": 3_648_784,
        },
    ],
    "replogle": [
        # Manifest audit 2026-11-30: Dataverse 7458695/7458694 are GEARS-filtered
        # essential zips, NOT the genome-wide pseudobulk. Official pseudobulk h5ad
        # lives on figshare Plus article 20029387 (doi:10.25452/figshare.plus.20029387.v1).
        {
            "url": "https://ndownloader.figshare.com/files/35773217",
            "relpath": "raw/replogle/K562_gwps_normalized_bulk_01.h5ad",
            "size": 374_587_922,
        },
        {
            "url": "https://ndownloader.figshare.com/files/35775512",
            "relpath": "raw/replogle/rpe1_normalized_bulk_01.h5ad",
            "size": 95_350_546,
        },
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch WellSafe-Cell Gate 0 public subsets (docs/14 §1).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("AI4S_DATA_DIR", "./data")),
        help="Destination root (default: AI4S_DATA_DIR or ./data).",
    )
    parser.add_argument(
        "--only",
        default=",".join(WELLSAFE_BENCHMARKS),
        help=f"Comma-separated subset of: {', '.join(WELLSAFE_BENCHMARKS)}.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files.")
    args = parser.parse_args()

    groups = [g.strip() for g in args.only.split(",") if g.strip()]
    unknown = [g for g in groups if g not in WELLSAFE_BENCHMARKS]
    if unknown:
        parser.error(f"unknown benchmark group(s): {unknown}")

    data_dir: Path = args.data_dir
    print(f"[INFO] data dir: {data_dir.resolve()}")
    specs = [s for g in groups for s in WELLSAFE_BENCHMARKS[g]]

    if not args.verify_only:
        for spec in specs:
            dest = data_dir / str(spec["relpath"])
            print(f"[FETCH] {spec['relpath']}", flush=True)
            _download_resumable(
                str(spec["url"]),
                dest,
                expected_size=int(spec["size"]) if spec.get("size") is not None else None,
                expected_md5=str(spec["md5"]) if spec.get("md5") is not None else None,
            )
            print(f"[OK] {spec['relpath']}", flush=True)

    problems = _verify_files(specs, data_dir)
    if problems:
        print("\n[FAIL] verification problems:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n[PASS] all requested WellSafe benchmark files verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())