#!/usr/bin/env python3
"""Run golden-output test and extract frozen neural embeddings for scGPT / SE-600M.

Emits NPZ files conforming strictly to `projects.regulon_rank_cp.src.model_prerequisites.load_frozen_embedding`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.src.model_prerequisites import load_frozen_embedding  # noqa: E402
from projects.regulon_rank_cp.src.scgpt_adapter import (  # noqa: E402
    encode_scgpt_matrix,
    load_scgpt_model,
    run_scgpt_golden_test,
)
from projects.regulon_rank_cp.src.se600m_adapter import (  # noqa: E402
    encode_se600m_matrix,
    load_se600m_model,
    run_se600m_golden_test,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("scgpt", "se600m"), required=True)
    p.add_argument("--official-root", type=Path, default=REPO_ROOT / ".cache_local/wellsafe_official")
    p.add_argument("--inputs-dir", type=Path, default=REPO_ROOT / ".cache_local/wellsafe_v35_inputs")
    p.add_argument("--h1-h5ad", type=Path, default=REPO_ROOT / "data/raw/arc_vcc/H1-VCC-2025-training.h5ad")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".cache_local/wellsafe_v35_embeddings")
    p.add_argument("--golden-test-only", action="store_true")
    p.add_argument("--n-golden-cells", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--amp-dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    t0 = time.monotonic()

    if args.model == "scgpt":
        repo = args.official_root / "scGPT"
        ckpt_dir = args.official_root / "scgpt_human"
        ckpt_path = ckpt_dir / "best_model.pt"
        ckpt_sha = _sha256(ckpt_path)
        golden = run_scgpt_golden_test(repo, ckpt_dir, args.h1_h5ad, device=device, n_cells=args.n_golden_cells)
        (args.out_dir / "scgpt_golden_test.json").write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
        print(f"[PASS] scGPT golden test on {device}: {golden}")
        if args.golden_test_only:
            return 0

        bs = args.batch_size or 64
        model, vocab, model_args = load_scgpt_model(repo, ckpt_dir, device=device)

        def _encode_fn(mat, genes):
            return encode_scgpt_matrix(model, vocab, model_args, mat, genes, batch_size=bs, seed=3501, amp_dtype=args.amp_dtype)
    else:
        repo = args.official_root / "state"
        ckpt_dir = args.official_root / "se600m"
        ckpt_path = ckpt_dir / "model.safetensors"
        ckpt_sha = _sha256(ckpt_path)
        golden = run_se600m_golden_test(
            repo,
            ckpt_dir,
            args.h1_h5ad,
            device=device,
            n_cells=args.n_golden_cells,
            check_fp16_parity=(device.type == "cuda" and args.amp_dtype == "fp16"),
        )
        (args.out_dir / "se600m_golden_test.json").write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
        print(f"[PASS] SE-600M golden test on {device}: {golden}")
        if args.golden_test_only:
            return 0

        bs = args.batch_size or (8 if device.type == "cuda" else 4)
        model, gpos, cfg_sum = load_se600m_model(repo, ckpt_dir, device=device)

        def _encode_fn(mat, genes):
            return encode_se600m_matrix(model, gpos, cfg_sum, mat, genes, batch_size=bs, seed=3501, amp_dtype=args.amp_dtype)

    pack_manifest = json.loads((args.inputs_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
    container_sha = os.environ.get("AI4S_CONTAINER_IMAGE_SHA256", "")
    datasets_report = {}

    for ds_name in ("arc_vcc", "replogle", "xatlas"):
        ds_meta = pack_manifest["packs"][ds_name]
        in_npz = args.inputs_dir / ds_meta["path"]
        with np.load(in_npz, allow_pickle=False) as z:
            mat = np.asarray(z["matrix"], dtype=np.float32)
            rows = np.asarray(z["rows"]).astype(str)
            genes = np.asarray(z["genes"]).astype(str)
            in_sha = str(z["input_sha256"].item())

        ds_t0 = time.monotonic()
        res = _encode_fn(mat, genes)
        ds_sec = time.monotonic() - ds_t0
        emb = res["embedding"]

        meta_json = json.dumps(
            {
                "model_name": args.model,
                "model_source": "official",
                "checkpoint_sha256": ckpt_sha,
                "input_sha256": in_sha,
                "all_inputs_manifest_sha256": pack_manifest["all_inputs_manifest_sha256"],
                "split_manifest_sha256": pack_manifest["split_manifest_sha256"],
                "dataset": ds_name,
                "slurm_job_id": slurm_job_id,
                "container_image_sha256": container_sha,
                "amp_dtype": args.amp_dtype,
                "wall_seconds": round(ds_sec, 3),
                "gpu_hours_used": round(ds_sec / 3600.0, 6) if device.type == "cuda" else 0.0,
            }
        )
        out_npz = args.out_dir / f"{args.model}_{ds_name}.npz"
        np.savez(
            out_npz,
            embedding=emb.astype(np.float32),
            rows=np.asarray(rows.tolist(), dtype=str),
            metadata_json=np.asarray(meta_json, dtype=str),
        )
        # Verify contract immediately after write
        verified = load_frozen_embedding(
            out_npz,
            "embedding",
            args.model,
            "official",
            expected_checkpoint_sha256=ckpt_sha,
            expected_input_sha256=in_sha,
        )
        datasets_report[ds_name] = {
            "out_npz": out_npz.name,
            "shape": list(verified["matrix"].shape),
            "file_sha256": verified["file_sha256"],
            "input_sha256": in_sha,
            "wall_seconds": round(ds_sec, 3),
        }
        print(f"[PASS] Extracted & verified {out_npz.name} shape={verified['matrix'].shape} ({ds_sec:.1f}s)")

    total_sec = time.monotonic() - t0
    report = {
        "model_name": args.model,
        "checkpoint_sha256": ckpt_sha,
        "device": str(device),
        "amp_dtype": args.amp_dtype,
        "slurm_job_id": slurm_job_id,
        "container_image_sha256": container_sha,
        "wall_seconds": round(total_sec, 3),
        "gpu_hours_used": round(total_sec / 3600.0, 6) if device.type == "cuda" else 0.0,
        "golden_test": golden,
        "datasets": datasets_report,
    }
    report_path = args.out_dir / f"{args.model}_extraction_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote extraction report to {report_path} (total {total_sec:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
