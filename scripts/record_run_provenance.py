#!/usr/bin/env python3
"""V3.5 run manifest: hash actual inputs and preserve model/data evidence boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_ENV = ("AI4S_DATA_DIR", "AI4S_CACHE_DIR", "AI4S_OUT_DIR", "AI4S_SEED")
CONFIRMATORY_TIERS = ("confirmatory_real_model",)
SHA256_RE = re.compile(r"[0-9a-f]{64}")
ROOT = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _portable_path(path: Path) -> str:
    """Record repo-relative POSIX paths so a Windows artifact is readable on POSIX."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _container_image_sha256() -> str | None:
    """Accept a bare digest or sha256:<digest>; reject path-like labels."""
    value = os.environ.get("AI4S_CONTAINER_IMAGE_SHA256") or os.environ.get("AI4S_CONTAINER_IMAGE", "")
    value = value.strip()
    if value.startswith("sha256:"):
        value = value.removeprefix("sha256:")
    return value if SHA256_RE.fullmatch(value) else None


def _code_manifest(files: list[Path]) -> tuple[str | None, list[dict[str, object]]]:
    records: list[dict[str, object]] = []
    for path in files:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Declared code file is missing: {resolved}")
        digest = sha256(resolved)
        records.append({"path": _portable_path(resolved), "bytes": resolved.stat().st_size, "sha256": digest})
    if not records:
        return None, []
    joined = "\n".join(f"{record['sha256']} {record['bytes']}" for record in records)
    return hashlib.sha256(joined.encode()).hexdigest(), records


def run_provenance(seed: int | None = None, code_files: list[Path] | None = None) -> dict[str, object]:
    """Run-level fields for a descriptive evidence artifact, not a proof of correctness."""
    code_sha256, code_records = _code_manifest(code_files or [])
    return {
        "seed": seed,
        "code_sha256": code_sha256,
        "code_files": code_records,
        "python": sys.version,
        "platform": platform.platform(),
        "container_image": os.environ.get("AI4S_CONTAINER_IMAGE", "unrecorded_local_python"),
        "container_image_sha256": _container_image_sha256(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "environment": {key: os.environ.get(key) for key in REQUIRED_ENV},
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": "This run provenance records identity, not model or algorithm correctness.",
    }


def manifest_for_inputs(inputs: list[Path], evidence_tier: str) -> dict[str, object]:
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Refusing to certify missing input files: {missing}")
    records = [{"path": _portable_path(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in inputs]
    normalized = [record["path"] for record in records]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Input manifest contains duplicate paths; refusing ambiguous provenance.")
    joined = "\n".join(f"{r['sha256']} {r['bytes']}" for r in records).encode()
    return {
        "evidence_tier": evidence_tier,
        "input_files": records,
        "input_manifest_sha256": hashlib.sha256(joined).hexdigest(),
        "n_input_files": len(records),
    }


def write_manifest(args: argparse.Namespace) -> dict[str, object]:
    root = Path(args.repo_root).resolve()
    inputs = [Path(x).resolve() for x in args.input]
    manifest = manifest_for_inputs(inputs, args.evidence_tier)
    if args.evidence_tier in CONFIRMATORY_TIERS and not args.model_file:
        raise ValueError("Confirmatory real-model evidence requires --model-file with SHA256 provenance.")
    if args.evidence_tier in CONFIRMATORY_TIERS and (not args.model_name or not args.model_source):
        raise ValueError("Confirmatory real-model evidence requires explicit --model-name and --model-source.")
    model = [Path(x).resolve() for x in args.model_file]
    if any(not p.is_file() for p in model):
        raise FileNotFoundError("A declared model/checkpoint file is missing.")
    model_records = [
        {
            "path": _portable_path(p),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
            "model_name": args.model_name,
            "model_source": args.model_source,
        }
        for p in model
    ]
    model_manifest = (
        hashlib.sha256(
            "\n".join(
                f"{record['model_name']} {record['model_source']} {record['sha256']} {record['bytes']}"
                for record in model_records
            ).encode()
        ).hexdigest()
        if model_records
        else None
    )
    manifest.update({
        "model_name": args.model_name,
        "model_source": args.model_source,
        "model_files": model_records,
        "model_manifest_sha256": model_manifest,
    })
    manifest.update(run_provenance(
        seed=args.seed,
        code_files=[Path(args.code_file).resolve()] if args.code_file else [],
    ))
    try:
        manifest["source_control_revision"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["source_control_revision"] = "not_a_git_checkout"
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--evidence-tier", choices=("real_data_descriptive_baseline", "semi_synthetic_smoke", "cpu_surrogate", "confirmatory_real_model"), required=True)
    p.add_argument("--model-file", type=Path, action="append", default=[])
    p.add_argument("--model-name", default="none_cpu_baseline")
    p.add_argument("--model-source", default="not_applicable")
    p.add_argument("--code-file", type=Path)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = p.parse_args()
    write_manifest(args)
    print(f"[OK] evidence manifest: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
