"""Run V3.5 WellSafe-Cell confirmatory 7-row ablation + cell-eval2, or fail closed BLOCKED.

Preserves strict fail-closed semantics: omitting required real prerequisites or
supplying unverified / mismatched inputs emits status="BLOCKED" and exits with 2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.src.model_prerequisites import blocked_payload  # noqa: E402
from scripts.record_run_provenance import run_provenance  # noqa: E402

GATE = "gate_1_frozen_model_confirmation_v3_5"


def _emit_blocked(out_path: Path, missing: list[str], mode: str) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(blocked_payload("wellsafe_cell", GATE, missing, mode), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[BLOCKED] No neural-model confirmatory result emitted: {out_path}")
    return 2


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings-dir", type=Path, default=None)
    p.add_argument("--split-manifest", type=Path, default=None)
    p.add_argument("--official-root", type=Path, default=None)
    p.add_argument("--seed", type=int, default=int(os.environ.get("AI4S_SEED", "3501")))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    missing: list[str] = []
    if args.embeddings_dir is None or not args.embeddings_dir.is_dir():
        missing.append("verified official scgpt/se600m frozen embedding directory")
    else:
        for m in ("scgpt", "se600m"):
            for ds in ("replogle", "xatlas", "arc_vcc"):
                if not (args.embeddings_dir / f"{m}_{ds}.npz").is_file():
                    missing.append(f"verified official {m} frozen embedding NPZ ({m}_{ds}.npz)")

    if args.split_manifest is None or not args.split_manifest.is_file():
        missing.append("shared real perturbation/fold split manifest")

    if args.official_root is None or not args.official_root.is_dir():
        missing.append("official Arc VCC cell-eval2 and model checkpoints root")
    else:
        for rel in (
            "scgpt_human/best_model.pt",
            "se600m/model.safetensors",
            "se600m/protein_embeddings.pt",
            "cell-eval2/src/cell_eval2/__init__.py",
        ):
            if not (args.official_root / rel).is_file():
                missing.append(f"official prerequisite: {rel}")

    if missing:
        return _emit_blocked(args.out, missing, "missing_real_model_or_evaluation_inputs")

    from projects.regulon_rank_cp.src.wellsafe_v35_pipeline import run_full_confirmation_v35

    try:
        result = run_full_confirmation_v35(
            repo_root=REPO_ROOT,
            embeddings_dir=args.embeddings_dir,
            split_manifest_path=args.split_manifest,
            official_root=args.official_root,
            seed=args.seed,
        )
    except Exception as exc:
        return _emit_blocked(args.out, [f"prerequisite_verification_failed: {exc}"], "verification_failed")

    code_files = [
        Path(__file__),
        REPO_ROOT / "projects" / "regulon_rank_cp" / "src" / "wellsafe_v35_pipeline.py",
        REPO_ROOT / "projects" / "regulon_rank_cp" / "src" / "operators.py",
        REPO_ROOT / "projects" / "regulon_rank_cp" / "src" / "gate0_stats.py",
    ]
    downstream_prov = run_provenance(seed=args.seed, code_files=code_files)
    # Keep upstream SCNet container_image_sha256, slurm_job_id, and gpu_hours_used intact;
    # attach code manifest at top level and record local confirmation provenance separately.
    result["seed"] = args.seed
    result["code_sha256"] = downstream_prov["code_sha256"]
    result["code_files"] = downstream_prov["code_files"]
    result["downstream_confirmation_provenance"] = downstream_prov

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote V3.5 confirmatory gate metrics: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
