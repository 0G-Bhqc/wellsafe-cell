"""Real SolubleMPNN LoRA/DPO prerequisite gate and runner, never a silent CPU fallback.

If required official checkpoints, backbones, or adapter inputs are absent, this
script fails closed with status ``BLOCKED`` (exit code 2). When supplied with
audited inputs in ``--mode golden|train_eval|eval_traces``, it executes the
official ``dauparas/LigandMPNN`` (``model_type="soluble_mpnn"``) adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.src.model_prerequisites import blocked_payload  # noqa: E402
from projects.topo_expr_rc.src.model_prerequisites import (  # noqa: E402
    checkpoint_digest,
    hash_backbones,
    load_trace_contract,
)
from scripts.record_run_provenance import manifest_for_inputs, run_provenance  # noqa: E402

GATE = "gate_1b_real_solublempnn_v3_5"


def _emit_blocked(args: argparse.Namespace, missing: list[str], reason: str) -> int:
    payload = blocked_payload("cascade_crc", GATE, missing, reason)
    if args.backbone_dir is not None and args.backbone_dir.is_dir():
        payload["backbone_manifest_sha256"] = hash_backbones(args.backbone_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[BLOCKED] No SolubleMPNN result emitted: {args.out}")
    return 2


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("golden", "train_eval", "eval_traces"), default="train_eval")
    p.add_argument("--ligandmpnn-repo", type=Path)
    p.add_argument("--base-checkpoint", type=Path)
    p.add_argument("--aligned-checkpoint", type=Path)
    p.add_argument("--backbone-dir", type=Path)
    p.add_argument("--overath-csv", type=Path)
    p.add_argument("--base-traces", type=Path)
    p.add_argument("--aligned-traces", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=int(os.environ.get("AI4S_SEED", "42")))
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--beta-dpo", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--steps-per-fold", type=int, default=400)
    p.add_argument("--kl-reg", type=float, default=1e-2)
    p.add_argument("--max-hours", type=float, default=4.5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    missing = []
    if args.base_checkpoint is None or not args.base_checkpoint.is_file():
        missing.append("official SolubleMPNN base checkpoint")
    if args.backbone_dir is None or not args.backbone_dir.is_dir():
        missing.append("real fold-disjoint PDB backbone directory")
    if args.overath_csv is None or not args.overath_csv.is_file():
        missing.append("Overath benchmark CSV")

    if args.mode in ("golden", "train_eval"):
        if args.ligandmpnn_repo is None or not (args.ligandmpnn_repo / "model_utils.py").is_file():
            missing.append("audited official dauparas/LigandMPNN repository")
    if args.mode == "eval_traces":
        if args.aligned_checkpoint is None or not args.aligned_checkpoint.is_file():
            missing.append("trained distinct aligned checkpoint")
        if args.base_traces is None or not args.base_traces.is_file():
            missing.append("base conditional log-probability traces NPZ")
        if args.aligned_traces is None or not args.aligned_traces.is_file():
            missing.append("held-out aligned conditional log-probability traces NPZ")

    if missing:
        return _emit_blocked(args, missing, "missing_real_model_backbone_or_checkpoint")

    from projects.topo_expr_rc.src.solublempnn_adapter import (
        OFFICIAL_SOLUBLEMPNN_COMMIT,
        OFFICIAL_SOLUBLEMPNN_REPO,
        evaluate_overath_traces,
        load_labeled_overath_records,
        run_golden_test,
        train_and_evaluate_overath_loto,
    )

    if args.mode == "golden":
        payload = run_golden_test(
            repo_dir=args.ligandmpnn_repo,
            checkpoint_path=args.base_checkpoint,
            pdb_dir=args.backbone_dir,
            csv_path=args.overath_csv,
            device=args.device,
            seed=args.seed,
            rank=args.rank,
            alpha=args.alpha,
        )
    elif args.mode == "train_eval":
        out_dir = args.out_dir or args.out.parent
        payload = train_and_evaluate_overath_loto(
            repo_dir=args.ligandmpnn_repo,
            checkpoint_path=args.base_checkpoint,
            pdb_dir=args.backbone_dir,
            csv_path=args.overath_csv,
            out_dir=out_dir,
            device=args.device,
            seed=args.seed,
            rank=args.rank,
            alpha=args.alpha,
            beta_dpo=args.beta_dpo,
            lr=args.lr,
            steps_per_fold=args.steps_per_fold,
            kl_reg=args.kl_reg,
            max_hours=args.max_hours,
        )
    else:
        base_sha = checkpoint_digest(args.base_checkpoint)
        aligned_sha = checkpoint_digest(args.aligned_checkpoint)
        if base_sha == aligned_sha:
            return _emit_blocked(args, ["distinct aligned checkpoint"], "aligned_checkpoint_matches_base")
        base_trace = load_trace_contract(args.base_traces, base_sha)
        aligned_trace = load_trace_contract(args.aligned_traces, aligned_sha)
        labeled = load_labeled_overath_records(args.overath_csv, args.backbone_dir)
        eval_metrics = evaluate_overath_traces(labeled, base_trace, aligned_trace)
        input_manifest = manifest_for_inputs([args.overath_csv], "confirmatory_real_model")
        model_manifest = manifest_for_inputs([args.base_checkpoint], "confirmatory_real_model")
        ckpt_rec = model_manifest["input_files"][0]
        ckpt_rec["model_name"] = "solublempnn"
        ckpt_rec["model_source"] = f"official:{OFFICIAL_SOLUBLEMPNN_REPO}@{OFFICIAL_SOLUBLEMPNN_COMMIT}"
        model_manifest_sha256 = hashlib.sha256(
            f"{ckpt_rec['model_name']} {ckpt_rec['model_source']} {ckpt_rec['sha256']} {ckpt_rec['bytes']}".encode()
        ).hexdigest()
        prov = run_provenance(
            seed=args.seed,
            code_files=[
                Path(__file__),
                REPO_ROOT / "projects" / "topo_expr_rc" / "src" / "solublempnn_adapter.py",
            ],
        )
        payload = {
            "protocol_version": "3.5.0",
            "project": "cascade_crc",
            "gate": GATE,
            "evidence_tier": "confirmatory_real_model",
            "protocol_object_measured": True,
            "real_decoder_lora_dpo_measured": True,
            "real_backbones_measured": True,
            "fold_disjoint_evaluation": True,
            "base_checkpoint_sha256": base_sha,
            "aligned_checkpoint_sha256": aligned_sha,
            "backbone_manifest_sha256": hash_backbones(args.backbone_dir),
            "input_files": input_manifest["input_files"],
            "input_manifest_sha256": input_manifest["input_manifest_sha256"],
            "model_files": [ckpt_rec],
            "model_manifest_sha256": model_manifest_sha256,
            **prov,
            **eval_metrics,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {args.mode} output: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
