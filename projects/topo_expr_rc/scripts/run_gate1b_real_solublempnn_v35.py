"""Real SolubleMPNN LoRA/DPO prerequisite gate, never a silent CPU fallback.

Official decoder loading/injection is intentionally not fabricated here. Real
fold-disjoint trace evaluation is separate and still requires measured outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from projects.regulon_rank_cp.src.model_prerequisites import blocked_payload
from projects.topo_expr_rc.src.model_prerequisites import checkpoint_digest, hash_backbones, load_trace_contract

GATE = "gate_1b_real_solublempnn_v3_5"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", type=Path)
    p.add_argument("--aligned-checkpoint", type=Path)
    p.add_argument("--backbone-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    missing = [label for label, path in (("official SolubleMPNN base checkpoint", args.base_checkpoint),
                                        ("trained distinct aligned checkpoint", args.aligned_checkpoint))
               if path is None or not path.is_file()]
    if args.backbone_dir is None or not args.backbone_dir.is_dir():
        missing.append("real fold-disjoint PDB backbone directory")
    missing += ["reviewed official SolubleMPNN decoder and LoRA injection implementation",
                "training-only DPO pair manifest and held-out real log-probability traces"]
    if not missing:
        raise NotImplementedError("Real decoder training cannot be inferred from checkpoint paths; review the pinned model adapter first.")
    payload = blocked_payload("cascade_crc", GATE, missing, "missing_real_model_backbone_or_checkpoint")
    if args.backbone_dir is not None and args.backbone_dir.is_dir():
        payload["backbone_manifest_sha256"] = hash_backbones(args.backbone_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[BLOCKED] No SolubleMPNN result emitted: {args.out}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
