"""Validate the real scGPT/SE-600M confirmation inputs, or explicitly BLOCK.

This is an evidence-gate entry point, not an implementation of either neural
model. Official model adapters require separately reviewed and pinned sources.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from projects.regulon_rank_cp.src.model_prerequisites import blocked_payload, load_frozen_embedding

GATE = "gate_1_frozen_model_confirmation_v3_5"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scgpt-npz", type=Path)
    p.add_argument("--se600m-npz", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    missing = []
    for name, path in (("scgpt", args.scgpt_npz), ("se600m", args.se600m_npz)):
        if path is None:
            missing.append(f"verified official {name} frozen embedding NPZ")
    missing += ["official Arc VCC inputs and cell-eval2 adapter", "real X-Atlas lineage transfer panel",
                "official model sources and checkpoint manifests", "shared real perturbation/fold split manifest"]
    if not missing:
        # No synthetic replacements: even supplied files must pass the strict contract.
        for name, path in (("scgpt", args.scgpt_npz), ("se600m", args.se600m_npz)):
            load_frozen_embedding(path, "embedding", name, "declared_official_source_pending_pinning")
        raise NotImplementedError("Official model/eval adapters are not installed; no confirmatory result is emitted.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(blocked_payload("wellsafe_cell", GATE, missing, "missing_real_model_or_evaluation_inputs"), indent=2) + "\n", encoding="utf-8")
    print(f"[BLOCKED] No neural-model result emitted: {args.out}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
