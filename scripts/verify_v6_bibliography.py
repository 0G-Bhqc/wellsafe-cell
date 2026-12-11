#!/usr/bin/env python3
"""Verify 51/51 scholarly references for WellSafe-Cell V6.0 (+ waudbysmith2024 via CrossRef/OpenAlex)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_v5_bibliography import _fetch_crossref, _fetch_openalex_doi


V6_EXTRA_SPECS = [
    ("waudbysmith2024", "doi", "10.1093/jrsssb/qkad009", 2024, "waudby-smith"),
    ("rosen2023", "doi", "10.1038/s41586-026-10689-z", 2026, "rosen"),
]


def main() -> int:
    v5_path = REPO_ROOT / "outputs/stage2/v5_verified_references.json"
    v5_data = json.loads(v5_path.read_text(encoding="utf-8"))
    verified: dict[str, Any] = dict(v5_data["references"])
    failed: list[str] = list(v5_data.get("failed", []))

    for key, _kind, doi, _yr, exp_sur in V6_EXTRA_SPECS:
        rec = _fetch_crossref(doi) or _fetch_openalex_doi(doi)
        if rec is None:
            failed.append(f"{key} ({doi}): lookup failed")
            continue
        all_auth_low = " ".join(rec["authors"]).lower()
        if exp_sur not in all_auth_low:
            failed.append(f"{key} ({doi}): surname {exp_sur} missing")
            continue
        verified[key] = rec
        print(f"[OK] {key:16s} | {rec['year']} | {rec['first_author']} | {rec['venue']} | {rec['title']}")

    out_path = REPO_ROOT / "outputs/stage2/v6_verified_references.json"
    out_path.write_text(
        json.dumps({"n_verified": len(verified), "n_failed": len(failed), "failed": failed, "references": verified}, indent=2),
        encoding="utf-8",
    )
    print(f"Verified {len(verified)}/51 references -> {out_path}")
    return 0 if len(failed) == 0 and len(verified) == 51 else 1


if __name__ == "__main__":
    raise SystemExit(main())
