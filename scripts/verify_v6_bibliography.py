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

from scripts.verify_v5_bibliography import _fetch_arxiv, _fetch_crossref, _fetch_openalex_doi


V6_EXTRA_SPECS = [
    ("waudbysmith2024", "doi", "10.1093/jrsssb/qkad009", 2024, "waudby-smith"),
    ("rosen2023", "doi", "10.1038/s41586-026-10689-z", 2026, "rosen"),
    ("adduri2025", "doi", "10.1016/j.cell.2026.07.052", 2026, "adduri"),
    ("wu2024", "arxiv", "2408.10609", 2024, "wu"),
]


def main() -> int:
    v5_path = REPO_ROOT / "outputs/stage2/v5_verified_references.json"
    v5_data = json.loads(v5_path.read_text(encoding="utf-8"))
    verified: dict[str, Any] = dict(v5_data["references"])
    failed: list[str] = list(v5_data.get("failed", []))

    for key, kind, ident, _yr, exp_sur in V6_EXTRA_SPECS:
        if kind == "arxiv":
            rec = _fetch_arxiv(ident)
        else:
            rec = _fetch_crossref(ident) or _fetch_openalex_doi(ident)
        if rec is None:
            failed.append(f"{key} ({ident}): lookup failed")
            continue
        all_auth_low = " ".join(rec["authors"]).lower()
        if exp_sur not in all_auth_low:
            failed.append(f"{key} ({ident}): surname {exp_sur} missing")
            continue
        verified[key] = rec
        print(f"[OK] {key:16s} | {rec['year']} | {rec['first_author']} | {rec['venue']} | {rec['title']}")

    out_path = REPO_ROOT / "outputs/stage2/v6_verified_references.json"
    out_path.write_text(
        json.dumps({"n_verified": len(verified), "n_failed": len(failed), "failed": failed, "references": verified}, indent=2),
        encoding="utf-8",
    )
    print(f"Verified {len(verified)}/52 references -> {out_path}")
    return 0 if len(failed) == 0 and len(verified) == 52 else 1


if __name__ == "__main__":
    raise SystemExit(main())
