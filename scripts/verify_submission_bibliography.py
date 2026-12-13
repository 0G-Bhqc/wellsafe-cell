#!/usr/bin/env python3
"""Verify all 50 references in the WellSafe-Cell V6.1 manuscript."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_v5_bibliography import REFERENCE_SPECS, _fetch_arxiv, _fetch_crossref, _fetch_openalex_doi


def build_specs() -> list[tuple[str, str, str, int | None, str]]:
    removed = {"bunne2024", "hetzel2022", "bereket2023"}
    specs = [s for s in REFERENCE_SPECS if s[0] not in removed]
    overrides = {
        "adduri2025": ("adduri2025", "doi", "10.1016/j.cell.2026.07.052", 2026, "adduri"),
        "rosen2023": ("rosen2023", "doi", "10.1038/s41586-026-10689-z", 2026, "rosen"),
        "angelopoulos2026": ("angelopoulos2026", "doi", "10.1098/rsta.2025.0068", 2026, "angelopoulos"),
    }
    specs = [overrides.get(s[0], s) for s in specs]
    specs.extend([
        ("waudbysmith2024", "doi", "10.1093/jrsssb/qkad009", 2024, "waudby-smith"),
        ("wu2024", "doi", "10.52202/085713-3225", 2025, "wu"),
        ("miller2026", "doi", "10.1038/s41587-026-03307-w", 2026, "miller"),
    ])
    return specs


def main() -> int:
    main_tex = (REPO_ROOT / "manuscripts/WellSafe_Cell_Submission_Ready/01_WellSafe_Cell_Manuscript.tex").read_text(encoding="utf-8")
    bibkeys = re.findall(r"\\bibitem\{([^}]+)\}", main_tex)
    specs = build_specs()
    spec_keys = [s[0] for s in specs]
    if len(specs) != 50 or set(spec_keys) != set(bibkeys):
        raise RuntimeError(f"Spec/manuscript mismatch: specs={len(specs)}, bib={len(bibkeys)}, missing={set(bibkeys)-set(spec_keys)}, extra={set(spec_keys)-set(bibkeys)}")

    verified: dict[str, Any] = {}
    failed: list[str] = []
    for key, kind, ident, _year, expected_surname in specs:
        rec = _fetch_crossref(ident) or _fetch_openalex_doi(ident) if kind == "doi" else _fetch_arxiv(ident)
        if rec is None:
            failed.append(f"{key} ({ident}): lookup failed")
            print(f"[MISS] {key} ({ident})", flush=True)
            continue
        authors_lower = " ".join(rec.get("authors", [])).lower()
        if expected_surname.lower() not in authors_lower:
            failed.append(f"{key} ({ident}): expected surname {expected_surname}, got {rec.get('authors', [])}")
            print(f"[MISMATCH] {key}: {rec.get('title')}", flush=True)
            continue
        verified[key] = rec
        print(f"[OK] {key:18s} | {rec.get('year')} | {rec.get('venue')} | {rec.get('title')}", flush=True)
        time.sleep(0.12)

    out = REPO_ROOT / "outputs/stage2/v6_verified_references.json"
    out.write_text(json.dumps({"n_verified": len(verified), "n_failed": len(failed), "failed": failed, "references": verified}, indent=2), encoding="utf-8")
    print(f"Verified {len(verified)}/50 -> {out}")
    return 0 if len(verified) == 50 and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
