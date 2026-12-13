#!/usr/bin/env python3
"""Build the verified WellSafe-Cell V6.1 Nature Methods submission bundle."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_submission_readiness import run_audit
PKG = REPO_ROOT / "manuscripts/WellSafe_Cell_Submission_Ready"
ZIP_PATH = PKG / "WellSafe_Cell_V6_1_Nature_Methods_Submission.zip"
MANIFEST_PATH = PKG / "SUBMISSION_BUNDLE_MANIFEST_V6_1.txt"
EXCLUDE_SUFFIXES = {".aux", ".log", ".out", ".fls", ".fdb_latexmk", ".synctex.gz"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    audit = run_audit(REPO_ROOT)
    if not audit["passed"]:
        raise RuntimeError(f"Submission audit failed: {audit['errors']}")

    files: list[tuple[Path, str]] = []
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or path.suffix.lower() in EXCLUDE_SUFFIXES or path.suffix.lower() == ".zip":
            continue
        if path == ZIP_PATH or path == MANIFEST_PATH:
            continue
        files.append((path, path.relative_to(PKG).as_posix()))

    extras = [
        (REPO_ROOT / "data_manifests/wellsafe_v6_croissant.jsonld", "99_Code_Metadata/wellsafe_v6_croissant.jsonld"),
        (REPO_ROOT / "environments/wellsafe_v6_pinned_requirements.txt", "99_Code_Metadata/wellsafe_v6_pinned_requirements.txt"),
        (REPO_ROOT / "scripts/audit_submission_readiness.py", "99_Code_Metadata/audit_submission_readiness.py"),
        (REPO_ROOT / "scripts/verify_submission_bibliography.py", "99_Code_Metadata/verify_submission_bibliography.py"),
    ]
    existing_arcnames = {arcname for _, arcname in files}
    for path, arcname in extras:
        if not path.exists():
            raise FileNotFoundError(path)
        if arcname not in existing_arcnames:
            files.append((path, arcname))

    readme = PKG / "99_Code_Metadata/README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(
        "# Code metadata\n\nComplete source code and deterministic renderers: https://github.com/0G-Bhqc/wellsafe-cell (v1.0.4).\n"
        "Archived release: https://doi.org/10.5281/zenodo.25148874.\n",
        encoding="utf-8",
    )
    if "99_Code_Metadata/README.md" not in {arcname for _, arcname in files}:
        files.append((readme, "99_Code_Metadata/README.md"))
    files.sort(key=lambda item: item[1])

    entries: list[str] = []
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path, arcname in files:
            raw = path.read_bytes()
            info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 13, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, raw)
            entries.append(f"{len(raw):10d}  {sha256(raw)}  {arcname}")

    with zipfile.ZipFile(ZIP_PATH) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"Corrupt zip entry: {bad}")

    raw_zip = ZIP_PATH.read_bytes()
    manifest = "\n".join([
        "# WellSafe-Cell V6.1 — Nature Methods Submission Bundle Manifest",
        f"Archive: {ZIP_PATH.name}",
        f"Archive bytes: {len(raw_zip)}",
        f"Archive SHA256: {sha256(raw_zip)}",
        f"Files: {len(files)}",
        "",
        "     Bytes  SHA256                                                            Archive Path",
        "----------  ----------------------------------------------------------------  ------------------------------------------------------------",
        *entries,
        "",
    ])
    MANIFEST_PATH.write_text(manifest, encoding="utf-8")
    print(json.dumps({"passed": True, "zip_path": str(ZIP_PATH), "zip_sha256": sha256(raw_zip), "n_files": len(files), "manifest_path": str(MANIFEST_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
