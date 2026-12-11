#!/usr/bin/env python3
"""Assemble the verified, self-contained Nature Methods (Analysis) submission zip for WellSafe-Cell V6.0."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_v6_manuscript_integrity import run_v6_integrity_audit


FORBIDDEN_SUFFIXES = {".npz", ".pt", ".pth", ".h5ad", ".ckpt", ".safetensors", ".sif"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_nature_submission_bundle_v6(repo_root: Path) -> dict[str, object]:
    """Run deterministic V6 integrity audit and pack a clean Nature Methods portal zip."""
    audit = run_v6_integrity_audit(repo_root, write_source_data_index=False)
    if not audit["passed"]:
        raise RuntimeError(f"V6 integrity audit failed: {audit['errors']}")

    pkg_dir = repo_root / "manuscripts/v6_submission_package"
    zip_path = pkg_dir / "WellSafe_Cell_V6_0_Nature_Methods_Submission.zip"
    manifest_path = pkg_dir / "SUBMISSION_BUNDLE_MANIFEST_V6.txt"

    file_mapping: list[tuple[Path, str]] = [
        (pkg_dir / "README_UPLOAD_GUIDE_V6.md", "00_README_UPLOAD_GUIDE_V6.md"),
        (repo_root / "manuscripts/wellsafe_cell_v6_0.pdf", "01_Manuscript/wellsafe_cell_v6_0.pdf"),
        (repo_root / "manuscripts/wellsafe_cell_v6_0.tex", "01_Manuscript/wellsafe_cell_v6_0.tex"),
        (pkg_dir / "cover_letter_nature_methods_v6.pdf", "01_Manuscript/cover_letter_nature_methods_v6.pdf"),
        (pkg_dir / "cover_letter_nature_methods_v6.tex", "01_Manuscript/cover_letter_nature_methods_v6.tex"),
        (pkg_dir / "cover_letter_nature_methods_v6.md", "01_Manuscript/cover_letter_nature_methods_v6.md"),
        (
            repo_root / "manuscripts/supplementary_wellsafe_v6_0.pdf",
            "02_Supplementary_Information/supplementary_wellsafe_v6_0.pdf",
        ),
        (
            repo_root / "manuscripts/supplementary_wellsafe_v6_0.tex",
            "02_Supplementary_Information/supplementary_wellsafe_v6_0.tex",
        ),
        (
            repo_root / "outputs/figures/fig0_wellsafe_v6_overview_schematic.pdf",
            "03_Figures_Vector/Fig1_overview_schematic.pdf",
        ),
        (
            repo_root / "outputs/figures/fig0_wellsafe_v6_overview_schematic.svg",
            "03_Figures_Vector/Fig1_overview_schematic.svg",
        ),
        (
            repo_root / "outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.pdf",
            "03_Figures_Vector/Fig2_cross_arch_performance.pdf",
        ),
        (
            repo_root / "outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.svg",
            "03_Figures_Vector/Fig2_cross_arch_performance.svg",
        ),
        (
            repo_root / "outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.pdf",
            "03_Figures_Vector/Fig3_arc_cell_eval2_ci.pdf",
        ),
        (
            repo_root / "outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.svg",
            "03_Figures_Vector/Fig3_arc_cell_eval2_ci.svg",
        ),
        (
            repo_root / "outputs/figures/fig4_wellsafe_v5_a1_and_wcrc_invariance.pdf",
            "03_Figures_Vector/Fig4_a1_and_wcrc_invariance.pdf",
        ),
        (
            repo_root / "outputs/figures/fig4_wellsafe_v5_a1_and_wcrc_invariance.svg",
            "03_Figures_Vector/Fig4_a1_and_wcrc_invariance.svg",
        ),
        (
            repo_root / "outputs/figures/fig5_wellsafe_v6_native_state_and_cawcrc.pdf",
            "03_Figures_Vector/Fig5_native_state_and_cawcrc.pdf",
        ),
        (
            repo_root / "outputs/figures/fig5_wellsafe_v6_native_state_and_cawcrc.svg",
            "03_Figures_Vector/Fig5_native_state_and_cawcrc.svg",
        ),
        (
            repo_root / "outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.pdf",
            "03_Figures_Vector/ED_Fig1_multiseed_stability.pdf",
        ),
        (
            repo_root / "outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.svg",
            "03_Figures_Vector/ED_Fig1_multiseed_stability.svg",
        ),
        (
            repo_root / "outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.pdf",
            "03_Figures_Vector/ED_Fig2_paired_and_prop1d.pdf",
        ),
        (
            repo_root / "outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.svg",
            "03_Figures_Vector/ED_Fig2_paired_and_prop1d.svg",
        ),
        (
            repo_root / "outputs/figures/ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.pdf",
            "03_Figures_Vector/ED_Fig3_multisplit_and_kelly_mc.pdf",
        ),
        (
            repo_root / "outputs/figures/ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.svg",
            "03_Figures_Vector/ED_Fig3_multisplit_and_kelly_mc.svg",
        ),
        (pkg_dir / "source_data_index_v6.csv", "04_Source_Data/source_data_index_v6.csv"),
        (pkg_dir / "source_data_index_v6.md", "04_Source_Data/source_data_index_v6.md"),
        (pkg_dir / "reviewer2_pre_rebuttal_faq_v6.md", "05_Reviewer_PreRebuttal/reviewer2_pre_rebuttal_faq_v6.md"),
    ]

    for csv_path in sorted((repo_root / "manuscripts/v6_nature_tables").glob("*.csv")):
        file_mapping.append((csv_path, f"04_Source_Data/v6_nature_tables/{csv_path.name}"))
    for csv_path in sorted((repo_root / "manuscripts/v5_nature_tables").glob("*.csv")):
        file_mapping.append((csv_path, f"04_Source_Data/v5_nature_tables/{csv_path.name}"))
    for csv_path in sorted((repo_root / "manuscripts/v4_stage2_wellsafe_tables").glob("*.csv")):
        file_mapping.append((csv_path, f"04_Source_Data/v4_stage2_wellsafe_tables/{csv_path.name}"))
    for json_path in sorted((repo_root / "outputs/stage2").glob("*.json")):
        file_mapping.append((json_path, f"04_Source_Data/stage2_json/{json_path.name}"))

    file_mapping.sort(key=lambda pair: pair[1])

    entries_log: list[str] = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in file_mapping:
            if not src.exists():
                raise FileNotFoundError(f"Missing bundle source file: {src}")
            if src.suffix.lower() in FORBIDDEN_SUFFIXES:
                raise RuntimeError(f"Forbidden large-cache/checkpoint suffix in bundle: {src}")
            raw = src.read_bytes()
            zi = zipfile.ZipInfo(filename=arcname, date_time=(2026, 12, 11, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, raw)
            entries_log.append(f"{len(raw):10d}  {_sha256_bytes(raw)}  {arcname}")

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt entry inside generated zip: {bad}")

    zip_bytes = zip_path.read_bytes()
    zip_sha256 = _sha256_bytes(zip_bytes)
    manifest_lines = [
        "# WellSafe-Cell V6.0 — Nature Methods Submission Bundle Manifest",
        f"Archive: {zip_path.name}",
        f"Archive Size (bytes): {len(zip_bytes)}",
        f"Archive SHA256: {zip_sha256}",
        f"Total Files: {len(file_mapping)}",
        "",
        "     Bytes  SHA256                                                            Archive Path",
        "----------  ----------------------------------------------------------------  ------------------------------------------------------------",
        *entries_log,
        "",
    ]
    manifest_path.write_text("\n".join(manifest_lines), encoding="utf-8")

    return {
        "passed": True,
        "zip_path": str(zip_path),
        "zip_size_bytes": len(zip_bytes),
        "zip_sha256": zip_sha256,
        "n_files": len(file_mapping),
        "manifest_path": str(manifest_path),
    }


def main() -> int:
    res = build_nature_submission_bundle_v6(REPO_ROOT)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
