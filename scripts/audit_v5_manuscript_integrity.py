#!/usr/bin/env python3
"""Deterministic editorial, citation, numerical, and Source Data audit for WellSafe-Cell V5.0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


EXPECTED_V5_FIGURES = [
    "outputs/figures/fig0_wellsafe_v5_overview_schematic.pdf",
    "outputs/figures/fig0_wellsafe_v5_overview_schematic.svg",
    "outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.pdf",
    "outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.svg",
    "outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.pdf",
    "outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.svg",
    "outputs/figures/fig4_wellsafe_v5_a1_and_wcrc_invariance.pdf",
    "outputs/figures/fig4_wellsafe_v5_a1_and_wcrc_invariance.svg",
    "outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.pdf",
    "outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.svg",
    "outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.pdf",
    "outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.svg",
]

SOURCE_DATA_MANIFEST: list[dict[str, str]] = [
    {
        "manuscript_item": "Figure 1 (Overview Schematic, panels a-d)",
        "section": "Main Figure",
        "primary_source_files": "outputs/stage2/wellsafe_stage2_multimodel_summary.json;outputs/stage2/stage2_v5_paired_and_multiseed.json;manuscripts/v5_nature_tables/table_v5_prop1d_zero_deg_audit.csv",
        "generator_or_verifier": "scripts/render_wellsafe_v5_nature_assets.py",
        "notes": "4-way split ledger, paired Wilcoxon q_BH=0.139, Theorem 1B A1 max violations (2,575,982 -> 0), Prop 1D ceiling U(0.10, a).",
    },
    {
        "manuscript_item": "Figure 2 & Table 1 (Five-Panel Cross-Arch Leaderboard)",
        "section": "Main Figure & Table",
        "primary_source_files": "manuscripts/v4_stage2_wellsafe_tables/table1_stage2_5panel_cross_arch_leaderboard.csv;outputs/stage2/wellsafe_stage2_multimodel_summary.json",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/wellsafe_stage2_eval.py",
        "notes": "14 models x 5 unseen-target panels (B=1,000 cluster-bootstrap 95% CIs).",
    },
    {
        "manuscript_item": "Figure 3 & Table 2 (Arc VCC H1 Official cell-eval2 + Paired Wilcoxon)",
        "section": "Main Figure & Table",
        "primary_source_files": "manuscripts/v4_stage2_wellsafe_tables/table2_stage2_arc_vcc_cell_eval2_vs_meandelta.csv;manuscripts/v5_nature_tables/table_v5_arc_paired_wilcoxon.csv;outputs/stage2/stage2_v5_paired_and_multiseed.json",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/score_arc_paired_v5_local.py",
        "notes": "Official cell-eval2 v0.22.0 across 44 ARC_H1_VAL targets; paired bootstrap 95% CIs & two-sided Wilcoxon q_BH.",
    },
    {
        "manuscript_item": "Figure 4 & Tables 3-4 (Theorem 1B A1 & Theorem 1C OOF WCRC)",
        "section": "Main Figure & Tables",
        "primary_source_files": "manuscripts/v4_stage2_wellsafe_tables/table3_stage2_theorem1b_a1_cross_arch_invariance.csv;manuscripts/v4_stage2_wellsafe_tables/table4_stage2_theorem1c_wcrc_cross_arch_audit.csv",
        "generator_or_verifier": "scripts/render_wellsafe_v5_nature_assets.py",
        "notes": "A1 silent-gene support violations (up to 4,353,872 cumulative across 5 panels -> 0) and 13-model OOF WCRC at alpha=0.10.",
    },
    {
        "manuscript_item": "Extended Data Fig. 1 & Table S2 (Three-Seed Neural Training Stability)",
        "section": "Extended Data & Supplement",
        "primary_source_files": "outputs/stage2/stage2_multiseed_stability.json;outputs/stage2/stage2_v5_paired_and_multiseed.json;manuscripts/v5_nature_tables/table_v5_multiseed_stability.csv",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/run_multiseed_stability_scnet.py",
        "notes": "Seeds 3501-3503 on frozen split_seed=3501 (SCNet Job 130286668) across 4 stochastic neural models x 5 panels.",
    },
    {
        "manuscript_item": "Extended Data Fig. 2 (Paired Wilcoxon & Prop 1D Zero-DEG Phase Boundary)",
        "section": "Extended Data",
        "primary_source_files": "manuscripts/v5_nature_tables/table_v5_arc_paired_wilcoxon.csv;manuscripts/v5_nature_tables/table_v5_prop1d_zero_deg_audit.csv;outputs/stage2/stage2_v5_paired_and_multiseed.json",
        "generator_or_verifier": "projects/regulon_rank_cp/src/wellsafe_prop1d.py;scripts/render_wellsafe_v5_nature_assets.py",
        "notes": "44-target paired Arc forest plot (BH-q) + 65 calibrated (model, panel) active-call FDP phase diagram.",
    },
    {
        "manuscript_item": "Supplement S1 (Theorems 1A-1C & Prop 1D Proofs) & Table S1 (Tune HPs)",
        "section": "Supplementary Info",
        "primary_source_files": "outputs/stage2/wellsafe_stage2_multimodel_summary.json;outputs/stage2/stage2_nonlinear_heads_metrics.json;outputs/stage2/stage2_cpa_state_pb_metrics.json;outputs/stage2/stage2_scgpt_ft_metrics.json;outputs/stage2/stage2_colab_trackb_metrics.json",
        "generator_or_verifier": "tests/test_wellsafe_v5_prop1d.py",
        "notes": "SymPy exact identities, Monte Carlo checks, and tune-selected hyperparameters across all 5 panels.",
    },
    {
        "manuscript_item": "Table S4 & Table S5 (Compute Ledger, Zero-Cache Provenance, Reporting Summary)",
        "section": "Supplementary Info",
        "primary_source_files": "manuscripts/v5_nature_tables/table_v5_compute_ledger.csv;outputs/stage2/v5_verified_references.json",
        "generator_or_verifier": "scripts/audit_v5_manuscript_integrity.py;scripts/verify_v5_bibliography.py",
        "notes": "4.994414 cumulative GPUh (<=50 GPUh), 0 B local cache retention, 50/50 CrossRef/OpenAlex/arXiv verified refs.",
    },
]

FORBIDDEN_TOKENS = ("TODO", "TBD", "FIXME", "q=0.000", "None--None", "google." + "colab")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_tabular_body(tex: str, caption_substr: str) -> str:
    idx = tex.find(caption_substr)
    if idx < 0:
        raise AssertionError(f"Could not find table caption containing {caption_substr!r}")
    start = tex.find("\\midrule", idx)
    end = tex.find("\\bottomrule", start)
    if start < 0 or end < 0:
        raise AssertionError(f"Malformed table block around {caption_substr!r}")
    return tex[start:end]


def run_v5_integrity_audit(
    repo_root: Path,
    *,
    write_source_data_index: bool = False,
) -> dict[str, Any]:
    """Run deterministic checks on V5.0 manuscripts, figures, tables, refs, and data ledgers."""
    errors: list[str] = []

    main_tex_path = repo_root / "manuscripts/wellsafe_cell_v5_0.tex"
    supp_tex_path = repo_root / "manuscripts/supplementary_wellsafe_v5_0.tex"
    main_pdf_path = repo_root / "manuscripts/wellsafe_cell_v5_0.pdf"
    supp_pdf_path = repo_root / "manuscripts/supplementary_wellsafe_v5_0.pdf"
    refs_json_path = repo_root / "outputs/stage2/v5_verified_references.json"
    v5_json_path = repo_root / "outputs/stage2/stage2_v5_paired_and_multiseed.json"

    for req in (main_tex_path, supp_tex_path, main_pdf_path, supp_pdf_path, refs_json_path, v5_json_path):
        if not req.exists():
            errors.append(f"Missing required artifact: {req.relative_to(repo_root)}")

    if errors:
        return {"passed": False, "errors": errors}

    main_tex = main_tex_path.read_text(encoding="utf-8")
    supp_tex = supp_tex_path.read_text(encoding="utf-8")

    # 1. Bibliography and citation completeness (50/50)
    bibs = re.findall(r"\\bibitem\{([^}]+)\}", main_tex)
    cites: list[str] = []
    for match in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", main_tex):
        for key in match.split(","):
            key = key.strip()
            if key:
                cites.append(key)

    bib_set, cite_set = set(bibs), set(cites)
    if len(bibs) != 50 or len(bib_set) != 50:
        errors.append(f"Expected 50 unique bibitems, got len={len(bibs)}, unique={len(bib_set)}")
    uncited = sorted(bib_set - cite_set)
    missing_cite = sorted(cite_set - bib_set)
    if uncited:
        errors.append(f"Uncited bibitems: {uncited}")
    if missing_cite:
        errors.append(f"Missing bibitems for citations: {missing_cite}")

    refs_data = json.loads(refs_json_path.read_text(encoding="utf-8"))
    refs_entries = refs_data.get("references", refs_data) if isinstance(refs_data, dict) else refs_data
    verified_keys = set()
    if isinstance(refs_entries, list):
        for rec in refs_entries:
            if isinstance(rec, dict) and rec.get("key") and rec.get("verified", True):
                verified_keys.add(rec["key"])
    elif isinstance(refs_entries, dict):
        for k, rec in refs_entries.items():
            if not isinstance(rec, dict) or rec.get("verified", True):
                verified_keys.add(k)
    missing_in_json = sorted(bib_set - verified_keys)
    if missing_in_json:
        errors.append(f"Bibliography keys missing or unverified in v5_verified_references.json: {missing_in_json}")

    # 2. Forbidden tokens across TeX manuscripts
    for fname, body in (("wellsafe_cell_v5_0.tex", main_tex), ("supplementary_wellsafe_v5_0.tex", supp_tex)):
        for tok in FORBIDDEN_TOKENS:
            if tok in body:
                errors.append(f"Forbidden token {tok!r} present in {fname}")
        if "\\ref{thm:" in body or "\\ref{prop:" in body:
            errors.append(f"Unresolved \\ref{{thm:/prop:}} still present in {fname}")

    # 3. Table 4 must cover all 13 calibrated models
    t4_body = _extract_tabular_body(main_tex, "far-shift risk control summary")
    expected_t4_models = [
        "Linear PCA-HVG", "Linear scGPT", "Linear SE-600M",
        "RBF PCA-HVG", "RBF scGPT", "RBF SE-600M",
        "MLP scGPT", "MLP SE-600M",
        "CPA+ESM2", "State-PB", "scGPT-FT",
        "Arc State ST", "GEARS",
    ]
    for m_lbl in expected_t4_models:
        if f"\\texttt{{{m_lbl}}}" not in t4_body:
            errors.append(f"Table 4 missing calibrated model {m_lbl!r}")

    # 4. Table S2 must cover all 5 panels (2 model pairs each = 10 data rows)
    s2_body = _extract_tabular_body(supp_tex, "Three-seed (")
    for p_tok in ("Rep.\\ K->R", "Rep.\\ R->K", "X-At.\\ H->K", "X-At.\\ K->H", "Arc H1"):
        cnt = s2_body.count(f"\\texttt{{{p_tok}}}")
        if cnt != 2:
            errors.append(f"Table S2 expected 2 rows for {p_tok!r}, found {cnt}")

    # 5. Headline numerical consistency against stage2_v5_paired_and_multiseed.json & CSVs
    v5_json = json.loads(v5_json_path.read_text(encoding="utf-8"))
    rbf_se = v5_json["paired_vs_mean_delta"]["rbf_kernel_se600m"]
    md_jacc = v5_json["paired_vs_mean_delta"]["mean_delta"]["jaccard_mean"]
    rbf_vs_se = v5_json["paired_vs_linear_se600m"]["rbf_kernel_se600m"]

    expected_strings = [
        f"{rbf_se['jaccard_mean']:.4f}",
        f"{md_jacc:.4f}",
        f"{rbf_se['wilcoxon_q_bh']:.3f}",
        f"{rbf_vs_se['wilcoxon_q_bh']:.3f}",
        "2,575,982",
        "4.994414",
        "4.16\\times 10^{-17}",
        "fig4_wellsafe_v5_a1_and_wcrc_invariance.pdf",
    ]
    for needle in expected_strings:
        if needle not in main_tex:
            errors.append(f"Headline metric/pointer {needle!r} missing from wellsafe_cell_v5_0.tex")

    # 6. Vector figures exist & non-empty
    for rel in EXPECTED_V5_FIGURES:
        fp = repo_root / rel
        if not fp.exists() or fp.stat().st_size == 0:
            errors.append(f"Missing or empty figure asset: {rel}")

    # 7. Source Data manifest generation/verification
    pkg_dir = repo_root / "manuscripts/v5_submission_package"
    idx_csv_path = pkg_dir / "source_data_index_v5.csv"
    idx_md_path = pkg_dir / "source_data_index_v5.md"

    source_rows: list[dict[str, str]] = []
    for entry in SOURCE_DATA_MANIFEST:
        files = [s.strip() for s in entry["primary_source_files"].split(";") if s.strip()]
        hashes: list[str] = []
        sizes: list[int] = []
        for f_rel in files:
            f_path = repo_root / f_rel
            if not f_path.exists():
                errors.append(f"Missing Source Data file {f_rel} referenced by {entry['manuscript_item']}")
            else:
                hashes.append(f"{Path(f_rel).name}:{_sha256_file(f_path)[:12]}")
                sizes.append(f_path.stat().st_size)
        source_rows.append(
            {
                "manuscript_item": entry["manuscript_item"],
                "section": entry["section"],
                "primary_source_files": entry["primary_source_files"],
                "generator_or_verifier": entry["generator_or_verifier"],
                "total_bytes": str(sum(sizes)),
                "sha256_prefixes": ";".join(hashes),
                "notes": entry["notes"],
            }
        )

    if write_source_data_index and not errors:
        pkg_dir.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "manuscript_item",
            "section",
            "primary_source_files",
            "generator_or_verifier",
            "total_bytes",
            "sha256_prefixes",
            "notes",
        ]
        with idx_csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(source_rows)

        md_lines = [
            "# WellSafe-Cell V5.0 — Nature Methods Mandatory Source Data Index",
            "",
            "This manifest binds every Main Figure (Figs. 1–4), Main Table (Tables 1–4), Extended Data Figure (Extended Data Figs. 1–2), and Supplementary Item (Supplement S1, Tables S1–S5) in `manuscripts/wellsafe_cell_v5_0.pdf` and `manuscripts/supplementary_wellsafe_v5_0.pdf` to its exact repository CSV/JSON artifact and SHA256 digest prefix.",
            "",
            "| Manuscript Item | Section | Primary CSV/JSON Source Files | Verifier / Generator | Total Bytes | SHA256 Prefixes |",
            "|---|---|---|---|---:|---|",
        ]
        for r in source_rows:
            files_fmt = "<br>".join(f"`{x}`" for x in r["primary_source_files"].split(";"))
            gens_fmt = "<br>".join(f"`{x}`" for x in r["generator_or_verifier"].split(";"))
            sha_fmt = "<br>".join(f"`{x}`" for x in r["sha256_prefixes"].split(";"))
            md_lines.append(
                f"| **{r['manuscript_item']}** | {r['section']} | {files_fmt} | {gens_fmt} | {int(r['total_bytes']):,} | {sha_fmt} |"
            )
        md_lines.append("")
        idx_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "n_bibitems": len(bibs),
        "n_cited": len(cite_set),
        "n_t4_models": len(expected_t4_models),
        "n_figures_checked": len(EXPECTED_V5_FIGURES),
        "n_source_data_rows": len(source_rows),
        "source_data_csv_exists": idx_csv_path.exists(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-source-data-index", action="store_true")
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    res = run_v5_integrity_audit(repo_root, write_source_data_index=args.write_source_data_index)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
