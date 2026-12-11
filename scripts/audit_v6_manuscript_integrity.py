#!/usr/bin/env python3
"""Deterministic editorial, citation, numerical, and Source Data audit for WellSafe-Cell V6.0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


EXPECTED_V6_FIGURES = [
    "outputs/figures/fig0_wellsafe_v6_overview_schematic.pdf",
    "outputs/figures/fig0_wellsafe_v6_overview_schematic.svg",
    "outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.pdf",
    "outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.svg",
    "outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.pdf",
    "outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.svg",
    "outputs/figures/fig4_wellsafe_v5_a1_and_wcrc_invariance.pdf",
    "outputs/figures/fig4_wellsafe_v5_a1_and_wcrc_invariance.svg",
    "outputs/figures/fig5_wellsafe_v6_native_state_and_cawcrc.pdf",
    "outputs/figures/fig5_wellsafe_v6_native_state_and_cawcrc.svg",
    "outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.pdf",
    "outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.svg",
    "outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.pdf",
    "outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.svg",
    "outputs/figures/ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.pdf",
    "outputs/figures/ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.svg",
]

EXPECTED_V6_TABLES = [
    "manuscripts/v6_nature_tables/table_v6_official_native_state_audit.csv",
    "manuscripts/v6_nature_tables/table_v6_cawcrc_vs_wcrc_5panels.csv",
    "manuscripts/v6_nature_tables/table_v6_multisplit_robustness.csv",
    "manuscripts/v6_nature_tables/table_v6_compute_ledger.csv",
]

SOURCE_DATA_MANIFEST_V6: list[dict[str, str]] = [
    {
        "manuscript_item": "Figure 1 (V6.0 Overview Schematic, panels a-d)",
        "section": "Main Figure",
        "primary_source_files": "outputs/stage2/stage2_v6_official_native_state_audit.json;outputs/stage2/stage2_v6_cawcrc_and_multisplit.json;manuscripts/v6_nature_tables/table_v6_compute_ledger.csv",
        "generator_or_verifier": "scripts/render_wellsafe_v6_nature_assets.py",
        "notes": "Theorem 1A co-cultured vs disjoint split, 11,518 native State evals, Theorem 1B A1 floor projection, Theorem 1D CA-WCRC zero-dilution E-process.",
    },
    {
        "manuscript_item": "Figure 2 & Table 1 (Five-Panel 14-Model Pseudobulk Leaderboard)",
        "section": "Main Figure & Table",
        "primary_source_files": "manuscripts/v4_stage2_wellsafe_tables/table1_stage2_5panel_cross_arch_leaderboard.csv;outputs/stage2/wellsafe_stage2_multimodel_summary.json",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/wellsafe_stage2_eval.py",
        "notes": "14 pseudobulk models across 5 unseen-target panels (B=1,000 cluster-bootstrap 95% CIs).",
    },
    {
        "manuscript_item": "Figure 3 & Table 2 (Arc VCC H1 Official cell-eval2 + Paired Wilcoxon)",
        "section": "Main Figure & Table",
        "primary_source_files": "manuscripts/v4_stage2_wellsafe_tables/table2_stage2_arc_vcc_cell_eval2_vs_meandelta.csv;manuscripts/v5_nature_tables/table_v5_arc_paired_wilcoxon.csv;outputs/stage2/stage2_v5_paired_and_multiseed.json",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/score_arc_paired_v5_local.py",
        "notes": "Official cell-eval2 v0.22.0 across 44 ARC_H1_VAL targets; paired bootstrap 95% CIs & two-sided Wilcoxon q_BH.",
    },
    {
        "manuscript_item": "Figure 4 & Table 4 (Theorem 1B A1 Support Elimination & Standard WCRC)",
        "section": "Main Figure & Table",
        "primary_source_files": "manuscripts/v4_stage2_wellsafe_tables/table3_stage2_theorem1b_a1_cross_arch_invariance.csv;manuscripts/v4_stage2_wellsafe_tables/table4_stage2_theorem1c_wcrc_cross_arch_audit.csv",
        "generator_or_verifier": "scripts/render_wellsafe_v5_nature_assets.py",
        "notes": "A1 silent-gene support violations (up to 2,575,982 on GEARS X-Atlas K->H -> 0) and standard OOF WCRC across 5 panels.",
    },
    {
        "manuscript_item": "Figure 5 & Tables 3, 5 (Official Native State Audit & Theorem 1D CA-WCRC)",
        "section": "Main Figure & Tables",
        "primary_source_files": "manuscripts/v6_nature_tables/table_v6_official_native_state_audit.csv;manuscripts/v6_nature_tables/table_v6_cawcrc_vs_wcrc_5panels.csv;outputs/stage2/stage2_v6_official_native_state_audit.json;outputs/stage2/stage2_v6_cawcrc_and_multisplit.json",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/audit_official_native_state_v6.py;scripts/render_wellsafe_v6_nature_assets.py",
        "notes": "11,518 zero-shot native State evals (ST-SE vs ST-HVG vs Mean-Delta) + 50-pair CA-WCRC vs Full_WCRC audit (6/10 certified on Rep K->R, 40/40 safe abstentions).",
    },
    {
        "manuscript_item": "Extended Data Fig. 1 & Table S2 (Three-Seed Neural Stability)",
        "section": "Extended Data & Supplement",
        "primary_source_files": "outputs/stage2/stage2_multiseed_stability.json;outputs/stage2/stage2_v5_paired_and_multiseed.json;manuscripts/v5_nature_tables/table_v5_multiseed_stability.csv",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/run_multiseed_stability_scnet.py",
        "notes": "Seeds 3501-3503 on frozen split_seed=3501 across 4 stochastic neural models x 5 panels.",
    },
    {
        "manuscript_item": "Extended Data Fig. 2 (Paired Wilcoxon & Prop 1D Zero-DEG Phase Boundary)",
        "section": "Extended Data",
        "primary_source_files": "manuscripts/v5_nature_tables/table_v5_arc_paired_wilcoxon.csv;manuscripts/v5_nature_tables/table_v5_prop1d_zero_deg_audit.csv;outputs/stage2/stage2_v5_paired_and_multiseed.json",
        "generator_or_verifier": "projects/regulon_rank_cp/src/wellsafe_prop1d.py",
        "notes": "44-target paired Arc forest plot + 65 calibrated active-call FDP phase diagram and a*=1-alpha saturation.",
    },
    {
        "manuscript_item": "Extended Data Fig. 3 & Table S3 (3-Split Cluster Robustness & Kelly MC)",
        "section": "Extended Data & Supplement",
        "primary_source_files": "manuscripts/v6_nature_tables/table_v6_multisplit_robustness.csv;outputs/stage2/stage2_v6_cawcrc_and_multisplit.json",
        "generator_or_verifier": "projects/regulon_rank_cp/scripts/stage2/run_v6_cawcrc_and_multisplit_scnet.py;scripts/render_wellsafe_v6_nature_assets.py",
        "notes": "135 cluster-disjoint evaluations (split_seed 3501-3503; 0 post-A1 violations) + PrPl-Kelly Monte Carlo power & Ville FWER verification.",
    },
    {
        "manuscript_item": "Supplement S1 & Table S1 (Proofs Theorems 1A-1D / Prop 1D & Tune HPs)",
        "section": "Supplementary Info",
        "primary_source_files": "outputs/stage2/wellsafe_stage2_multimodel_summary.json;outputs/stage2/stage2_nonlinear_heads_metrics.json;outputs/stage2/stage2_cpa_state_pb_metrics.json;outputs/stage2/stage2_scgpt_ft_metrics.json;outputs/stage2/stage2_colab_trackb_metrics.json",
        "generator_or_verifier": "tests/test_wellsafe_v6_cawcrc.py;tests/test_wellsafe_v5_prop1d.py",
        "notes": "SymPy exact proofs, MC FWER verification, and tune-selected hyperparameters across all 5 panels.",
    },
    {
        "manuscript_item": "Tables S4-S7 (Extended Native State, Segregated Gates, Compute Ledger, Reporting)",
        "section": "Supplementary Info",
        "primary_source_files": "manuscripts/v6_nature_tables/table_v6_official_native_state_audit.csv;manuscripts/v6_nature_tables/table_v6_compute_ledger.csv;outputs/stage2/v6_verified_references.json",
        "generator_or_verifier": "scripts/audit_v6_manuscript_integrity.py;scripts/verify_v6_bibliography.py",
        "notes": "All 8 native State far-shift metrics, 9.473563 cumulative GPUh (<=50 GPUh, including failed/timed-out attempts), 0 B cache retention, 51/51 verified refs.",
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


def _check_latex_log(log_path: Path, name: str, errors: list[str]) -> None:
    if not log_path.exists():
        errors.append(f"Missing LaTeX log: {name}")
        return
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    if "Overfull \\hbox" in txt:
        errors.append(f"Overfull \\hbox detected in {name}")
    if re.search(r"Reference `.*' on page .* undefined|There were undefined references", txt):
        errors.append(f"Undefined references detected in {name}")
    if re.search(r"^! ", txt, flags=re.MULTILINE):
        errors.append(f"LaTeX error (! ) detected in {name}")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_v6_integrity_audit(
    repo_root: Path,
    *,
    write_source_data_index: bool = False,
) -> dict[str, Any]:
    """Run deterministic checks on V6.0 manuscripts, figures, tables, refs, and data ledgers."""
    errors: list[str] = []

    main_tex_path = repo_root / "manuscripts/wellsafe_cell_v6_0.tex"
    supp_tex_path = repo_root / "manuscripts/supplementary_wellsafe_v6_0.tex"
    main_pdf_path = repo_root / "manuscripts/wellsafe_cell_v6_0.pdf"
    supp_pdf_path = repo_root / "manuscripts/supplementary_wellsafe_v6_0.pdf"
    main_log_path = repo_root / "manuscripts/wellsafe_cell_v6_0.log"
    supp_log_path = repo_root / "manuscripts/supplementary_wellsafe_v6_0.log"
    refs_json_path = repo_root / "outputs/stage2/v6_verified_references.json"
    native_json_path = repo_root / "outputs/stage2/stage2_v6_official_native_state_audit.json"
    cawcrc_json_path = repo_root / "outputs/stage2/stage2_v6_cawcrc_and_multisplit.json"
    v5_json_path = repo_root / "outputs/stage2/stage2_v5_paired_and_multiseed.json"

    required_paths = [
        main_tex_path,
        supp_tex_path,
        main_pdf_path,
        supp_pdf_path,
        refs_json_path,
        native_json_path,
        cawcrc_json_path,
        v5_json_path,
        *(repo_root / t for t in EXPECTED_V6_TABLES),
    ]
    for req in required_paths:
        if not req.exists() or req.stat().st_size == 0:
            errors.append(f"Missing or empty required artifact: {req.relative_to(repo_root)}")

    if errors:
        return {"passed": False, "errors": errors}

    main_tex = main_tex_path.read_text(encoding="utf-8")
    supp_tex = supp_tex_path.read_text(encoding="utf-8")

    # 1. Bibliography and citation completeness (51/51)
    bibs = re.findall(r"\\bibitem\{([^}]+)\}", main_tex)
    cites: list[str] = []
    for match in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", main_tex):
        for key in match.split(","):
            key = key.strip()
            if key:
                cites.append(key)

    bib_set, cite_set = set(bibs), set(cites)
    if len(bibs) != 51 or len(bib_set) != 51:
        errors.append(f"Expected 51 unique bibitems, got len={len(bibs)}, unique={len(bib_set)}")
    uncited = sorted(bib_set - cite_set)
    missing_cite = sorted(cite_set - bib_set)
    if uncited:
        errors.append(f"Uncited bibitems: {uncited}")
    if missing_cite:
        errors.append(f"Missing bibitems for citations: {missing_cite}")

    refs_data = json.loads(refs_json_path.read_text(encoding="utf-8"))
    if int(refs_data.get("n_failed", -1)) != 0:
        errors.append(f"v6_verified_references.json has n_failed={refs_data.get('n_failed')}")
    refs_entries = refs_data.get("references", refs_data) if isinstance(refs_data, dict) else refs_data
    verified_keys: set[str] = set()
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
        errors.append(f"Bibliography keys missing or unverified in v6_verified_references.json: {missing_in_json}")

    # 2. Forbidden tokens, unresolved labels, and TeX logs
    for fname, body in (("wellsafe_cell_v6_0.tex", main_tex), ("supplementary_wellsafe_v6_0.tex", supp_tex)):
        for tok in FORBIDDEN_TOKENS:
            if tok in body:
                errors.append(f"Forbidden token {tok!r} present in {fname}")
        if "\\ref{thm:" in body or "\\ref{prop:" in body:
            errors.append(f"Unresolved \\ref{{thm:/prop:}} still present in {fname}")
    _check_latex_log(main_log_path, "wellsafe_cell_v6_0.log", errors)
    _check_latex_log(supp_log_path, "supplementary_wellsafe_v6_0.log", errors)

    # 3. Table structural checks in main_tex and supp_tex
    t3_body = _extract_tabular_body(main_tex, "Official native single-cell")
    for line_lbl in ("K562", "RPE1", "HepG2", "Jurkat"):
        cnt = t3_body.count(f"\\texttt{{{line_lbl}}}")
        if cnt != 2:
            errors.append(f"Table 3 expected 2 rows for {line_lbl!r}, found {cnt}")

    t5_body = _extract_tabular_body(main_tex, "far-shift audit on \\texttt{Replogle K->R}")
    expected_t5_models = [
        "Linear PCA-HVG", "Linear scGPT", "Linear SE-600M",
        "RBF PCA-HVG", "RBF scGPT", "RBF SE-600M",
        "MLP scGPT", "MLP SE-600M",
        "CPA+ESM2", "State-PB",
    ]
    for m_lbl in expected_t5_models:
        if f"\\texttt{{{m_lbl}}}" not in t5_body:
            errors.append(f"Table 5 missing Rep. K->R CA-WCRC row {m_lbl!r}")

    s2_body = _extract_tabular_body(supp_tex, "Three-seed (")
    for p_tok in ("Rep.\\ K->R", "Rep.\\ R->K", "X-At.\\ H->K", "X-At.\\ K->H", "Arc H1"):
        cnt = s2_body.count(f"\\texttt{{{p_tok}}}")
        if cnt != 2:
            errors.append(f"Table S2 expected 2 rows for {p_tok!r}, found {cnt}")

    # 4. Canonical V6 JSON & CSV numerical agreement
    native_json = json.loads(native_json_path.read_text(encoding="utf-8"))
    if int(native_json.get("total_target_evaluations", -1)) != 11518:
        errors.append(f"Expected 11518 native target evaluations, got {native_json.get('total_target_evaluations')}")

    native_rows = _read_csv_rows(repo_root / "manuscripts/v6_nature_tables/table_v6_official_native_state_audit.csv")
    if len(native_rows) != 8:
        errors.append(f"Expected 8 rows in table_v6_official_native_state_audit.csv, got {len(native_rows)}")
    native_lookup = {(r["model_label"], r["cell_line"]): r for r in native_rows}
    for r in native_rows:
        if int(r["neg_target_mean_all"]) != 0 or int(r["neg_target_mean_silent"]) != 0:
            errors.append(f"Non-zero physical violation in native CSV for {r['model_label']} {r['cell_line']}")

    st_se_k562 = float(native_lookup[("ST-SE (Official SC)", "k562")]["st_mean_target_pearson"])
    st_se_hepg2 = float(native_lookup[("ST-SE (Official SC)", "hepg2")]["st_mean_target_pearson"])
    st_se_jurkat = float(native_lookup[("ST-SE (Official SC)", "jurkat")]["st_mean_target_pearson"])
    st_se_rpe1 = float(native_lookup[("ST-SE (Official SC)", "rpe1")]["st_mean_target_pearson"])
    md_rpe1 = float(native_lookup[("ST-SE (Official SC)", "rpe1")]["md_mean_target_pearson"])
    st_hvg_rpe1 = float(native_lookup[("ST-HVG (Official SC)", "rpe1")]["st_mean_target_pearson"])

    cawcrc_rows = _read_csv_rows(repo_root / "manuscripts/v6_nature_tables/table_v6_cawcrc_vs_wcrc_5panels.csv")
    if len(cawcrc_rows) != 50:
        errors.append(f"Expected 50 rows in table_v6_cawcrc_vs_wcrc_5panels.csv, got {len(cawcrc_rows)}")
    rep_kr_cert = sum(
        int(r["cawcrc_a20_certified"])
        for r in cawcrc_rows
        if r["panel_id"] == "replogle_K562_to_RPE1"
    )
    other_cert = sum(
        int(r["cawcrc_a10_certified"]) + int(r["cawcrc_a20_certified"])
        for r in cawcrc_rows
        if r["panel_id"] != "replogle_K562_to_RPE1"
    )
    if rep_kr_cert != 6:
        errors.append(f"Expected 6/10 CA20 certifications on Rep K->R, got {rep_kr_cert}")
    if other_cert != 0:
        errors.append(f"Expected 0 false certifications across 40 non-K->R pairs, got {other_cert}")

    ms_rows = _read_csv_rows(repo_root / "manuscripts/v6_nature_tables/table_v6_multisplit_robustness.csv")
    if len(ms_rows) != 45:
        errors.append(f"Expected 45 rows in table_v6_multisplit_robustness.csv, got {len(ms_rows)}")
    total_ms_evals = sum(int(r["n_splits"]) for r in ms_rows)
    if total_ms_evals != 135:
        errors.append(f"Expected 135 3-split evaluations, got {total_ms_evals}")
    if any(int(r["silent_viol_a1_max"]) != 0 for r in ms_rows):
        errors.append("Non-zero post-A1 silent violations detected in table_v6_multisplit_robustness.csv")

    ledger_rows = _read_csv_rows(repo_root / "manuscripts/v6_nature_tables/table_v6_compute_ledger.csv")
    if len(ledger_rows) != 11:
        errors.append(f"Expected 11 rows in table_v6_compute_ledger.csv, got {len(ledger_rows)}")
    cum_gpuh = float(ledger_rows[-1]["cumulative_stage2_gpuh"])
    if cum_gpuh > 50.0 or f"{cum_gpuh:.6f}" != "9.473563":
        errors.append(f"Unexpected cumulative compute ledger GPUh: {cum_gpuh:.6f}")
    if any(int(r["local_large_cache_bytes"]) != 0 for r in ledger_rows):
        errors.append("Non-zero local cache bytes recorded in table_v6_compute_ledger.csv")

    expected_main_needles = [
        "11,518",
        f"{st_se_k562:.4f}",
        f"{st_se_hepg2:.4f}",
        f"{st_se_jurkat:.4f}",
        f"{st_se_rpe1:.4f}",
        f"{md_rpe1:.4f}",
        f"{st_hvg_rpe1:.4f}",
        f"{cum_gpuh:.6f}",
        "fig0_wellsafe_v6_overview_schematic.pdf",
        "fig5_wellsafe_v6_native_state_and_cawcrc.pdf",
        "ed_fig3_wellsafe_v6_multisplit_and_kelly_mc.pdf",
    ]
    for needle in expected_main_needles:
        if needle not in main_tex:
            errors.append(f"Headline metric/figure pointer {needle!r} missing from wellsafe_cell_v6_0.tex")

    if f"{cum_gpuh:.6f}" not in supp_tex:
        errors.append(f"Cumulative compute {cum_gpuh:.6f} missing from supplementary_wellsafe_v6_0.tex")

    # 5. All 16 vector figure files exist & non-empty
    for rel in EXPECTED_V6_FIGURES:
        fp = repo_root / rel
        if not fp.exists() or fp.stat().st_size == 0:
            errors.append(f"Missing or empty figure asset: {rel}")

    # 6. Source Data manifest verification/writing
    pkg_dir = repo_root / "manuscripts/v6_submission_package"
    idx_csv_path = pkg_dir / "source_data_index_v6.csv"
    idx_md_path = pkg_dir / "source_data_index_v6.md"

    source_rows: list[dict[str, str]] = []
    for entry in SOURCE_DATA_MANIFEST_V6:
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
            "# WellSafe-Cell V6.0 — Nature Methods Mandatory Source Data Index",
            "",
            "This manifest binds every Main Figure (Figs. 1–5), Main Table (Tables 1–5), Extended Data Figure (Extended Data Figs. 1–3), and Supplementary Item (Supplement S1, Tables S1–S7) in `manuscripts/wellsafe_cell_v6_0.pdf` and `manuscripts/supplementary_wellsafe_v6_0.pdf` to its exact repository CSV/JSON artifact and SHA256 digest prefix.",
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
        "native_evals": int(native_json.get("total_target_evaluations", 0)),
        "cawcrc_rep_kr_certified_a20": rep_kr_cert,
        "cawcrc_other_false_cert": other_cert,
        "multisplit_total_evals": total_ms_evals,
        "cumulative_gpuh": cum_gpuh,
        "n_figures_checked": len(EXPECTED_V6_FIGURES),
        "n_source_data_rows": len(source_rows),
        "source_data_csv_exists": idx_csv_path.exists(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-source-data-index", action="store_true")
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    res = run_v6_integrity_audit(repo_root, write_source_data_index=args.write_source_data_index)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
