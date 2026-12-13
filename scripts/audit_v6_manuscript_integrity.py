#!/usr/bin/env python3
"""Audit the WellSafe-Cell V6.1 Nature Methods submission package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG = REPO_ROOT / "manuscripts/WellSafe_Cell_Submission_Ready"
MAIN_TEX = PKG / "01_WellSafe_Cell_Manuscript.tex"
SUPP_TEX = PKG / "03_WellSafe_Cell_Supplementary_Information.tex"
COVER_TEX = REPO_ROOT / "manuscripts/v6_submission_package/cover_letter_nature_methods_v6.tex"
REPORT_TEX = PKG / "06_WellSafe_Cell_Reporting_Summary.tex"
INDEX = PKG / "05_Source_Data/Source_Data_Index.csv"
CROISSANT = REPO_ROOT / "data_manifests/wellsafe_v6_croissant.jsonld"
REFS = REPO_ROOT / "outputs/stage2/v6_verified_references.json"

FORBIDDEN = ("TODO", "TBD", "FIXME", "None--None", "blind test", "Blind Test", "v1.0.2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_latex_words(text: str) -> int:
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"\\begin\{[^}]+\}|\\end\{[^}]+\}", " ", text)
    text = re.sub(r"[$_{}\\]", " ", text)
    return len([w for w in text.split() if any(ch.isalnum() for ch in w)])


def check_log(path: Path, errors: list[str], one_page: bool = False) -> None:
    if not path.exists():
        errors.append(f"Missing LaTeX log: {path.name}")
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"^! ", text, flags=re.M):
        errors.append(f"LaTeX error in {path.name}")
    if "Undefined control sequence" in text or "undefined references" in text:
        errors.append(f"Undefined control sequence/reference in {path.name}")
    if "Overfull \\hbox" in text:
        errors.append(f"Overfull hbox in {path.name}")
    if one_page and not re.search(r"Output written on .*\(1 page", text):
        errors.append(f"Cover letter is not one page: {path.name}")


def run_audit(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    pkg = repo_root / "manuscripts/WellSafe_Cell_Submission_Ready"
    main_tex_path = pkg / "01_WellSafe_Cell_Manuscript.tex"
    supp_tex_path = pkg / "03_WellSafe_Cell_Supplementary_Information.tex"
    cover_tex_path = repo_root / "manuscripts/v6_submission_package/cover_letter_nature_methods_v6.tex"
    report_tex_path = pkg / "06_WellSafe_Cell_Reporting_Summary.tex"
    index_path = pkg / "05_Source_Data/Source_Data_Index.csv"
    croissant_path = repo_root / "data_manifests/wellsafe_v6_croissant.jsonld"
    refs_path = repo_root / "outputs/stage2/v6_verified_references.json"

    required = [
        main_tex_path, main_tex_path.with_suffix(".pdf"), main_tex_path.with_suffix(".log"),
        supp_tex_path, supp_tex_path.with_suffix(".pdf"), supp_tex_path.with_suffix(".log"),
        cover_tex_path, cover_tex_path.with_suffix(".pdf"), cover_tex_path.with_suffix(".log"),
        report_tex_path, report_tex_path.with_suffix(".pdf"), report_tex_path.with_suffix(".log"),
        index_path, croissant_path, refs_path,
        pkg / "05_Source_Data/Source_Data_Index.md",
        pkg / "05_Source_Data/DATA_VERSION_HIERARCHY.md",
    ]
    for path in required:
        if not path.exists() or path.stat().st_size == 0:
            errors.append(f"Missing/empty artifact: {path.relative_to(repo_root)}")
    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings}

    main = main_tex_path.read_text(encoding="utf-8")
    supp = supp_tex_path.read_text(encoding="utf-8")
    cover = cover_tex_path.read_text(encoding="utf-8")
    report = report_tex_path.read_text(encoding="utf-8")

    # Bibliography and citations.
    bibs = re.findall(r"\\bibitem\{([^}]+)\}", main)
    cites: list[str] = []
    for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", main):
        cites.extend(k.strip() for k in group.split(",") if k.strip())
    bib_set, cite_set = set(bibs), set(cites)
    if len(bibs) != 50 or len(bib_set) != 50:
        errors.append(f"Expected 50 unique bibitems, got {len(bibs)} total/{len(bib_set)} unique")
    if sorted(bib_set - cite_set):
        errors.append(f"Uncited bibitems: {sorted(bib_set - cite_set)}")
    if sorted(cite_set - bib_set):
        errors.append(f"Missing bibitems: {sorted(cite_set - bib_set)}")
    for removed in ("bunne2024", "hetzel2022", "bereket2023"):
        if removed in main:
            errors.append(f"Removed reference still present: {removed}")
    for required_key in ("miller2026", "wu2024", "angelopoulos2026"):
        if required_key not in bib_set:
            errors.append(f"Missing required reference: {required_key}")

    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    if int(refs.get("n_failed", -1)) != 0:
        errors.append(f"Bibliography verification reports n_failed={refs.get('n_failed')}")
    verified_keys = set(refs.get("references", {}))
    missing_verified = sorted(bib_set - verified_keys)
    if missing_verified:
        errors.append(f"References absent from verification JSON: {missing_verified}")

    # Text hygiene and required disclosures.
    for name, text in (("main", main), ("supplement", supp), ("cover", cover), ("reporting", report)):
        for token in FORBIDDEN:
            if token in text:
                errors.append(f"Forbidden token {token!r} in {name}")
    for token in ("Data Availability", "Code Availability", "AI-assisted tools", "CRediT", "Competing Interests"):
        if token not in main:
            errors.append(f"Missing main-text section/disclosure: {token}")
    for token in ("Sample size", "Data exclusions", "Replication", "Randomization", "Blinding"):
        if token not in report:
            errors.append(f"Missing Reporting Summary item: {token}")

    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main, flags=re.S)
    if not abstract:
        errors.append("Missing abstract")
    else:
        n_words = strip_latex_words(abstract.group(1))
        if n_words > 150:
            errors.append(f"Abstract has {n_words} words (>150)")
        else:
            warnings.append(f"Abstract word count: {n_words}")

    section_order = [
        r"\section*{Introduction}", r"\section*{Results}", r"\section*{Discussion}",
        r"\section*{Methods}", r"\subsection*{AI-assisted tools}",
        r"\section*{Data Availability}", r"\section*{Code Availability}",
        r"\section*{Acknowledgements}", r"\section*{Author Contributions}",
        r"\section*{Competing Interests}", r"\begin{thebibliography}",
        r"\end{thebibliography}", r"\section*{Extended Data}",
    ]
    pos = -1
    for token in section_order:
        nxt = main.find(token)
        if nxt < 0:
            errors.append(f"Missing section token: {token}")
        elif nxt <= pos:
            errors.append(f"Section order violation: {token}")
        pos = max(pos, nxt)

    ed_idx = main.find(r"\section*{Extended Data}")
    main_part, ed_part = main[:ed_idx], main[ed_idx:]
    if main_part.count(r"\begin{figure}") != 5 or main_part.count(r"\begin{table}") != 1:
        errors.append("Main display count must be 5 figures and 1 table")
    if ed_part.count(r"\begin{figure}") != 3 or ed_part.count(r"\begin{table}") != 4:
        errors.append("Extended Data count must be 3 figures and 4 tables")

    # Figure includes and PDF/SVG pairs.
    for rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main):
        path = pkg / rel
        if not path.exists():
            errors.append(f"Missing included figure: {rel}")
    figures = sorted((pkg / "04_Figures").glob("*.pdf"))
    if len(figures) != 8:
        errors.append(f"Expected 8 figure PDFs, got {len(figures)}")
    for pdf in figures:
        if not pdf.with_suffix(".svg").exists():
            errors.append(f"Missing SVG pair for {pdf.name}")

    # Source Data index hashes and scoped versions.
    with index_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 25:
        errors.append(f"Source Data index has only {len(rows)} entries")
    versions = {r.get("version") for r in rows}
    if not {"V4", "V5", "V6"}.issubset(versions):
        errors.append(f"Source Data versions incomplete: {versions}")
    for row in rows:
        rel = row["path"]
        path = pkg / rel
        if not path.exists():
            errors.append(f"Indexed Source Data missing: {rel}")
            continue
        if path.stat().st_size != int(row["bytes"]):
            errors.append(f"Source Data size mismatch: {rel}")
        digest = row["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append(f"Invalid SHA256 in index: {rel}")
        elif sha256(path) != digest:
            errors.append(f"Source Data SHA256 mismatch: {rel}")
    cpu = pkg / "05_Source_Data/table_v6_cpu_compute_ledger.csv"
    if cpu.exists():
        cpu_text = cpu.read_text(encoding="utf-8")
        for value in ("311.920", "51036.328", "0.000000"):
            if value not in cpu_text:
                errors.append(f"CPU ledger missing {value}")

    # Croissant distribution hashes.
    croissant = json.loads(croissant_path.read_text(encoding="utf-8"))
    if croissant.get("version") != "1.0.3":
        errors.append("Croissant manifest version is not 1.0.3")
    for dist in croissant.get("distribution", []):
        path = repo_root / dist["contentUrl"]
        if not path.exists():
            errors.append(f"Croissant distribution missing: {dist['contentUrl']}")
            continue
        if sha256(path) != dist.get("sha256"):
            errors.append(f"Croissant hash mismatch: {dist['contentUrl']}")
        if path.stat().st_size != int(str(dist.get("contentSize", "0")).split()[0]):
            errors.append(f"Croissant size mismatch: {dist['contentUrl']}")

    # Critical claim and number checks.
    critical = {
        "2,914": main,
        "11,518": main,
        "0.0301": main,
        "0.1389": main,
        "0.0867": main,
        "0.1229": main,
        "5/10": main,
        "40/40": main,
        "proxy-true": main,
        "pipeline-held-out": main,
        "empirically certifies": main,
        "raw predictions": main,
        "target-level bootstrap": main,
        "Theorem 1C": supp,
        r"D_2 \to \sigma_\mu^2 + \sigma_u^2": supp,
        r"\lambda^*(Z_{1:n+1})": supp,
        "weighted rank identity": supp,
        "empirical calibrations rather than exact finite-sample guarantees": supp,
    }
    for token, text in critical.items():
        if token not in text:
            errors.append(f"Missing critical text/number: {token}")

    check_log(main_tex_path.with_suffix(".log"), errors)
    check_log(supp_tex_path.with_suffix(".log"), errors)
    check_log(cover_tex_path.with_suffix(".log"), errors, one_page=True)
    check_log(report_tex_path.with_suffix(".log"), errors)

    return {"passed": not errors, "errors": errors, "warnings": warnings}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    result = run_audit(args.repo_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
