#!/usr/bin/env python3
"""Verify 45+ real scholarly references via OpenAlex, CrossRef, and arXiv APIs for WellSafe-Cell V5.0."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Spec tuples: (key, lookup_type, identifier_or_query, required_year, expected_surname_lower)
REFERENCE_SPECS: list[tuple[str, str, str, int | None, str]] = [
    # Core 19 V4.0 references
    ("replogle2022", "doi", "10.1016/j.cell.2022.05.013", 2022, "replogle"),
    ("xatlas2025", "doi", "10.1101/2025.06.11.659105", 2025, "huang"),
    ("roohani2025", "doi", "10.1016/j.cell.2025.06.008", 2025, "roohani"),
    ("tahoe2025", "doi", "10.1101/2025.02.20.639398", 2025, "zhang"),
    ("cui2024", "doi", "10.1038/s41592-024-02201-0", 2024, "cui"),
    ("adduri2025", "doi", "10.1101/2025.06.26.661135", 2025, "adduri"),
    ("ahlmann2025", "doi", "10.1038/s41592-025-02772-6", 2025, "ahlmann"),
    ("huang2026", "arxiv", "2611.01604", 2026, "huang"),
    ("zhang2026", "arxiv", "2611.05849", 2026, "zhang"),
    ("angelopoulos2024", "arxiv", "2208.02814", 2022, "angelopoulos"),
    ("prinster2026", "arxiv", "2603.02196", 2026, "prinster"),
    ("angelopoulos2026", "arxiv", "2602.20151", 2026, "angelopoulos"),
    ("tibshirani2019", "arxiv", "1904.06019", 2019, "tibshirani"),
    ("guan2023", "doi", "10.1093/biomet/asac040", 2023, "guan"),
    ("song2026", "arxiv", "2605.20726", 2026, "song"),
    ("angelopoulos2025", "doi", "10.1214/24-aoas1998", 2025, "angelopoulos"),
    ("lotfollahi2023", "doi", "10.15252/msb.202211517", 2023, "lotfollahi"),
    ("lin2023", "doi", "10.1126/science.ade2574", 2023, "lin"),
    ("roohani2024", "doi", "10.1038/s41587-023-01905-6", 2024, "roohani"),
    # Expanded Perturb-seq & Functional Genomics Atlases
    ("dixit2016", "doi", "10.1016/j.cell.2016.11.038", 2016, "dixit"),
    ("adamson2016", "doi", "10.1016/j.cell.2016.11.048", 2016, "adamson"),
    ("datlinger2017", "doi", "10.1038/nmeth.4177", 2017, "datlinger"),
    ("norman2019", "doi", "10.1126/science.aax4438", 2019, "norman"),
    ("srivatsan2020", "doi", "10.1126/science.aax6234", 2020, "srivatsan"),
    ("peidli2024", "doi", "10.1038/s41592-023-02144-y", 2024, "peidli"),
    ("nadig2025", "doi", "10.1038/s41588-025-02169-3", 2025, "nadig"),
    # Expanded Single-Cell Perturbation & Foundation Architectures
    ("lopez2018", "doi", "10.1038/s41592-018-0229-2", 2018, "lopez"),
    ("lotfollahi2019", "doi", "10.1038/s41592-019-0494-8", 2019, "lotfollahi"),
    ("hetzel2022", "arxiv", "2204.13545", 2022, "hetzel"),
    ("bunne2023", "doi", "10.1038/s41592-023-01969-x", 2023, "bunne"),
    ("theodoris2023", "doi", "10.1038/s41586-023-06139-9", 2023, "theodoris"),
    ("rosen2023", "doi", "10.1101/2023.11.28.568918", 2023, "rosen"),
    ("piran2024", "doi", "10.1038/s41587-023-02079-x", 2024, "piran"),
    ("hao2024", "doi", "10.1038/s41592-024-02305-7", 2024, "hao"),
    ("bunne2024", "doi", "10.1016/j.cell.2024.11.015", 2024, "bunne"),
    ("yang2022", "doi", "10.1038/s42256-022-00534-z", 2022, "yang"),
    ("kalfon2025", "doi", "10.1038/s41467-025-58699-1", 2025, "kalfon"),
    ("bereket2023", "doi", "10.52202/075280-0001", 2023, "bereket"),
    # Benchmarking, Baselines, Linear Probes & Leakage
    ("kaufman2012", "doi", "10.1145/2382577.2382579", 2012, "kaufman"),
    ("kapoor2023", "doi", "10.1016/j.patter.2023.100804", 2023, "kapoor"),
    ("kedzierska2025", "doi", "10.1186/s13059-025-03574-x", 2025, "kedzierska"),
    ("chen2024", "doi", "10.1101/2024.10.27.620513", 2024, "chen"),
    # Conformal Prediction, Selective Risk, Covariate Shift & Multiple Testing
    ("benjamini1995", "doi", "10.1111/j.2517-6161.1995.tb02031.x", 1995, "benjamini"),
    ("vovk2005", "doi", "10.1007/b106715", 2005, "vovk"),
    ("romano2019", "arxiv", "1905.03222", 2019, "romano"),
    ("bates2021", "doi", "10.1145/3478535", 2021, "bates"),
    ("jin2023", "arxiv", "2210.01408", 2022, "jin"),
    ("barber2023", "doi", "10.1214/23-aos2276", 2023, "barber"),
    ("gui2024", "doi", "10.52202/079017-2350", 2024, "gui"),
    ("podkopaev2021", "arxiv", "2103.03323", 2021, "podkopaev"),
]


def _fetch_crossref(doi: str) -> dict[str, Any] | None:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "Antigravity-WellSafe/1.0 (mailto:research@example.org)"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))["message"]
        authors = []
        for a in data.get("author", []):
            fam = a.get("family", "")
            giv = a.get("given", "")
            authors.append(f"{fam}, {giv}".strip(", "))
        title = " ".join((data.get("title") or ["Untitled"])[0].split())
        venue = " ".join((data.get("container-title") or data.get("institution", [{}]) and [data["institution"][0].get("name", "Preprint")] or ["Unknown"])[0].split())
        if not venue and data.get("publisher"):
            venue = str(data["publisher"])
        pub_parts = (
            data.get("published-print", {}).get("date-parts")
            or data.get("published-online", {}).get("date-parts")
            or data.get("issued", {}).get("date-parts")
            or [[None]]
        )
        year = pub_parts[0][0]
        return {
            "source": "CrossRef",
            "title": title,
            "authors": authors,
            "first_author": authors[0] if authors else "",
            "venue": venue,
            "year": year,
            "volume": data.get("volume", ""),
            "pages": data.get("page", ""),
            "doi": doi,
            "arxiv_id": "",
        }
    except Exception:
        return None


def _fetch_openalex_doi(doi: str) -> dict[str, Any] | None:
    url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi, safe='/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "Antigravity-WellSafe/1.0 (mailto:research@example.org)"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        authors = [a.get("author", {}).get("display_name", "") for a in data.get("authorships", [])]
        venue = ((data.get("primary_location") or {}).get("source") or {}).get("display_name", "Preprint")
        bib = data.get("biblio") or {}
        pages = f"{bib.get('first_page', '')}--{bib.get('last_page', '')}".strip("-")
        return {
            "source": "OpenAlex",
            "title": " ".join((data.get("title") or "Untitled").split()),
            "authors": authors,
            "first_author": authors[0] if authors else "",
            "venue": venue,
            "year": data.get("publication_year"),
            "volume": bib.get("volume") or "",
            "pages": pages,
            "doi": doi,
            "arxiv_id": "",
        }
    except Exception:
        return None


def _fetch_arxiv(arxiv_id: str) -> dict[str, Any] | None:
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Antigravity-WellSafe/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            root = ET.fromstring(resp.read())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entry = root.find("a:entry", ns)
        if entry is None:
            return None
        title = " ".join(entry.find("a:title", ns).text.split())
        authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns)]
        pub = entry.find("a:published", ns).text if entry.find("a:published", ns) is not None else ""
        year = int(pub[:4]) if pub else None
        return {
            "source": "arXiv",
            "title": title,
            "authors": authors,
            "first_author": authors[0] if authors else "",
            "venue": f"arXiv:{arxiv_id}",
            "year": year,
            "volume": "",
            "pages": "",
            "doi": "",
            "arxiv_id": arxiv_id,
        }
    except Exception:
        return None


def main() -> int:
    verified: dict[str, Any] = {}
    failed: list[str] = []
    for key, kind, ident, _req_yr, exp_sur in REFERENCE_SPECS:
        rec = None
        if kind == "doi":
            rec = _fetch_crossref(ident) or _fetch_openalex_doi(ident)
        elif kind == "arxiv":
            rec = _fetch_arxiv(ident)
        time.sleep(0.12)
        if rec is None:
            failed.append(f"{key} ({ident}): lookup failed")
            print(f"[MISS] {key} ({ident})", flush=True)
            continue
        fa_low = rec["first_author"].lower()
        all_auth_low = " ".join(rec["authors"]).lower()
        if exp_sur not in fa_low and exp_sur not in all_auth_low:
            failed.append(f"{key} ({ident}): surname '{exp_sur}' not in {rec['first_author']}")
            print(f"[MISMATCH] {key}: expected {exp_sur}, got {rec['first_author']} | {rec['title']}", flush=True)
            continue
        verified[key] = rec
        print(f"[OK] {key:16s} | {rec['year']} | {rec['first_author'][:24]:24s} | {rec['venue'][:30]} | {rec['title'][:55]}", flush=True)

    out_path = REPO_ROOT / "outputs/stage2/v5_verified_references.json"
    out_path.write_text(json.dumps({"n_verified": len(verified), "n_failed": len(failed), "failed": failed, "references": verified}, indent=2), encoding="utf-8")
    print(f"\nVerified {len(verified)}/{len(REFERENCE_SPECS)} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
