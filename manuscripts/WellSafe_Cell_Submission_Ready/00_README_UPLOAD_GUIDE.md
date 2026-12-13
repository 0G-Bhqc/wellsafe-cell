# WellSafe-Cell V6.1 — Nature Methods submission upload guide

**Manuscript title:** Physical Support Projection, Model-Dependent Transfer Boundaries, and Conditional Active-Call Conformal Auditing in Virtual-Cell Modeling  
**Article type:** Analysis  
**Corresponding author:** Jihui Guo  
**Prepared:** 2026-12-13  
**Repository release:** v1.0.4  
**Zenodo concept DOI:** https://doi.org/10.5281/zenodo.25148874

## Portal file mapping

| Submission item | File |
|---|---|
| Main manuscript | `01_WellSafe_Cell_Manuscript.pdf` |
| Main manuscript source | `01_WellSafe_Cell_Manuscript.tex` |
| Cover letter | `02_WellSafe_Cell_Cover_Letter.pdf` |
| Cover letter source | `02_WellSafe_Cell_Cover_Letter.tex` |
| Supplementary Information | `03_WellSafe_Cell_Supplementary_Information.pdf` |
| Supplementary Information source | `03_WellSafe_Cell_Supplementary_Information.tex` |
| Reporting Summary | `06_WellSafe_Cell_Reporting_Summary.pdf` |
| Reporting Summary source | `06_WellSafe_Cell_Reporting_Summary.tex` |
| Figures (PDF/SVG) | `04_Figures/` |
| Source Data | `05_Source_Data/` |
| Source Data checksums | `05_Source_Data/Source_Data_Index.csv` |
| Data version hierarchy | `05_Source_Data/DATA_VERSION_HIERARCHY.md` |

## Before upload

1. Confirm that the author has approved public release of GitHub tag `v1.0.4` and the corresponding Zenodo archive. `v1.0.3` is already public; `v1.0.4` is the figure-legibility and terminology correction release prepared locally.
2. If the journal portal requires its own Reporting Summary form, transfer the completed answers from `06_WellSafe_Cell_Reporting_Summary.pdf` into that form.
3. Upload the main manuscript, Supplementary Information, cover letter, Reporting Summary, figures and Source Data using the mapping above.
4. Verify that the displayed abstract is the 135-word version in the compiled PDF.
5. Confirm that the Data Availability and Code Availability statements remain separate in the portal metadata.

## Verification performed

- 50/50 references verified through Crossref, OpenAlex or arXiv.
- All Source Data paths and full SHA256 digests verified.
- Croissant 1.1 distribution hashes and sizes verified.
- Main manuscript, supplement, cover letter and Reporting Summary compiled without LaTeX errors or overfull boxes.
- Main display count: 5 figures and 1 table; Extended Data: 3 figures and 4 tables.
- Abstract: 135 words.
- Core tests and deterministic figure/table renderers are run as part of release verification.
