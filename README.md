# WellSafe-Cell

**Physical Support Projection, Model-Dependent Transfer Boundaries, and Conditional Active-Call Conformal Auditing in Virtual-Cell Modeling**

Author: **Jihui Guo** (School of Mathematics and Statistics, Nanjing University of Information Science and Technology, Nanjing 210044, China; `202563420028@nuist.edu.cn`)  
Release: `v1.0.1` · Zenodo Archive: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25148875.svg)](https://doi.org/10.5281/zenodo.25148875) (Concept DOI: [10.5281/zenodo.25148874](https://doi.org/10.5281/zenodo.25148874))

## Repository Contents
- `projects/regulon_rank_cp/`: Core Theorem 1B/1C/1D implementation (`wellsafe_cawcrc.py`, `operators.py`) and pseudobulk / native single-cell `State` evaluation scripts (`audit_official_native_state_v6.py`, `run_v6_cawcrc_and_multisplit_scnet.py`).
- `scripts/`: Vector figure and table rendering (`render_wellsafe_v5_nature_assets.py`, `render_wellsafe_v6_nature_assets.py`), bibliography verification (`verify_v6_bibliography.py`), and integrity checks (`audit_v6_manuscript_integrity.py`).
- `tests/test_wellsafe_v6_cawcrc.py`: Symbolic (`SymPy`) and numerical (`pytest`) verification suite (10/10 tests).
- `manuscripts/`: Manuscript PDF/TeX, Supplementary Information PDF/TeX, and Source Data CSV tables.
- `data_manifests/` & `environments/`: Split manifest, MLCommons Croissant 1.1 metadata (`wellsafe_v6_croissant.jsonld`), and pinned Python requirements (`wellsafe_v6_pinned_requirements.txt`).
- `outputs/`: Vector figures (`figures/`) and evaluation JSON outputs (`stage2/`).

## Verification
```bash
uv run --no-project --with pytest --with numpy --with scipy --with sympy --with pandas pytest tests/test_wellsafe_v6_cawcrc.py -v
python scripts/verify_v6_bibliography.py
python scripts/audit_v6_manuscript_integrity.py
```
