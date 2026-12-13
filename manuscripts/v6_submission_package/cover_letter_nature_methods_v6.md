# Cover Letter — *Nature Methods* (Analysis)

**Date:** 13 December 2026  
**To:** Senior Editor, *Nature Methods*  
**Manuscript Type:** Analysis  
**Title:** Physical Support Projection, Model-Dependent Transfer Boundaries, and Conditional Active-Call Conformal Auditing in Virtual-Cell Modeling  
**Author:** Jihui Guo\* (School of Mathematics and Statistics, Nanjing University of Information Science and Technology, Nanjing 210044, China; `202563420028@nuist.edu.cn`)

Dear Senior Editor,

We submit our Analysis manuscript, **WellSafe-Cell**, formatted strictly to *Nature Methods* display limits (`6` main display items: Figs. 1–5 and Table 1, plus Extended Data Figs. 1–3 and Extended Data Tables 1–4). Recent evaluations (Ahlmann-Eltze *et al.*, *Nature Methods* 2025; Adduri *et al.*, *Cell* 2026) revealed that deep single-cell perturbation predictors frequently trail simple mean-shift or linear baselines, yet left unresolved (i) whether foundation checkpoints pretrained directly at single-cell resolution clear this baseline against controlled zero-leakage pseudobulk baselines, (ii) how architectural decoders respect biological non-negativity across clusters, and (iii) how distribution-free risk control can audit active differential-expression (DE) calls without abstention dilution.

Under a strictly leak-free **4-way cluster-disjoint split** (`fit`/`tune`/`cal`/`test`, zero calibration reuse), we audit **14 pseudobulk architectures across 5 model families** alongside **Arc Institute's official native single-cell `State` checkpoints** (`ST-SE-Replogle`, `ST-HVG-Replogle`; **2,914** blind test evaluations across **11,518** streamed profiles in `K562`, `RPE1`, `HepG2`, and `Jurkat`), backed by 3-seed training stability and 3-split cluster-disjoint robustness (`3501–3503`). Key contributions include:

1. **Dual-regime resolution of transfer boundaries:** On `Arc VCC 2025 H1` (`cell-eval2 v0.22.0`, 44 targets), `RBF SE-600M` beats `Linear SE-600M` (Wilcoxon `q_BH = 0.0301`) yet fails rank significance over `Mean-Delta` (`q_BH = 0.1389`), and all five parameterized neural models underperform both `Mean-Delta` (`q_BH <= 2.87e-5`) and `Linear SE-600M` (`q_BH <= 7.78e-3`). Auditing native single-cell `ST-SE` shows that `ST-SE` clears target-fit `Mean-Delta` in per-target Pearson on 3/4 cell lines (`K562` `0.3669`, `HepG2` `0.4449`, `Jurkat` `0.4560`; `q_BH <= 4.27e-3`) yet still trails on `RPE1` (`0.3767` vs. `0.4610`, `q_BH = 3.36e-5`), whereas `ST-HVG` trails on 3/4 significantly (`K562` `q_BH = 0.312`).
2. **Theorem 1B (`A1`) convex physical support projection:** Unconstrained additive decoders leak up to **2,575,982** (`GEARS`) and **967,627** (`State-PB`) unphysical negative values on silent genes. Zero-parameter projection `P_{>=-b_tgt}` deterministically eliminates 100% of violations on the three panels with silent genes with L2-squared contraction, matching native counts-space `State`'s exact zero violations (`0`).
3. **Theorem 1D (`CA-WCRC`) zero-dilution conditional DE auditing:** Overcoming Proposition 1D's marginal `a* = 1 - alpha` saturation barrier, our two-stage activity-gated predictable Kelly (`PrPl-Kelly`) fixed-sequence E-process actively certifies **5/10** architectures on `Replogle K->R` primary split (`alpha = 0.20, delta = 0.05`; pooled FDP `0.0867–0.1229`, `3,488–13,485` proxy-true DEGs; replicating across 3 splits at `0.0867–0.1983`, with calibration-fold Clopper–Pearson `p_A^cal >= 0.4071–0.6740` and `1/50` global Bonferroni significance) while issuing **no active certifications** (`0/40`) on `Replogle R->K`, `X-Atlas`, `Arc H1`, and moderate-`n_cal` native `State` (`p_bet = 0.095–0.111`).

**Open-Science, CRediT & AI Transparency:** All 52 citations (including *Cell* 2026 `State` and *Nature* 2026 `rosen2023`) are verified via CrossRef/arXiv, accompanied by our public repository (https://github.com/0G-Bhqc/wellsafe-cell, release `v1.0.2`) and permanent Zenodo archive (https://doi.org/10.5281/zenodo.25148874), Reporting Summary checklist (`Table S7`), MLCommons Croissant 1.1 manifest, SHA256 Source Data index, pinned Python lockfile, and `SymPy`/`pytest` verification suite. Per COPE guidelines, we disclose assisted use of AI-assisted coding and editing tools for script formatting, bibliography checks, and LaTeX typesetting; sole human author Jihui Guo (13 applicable CRediT roles) verified all claims and declares no competing interests. Appropriate referees span perturbation benchmarking, foundation models, and conformal risk control.

Thank you for your consideration.

Sincerely,  
**Jihui Guo**  
School of Mathematics and Statistics, Nanjing University of Information Science and Technology, Nanjing 210044, China (`202563420028@nuist.edu.cn`)
