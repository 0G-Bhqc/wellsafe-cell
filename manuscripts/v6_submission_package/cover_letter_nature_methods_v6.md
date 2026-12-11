# Cover Letter — *Nature Methods* (Analysis)

**Date:** 11 December 2026  
**To:** Senior Editor, *Nature Methods*  
**Manuscript Type:** Analysis  
**Title:** Cross-Architecture Physical Support Invariance, the Mean-Delta Ceiling, and Conditional Active-Call Conformal Certification in Virtual-Cell Modeling  
**Author:** Jihui Guo (School of Computer Science, Nanjing University of Information Science & Technology, Nanjing, China)

Dear Senior Editor,

We submit our Analysis manuscript, **WellSafe-Cell V6.0**, for consideration in *Nature Methods*. Recent evaluations (Ahlmann-Eltze *et al.*, *Nature Methods* 2025; Adduri *et al.*, 2025) revealed that deep single-cell perturbation predictors frequently trail simple mean-shift or linear baselines, yet left unresolved (i) whether foundation checkpoints pretrained directly at single-cell resolution escape this ceiling against controlled zero-leakage pseudobulk baselines, (ii) how architectural decoders respect biological non-negativity across clusters, and (iii) how distribution-free risk control can certify active differential-expression (DE) calls without abstention dilution.

Under a strictly leak-free **4-way cluster-disjoint split** (`fit`/`tune`/`cal`/`test`, zero calibration reuse), we audit **14 pseudobulk architectures across 5 model families** alongside **Arc Institute's official native single-cell `State` checkpoints** (`ST-SE-Replogle`, `ST-HVG-Replogle`; **11,518** zero-shot evaluations across `K562`, `RPE1`, `HepG2`, and `Jurkat`), backed by 3-seed training stability and 3-split cluster-disjoint robustness (`3501–3503`) within an audited `9.473563 GPUh <= 50 GPUh` ledger (`0 B` retained large caches). Key contributions include:

1. **Dual-regime resolution of the `Mean-Delta` ceiling:** On `Arc VCC 2025 H1` (`cell-eval2 v0.22.0`, 44 targets), `RBF SE-600M` beats `Linear SE-600M` (Wilcoxon `q_BH = 0.030`) yet fails rank significance over `Mean-Delta` (`q_BH = 0.139`), and all five parameterized neural models underperform both baselines (`q_BH <= 2.87e-5`; invariant across 3 seeds and 3 cluster splits). Crucially, auditing native single-cell `ST-SE` resolves the single-cell vs. pseudobulk controversy: single-cell pretraining with `SE-600M` clears `Mean-Delta` in per-target Pearson on 3/4 cell lines (`K562` `0.3669`, `HepG2` `0.4449`, `Jurkat` `0.4560`; `q_BH <= 4.27e-3`) yet still loses `RPE1` (`0.3767` vs. `0.4610`, `q_BH = 3.36e-5`), whereas `ST-HVG` without `SE-600M` loses 4/4 (`RPE1`: `0.1451`).
2. **Theorem 1B (`A1`) universal convex physical support invariance:** Unconstrained additive decoders leak up to **2,575,982** (`GEARS`) and **967,627** (`State-PB`) unphysical negative values on silent genes. Zero-parameter projection `P_{>=-b_tgt}` eliminates 100% of violations across all 14 architectures and all 135 3-split evaluations with L2-squared contraction, matching native counts-space `State`'s exact zero violations (`0`).
3. **Theorem 1D (`CA-WCRC`) zero-dilution conditional DE certification:** Overcoming Proposition 1D's marginal `a* = 1 - alpha` saturation barrier (`35.7%–72.8%` uncalibrated native DE pooled FDP; `17.35%–47.95%` under standard `Full_WCRC`), our two-stage activity-gated predictable Kelly (`PrPl-Kelly`) fixed-sequence E-process actively certifies **6/10** architectures on `Replogle K->R` (`alpha = 0.20, delta = 0.05`; pooled FDP `0.0867–0.1353`, `3,488–13,485` true DEGs; replicating across 3 splits at `0.0867–0.1983`) while issuing **100%** honest abstention (`0/40` false certifications) on `Replogle R->K`, `X-Atlas`, `Arc H1`, and moderate-`n_cal` native `State` (`p_bet = 0.095–0.111`).

**Open-Science & Scope Transparency:** All 51 citations are independently verified against CrossRef/OpenAlex/arXiv, accompanied by a complete *Nature Portfolio* Reporting Summary Checklist (`Table S7`), SHA256 Source Data manifest, `SymPy`/`pytest` verification suite, and full disclosure of aborted/timed-out SCNet jobs in our compute ledger. All code and compact tables reside cleanly without large binary retention. This manuscript is original, unpublished, and not under review elsewhere; the author declares no competing interests. Appropriate referees cover single-cell perturbation benchmarking, foundation models, and finite-sample conformal risk control.

Thank you for your consideration.

Sincerely,  
**Jihui Guo**  
School of Computer Science, Nanjing University of Information Science & Technology, Nanjing, China
