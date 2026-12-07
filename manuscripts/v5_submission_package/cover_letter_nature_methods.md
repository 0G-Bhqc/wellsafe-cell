# Cover Letter — *Nature Methods* (Analysis)

**Date:** 6 December 2026  
**To:** Senior Editor, *Nature Methods*  
**Manuscript Type:** Analysis  
**Title:** Cross-Architecture Physical Support Invariance, the Mean-Delta Ceiling, and Zero-Inflated Conformal Abstention Boundaries in Virtual-Cell Modeling  
**Author:** Jihui Guo (School of Computer Science, Nanjing University of Information Science & Technology, Nanjing, China)

Dear Senior Editor,

We submit our Analysis manuscript, *"Cross-Architecture Physical Support Invariance, the Mean-Delta Ceiling, and Zero-Inflated Conformal Abstention Boundaries in Virtual-Cell Modeling"* (**WellSafe-Cell V5.0**), for consideration in *Nature Methods*.

Recent landmark evaluations in *Nature Methods* (Ahlmann-Eltze *et al.*, 2025) and community benchmarks such as the Arc Institute Virtual Cell Challenge (*Cell*, 2025) demonstrated that deep single-cell perturbation predictors often struggle to outperform simple linear or constant mean baselines. However, how architectural complexity, evaluation leakage, biological support constraints, training stochasticity, and finite-sample distribution-free calibration interact across modern virtual-cell model families has lacked a unified theoretical and empirical audit.

In **WellSafe-Cell V5.0**, we enforce a strictly leak-free **4-way cluster-disjoint evaluation protocol** (`fit`/`tune`/`cal`/`test`) with zero calibration reuse and benchmark **14 architectures across 5 model families**—constant `Mean-Delta`, linear ridge probes (`PCA-HVG`, `scGPT`, `SE-600M`), fit-only Gaussian `RBF` kernel ridge and residual `MLP` heads, end-to-end neural decoders (`CPA+ESM2`, `State-PB`, `scGPT-FT`), and pseudobulk-adapted community predictors (`Arc State ST`, `GEARS`)—across five cross-context Perturb-seq panels (`Replogle K562<->RPE1`, `X-Atlas PIE HCT116<->HEK293T`, and `Arc VCC 2025 H1`) under a fully audited cloud compute ledger (`4.994414 GPUh <= 50 GPUh`, `0 B` retained large caches). Our work makes four generalizable contributions:

1. **Nonparametric paired resolution of the Mean-Delta ceiling (`Arc VCC 2025 H1`, 44 targets, official `cell-eval2 v0.22.0`):** Nonlinear `RBF SE-600M` significantly outperforms `Linear SE-600M` (paired Wilcoxon DE Jaccard `+0.0043`, `p = 0.0164`, Benjamini–Hochberg `q_BH = 0.0301`), yet fails paired rank significance above `Mean-Delta` (`0.1491` vs. `0.1388`, `+0.0103 [+0.0024, +0.0203]`, `p = 0.0884`, `q_BH = 0.1389`). Crucially, all five parameterized stochastic neural architectures (`scGPT-FT`, `CPA+ESM2`, `State-PB`, `MLP SE-600M`, `MLP scGPT`) significantly *underperform* both `Mean-Delta` and `Linear SE-600M` (`q_BH <= 2.87e-5`).
2. **Three-seed neural training stability:** Training independent random initializations (`seeds 3501–3503`) across all five panels on frozen cluster-disjoint splits confirms tight variance (`Arc VCC H1` `cell-eval2` Jaccard `SD <= 0.0021`), ruling out optimization luck as an explanation for neural underperformance.
3. **Theorem 1B (`A1`) universal convex physical support invariance:** Unconstrained additive neural and graph-residual decoders predict up to **2,575,982** (`GEARS`) and **967,627** (`State-PB`) unphysical negative expression values on silent genes (`b_tgt <= 0.05`) per panel. Parameter-free Euclidean projection `P_{>=-b_tgt}` eliminates **100%** of violations across every architecture with guaranteed L2-squared error contraction and `<= 0.54%` Top-*K* false-DEG change.
4. **Theorem 1C & SymPy-verified Proposition 1D zero-inflated conformal abstention boundary:** Univariate out-of-fold weighted conformal risk control (`WCRC`, `alpha = 0.10`) suppresses pooled false discovery on high-SNR `Replogle` (`0.44 -> 0.06–0.20`), yet exposes an exact boundary `U(alpha, a) = min(1, alpha/(1-a))` saturating vacuously at `a* = 1 - alpha = 0.90` on sparse `X-Atlas` screens with `38.0%–48.9%` zero-DEG targets (empirical identity reconstruction `4.16e-17` across all 65 calibrated audits).

**Methodological Scope & Open-Science Compliance:** We explicitly disclose that `CPA+ESM2`, `State-PB`, `Arc State ST`, and `GEARS` were evaluated as pseudobulk-adapted from-scratch baselines under the identical zero-leakage pseudobulk contract rather than loading Arc's native single-cell `.h5ad` checkpoints; paired Wilcoxon tests cover all 12 SCNet architectures, while Track B is reported with marginal cluster-bootstrap CIs because temporary predictions were purged immediately post-scoring. All 50 references were independently verified against CrossRef/OpenAlex/arXiv, accompanied by a complete *Nature Portfolio* Reporting Summary Checklist (`Table S5`), panel-by-panel Source Data SHA256 index (`source_data_index_v5.csv`), and deterministic `SymPy`/`pytest` verification suite.

This manuscript is original, has not been published elsewhere, and is not under consideration by another journal. The author declares no competing financial or non-financial interests. Appropriate referee expertise includes single-cell Perturb-seq benchmarking and foundation-model evaluation, statistical conformal inference under distribution shift, and deep generative modeling of cellular perturbations.

Thank you for your consideration.

Sincerely,  
**Jihui Guo**  
School of Computer Science, Nanjing University of Information Science & Technology, Nanjing, China
