# Cross-Architecture Physical Support Invariance, the Mean-Delta Ceiling, and Zero-Inflated Conformal Abstention Boundaries in Virtual-Cell Modeling

- **Author:** Jihui Guo, School of Computer Science, Nanjing University of Information Science & Technology, Nanjing, China
- **Version:** V5.0 Submission Manuscript (*Nature Methods* Analysis format), 6 December 2026
- **Evidence Scope:** **14 architectures across 5 model families** evaluated on 5 unseen-target cross-context panels (`Replogle`, `X-Atlas PIE`, `Arc VCC 2025 H1`) under leak-free 4-way cluster-disjoint splitting (`fit/tune/cal/test`, zero `cal` reuse), official `cell-eval2` (`v0.22.0`), target-level **paired Wilcoxon signed-rank + Benjamini--Hochberg `q`-values**, **three-seed neural training stability** (`3501–3503`, SCNet Job `130286668`), **Theorem 1B / 1C**, **Proposition 1D** (`SymPy`-verified), **50/50 verified citations**, and **`4.994414 GPUh <= 50.0 GPUh`** cumulative Stage 2 cloud compute (`0 B` local large caches).
- **Companion Materials:** [V5.0 LaTeX](wellsafe_cell_v5_0.tex) | [V5.0 PDF](wellsafe_cell_v5_0.pdf) | [V5.0 Supplement](supplementary_wellsafe_v5_0.md) ([PDF](supplementary_wellsafe_v5_0.pdf)) | [V5 Nature CSV Tables](v5_nature_tables/) | [Paired & Multi-Seed JSON](../outputs/stage2/stage2_v5_paired_and_multiseed.json) | [Verified 50-Ref Ledger](../outputs/stage2/v5_verified_references.json)

## Abstract

Virtual-cell perturbation predictors promise in silico transcriptional forecasting for unseen genetic targets and cellular contexts, yet rigorous assessment requires eliminating split-plot and calibration leakage, enforcing biological non-negativity, and certifying false-discovery risk. Here we establish **WellSafe-Cell V5.0**, a zero-leakage 4-way cluster-disjoint evaluation framework (`fit/tune/cal/test`), and benchmark **14 architectures across 5 model families**—constant `Mean-Delta`, linear ridge probes (`PCA-HVG`, `scGPT`, `SE-600M`), nonlinear `RBF` kernel and residual `MLP` heads, end-to-end neural decoders (`CPA+ESM2`, `State-PB`, `scGPT-FT`), and pseudobulk-adapted community predictors (`Arc State ST`, `GEARS`)—across five cross-context panels (`Replogle`, `X-Atlas PIE`, `Arc VCC 2025 H1`) scored with official `cell-eval2` and multi-seed stability (`4.994414 GPUh` total Stage 2 cloud compute). On `Arc VCC H1`, `RBF SE-600M` significantly outperforms `Linear SE-600M` (paired Jaccard `+0.0043`, Wilcoxon `p = 0.016`, `q_BH = 0.030`) but fails rank-based significance above `Mean-Delta` (`0.1491` vs. `0.1388`, `+0.0103 [+0.0024, +0.0203]`, `p = 0.088`, `q_BH = 0.139`), while all five stochastic neural models significantly underperform both baselines (`q_BH <= 2.87e-5`), with three-seed variance (`SD <= 0.0021`) ruling out initialization noise. Parameter-free physical floor projection eliminates 100% of silent-gene violations across every architecture (up to `2,575,982 -> 0` for `GEARS` and `967,627 -> 0` for `State-PB`). Finally, Proposition 1D proves why univariate weighted conformal risk control suppresses pooled false discovery on high-SNR screens (`0.44 -> 0.06–0.20`) yet diverges on zero-inflated DEG atlases once abstention crosses $a^* = 1 - \alpha = 0.90$.

## Results

### A zero-leakage 4-way framework across 14 models and 5 cross-context panels

![Figure 1. WellSafe-Cell V5.0 theoretical and empirical evaluation framework.](../outputs/figures/fig0_wellsafe_v5_overview_schematic.svg)

### Nonlinear kernels beat linear probes yet fail paired significance against Mean-Delta

Exact paired perturbation-level testing on all 44 `Arc VCC 2025 H1` validation targets (`table_v5_arc_paired_wilcoxon.csv`, **Extended Data Fig. 2a**) establishes:
- `RBF SE-600M` (`0.1491 [0.1163, 0.1805]`) statistically clears `Linear SE-600M` (`+0.0043 [+0.0013, +0.0087]`, `p = 0.0164`, `q_BH = 0.0301 < 0.05`).
- Relative to `Mean-Delta` (`0.1388 [0.1121, 0.1660]`), `RBF SE-600M` misses paired rank significance (`+0.0103 [+0.0024, +0.0203]`, `p = 0.0884`, `q_BH = 0.1389 > 0.05`), as do `Linear SE-600M` (`q_BH = 0.4412`) and `Linear scGPT` (`q_BH = 0.0917`).
- All five stochastic neural architectures significantly trail both `Mean-Delta` (`q_BH <= 2.87e-5`) and `Linear SE-600M` (`q_BH <= 7.78e-3`): `scGPT-FT` (`-0.0028, q=1.95e-6`), `CPA+ESM2` (`-0.0047, q=6.67e-6`), `State-PB` (`-0.0091, q=1.76e-6`), `MLP SE-600M` (`-0.0197, q=2.87e-5`), and `MLP scGPT` (`-0.0227, q=2.87e-5`).
- Track B pseudobulk-adapted `GEARS` ties `Mean-Delta` marginally (`0.1391 [0.1099, 0.1670]`, `+0.23%`), while `Arc State ST` drops below `Mean-Delta` (`0.0661 [0.0521, 0.0796]`).

### Neural training stochasticity does not rescue cross-context generalization

Across three random seeds (`3501`, `3502`, `3503`) held on the frozen `split_seed=3501` 4-way splits (`SCNet Job 130286668`, `0.577292 GPUh`; **Extended Data Fig. 1**, `table_v5_multiseed_stability.csv`), neural variance stays small (`Arc VCC H1` Jaccard `SD <= 0.0021`; Pearson `SD <= 0.0163`), and pre-`A1` silent-gene violations recur systematically in every seed (`State-PB` on `X-Atlas K->H`: `993,021 +/- 23,720`; `MLP SE-600M`: `913,548 +/- 4,040`), zeroed `100% -> 0.0 +/- 0.0` by `A1` in every seed.

### Parameter-free physical support projection is universally invariant across architectures

Across all 14 models in 5 families, zero-parameter $\mathcal{P}_{\ge -b_{\mathrm{tgt}}}$ (`A1`) eliminates `100%` of silent-gene violations (`GEARS` `2,575,982 -> 0`, `State-PB` `967,627 -> 0`, `MLP SE-600M` `916,359 -> 0`, `Arc State ST` natively `0 -> 0`) while bounding Top-$K$ false-DEG shifts at `0.0%–0.54%`.

### Weighted conformal risk control and Proposition 1D explain sparse-DEG divergence

Proposition 1D proves $\mathbb{E}[\mathrm{FDP}_i] = (1-a)\mathbb{E}[\mathrm{FDP}_i \mid R_i > 0]$, so marginal $\alpha$-control enforces $\mathbb{E}[\mathrm{FDP}_i \mid R_i > 0] \le U(\alpha,a) = \min(1, \alpha/(1-a))$ with exact saturation at $a^* = 1 - \alpha = 0.90$, while equal-cardinality active calls obey $\mathrm{PooledFDP} = \mathbb{E}[\mathrm{FDP}_i \mid R_i > 0] \ge p_{0\mid\mathrm{active}}$. Across all 65 calibrated `(model, panel)` cells (`table_v5_prop1d_zero_deg_audit.csv`, **Extended Data Fig. 2b**), algebraic reconstruction holds to `4.16e-17`.

## Discussion & Methods Highlights

- **Transparent Scope Disclosure:** `CPA+ESM2`, `State-PB`, `Arc State ST` (`cell_set_len=8`, $0.02\cdot\sigma(b_{\mathrm{tgt}})$ jittered pseudobulk vectors), and `GEARS` were evaluated as **pseudobulk-adapted from-scratch baselines** under a unified pseudobulk expression contract rather than Arc's pretrained single-cell `.h5ad` weights.
- **Extended Data:** [Extended Data Fig. 1](../outputs/figures/ed_fig1_wellsafe_v5_multiseed_stability.svg) | [Extended Data Fig. 2](../outputs/figures/ed_fig2_wellsafe_v5_paired_and_prop1d.svg)
- **References:** All 50 citations verified via CrossRef, OpenAlex, and arXiv APIs (`v5_verified_references.json`).
