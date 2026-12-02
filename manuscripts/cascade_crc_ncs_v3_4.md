> **V3.5 EVIDENCE NOTICE (2026-12-01).** This is a frozen V3.4 draft, not submission clearance. Its WP2-3 result is a CPU sequence-composition surrogate, not actual SolubleMPNN conditional likelihood or decoder LoRA/DPO. Zero false certificates among zero-coverage/abstained holdouts is not evidence of useful risk coverage. See docs/20 for V3.5 public-table reruns and the strict real-model stop-loss gate; the text below remains unchanged for audit. The rebuilt annotated PDF carrying this notice is `manuscripts/cascade_crc_ncs_v3_4_v3_5_notice.pdf`; see [V3_5_EVIDENCE_ERRATA.md](V3_5_EVIDENCE_ERRATA.md).
>
> **SCOPE CORRECTION (2026-12-02; option A).** Current Paper 2 is scoped to purely discriminative **Track 2a + Track 2b-Budget**. Track 2b-Cert is withdrawn as a validated contribution and is an explicit limitation: cross-cluster risk control is unvalidated. The title's "Risk Calibration," abstract contribution 3, core contribution (iii), Track 2b-Cert method/results sections, and its two `PASS` rows are historical V3.4 statements, not current claims. All three leave-cluster-out datasets have `n_selected=0` and `coverage=0` across all alpha values; `0/3` is an empty denominator, not a measured false-certificate rate of zero. See [docs/21](../docs/21_V3.5_Cascade_留出簇零覆盖诊断_20261202.md). The original V3.4 body and PDF remain unchanged for audit; this notice does not mark the HOLD as GO or provide a completed V3.5 manuscript.

# Exact Multiplicative Survival Equivalence and Dual-Track Pareto Risk Calibration for Multi-Stage Protein Design Funnels

- **Author**: Jihui Guo (School of Computer Science, Nanjing University of Information Science & Technology)
- **Target Venue**: *Nature Computational Science* (Pre-Registered Offline Protocol V3.4, 100% Zero Wet-Lab)
- **Companion LaTeX & Compiled PDF**: `manuscripts/cascade_crc_ncs_v3_4.tex`, `manuscripts/cascade_crc_ncs_v3_4.pdf`
- **Embedded Vector Figures**: `outputs/figures/fig3_cascade_pareto_frontier_and_cross_cluster.pdf`, `outputs/figures/fig4_cascade_ltt_certificates_and_a4_infeasibility.pdf` (Extended Data: `outputs/figures/figS2_cascade_overath_loco_and_assignment_null.pdf`)
- **Unified Zero-Sketch Proofs**: `manuscripts/supplementary_proofs_v3_4.pdf` (Section S2)

## Abstract

De novo protein design campaigns pass candidate sequences through serial experimental bottlenecks—expression, solubility, monomeric folding, and target binding—yet in silico ranking routinely aggregates structural and sequence predictors via linear weighted sums or uncalibrated global top-$k$ cutoffs. Across three multi-thousand-candidate public benchmarks spanning 16,223 experimentally labeled designs ([Garcia et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12817478/); [Overath et al., 2025](https://zenodo.org/records/15722219); [Kosonocky et al., 2026](https://zenodo.org/records/22015801)), we show that multi-stage funnels suffer from three coupled pathologies: (1) linear additive scores permit high-confidence charged helical decoys to compensate for single-stage failure; (2) severe cross-study and cross-target calibration shifts ($\Delta_{\mathrm{cal}} \neq 0$, $p \le 2.51 \times 10^{-5}$) concentrate global budgets into easy targets while starving rare $\beta$-sheet and non-helical candidates; and (3) unanchored static predictors lack high-purity tails at strict false discovery targets ($\alpha = 0.15$).

We introduce **Cascade-CRC**, built on three exact results (zero-sketch proofs in `manuscripts/supplementary_proofs_v3_4.pdf`, Section S2):
1. **Theorem 2A (Cauchy–Pexider Serial Log-Cascade Uniqueness & Rank-$M$ Censored Likelihood)**: Without continuity or differentiability assumptions, $S_{\mathrm{cas}}(v) = \sum_{m=1}^M \log\sigma(v_m)$ is the unique survival-consistent stage-separable aggregator for all $M \ge 2$, lifting 15%-budget precision over same-feature logistic regression `B1` by **+58.8%** on Bits to Binders (`0.0473 -> 0.0751`, winning in **99.7%** of 1,000 team-cluster resamples) while achieving full rank-$M$ Fisher identifiability from first-failure stage labels.
2. **Track 2B-Budget (Quantile Dominance IFF, Equal-Quota Ceiling & Concave KKT Pareto Allocation)**: Resolving the equal-participation puzzle of [Salem et al. (2026 `HG-CRC`)](https://arxiv.org/pdf/2607.24562), we prove both an exact quantile-space dominance IFF condition and an arithmetic ceiling showing 15% equal quotas cap rare-topology recall below `1.25 x R_A1` on 3/4 benchmark legs. Our decoupled Track 2B-Budget improves Garcia Precision@15% by **+13.33%** (`0.5233 -> 0.5930`) and Overath Precision@15% by **+42.98%** (`0.2073 -> 0.2964`, **15/15** leave-one-target-out folds strictly positive from `+5.04` pp to `+13.20` pp; 200x group-shuffle null $p = 0.000$), while zero-leakage double cross-fitted Platt Pareto allocation ($\phi_{\min} = 0.20$) recovers **+150.0%** $\beta$-propensity retention (`0.0870 -> 0.2174`, 500x CI `[0.2000, 0.2963]`) at Precision@15% `0.5465`.
3. **Track 2B-Cert & WP2-3 Fold-Disjoint Alignment Audit**: Pre-anchored Binomial and cluster Beta-Binomial LTT certificates achieve empirical **`FDR = 0.0455 <= 0.10`** at $\alpha = 0.30$ (`9.4%` coverage) within clusters and **`0/3` false certificates** under unanchored leave-cluster-out shift at $\alpha = 0.15$. Length-normalized per-residue DPO surrogate alignment across `5,168` intra-cluster positive-vs-decoy pairs lifts win rate from `0.6178` to `0.6552` (`+3.73` pp, clipped Hajek IPW `ESS = 17.01`).

## Key Empirical Summary Tables

### Table 1: Cross-Benchmark Out-of-Fold 15%-Budget Performance (`outputs/cascade_a4.json`, `outputs/cascade_gate1a_v3_4.json`)

| Benchmark | Method / Ablation Row | Prec@15% | Tie-AP | OOF AUC | Beta-Proxy | Non-Helical |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Garcia (`n=570`, `G=11`) | `B1` Same-feature additive logistic | `0.5233` | `0.5220` | `0.6912` | `0.2174` | `0.3043` |
| | `A1` Serial log-cascade (global top-`k`) | `0.5233` | `0.5211` | `0.6979` | `0.3043` | `0.3188` |
| | `A3` Double cross-fitted Platt (global) | `0.4070` | `0.4663` | `0.6593` | `0.5217` | `0.5652` |
| | `A4-block` within-cluster percentile | `0.5581` | `0.5387` | `0.6696` | `0.1739` | `0.1594` |
| | **`A2` Log-cascade + equal cluster quota** | **`0.5930`** | `0.5211` | `0.6979` | `0.0870` | `0.1159` |
| | **V3.4 Pareto (`phi_min = 0.20`, zero-leakage)** | **`0.5465`** | — | — | **`0.2174`** | **`0.2174`** |
| Overath (`n=3,669`, `G=15`) | `B1` / `A1` Global top-`k` | `0.2073` | `0.1946` | `0.7368` | — | — |
| | `A3` Double cross-fitted Platt (global) | `0.1873` | `0.1892` | `0.7289` | — | — |
| | **`A2` Log-cascade + equal target quota** | **`0.2964`** | **`0.3320`** | **`0.7428`** | `0.1497` | `0.1507` |
| Bits to Binders (`n=11,984`, `G=28`) | `B1` Same-feature additive logistic | `0.0473` | `0.0577` | `0.5150` | `0.2997` | `0.3173` |
| | **`A1` Serial log-cascade (global top-`k`)** | **`0.0751`** | **`0.0736`** | **`0.6083`** | **`0.3052`** | **`0.3015`** |
| | `A4-block` raw stage-subset cascade | `0.0250` | `0.0436` | `0.3795` | `0.0912` | `0.1251` |
| | **`A2` Log-cascade + equal team quota** | **`0.0829`** | `0.0736` | `0.6083` | `0.1350` | `0.1709` |

### Table 2: Gate 1a V3.4 Dual-Track Verification (`outputs/cascade_gate1a_v3_4_evaluation.json`)

| Track | Protocol V3.4 Criterion | Measured | Threshold | Status |
| :--- | :--- | ---: | ---: | :---: |
| Baseline | Explicit same-feature logistic regression `B1` reported | `True` | `== True` | **PASS** |
| 2B-Budget | Garcia 15% equal-quota precision relative gain over `B1` | **`+13.33%`** | `>= +12.0%` | **PASS** |
| 2B-Budget | Overath 15% equal-quota precision relative gain over `B1` | **`+42.98%`** | `>= +35.0%` | **PASS** |
| 2B-Budget | Garcia Pareto (`phi_min=0.20`) beta-proxy gain over `A2` | **`+150.00%`** | `>= +100.0%` | **PASS** |
| 2B-Cert | Within-cluster IID LTT empirical FDR at `alpha = 0.30` | **`0.0455`** | `<= 0.1000` | **PASS** |
| 2B-Cert | Unanchored 3-benchmark false-certificate rate at `alpha = 0.15` | **`0.0000`** | `<= 0.0000` | **PASS** |
