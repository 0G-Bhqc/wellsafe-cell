# Physical Floor Support Projection, Mean-Delta Baselines, and Leak-Free Conformal Abstention Boundaries in WellSafe-Cell

- **Author:** Jihui Guo, School of Computer Science, Nanjing University of Information Science & Technology
- **Version:** V3.6 working manuscript (zero-GPU mathematical, statistical-hygiene, and baseline repair), 5 December 2026
- **Target venue:** *Bioinformatics* / *PLOS Computational Biology* / *Nature Machine Intelligence* (Q1 methods/benchmark working target after `H_e1` Stage 1 repair; not acceptance or submission clearance)
- **Evidence status:** Confirmatory real-model evaluation across three frozen backbones (`PCA-HVG`, `scGPT`, `SE-600M`; SCNet DCU jobs `130149296` and `130149007`, container digest `65137da07a836feb65d2c08b8e56a5a7aed366151d67cd6028765c205be3f44c`, `0.78387 GPUh`), three real public datasets (`Replogle K562 <-> RPE1`, `X-Atlas PIE HCT116 <-> HEK293T`, `Arc VCC 2025 H1`), and official `cell-eval2` (`v0.22.0`), evaluated under a strict 4-way `fit / tune / cal / test` split (`zero cal reuse`) with `B = 1,000` perturbation-cluster Bootstrap 95% confidence intervals. The recorded V3.6 confirmation disposition is **`PIVOT` (19/24 checks passed, 0 `BLOCKED`)**, which must not be rewritten as `GO`. The Replogle Level 1 descriptive baseline holds **`GO` (38/38)**.
- **Companion materials:** [LaTeX source](wellsafe_cell_v3_6.tex), [compiled PDF](wellsafe_cell_v3_6.pdf), [V3.6 supplement](supplementary_wellsafe_v3_6.md) ([PDF](supplementary_wellsafe_v3_6.pdf)), and [exact CSV tables](v3_6_wellsafe_tables/).
- **Frozen records:** [V3.4 manuscript](wellsafe_cell_nmi_v3_4.md) and [V3.5 manuscript](wellsafe_cell_v3_5.md) remain untouched for provenance.

## Abstract

Perturbation foundation models are widely used to predict transcriptional responses across cellular lineages and unseen genetic interventions, yet cross-context evaluation frequently conflates calibration-fold reuse, unphysical negative expression predictions, missing constant-mean baselines, and uncalibrated false-discovery spikes under covariate shift. We present **WellSafe-Cell V3.6**, an eight-row diagnostic, physical-projection, and univariate out-of-fold conformal risk-control audit across three frozen representations (`PCA-HVG`, `scGPT`, and `SE-600M`, extracted on SCNet DCUs in `0.78387 GPUh`) and three public perturbation atlases (`Replogle K562 <-> RPE1`, `X-Atlas PIE HCT116 <-> HEK293T`, and `Arc VCC 2025 H1` scored with official `cell-eval2`), using a strict target- and cluster-disjoint 4-way (`fit / tune / cal / test`) protocol with `1,000`-draw perturbation-cluster Bootstrap 95% confidence intervals (CIs).

Four empirical findings define the honest operating boundaries of frozen-representation transfer. First, adding the previously omitted **`Mean-Delta`** ($\mu_{y,\mathrm{fit}}$) baseline reveals that a zero-feature constant training mean captures **95.9%** of `SE-600M` (`SE+ST`) `cell-eval2` Wilcoxon Jaccard on `Arc VCC H1` (`0.1388` [95% CI `0.1121–0.1660`] vs. `0.1448` [`0.1145–0.1746`], paired delta `+0.0060`, 95% CI `[+0.0005, +0.0122]`) and most raw pooled correlation on `X-Atlas HCT116 -> HEK293T` (`0.1665` vs. `0.1769–0.1888`), where high ridge shrinkage ($\lambda \in [2\times 10^4, 10^5]$) pulls frozen linear readouts toward $\mu_{y,\mathrm{fit}}$. Second, zero-parameter physical floor projection $\mathcal{P}_{\ge -b_{\mathrm{tgt}}}$ (`A1`, Theorem 1B) eliminates **100%** of sub-threshold physical support violations ($b_{\mathrm{tgt}} + \hat{\Delta} < -10^{-6}$ for $b_{\mathrm{tgt}} \le 0.05$: up to `3,253 -> 0` in `X-Atlas` and `333 -> 0` on `Arc VCC`), while transparently yielding `0` severe negative calls ($\hat{\Delta} < -0.05$), **`0.0%` Top-$K$ false-DEG reduction**, and `< 1e-4` `cell-eval2` Jaccard delta relative to `B0`. Third, the 22-scalar target-plus-pathway residual modulator (`A3`) fails the `+25%` upregulated high-basal slope criterion across all 15 panel-backbone pairs (`-17.16%` to `+10.45%`). Fourth, aligning Theorem 1C with a `tune`-fitted univariate OOF logistic density-ratio weight $\hat{w}(x)$ and $k_{\min}$-guarded sample envelopes eliminates calibration-fold reuse and restores live `max_weight` clipping: in high-SNR `Replogle K562 -> RPE1`, `Full WellSafe-Cell` attains mean FDP `0.0667–0.0871` and pooled FDP `0.0966–0.1358` at `31.4%–49.0%` abstention (`ESS = 422.0–469.5`), whereas on low-SNR/sparse-DEG/small-$n_{\mathrm{cal}}$ panels (`Replogle R->K`, `X-Atlas`, `Arc VCC`) it abstains `81.4%–100%` and exposes mean FDP up to `0.1843 > 0.12` alongside pooled FDP up to `0.9915` (`PIVOT 19/24, 0 BLOCKED`).

## 1. Introduction

Predicting transcriptional perturbation responses $\Delta_{c^*,p} \in \mathbb{R}^G$ in an unseen cell context $c^*$ or for an unseen perturbation target $p$ is central to virtual-cell modeling [1–4]. Although foundation models such as `scGPT` [5] and `SE-600M` (`State`) [6] scale pretraining across tens to hundreds of millions of cells, rigorous benchmarks demonstrate that simple mean or linear baselines remain competitive [7] and that frozen-decoder evaluations suffer from structural mismatches with single-cell non-negativity physics, statistical leakage, and covariate-shifted false discoveries [8, 9].

To enforce strict statistical hygiene and full mathematical-to-code alignment in **WellSafe-Cell V3.6**, we decompose cross-context prediction and differential-expression (DE) calling into three mathematically grounded layers audited under `gate_protocol_v3.5.json`:

1. **Physical non-negative floor support geometry (Theorem 1B).** Because log-expression $b_{c,g} \ge 0$ is non-negative, realized effects satisfy $\Delta_{c,p,g} \ge -b_{c,g}$. Unclipped linear decoders predict sub-threshold support violations $\hat{\Delta}_{c^*,p,g} < -b_{c^*,g}$ on silent genes. Euclidean projection $\mathcal{P}_{\ge -b_{c^*}}(\hat{\Delta})$ is parameter-free and strictly contracts $\ell_2$ error—eliminating 100% of physical support violations without claiming artificial Top-$K$ DEG gains when shrinkage already keeps predictions above $-0.05$.
2. **Leak-free 4-way benchmarking with explicit `Mean-Delta` and cluster CIs (`Mean_Delta -> B0 -> A1 -> A2 -> A3`).** By partitioning training clusters into strictly disjoint `fit` and `tune` splits while reserving `cal` solely for single-use conformal calibration and `test` for evaluation, we eliminate all calibration-fold hyperparameter selection (`B0` $\lambda$, `A3` `reg`, `Top-K`, `d_cos` reference, feature standardization, and WCRC CV). Reporting `Mean-Delta` ($\mu_{y,\mathrm{fit}}$) alongside 1,000-draw cluster-bootstrap 95% CIs prevents over-attributing shared perturbation means to pretrained representations.
3. **Univariate OOF $k_{\min}$-guarded weighted CRC (Theorem 1C).** Per-perturbation false discovery proportion $\mathrm{FDP}_i^{(k_{\min})}(\lambda)$ is a discontinuous step function, breaking smoothness-dependent empirical-risk monotonization (`gCRC`) [11, 12]. Compactifying thresholds onto $\overline{\mathbb{R}} = [-\infty, +\infty]$ with strict-open $k_{\min}$-guarded envelopes $L_i^{(k_{\min})}(\lambda)$ and a `tune`-fitted univariate OOF logistic density-ratio weight $\hat{w}(x)$ (with active `max_weight` clipping) preserves finite-sample permutation invariance [10, 13, 14], cleanly separates high-SNR certification from low-SNR abstention, and discloses both `mean_per_perturbation_fdp` and `pooled_fdp` with 95% cluster CIs.

Historical Gate 0 V3.4 audits on co-cultured multi-line `Tahoe-100M` panels [4] (where Theorem 1A applies; it is not invoked on single-line-per-well atlases) and semi-synthetic `HEK293T_Batch72` panels remain strictly segregated in Section 3.6.

## 2. Methods

### 2.1 Public datasets, quality control, and strict 4-way (`fit / tune / cal / test`) splits

All analyses read static public archives pinned by SHA256 (`data_manifests/wellsafe_v35_split_manifest.json`, `input_manifest_sha256 = 566c4a52...`). To guarantee zero `cal`-fold reuse, V3.6 subdivides the V3.5 training targets into strictly disjoint `fit` and `tune` folds while holding `cal` and `test` fixed on `Replogle` and `X-Atlas`:

- **Replogle GWPS (`K562 <-> RPE1`) [1].** Level 1 (`seen-target` descriptive baseline, `gate_1_real_replogle_baseline_v3_5`) uses `1,313` fit / `444` cal / `426` test targets (`7,050` shared finite genes). For Level 2 unseen-target confirmation (`7,049` symbol-disambiguated genes; `min(b_tgt) = 0.0711` K562 / `0.0894` RPE1, so `0` silent genes with $b_{\mathrm{tgt}} \le 0.05$), the `48` training Ward clusters are deterministically split `38/10` (`idx % 5 == 0` -> `tune`), yielding 4-way cluster-disjoint splits: `K562 -> RPE1` (`915 fit [38c] / 291 tune [10c] / 502 cal [16c] / 475 test [16c]`, `465` far with $d_{\cos} > 0.5$ relative to **`fit`**) and `RPE1 -> K562` (`939 [38c] / 281 [10c] / 448 [16c] / 515 [14 far clusters]`, `295` far). Level 2 DEG proxy truth uses $|\Delta_{p,g}| \ge \max(q_{0.95}(|\Delta_p|), 0.05)$.
- **X-Atlas/Orion PIE (`HCT116 <-> HEK293T`) [2].** From `3,277` shared targets across `100` Ward clusters, the `60` training clusters split `48/12` into `fit` and `tune`: `HCT116 -> HEK293T` uses `1,721 fit [48c] / 374 tune [12c] / 634 cal [20c] / 548 test [20c]` (`548` far relative to `fit`), and `HEK293T -> HCT116` uses `1,667 [48c] / 440 [12c] / 635 [20c] / 535 [20c]` (`463` far). Official DEG truth (`tested & fdr < 0.05`) is sparse (median `1.0` DEG per test perturbation; `48.9%` and `38.0%` zero-DEG targets), with `10,524` (HEK293T) and `11,729` (HCT116) silent genes ($b_{\mathrm{tgt}} \le 0.05$).
- **Arc VCC 2025 H1 (`ARC_H1 -> ARC_H1_VAL`) [3, 6].** `ARC_H1` (`146` targets) is hashed deterministically (`% 20`) into `89 fit / 26 tune / 31 cal` targets, completely disjoint from `ARC_H1_VAL` (`44` official targets, `1,848` silent genes at $b_{\mathrm{ctrl}} \le 0.05$, median `1,942` official DEGs at `FDR < 0.05`). Covariate distance $d_{\cos}$ is computed in fit-centered `SE-600M` ESM-2 space strictly against **`fit`** targets (zero `cal` or `val` expression access), classifying `33/44` validation targets as far-shifted ($d_{\cos} > 0.5$). Official `cell-eval2` (`v0.22.0`) scores all `44` targets against `competition_val.parquet`.

### 2.2 Frozen foundation-model backbones and SCNet extraction

No backbone weights are fine-tuned. All `PCA-HVG` bases (`128`-d on Replogle/X-Atlas; `32`-d gene co-expression SVD on Arc `fit` targets) and ridge mappings (`SE+ST` from ESM-2 `5120`-d, `scGPT-ST` from `512`-d) are fitted strictly on `fit`:
- **`scGPT` (`wanglab/scGPT-human`) [5]:** `TransformerModel` (`fp32`, Slurm `130149296`, `274.727 s`, `0.076313 GPUh`, SHA256 `6cb5d451...`).
- **`SE-600M` (`arcinstitute/SE-600M`) [6]:** `StateEmbeddingModel` (`fp16` SDPA, Slurm `130149007`, `2547.204 s`, `0.707557 GPUh`, SHA256 `3ebec58b...`).

### 2.3 Theorem 1A: Split-plot correlation-drop identities (historical Gate 0 framework)

For co-cultured multi-line split-plot screens ($M \ge 2$ cell lines, $\eta_M \triangleq \frac{1}{M-1}$, $W \ge 2$ replicate wells) in $\mathcal{H} = L^2(\Omega \times \mathcal{G}, \mathbb{P} \otimes \nu_G)$ with $Y_{c,w} = \mu_p + \gamma_{c,p} + u_w + e_{c,w}$ (conditions R1.1–R1.4, Supplement S1; note Theorem 1A is specific to multi-line co-cultured designs like `Tahoe-100M` and is not applied to single-line atlases):

**Theorem 1A (Super-ceiling paradox and exact disjoint-well drop).** *For any target-well-blind biological predictor $\hat{f} \in \mathcal{F}_{\mathrm{bio}}$, $C_{\mathrm{oracle}} = \sqrt{(\sigma_\mu^2 + \sigma_\gamma^2)/\sigma_Y^2} = \sqrt{\rho_{\mathcal{H}}(Y_{c,w}, Y_{c,w'})}$. The co-cultured mean $\bar{Y}_{-c,w}$ strictly exceeds $C_{\mathrm{oracle}}$ iff $(\sigma_\mu^2 + \sigma_u^2)^2 / [\sigma_\mu^2 + \sigma_u^2 + \eta_M(\sigma_\gamma^2 + \sigma_{e,\mathrm{eff}}^2)] > \sigma_\mu^2 + \sigma_\gamma^2$ under random effects (and $(\sigma_\mu^2 + \sigma_u^2 - \eta_M\sigma_\gamma^2)_+^2 / [\sigma_\mu^2 + \sigma_u^2 + \eta_M^2\sigma_\gamma^2 + \eta_M\sigma_{e,\mathrm{eff}}^2] > \sigma_\mu^2 + \sigma_\gamma^2$ under zero-sum ANOVA $\sum_c \gamma_{c,p} \equiv 0$), both converging to $\sigma_u^2 > \sigma_\gamma^2$ as $M \to \infty$. Under null drug activity ($\sigma_\mu^2 = \sigma_\gamma^2 = 0$), $\bar{Y}_{-c,w}$ retains strictly positive correlation whenever $\sigma_u^2 > 0$. Moreover, under random effects,*
$$\rho_{\mathrm{disjoint}}^{\mathrm{RE}} = \frac{\sigma_\mu^2}{\sqrt{\sigma_Y^2 \bigl[\sigma_\mu^2 + \eta_M\sigma_\gamma^2 + (\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)/(W-1)\bigr]}} \le \sqrt{\frac{\sigma_\mu^2}{\sigma_Y^2}} \le C_{\mathrm{oracle}}.$$

### 2.4 Theorem 1B: Physical floor support projection (`A1`) and 8-row stack

Non-negative basal expression $b_{c,g} \ge 0$ censors repressed responses via $\Delta_{c,p,g} = \max(-b_{c,g}, \alpha_c(p)\delta_{p,g})$ with centered interaction matrix $\Gamma^{(p)} = (I_M - \frac{1}{M}\mathbf{1}_M\mathbf{1}_M^\top)\Delta^{(p)}$:

**Theorem 1B (Staircase rank lower bound and convex floor contraction).** *(1) If $K$ lines ($2 \le K \le M$) share $\alpha_{c_i}(p) = \alpha(p) > 0$ and $K$ repressed genes ($\delta_{p,g_j} = -d_{g_j} < 0$) satisfy $b_{c_i,g_j} < \alpha(p)d_{g_j} \iff i \le j$, forward row-differencing eliminates column means across all $M$ lines to yield an invertible upper-triangular minor of order $K-1$, proving $\operatorname{rank}(\Gamma^{(p)}) \ge K - 1$. (2) Euclidean projection $(\mathcal{P}_{\ge -b_{c^*}}(\hat{z}))_g = \max(-b_{c^*,g}, \hat{z}_g)$ adds zero free parameters and strictly contracts $\ell_2$ error:*
$$\|\hat{z} - \Delta_{c^*,p}\|_2^2 - \|\mathcal{P}_{\ge -b_{c^*}}(\hat{z}) - \Delta_{c^*,p}\|_2^2 \ge \sum_{g:\,\hat{z}_g < -b_{c^*,g}} (-b_{c^*,g} - \hat{z}_g)^2,$$
*driving physical support violations ($b_{c^*,g} + \hat{z}_g < 0$) identically to zero.*

V3.6 evaluates an **8-row** stack with zero `cal` reuse: **`Mean_Delta`** ($\mu_{y,\mathrm{fit}}$), **`B0`** (ridge fitted on `fit`, $\lambda \in \{10,\dots,10^5\}$ selected on `tune`, Top-$K$ selected on `tune`), **`A1`** ($\mathcal{P}_{\ge -b_{\mathrm{tgt}}}$), **`A2`** (`2`-scalar target basal gate fitted on `fit` OOF `A1`), and **`A3`** (`20`-scalar rank-10 SVD modulator fitted on `fit` OOF `A2` with `reg` selected on `tune`, total `22 <= 30` scalars).

### 2.5 Theorem 1C: $k_{\min}$-guarded strict-open univariate OOF weighted CRC (`A4`, `A5`, `Full`)

Let $(X_i, Y_i) \stackrel{\mathrm{i.i.d.}}{\sim} P_{\mathrm{cal}}$ ($i=1,\dots,n$) be calibration perturbations and $Z_{n+1} \sim P_{\mathrm{test}}$ a shifted test perturbation with gene scores $s_i = |\hat{\Delta}^{A_3}_i| \in \mathbb{R}^G$ and null gene set $\mathcal{H}_{0,i}$. Fix minimum call-set size $k_{\min} \ge 1$ (`min_selected_genes`). For $\lambda \in \overline{\mathbb{R}} = [-\infty, +\infty]$, define the $k_{\min}$-guarded strict-open selection set
$$\widehat{S}_\lambda^{(k_{\min})}(i) \triangleq \begin{cases} \{g \in \mathcal{G} : s_{i,g} > \lambda\}, & \text{if } |\{g : s_{i,g} > \lambda\}| \ge k_{\min}, \\ \emptyset, & \text{otherwise}, \end{cases}$$
with guarded loss $\mathrm{FDP}_i^{(k_{\min})}(\lambda) \triangleq |\widehat{S}_\lambda^{(k_{\min})}(i) \cap \mathcal{H}_{0,i}| / \max(1, |\widehat{S}_\lambda^{(k_{\min})}(i)|)$ and right-continuous sample envelope $L_i^{(k_{\min})}(\lambda) \triangleq \sup_{\lambda' \in [\lambda, +\infty]} \mathrm{FDP}_i^{(k_{\min})}(\lambda')$ bounded by $B(\lambda) = \mathbf{1}\{\lambda < +\infty\}$.

**Theorem 1C (Compactified $k_{\min}$-guarded univariate weighted CRC).** *For any measurable out-of-fold weight $\hat{w} : \mathcal{X} \to [w_{\min}, M_{\max}]$ ($0 < w_{\min} \le M_{\max} < \infty$, fitted independently of $(X_{1:n}, Y_{1:n})$ and test labels) with $W_n(x) = \sum_{i=1}^n \hat{w}(X_i) + \hat{w}(x) > 0$, define*
$$\hat{\lambda}(Z_{1:n}; x) \triangleq \inf\left\{ \lambda \in [-\infty, +\infty] : \sum_{i=1}^n \hat{w}(X_i) L_i^{(k_{\min})}(\lambda) + \hat{w}(x) B(\lambda) \le \alpha W_n(x) \right\}.$$
*Without tie-free, gene-independence, or smoothness assumptions, $\hat{\lambda}$ attains its infimum in $\overline{\mathbb{R}}$, satisfies $\mathbb{E}_{P_{\mathrm{cal}}^n \otimes P_{\mathrm{test}}}[\mathrm{FDP}_{n+1}^{(k_{\min})}(\hat{\lambda}(Z_{1:n}; X_{n+1}))] \le \alpha + d_{\mathrm{TV}}(P_{\mathrm{test}}, Q_{\mathrm{test}})$ where $dQ_{\mathrm{test}} \propto \hat{w}\,dP_{\mathrm{cal}}$, and automatically abstains ($\hat{\lambda} = +\infty$, $\widehat{S}_{+\infty}^{(k_{\min})} = \emptyset$) whenever $\hat{w}(x) / W_n(x) > \alpha$.*

On `A3` scores at $\alpha = 0.10$, we compare **`A4`** (unweighted fixed-sequence LTT), **`A5`** (`gCRC` [11]), and **`Full WellSafe-Cell`** (`WCRC`), where $\hat{w}(x)$ is an L2-regularized logistic density-ratio estimator on standardized features $[d_{\cos}, \log(1 + \|\hat{\Delta}^{A_3}\|_2), \max_g|\hat{\Delta}^{A_3}_g|]$ fitted strictly on `tune` vs. unlabeled `test` covariates, with `(l2_reg, max_weight, min_selected_genes)` selected via 5-fold CV inside `tune` only. Both `Mean FDP` and `Pooled FDP` are reported with `B = 1,000` perturbation-cluster Bootstrap 95% CIs.

### 2.6 Evidence provenance and automated protocol

Provenance links raw input SHA256s (`566c4a52...`), official model weights (`11ff6486...`), Apptainer SIF (`65137da0...`), and SCNet Slurm job IDs (`scgpt:130149296`, `se600m:130149007`, `0.78387 GPUh`) to local V3.6 confirmation (`seed = 3501`, `192.261 s`, total wall `3014.192 s`, `code_sha256 = d3e86ca1...`) evaluated by `scripts/evaluate_gate.py`.

## 3. Results

### 3.1 Seen-target linear baseline (`Replogle Level 1`, `GO 38/38`)

Table 1 reproduces the real `Replogle` Level 1 seen-target baseline (`426` test targets, `1,313` fit / `444` cal): `B3_pca_ridge` reaches pooled $r = 0.5985$ (`K562 -> RPE1`) and $0.4598$ (`RPE1 -> K562`), beating `B0_target_mean` by `+0.0486` (`[0.0401, 0.0579]`) and `+0.0975` (`[0.0849, 0.1115]`) in mean target Pearson. Because targets overlap across lineages, this descriptive `GO (38/38)` does not test unseen-target transfer or `cell-eval2`.

| Direction | Method | Pooled $r$ | Mean target $r$ | Median target $r$ | RMSE | Top-50 Jaccard |
|---|---|---:|---:|---:|---:|---:|
| `K562 -> RPE1` | `B0_target_mean` | 0.4641 | 0.4419 | 0.5297 | 0.2344 | 0.1474 |
| `K562 -> RPE1` | `B2_gene_affine` | 0.5281 | 0.4802 | 0.5799 | 0.2247 | 0.1766 |
| `K562 -> RPE1` | **`B3_pca_ridge`** | **0.5985** | **0.4904** | **0.5663** | **0.2120** | **0.2035** |
| `RPE1 -> K562` | `B0_target_mean` | 0.2586 | 0.2443 | 0.2578 | 0.1383 | 0.0643 |
| `RPE1 -> K562` | `B2_gene_affine` | 0.3603 | 0.3054 | 0.3215 | 0.1335 | 0.1187 |
| `RPE1 -> K562` | **`B3_pca_ridge`** | **0.4598** | **0.3417** | **0.3258** | **0.1271** | **0.1442** |

### 3.2 Cross-context unseen-target transferability versus `Mean-Delta` (95% cluster CIs)

Figure 1a and Table 2 (`table2_gate1_8row_ablation_all_panels.csv`) benchmark frozen backbones (`A1`) directly against `Mean-Delta` ($\mu_{y,\mathrm{fit}}$) with 1,000-draw cluster-bootstrap 95% CIs:

1. **High-SNR asymmetric transfer (`Replogle K562 -> RPE1`):** `Mean-Delta` reaches `r_pool = 0.5614 [0.4687, 0.6622]`; `PCA-HVG` (`0.6716 [0.5621, 0.7514]`, paired `B0 - Mean_Delta` CI `[+0.0665, +0.1457]`), `SE-600M` (`0.6634 [0.5616, 0.7384]`, `[+0.0444, +0.1488]`), and `scGPT` (`0.6207 [0.5217, 0.6964]`, `[+0.0060, +0.0964]`) all outperform `Mean-Delta`.
2. **Moderate-SNR asymmetric transfer (`Replogle RPE1 -> K562`):** `Mean-Delta` reaches `0.2511 [0.1967, 0.3177]`, while `SE-600M` (`0.4700 [0.3436, 0.5696]`, paired `[+0.0903, +0.3420]`), `PCA-HVG` (`0.4676`, `[+0.0864, +0.3348]`), and `scGPT` (`0.3942`, `[+0.0522, +0.2297]`) show substantial positive paired gains.
3. **Low-SNR transfer (`X-Atlas PIE` and `Arc VCC H1`):** On `X-Atlas HCT116 -> HEK293T`, `Mean-Delta` reaches `0.1665 [0.1016, 0.2224]` versus `scGPT` `0.1888 [0.0891, 0.2632]`, `SE-600M` `0.1840 [0.0982, 0.2533]`, and `PCA-HVG` `0.1769 [0.0935, 0.2412]`, with **all three `B0 - Mean_Delta` paired CIs spanning zero** (`[-0.0311, +0.0485]`). On `HEK293T -> HCT116`, `Mean-Delta` (`0.0423 [0.0083, 0.0720]`) is modestly beaten by `scGPT` (`0.0864`) and `SE-600M` (`0.0857`, paired `[+0.0116, +0.0798]`). On `Arc VCC H1`, `Mean-Delta` achieves `0.1594 [0.1070, 0.2052]` versus `SE-600M` `0.1748 [0.1213, 0.2290]` (paired `[-0.0208, +0.0550]`) and `scGPT` `0.1640` (`[-0.0039, +0.0133]`), as high `tune`-selected ridge penalties ($\lambda \in [2\times 10^4, 10^5]$) shrink predictions toward $\mu_{y,\mathrm{fit}}$.

![Figure 1. Unseen-target transferability versus Mean-Delta baseline and Theorem 1B physical support projection. Panel a compares A1 pooled Pearson correlations against Mean-Delta across all five panels with 95% cluster-bootstrap CIs. Panel b shows A1 clearing 100% of sub-threshold physical support violations (b + pred < -1e-6) while leaving severe negative calls (< -0.05) at 0, Top-K false-DEG reduction at 0.0%, and cell-eval2 Jaccard delta < 1e-4.](../outputs/figures/fig1_wellsafe_v3_6_transfer_and_floor.svg)

### 3.3 Theorem 1B physical support elimination versus `A1` DEG invariance and negative `A3` slope

Figure 1b, Figure 2a, and Table 3 (`table3_theorem1b_floor_and_pathway_ablation.csv`) clarify what `A1` and `A3` do—and do not—achieve:

- **Physical support violations eliminated 100% by `A1`, with `0%` Top-$K$ false-DEG change:** On silent genes ($b_{\mathrm{tgt}} \le 0.05$), unclipped `B0` violates $b_{\mathrm{tgt}} + \hat{\Delta} < -10^{-6}$ on `3,253` (`PCA-HVG`), `1,572` (`scGPT`), and `2,702` (`SE-600M`) entries in `X-Atlas HCT116 -> HEK293T`; `1,732`, `150`, and `669` entries in `HEK293T -> HCT116`; and `333` (`SE-600M`) entries on `Arc VCC H1`. `A1` clears **100%** of these support violations to `0`. Crucially, however, ridge shrinkage keeps `B0` above `-0.05` (`false_down_lt_neg005_b0 == 0` across all 15 panels), so `A1` yields **`0.0%` reduction in Top-$K$ false DEGs** across all 15 runs and `< 1e-4` `cell-eval2` Jaccard delta (`+0.00004` for `SE-600M`).
- **`A3` fails the `+25%` slope criterion:** Across all 15 panels, `A3` (`22` scalars) changes upregulated high-basal slopes by `-17.16%` (CI `[-25.99%, -13.39%]`, `X-Atlas K->H scGPT`) to `+10.45%` (`[+8.58%, +11.96%]`, `Replogle K->R PCA-HVG`), uniformly below `+25%`.

| Panel | Backbone | Silent ($b \le 0.05$) | `B0 -> A1` support viol. | Top-$K$ false-DEG red. | Up$\times$Hi `A1 -> A3` | `A3` rel. gain (95% CI) |
|---|---|---:|---:|---:|---:|---|
| `Replogle K562 -> RPE1` | `PCA-HVG` / `scGPT` / `SE-600M` | 0 | `0 -> 0` (NA) | 0.0% | `0.333->0.368` / `0.355->0.353` / `0.385->0.393` | `+10.45%` / `-0.71%` / `+2.07%` |
| `Replogle RPE1 -> K562` | `PCA-HVG` / `scGPT` / `SE-600M` | 0 | `0 -> 0` (NA) | 0.0% | `0.146->0.144` / `0.109->0.108` / `0.138->0.136` | `-1.88%` / `-1.07%` / `-1.33%` |
| `X-Atlas HCT116 -> HEK293T` | `PCA-HVG` | 10,524 | **`3,253 -> 0`** | 0.0% | `0.1139 -> 0.0986` | `-13.43%` `[-31.13%, -7.61%]` |
| `X-Atlas HCT116 -> HEK293T` | `scGPT` | 10,524 | **`1,572 -> 0`** | 0.0% | `0.1344 -> 0.1269` | `-5.54%` `[-13.41%, -3.03%]` |
| `X-Atlas HCT116 -> HEK293T` | `SE-600M` | 10,524 | **`2,702 -> 0`** | 0.0% | `0.1351 -> 0.1298` | `-3.88%` `[-12.78%, -1.11%]` |
| `X-Atlas HEK293T -> HCT116` | `PCA-HVG` | 11,729 | **`1,732 -> 0`** | 0.0% | `0.0094 -> 0.0080` | `-14.47%` `[-21.04%, -3.00%]` |
| `X-Atlas HEK293T -> HCT116` | `scGPT` | 11,729 | **`150 -> 0`** | 0.0% | `0.0122 -> 0.0101` | `-17.16%` `[-25.99%, -13.39%]` |
| `X-Atlas HEK293T -> HCT116` | `SE-600M` | 11,729 | **`669 -> 0`** | 0.0% | `0.0126 -> 0.0108` | `-14.23%` `[-18.40%, -7.19%]` |
| `Arc VCC H1 -> H1_VAL` | `PCA-HVG` / `scGPT` | 1,848 | `0 -> 0` (NA) | 0.0% | `0.0043->0.0039` / `0.0049->0.0049` | `-10.14%` / `-0.94%` |
| `Arc VCC H1 -> H1_VAL` | `SE-600M` | 1,848 | **`333 -> 0`** | 0.0% | `0.0071 -> 0.0070` | `-0.84%` `[-7.79%, -0.03%]` |

### 3.4 Theorem 1C univariate OOF WCRC phase transition and `mean` vs. `pooled` FDP

Figure 2b–c summarizes the strict 4-way conformal risk-control evaluation at $\alpha = 0.10$ (`d_cos > 0.5` relative to `fit`):

- **High-SNR regime (`Replogle K562 -> RPE1`, `465` far targets):** Uncalibrated `A3` Top-$K$ ($K=250$) incurs `43.87%–45.47%` pooled FDP. `Full WellSafe-Cell` with `tune`-fitted univariate OOF weights (`ESS = 422.0–469.5`, live clipping on `PCA-HVG` test weights at `max_weight = 5.0`) achieves mean FDP `0.0871` (`PCA-HVG`), `0.0741` (`scGPT`), and `0.0667` (`SE-600M`), pooled FDP `0.0966` (`390/4,039`), `0.1358` (`514/3,786`), and `0.1074` (`437/4,068`), and abstention `31.40%` (`146/465`), `49.03%`, and `47.53%`.
- **Low-SNR and sparse-DEG regimes (`Replogle R->K`, `X-Atlas`, `Arc VCC`):** Without `cal`-fold hyperparameter peeking, `tune`-selected `WCRC` (`ESS = 373.3–632.0` on Replogle/X-Atlas; `21.4–23.9` on `Arc` with `n_cal = 31`) abstains on `81.43%–100.0%` of far targets. On `X-Atlas`, `mean_per_perturbation_fdp` reaches `0.0799–0.1843` (`scGPT K->H` `0.1843 > 0.12`, eliminating V3.5's vacuous `mean_fdp` gate pass) while `pooled_fdp` spikes to `0.8810–0.9915` (`5,749/5,798` false on `X-Atlas K->H scGPT`), reflecting non-zero $d_{\mathrm{TV}}(P_{\mathrm{test}}, Q_{\mathrm{test}})$ and extreme DEG sparsity. Note that unweighted `A4` (`LTT`) and `A5` (`gCRC`) produce identical thresholds on these smooth empirical calibration curves despite Proposition S4's adversarial finite-sample counterexample.

| Panel ($n_{\mathrm{far}}$) | Backbone | `A3` Top-$K$ FDP ($K$) | `A4/A5` Mean / Pool / Abs. | `Full WCRC` Mean FDP | `Full WCRC` Pooled FDP (`FP/Sel`) | `Full WCRC` Abs. (`ESS`) |
|---|---|---:|---:|---:|---:|---:|
| `Replogle K->R` (`465`) | `PCA-HVG` | 0.4387 (`250`) | 0.0839 / 0.0833 / 0.2946 | 0.0871 | **0.0966** (`390/4,039`) | **0.3140** (`422.0`) |
| `Replogle K->R` (`465`) | `scGPT` | 0.4547 (`250`) | 0.0648 / 0.1136 / 0.4624 | 0.0741 | 0.1358 (`514/3,786`) | **0.4903** (`454.5`) |
| `Replogle K->R` (`465`) | `SE-600M` | 0.4502 (`250`) | 0.0557 / 0.0909 / 0.4796 | 0.0667 | **0.1074** (`437/4,068`) | **0.4753** (`469.5`) |
| `Replogle R->K` (`295`) | `PCA-HVG` / `scGPT` / `SE` | 0.873–0.894 (`25`) | 0.0000 / 0.0000 / 1.0000 | 0.062–0.102 | 0.451–0.630 | 0.824–0.908 (`373–385`) |
| `X-Atlas H->K` (`548`) | `PCA-HVG` / `scGPT` / `SE` | 0.985–0.986 (`250`) | 0.002–0.012 / 0.60–1.00 / 0.98–1.00 | 0.080–0.150 | 0.925–0.947 | 0.841–0.916 (`594–632`) |
| `X-Atlas K->H` (`463`) | `PCA-HVG` / `scGPT` / `SE` | 0.997–0.998 (`50`) | 0.000–0.002 / 0.00–1.00 / 0.998–1.00 | 0.093–0.184 | 0.881–0.992 | 0.814–0.905 (`505–534`) |
| `Arc VCC H1` (`33`) | `PCA-HVG` / `scGPT` | 0.687–0.689 (`2000`) | 0.0000 / 0.0000 / 1.0000 | 0.0000 | 0.0000 (`0/0`) | 1.0000 (`22.7–23.9`) |
| `Arc VCC H1` (`33`) | `SE-600M` | 0.6757 (`2000`) | 0.0000 / 0.0000 / 1.0000 | 0.0061 | 0.0556 (`1/18`) | 0.9394 (`21.4`) |

![Figure 2. V3.6 diagnostic outcomes and univariate OOF WCRC phase transition. Panel a shows A3 vs A1 upregulated high-basal slope gain with 95% cluster-bootstrap CIs (-17.2% to +10.4% vs +25.0% gate). Panel b plots abstention rate against pooled FDP across A3 Top-K, A4 LTT, and Full univariate OOF WCRC (alpha = 0.10). Panel c contrasts mean FDP vs pooled FDP with 95% cluster CIs.](../outputs/figures/fig2_wellsafe_v3_6_ablation_and_phase_transition.svg)

### 3.5 Official `cell-eval2` on `Arc VCC 2025 H1` (`44/44` targets) with `Mean-Delta` & Bootstrap CIs

Figure 3 and Table 4 (`table4_arc_vcc_cell_eval2.csv`) report official `cell-eval2` (`v0.22.0`) scores across all `44` `ARC_H1_VAL` targets with `B = 1,000` target-level Bootstrap 95% CIs:

- **`Mean-Delta` accounts for 95.9% of `SE-600M` (`SE+ST`) Jaccard:** Constant $\mu_{y,\mathrm{fit}}$ attains `de_wilcoxon_sig_jaccard = 0.1388 [0.1121, 0.1660]`, Top-50 overlap `0.0818`, and direction precision `0.5947`. `PCA-HVG B0` ties `Mean-Delta` (`0.1388`), `scGPT B0` reaches `0.1396 [0.1127, 0.1667]` (`+0.61%` over `Mean-Delta`), and `SE-600M B0` reaches `0.1448 [0.1145, 0.1746]` (`+4.31%` over `Mean-Delta`; paired `B0 - Mean_Delta` CI `[+0.0005, +0.0122]`).
- **`A1` leaves `cell-eval2` Jaccard unchanged; conformal certification abstains `93.9%–100%`:** `A1` vs. `B0` paired Jaccard delta is `[+0.000007, +0.000101]` (`SE-600M`). With `n_cal = 31`, enforcing $\alpha = 0.10$ yields `0.0000–0.0001` Jaccard (`Full_WellSafe_Cell` `SE-600M` activates on 2/33 far targets with `1/18` false calls, Jaccard `0.0001 [0.0, 0.0004]`).

| Backbone | Row | Jaccard (95% CI) | Rel. vs `Mean-Delta` | Sig. MCC | Top-50 ov. | LFC NMAE | Dir. prec. |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | **`Mean-Delta`** ($\mu_{y,\mathrm{fit}}$) | **0.1388** `[0.1121, 0.1660]` | 0.00% | 0.1428 | 0.0818 | 0.9611 | 0.5947 |
| `PCA-HVG` | `B0` / `A1` / `A2` | 0.1388 `[0.1121, 0.1660]` | -0.00% | 0.1428 | 0.0818 | 0.9611–0.9612 | 0.5947 |
| `PCA-HVG` | `A3` | 0.1389 `[0.1121, 0.1660]` | +0.11% | 0.1431 | 0.0827 | 0.9609 | 0.5949 |
| `PCA-HVG` | `A4` / `A5` / `Full` | 0.0000 `[0.0, 0.0]` | -100.00% | -1.0000 | 0.0000 | 0.9609 | 0.0000 |
| `scGPT` | `B0` / `A1` / `A2` / `A3` | 0.1396 `[0.1127, 0.1667]` | +0.61% | 0.1446 | 0.0877 | 0.9579 | 0.5971 |
| `scGPT` | `A4` / `A5` / `Full` | 0.0000 / 0.0001 | -100% / -99.94% | -1.000 / -0.953 | 0.0000 | 0.9579 | 0.000 / 0.500 |
| `SE-600M` | **`B0` (`SE+ST`)** | **0.1448** `[0.1145, 0.1746]` | **+4.31%** | **0.1529** | 0.0955 | **0.9442** | **0.6142** |
| `SE-600M` | `A1` / `A2` / `A3` | 0.1448 `[0.1146, 0.1747]` | +4.34% | 0.1530 | **0.0964** | 0.9442 | 0.6142 |
| `SE-600M` | `A4` / `A5` / `Full` | 0.0000 / 0.0001 | -100% / -99.89% | -1.000 / -0.952 | 0.0000 / 0.0009 | 0.9442 | 0.000 / 0.500 |

![Figure 3. Official Arc VCC 2025 H1 cell-eval2 benchmark (44/44 targets) including Mean-Delta and 95% Bootstrap CIs. Panel a shows that Mean-Delta (0.1388) already achieves 95.9% of SE-600M B0 Jaccard (0.1448). Panel b contrasts ranking accuracy against uncalibrated Top-2000 FDP and WCRC abstention.](../outputs/figures/fig3_wellsafe_v3_6_arc_cell_eval2.svg)

### 3.6 Gate 1 `PIVOT (19/24)` verdict and historical Gate 0 audit boundary

Automated verification against `gate_protocol_v3.5.json` (`table5_gate_verdict_and_historical_gate0.csv`) returns **`PIVOT` (`19/24` passed, `0 BLOCKED`)**: all `17` provenance/hash/container/Slurm preconditions, `a1_naive_floor_clip_must_be_explicit_baseline`, and silent-gene physical support elimination (`1.0 >= 0.80`) pass, while five criteria fail: `upregulated_deg_residual_slope_gain_over_a1_min_relative` (`-0.1716 < 0.25`), `far_perturbation_empirical_fdp_max_at_alpha_0_10` (`0.1843 > 0.12`, exposed once `cal` reuse was removed), `pooled_fdp_max` (`0.9915 > 0.12`), `abstention_rate_max` (`1.0 > 0.85`), and `cell_eval2_jaccard_relative_gain_over_se_st_min` (`-0.9990 < 0.35`). Historical `gate_0_v3_4` (`Tahoe-100M` 97 co-cultured drugs for Theorem 1A and 36 semi-synthetic `Batch72` panels, `GO 6/6`) remains strictly segregated in Supplement Section S4.

## 4. Discussion and Scope Limitations

V3.6 resolves all mathematical-proof and statistical-hygiene defects identified in formal verification and peer audit while clarifying what is needed to advance beyond frozen linear readouts: (1) zero-parameter $\mathcal{P}_{\ge -b_{\mathrm{tgt}}}$ should be standard to enforce non-negative expression support, without overclaiming DEG precision gains when ridge shrinkage already prevents negative calls `< -0.05`; (2) `Mean-Delta` + cluster-bootstrap CIs reveal that frozen-embedding ridge adapters on small or low-SNR panels mostly recover the shared perturbation mean; and (3) valid univariate OOF weighted CRC provides an honest precision–coverage wall when shift or DEG sparsity prevents $\alpha=0.10$ certification.

### Scope limitations
1. **Recorded disposition (`PIVOT 19/24`).** Five confirmatory criteria fail honestly under strict 4-way evaluation.
2. **Frozen linear readouts vs. fine-tuned generative decoders.** Stage 1 repairs frozen `scGPT`/`SE-600M` baselines (`0 GPUh`); advancing to *Nature Methods Analysis* / *NMI* requires Stage 2 evaluation across 6–8 end-to-end fine-tuned community models (`State ST`, `GEARS`, `CPA`, `scGPT-FT`, and nonlinear RBF/`MLP` residual heads).
3. **Dataset-dependent DEG definitions and small `Arc` calibration size (`n_cal = 31`).** `Replogle` uses an amplitude proxy whereas `X-Atlas` and `Arc` use `FDR < 0.05`.

## Data and Code Availability
Inputs and checkpoints are SHA256-pinned in `data_manifests/wellsafe_v35_split_manifest.json`, `configs/model_identity_v3_5.json`, and `containers/model-locks/`. V3.6 code (`projects/regulon_rank_cp/src/wellsafe_v36_pipeline.py`, `operators.py`, `gate0_stats.py`, `scripts/render_wellsafe_v3_6_tables_and_figures.py`), CSVs (`manuscripts/v3_6_wellsafe_tables/*.csv`), and vector figures (`outputs/figures/fig*_wellsafe_v3_6.{pdf,svg}`) reside on branch `paper1/wellsafe-v36`.

## References
1. Replogle, J. M. *et al.* Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* **185**, 2559–2575 (2022). DOI: `10.1016/j.cell.2022.05.013`.
2. Huang, A. *et al.* X-Atlas/Orion: Genome-wide Perturb-seq Datasets via a Scalable Fix-Cryopreserve Platform for Training Dose-Dependent Biological Foundation Models. *bioRxiv* `10.1101/2025.06.11.659105` (2025).
3. Roohani, Y. *et al.* Virtual Cell Challenge: Toward a Turing test for the virtual cell. *Cell* (2025). DOI: `10.1016/j.cell.2025.06.008`.
4. Zhang, J. M. *et al.* Tahoe-100M: A Giga-Scale Single-Cell Perturbation Atlas for Context-Dependent Gene Function and Cellular Modeling. *bioRxiv* `10.1101/2025.02.20.639398` (2025).
5. Cui, H. *et al.* scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* (2024). DOI: `10.1038/s41592-024-02201-0`.
6. Adduri, A. K. *et al.* Predicting cellular responses to perturbation across diverse contexts with State. *bioRxiv* `10.1101/2025.06.26.661135` (2025).
7. Ahlmann-Eltze, C., Huber, W. K. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nature Methods* (2025). DOI: `10.1038/s41592-025-02772-6`.
8. Huang, X. Cell lines that share a well are not independent observations in the Tahoe-100M drug screen. *arXiv:2611.01604* (2026).
9. Zhang, Z., Huang, Y., Feng, F. & Liu, J. A low-rank decoder bottleneck bounds reliability in foundation-model perturbation prediction. *arXiv:2611.05849* (2026).
10. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. & Schuster, T. Conformal Risk Control. `arXiv:2208.02814` (2022/2024).
11. Prinster, D., Fannjiang, C., Park, J. W., Cho, K. & Liu, A. Conformal Policy Control. *ICML* (2026), `arXiv:2603.02196`.
12. Angelopoulos, A. N. Conformal Risk Control for Non-Monotonic Losses. `arXiv:2602.20151` (2026).
13. Tibshirani, R. J., Barber, R. F., Candès, E. J. & Ramdas, A. Conformal Prediction Under Covariate Shift. *NeurIPS* (2019), `arXiv:1904.06019`.
14. Guan, L. Localized conformal prediction: A generalized inference framework for conformal prediction. *Biometrika* **110**, 33–50 (2023).
15. Song, Z., Jin, Y. & Candès, E. J. Everywhere Valid Bounds on False Discovery Proportions in Conformal Inference. `arXiv:2605.20726` (2026).
16. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. & Lei, L. Learn then test: Calibrating predictive algorithms to achieve risk control. *The Annals of Applied Statistics* (2025). DOI: `10.1214/24-aoas1998`.
