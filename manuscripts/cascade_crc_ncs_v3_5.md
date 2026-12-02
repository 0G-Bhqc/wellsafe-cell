# Multiplicative Staged Scoring and Budget-Constrained Pareto Allocation for Protein Design Funnels

- **Author:** Jihui Guo, School of Computer Science, Nanjing University of Information Science & Technology
- **Version:** V3.5 working manuscript, 2 December 2026
- **Target venue:** *Nature Computational Science* (manuscript-development target only)
- **Evidence status:** Retrospective, offline, descriptive public-table analysis. The recorded V3.5 Cascade protocol disposition remains **HOLD 16/22**. Neither the narrowed scope nor this rewrite constitutes GO, independent validation, or submission clearance.
- **Companion materials:** [LaTeX source](cascade_crc_ncs_v3_5.tex), [compiled PDF](cascade_crc_ncs_v3_5.pdf), [discriminative-only supplement](supplementary_cascade_v3_5.md) ([PDF](supplementary_cascade_v3_5.pdf)), and [numerical table views](v3_5_tables/).
- **Historical record:** [V3.4 manuscript](cascade_crc_ncs_v3_4.md) and its frozen PDF remain available for audit; their certification and surrogate-alignment contributions are not current claims.

## Abstract

Computational protein-design funnels combine serial experimental outcomes with a fixed screening budget, yet common scoring and allocation choices can obscure both the stage structure and the composition of the selected pool. We study two discriminative problems using 16,223 experimentally labeled candidates from three public datasets. Track 2a expresses staged survival as a sum of conditional log-survival terms. Within a stage-separable additive class, a Cauchy–Pexider argument establishes its order-equivalence uniqueness without assuming differentiability; complete first-failure outcomes also identify the vector of stage hazards, unlike a terminal binary label alone. Track 2b-Budget separates within-cluster ranking from cluster quotas and provides an exact ceiling on composition-proxy retention for any fixed quota vector. A continuous quantile-allocation result motivates, but does not establish the optimality of, a discrete reserve-and-fill heuristic.

In cross-fitted, pooled analyses, Bits to Binders precision at a fixed approximately 15% budget was 0.0751 for the staged score versus 0.0473 for same-feature additive logistic regression, with pooled out-of-fold AUC 0.6083 versus 0.5150; Garcia showed no corresponding precision difference. Equal quotas yielded descriptive precision point estimates of 0.5930 versus 0.5233 for additive logistic regression on Garcia and 0.2964 versus 0.2073 on Overath, but the cluster-resampled precision-contrast intervals included zero and composition retention often declined. At the historical Garcia operating point $\phi_{\min}=0.20$, the discrete allocator retained 5/23 beta-composition proxies rather than 2/23 under equal quotas, while precision decreased from 0.5930 to 0.5465. These findings characterize retrospective discrimination and allocation trade-offs, not prospective utility. Cross-cluster risk control remains unvalidated: all evaluated leave-cluster-out risk-calibration analyses abstained, so their false-discovery quantities are undefined rather than zero.

## 1. Introduction

A protein-design campaign does not usually observe a single, context-free measure of quality. Candidates may need to be recovered, remain soluble, adopt an intended fold, and bind a target. A terminal label compresses this chain into success or failure, whereas a first-failure record retains which conditional step ended the observation. These are different statistical observations, not merely different score transformations.

A second choice occurs after scoring: how should a finite budget be distributed across studies, targets, or design teams? A global ranking can concentrate candidates where raw scores are largest. An equal-rate quota can alter that concentration, but it also constrains how many members of a composition-defined stratum can be retained. Fixed-budget allocation therefore has a precision–composition trade-off even before any question of statistical risk certification arises.

This manuscript deliberately separates those two questions from risk control and generative modeling. It makes two contributions:

1. **Track 2a: staged discriminative scoring.** We derive the serial log-cascade from the probability chain rule, give its first-failure likelihood, distinguish hazard identification from regression-design identifiability, and state a uniqueness result restricted to stage-separable additive aggregators. We compare it with a same-feature additive logistic baseline using cluster-held-out predictions.
2. **Track 2b-Budget: allocation and composition.** We state the population quantile-allocation conditions, an exact finite-integer quota ceiling, and the implemented discrete proxy-retention heuristic. We report both favorable and unfavorable selection outcomes, along with model-conditional uncertainty and influence diagnostics.

The paper does **not** claim cross-cluster finite-sample FDR control, an effective zero-false-certificate rate, generative-model alignment, new wet-lab findings, or structural-diversity recovery. A previous certification branch is represented only by its negative diagnostic in Section 4. The historical V3.4 documents remain unchanged as audit records.

## 2. Methods

### 2.1 Public datasets and observed outcomes

All analyses use logged public tables and precomputed static features; no new assay, sequence synthesis, or structure prediction was performed for this manuscript.

- **Garcia et al. [1].** From 614 curated monomer designs, 44 deposited PDB structures were excluded, leaving 570 PDB-unseen designs from 11 studies, with 225 terminal positives. The four recorded stages are expressed $\to$ soluble $\to$ monomeric $\to$ circular dichroism, following the ingestion implementation. Five oriented features are AF2 pLDDT with 25 recycles ($+$), MPNN score ($-$), AF2 PAE ($-$), ESMFold pLDDT ($+$), and AF3 pLDDT ($+$). Only contiguous, unambiguous first-failure records enter the staged likelihood; ambiguous or missing stage records are not imputed as observed failures. Terminal-label baselines remain evaluable on the analysis table.
- **Overath et al. [2].** The labeled analysis set contains 3,669 miniprotein candidates, 394 positives, and 15 target clusters. Its binary binder label is encoded as a one-stage outcome. Features are AF2 binder pLDDT ($+$), AF2 interaction PAE ($-$), and Boltz-1 ipTM ($+$). Consequently, the one-stage cascade and additive logistic model are rank-equivalent for a shared linear logit. This table informs normalization/allocation only; it is not an independent test of multistage scoring or feature blocking.
- **Bits to Binders [3].** The analysis set contains 11,984 competitor designs, 704 positives, and 28 teams for CD20. The two stages are recovery followed by enrichment; depletion is a failure to enrich. Six features are Boltz LIS, pDockQ, ipSAE, ESM2 binder log-likelihood, Boltz binder pLDDT, and the tabulated SolubleMPNN score, all oriented so larger is favorable. Using an existing feature column is not a new SolubleMPNN execution.

A historical overlap audit of the external MGnify/RFdiffusion table [4] found substantial sequence overlap with these benchmarks. Those external stability values are excluded from the reported analyses and are not treated as independent confirmation. Hash pins establish input identity, not biological independence or algorithmic correctness.

### 2.2 Track 2a: conditional survival and first-failure likelihood

Let $\Omega=E_0\supseteq E_1\supseteq\cdots\supseteq E_M$ be nested survival events and define $s_m(v)=P(E_m\mid E_{m-1},v)$ for stage logits $v=(v_1,\ldots,v_M)$. The exact chain identity
$$
P(E_M\mid v)=\prod_{m=1}^{M}s_m(v)
$$
requires no conditional-independence assumption across stages. It becomes a parametric model only after specifying $s_m(v)=\sigma(v_m)$ and, in the fitted implementation, $v_{im}=\beta_m^\top\tilde{x}_i$.

Let $K=k\le M$ denote first failure at stage $k$ and $K=M+1$ full survival. Then
$$
P(K=k\mid v)=\left(\prod_{m<k}s_m(v)\right)(1-s_k(v)),\qquad
P(K=M+1\mid v)=\prod_{m=1}^{M}s_m(v).
$$
The corresponding complete-outcome log-likelihood is
$$
\ell_i=\sum_{m<K_i\wedge(M+1)}\log s_m(v_i)
+\mathbf 1\{K_i\le M\}\log(1-s_{K_i}(v_i)).
$$
The implementation maximizes its ridge-penalized negative mean using L-BFGS-B. Penalized numerical optimization does not by itself establish existence of an unpenalized finite-sample MLE, correct model specification, or unbiasedness under non-ignorable missing stage information.

The score is
$$
S_{\mathrm{cas}}(v)=\sum_{m=1}^{M}\log\sigma(v_m).
$$
For fixed $v_j$, $\sup_{v_{-j}}S_{\mathrm{cas}}(v)=\log\sigma(v_j)$, while the global supremum is zero. Thus a low conditional survival at one stage limits the attainable log-survival score even when other stages improve. This mathematical property is not, on its own, empirical proof of improved selection.

### 2.3 Uniqueness and information: restricted statements

**Theorem 1 (stage-separable order equivalence).** Let $M\ge2$ and let $g_1,\ldots,g_M:\mathbb R\to\mathbb R$ be arbitrary functions. The additive functional $S(v)=\sum_m g_m(v_m)$ is globally order-equivalent to $P(v)=\prod_m\sigma(v_m)$ on $\mathbb R^M$, meaning $S(v)\ge S(v')\iff P(v)\ge P(v')$, if and only if there are unique $c>0$ and $b_m\in\mathbb R$ such that $g_m(z)=c\log\sigma(z)+b_m$.

The qualifier “stage-separable additive” is essential: any strictly increasing transformation of $P$ is order-equivalent without belonging to that class. The result also does not establish that logistic conditional-survival models fit a particular assay. The derivative-free proof, including why $M\ge2$ is necessary, is given in Supplementary Section S2.

**Proposition 1 (stage information versus regression design).** Let $h_m=1-s_m\in(0,1)$ and $\theta=\prod_m(1-h_m)$. A terminal Bernoulli outcome has Fisher information
$$
I_{\mathrm{Bern}}(h)=\frac{\nabla_h\theta\,\nabla_h\theta^\top}{\theta(1-\theta)},
$$
which has rank one. In contrast, the complete first-failure outcome has
$$
I_{\mathrm{staged}}(h)=\sum_{k=1}^{M+1}\frac{\nabla_hP_k\,\nabla_hP_k^\top}{P_k}
=\operatorname{diag}_{1\le m\le M}\left(\frac{A_{m-1}}{h_m(1-h_m)}\right),
$$
where $A_{m-1}=\prod_{\ell<m}(1-h_\ell)$ and $A_0=1$. It is positive definite at every interior hazard vector. The same rank statement holds in per-candidate logit coordinates by smooth reparameterization.

This is an $M$-dimensional hazard statement, not a claim that the regression has only $M$ parameters. With $v_{im}=\beta_m^\top\tilde{x}_i$, the coefficient information is block diagonal with blocks
$$
I_m(\beta)=\sum_i A_{i,m-1}s_{im}(1-s_{im})\tilde{x}_i\tilde{x}_i^\top.
$$
Positive-definite coefficient information additionally requires each stage's weighted design matrix to have full column rank.

### 2.4 Track 2b-Budget: population allocation and a discrete ceiling

Consider strata $\tau$ with weights $\pi_\tau>0$, $\sum_\tau\pi_\tau=1$, score distributions having continuous densities strictly positive on a connected support interval (e.g., $\mathbb R$) so that each survival function $\bar F_\tau$ is a continuous strictly decreasing bijection onto $(0,1)$, and continuous strictly increasing posterior functions $p_\tau(s)$ with endpoint limits zero and one. At a common raw-score threshold $t$, the global quota is $q_\tau^{\mathrm{glob}}=\bar F_\tau(t)$ and $\sum_\tau\pi_\tau q_\tau^{\mathrm{glob}}=\phi\in(0,1)$. Define $\psi_\tau(q)=p_\tau(\bar F_\tau^{-1}(q))$ with its continuous endpoint extension ($\psi_\tau(0)=1$, $\psi_\tau(1)=0$). Under connected positive-density support and strictly increasing $p_\tau$, $\psi_\tau$ is automatically continuous and strictly decreasing on $(0,1)$ because $\bar F_\tau^{-1}$ is continuous and strictly decreasing (connected positive-density support rules out atoms, zero-density plateaus, and inverse-quantile jumps). Let
$$
H(q)=\sum_\tau\pi_\tau\int_0^{q_\tau}\psi_\tau(u)\,du,
\qquad q\in\mathcal Q_\phi=\{q\in[0,1]^T:\sum_\tau\pi_\tau q_\tau=\phi\}.
$$
At fixed $\phi$, precision is $H(q)/\phi$. The inverse is taken as the appropriate quantile boundary, with the continuous endpoint extension of $\psi$; “density-free” below means only that the proof does not divide by a boundary density, not that distributions need no regularity.

**Proposition 2 (quantile dominance).** Under these assumptions, there exists $q\in\mathcal Q_\phi$ with $H(q)>H(q^{\mathrm{glob}})$ if and only if
$$
\max_{\tau:q_\tau^{\mathrm{glob}}<1}\psi_\tau(q_\tau^{\mathrm{glob}})
\le
\min_{\tau:q_\tau^{\mathrm{glob}}>0}\psi_\tau(q_\tau^{\mathrm{glob}})
$$
fails. If the inequality holds, the global-threshold allocation is uniquely optimal within $\mathcal Q_\phi$. When all groups share the same raw-scale posterior $p_\tau=p_0$ and $q^{\mathrm{quant}}=(\phi,\ldots,\phi)\ne q^{\mathrm{glob}}$, equal quantiles strictly reduce $H$. The result is an existence theorem for a better feasible quota vector, not a guarantee that every group-adaptive or equal-quantile rule helps.

For a finite candidate pool, let $n_{\mathcal T}>0$ be the size of a composition stratum $\mathcal T$, with $n_{\mathcal T,g}$ members in cluster $g$. Fix integer quotas $0\le q_g\le n_g$. Any selection obeying those quotas satisfies
$$
R_{\mathcal T}\le R_{\max}(\mathcal T;q)=\frac{1}{n_{\mathcal T}}\sum_g\min(q_g,n_{\mathcal T,g}),
$$
and the bound is attainable by placing stratum members first within each cluster. If $R_{A1}>0$ and $\gamma\ge0$, $R_{\max}<(1+\gamma)R_{A1}$ makes that relative improvement impossible within the fixed quota family. It does not rule out changing quotas, explicitly reserving strata, or using a different budget.

**Proposition 3 (ideal continuous allocation, separate from the implementation).** For floors $0\le a_\tau<1$ satisfying $\sum_\tau\pi_\tau a_\tau<\phi<1$, maximize $H(q)$ subject to $q\in\mathcal Q_\phi$ and $q_\tau\ge a_\tau$. If each $\psi_\tau$ is continuous and strictly decreasing with $\psi_\tau(0)=1$ and $\psi_\tau(1)=0$, there is a unique optimum $q^*$ with $0<q_\tau^*<1$ and multipliers $\lambda^*\in(0,1)$ and $\nu_\tau^*\ge0$ such that
$$
\psi_\tau(q_\tau^*)=\lambda^*-\nu_\tau^*,\qquad
\nu_\tau^*(q_\tau^*-a_\tau)=0.
$$
“Interior” here permits $q_\tau^*=a_\tau$. Under the additional common-calibration assumption $p_\tau(s)=\Phi(s)$ for a strictly increasing calibration bijection $\Phi$ with endpoints zero and one, the raw thresholds satisfy $t_\tau^*=\tau_0-\mu_\tau^*$, where $\tau_0=\Phi^{-1}(\lambda^*)$ and $\mu_\tau^*=\Phi^{-1}(\lambda^*)-\Phi^{-1}(\lambda^*-\nu_\tau^*)$. This common-shift expression does not apply to generally miscalibrated scores. The proposition concerns an ideal continuous population program, not finite-sample risk, general Pareto completeness, or the exact behavior of the code below.

### 2.5 Cluster-held-out prediction and fixed-budget selection

For each study, target, or team $g$, models are trained without that cluster. Median imputation, orientation, centering, and scaling are fitted on training rows only. The same preprocessed features enter the ridge additive logistic baseline B1 (terminal binary label) and staged cascade A1 (first-failure label). Folds with insufficient training rows or a single staged outcome are excluded rather than replaced by an all-row fallback; the retained analysis tables report no excluded clusters.

Scores from all held-out clusters are pooled once. The budget is $k=\operatorname{round}(0.15N)$, giving 86/570, 550/3,669, and 1,798/11,984 selections. Precision is the fraction of those $k$ rows with terminal success, and is therefore a pooled fixed-budget estimand, not a mean of independent fold-specific precisions. A1 selects the global top $k$ with stable sorting. A2 retains A1 scores within each cluster but applies integer largest-remainder quotas: start with $q_g=\lfloor0.15n_g\rfloor$, then distribute the remaining slots by descending fractional remainder until the total is $k$.

A3 is a diagnostic global Platt recalibration. To prevent a specific second-order leakage path, double cross-fitting generates each calibration cluster $g'$ using a model excluding both the evaluated cluster $g$ and $g'$, then fits Platt scaling on those calibration pairs before applying it to $g$'s held-out scores. This does not remove retrospective selection bias, prove transportability, or make a single-row deployment rule. A4-block is an exploratory, post-hoc stage-feature partition; it is not treated as an independent contribution. Within-cluster percentile ranks use all scored candidates in a new batch and are batch-transductive.

### 2.6 Composition proxies and the implemented reserve-and-fill allocator

The composition flags are deterministic Chou–Fasman summaries of the candidate sequence, not DSSP annotations or measured three-dimensional topology. A beta proxy requires mean beta propensity to exceed mean alpha propensity by 0.05 and to be at least 1.0; a non-helical proxy requires mean alpha propensity below 1.0. Overath uses the binder chain A, not the target chain. Proxy retention is $|\widehat{\mathcal S}\cap\mathcal T|/|\mathcal T|$ over all proxy candidates, not positive-only recall.

The evaluated Garcia allocator takes $\phi_{\min}\in\{0,0.05,0.10,0.15,0.20,0.25\}$ and fixed total budget $k=86$. It first selects $\min(k,\lceil\phi_{\min}n_\beta\rceil)$ beta-proxy candidates with largest double-cross-fitted Platt probabilities. It then attempts to reach $\lceil\phi_{\min}n_{\mathrm{nh}}\rceil$ non-helical selections, subject to the remaining budget. Remaining slots are ranked by $0.75U_i+0.25\hat p_{\mathrm{cf},i}$. Here $U$ is produced by a double argsort within cluster, which can distinguish originally tied scores; the separate percentile diagnostic uses average mid-ranks. For A1 and A2 global and equal-quota selection, `selection.py` uses stable sorting (`kind="stable"`), whereas the Garcia reserve-and-fill implementation (`run_gate1_v34.py`) calls NumPy's default `np.argsort` (quicksort, not guaranteed stable) for both $U$ and slot selection, so boundary ties remain implementation- and order-dependent.

This is a discrete heuristic trade-off curve, not a numerical solution of Proposition 3: it does not compute the multipliers or prove global Pareto optimality, and beta reservations can limit the non-helical target. The 20% operating point and 0.75/0.25 mixture were fixed in the historical V3.4 protocol and reused unchanged in the V3.5 descriptive rerun. They were not freshly preregistered or independently selected in this rewrite. We therefore call the operating point **historical/post-hoc**, not an estimated optimum. No threshold rescue, new split, or new parameter scan was performed for V3.5.

### 2.7 Uncertainty, sensitivity, and null diagnostics

Two saved historical V3.4 resampling products are reported as secondary, model-conditional diagnostics:

1. **Cluster resampling (1,000 draws).** Whole clusters are sampled with replacement from fixed out-of-fold scores, and top-$k$ or equal-quota selection is recomputed on each sampled cluster multiset. Models are not refitted. Repeated copies retain the original cluster identifier, so percentile/quota calculations merge those copies instead of treating them as new independent clusters; this implementation is not an ideal standard cluster bootstrap. The 2.5% and 97.5% percentiles describe this particular conditional resampling distribution, not full training, rule-selection, or new-cluster uncertainty. A separate fixed-mask variant is not substituted for the rule-recomputed version. To address both model refitting and copy merging directly, a standalone 200-draw refitted standard cluster bootstrap (`scripts/run_cascade_refitted_cluster_bootstrap.py`, Supplementary Table S4) assigns distinct synthetic cluster IDs `0..G-1` to drawn copies and refits out-of-original-cluster preprocessing, B1, and A1 models in every draw.
2. **Garcia Pareto resampling (500 draws).** Rows are resampled with replacement within each observed study at its original size while fitted out-of-fold and Platt scores remain fixed. Allocation is recomputed. The resulting intervals are not cluster-bootstrap intervals, independent-study intervals, paired superiority intervals, or population recall guarantees.

The drop-one-cluster analysis holds scores fixed, removes each cluster in turn, recomputes the 15% budget and each arm's selection, and records the precision difference. These overlapping subsets are influence diagnostics, not newly trained or independent validation folds. The group-shuffle diagnostic permutes cluster labels used by the percentile map while holding scores fixed. Its script field `p_value=0` means zero observed exceedances among 200 draws, not an exactly zero probability. We report 0/200 exceedances; a stated plus-one Monte Carlo convention gives $1/201=0.00498$ for that narrow randomization null. The reported null interval is a percentile range of permuted statistics, not an effect-confidence interval.

For completeness, the saved MDE80 field is a rough normal-approximation scale derived from bootstrap interval width, not a prospective power calculation or an equivalence bound. All analyses are retrospective, and multiple rows and operating points have no confirmatory multiplicity control. Feature-block enumeration includes all 60 admissible Garcia assignments and all 15 Bits to Binders assignments under their prescribed block sizes; it is a post-hoc reference distribution containing the observed assignment, not evidence that every partition is biologically plausible.

### 2.8 Evidence provenance and computational boundary

The V3.5 CPU entry point directly recomputes Garcia's B1/A1/A2 and Pareto rows. Overath selection values and the LTT diagnostic are read from hash-pinned upstream JSON results; the V3.5 run computes the Overath relative contrast from those values. Bits to Binders discrimination rows, all bootstrap intervals, feature-block enumeration, and influence results are retained historical auxiliary outputs rather than newly executed V3.5 experiments. Raw-table hashes are pinned for all three public datasets, but that does not imply that all original tables were rerun.

The recorded environment is local Python, `container_image=unrecorded_local_python`, with no container digest or Slurm job and zero GPU hours. V3.5 figure rendering reads these saved results and performs no fitting, gate rerun, threshold tuning, or model execution. The supplement extracts only discriminative mathematical material; it does not carry over certification or surrogate-alignment propositions.

## 3. Results

### 3.1 Benchmark scale and estimands

Table 1 summarizes the three analysis populations. Their different endpoint structures are central to interpretation: only Garcia and Bits to Binders have multistage first-failure labels, and they differ in prevalence and cluster count. Pooling out-of-fold scores prevents a cluster's labels from fitting its own base model, but a pooled metric is still a retrospective summary of these observed clusters.

| Dataset | Rows / positives | Clusters | Stages | Budget $k$ | Role |
|---|---:|---:|---:|---:|---|
| Garcia | 570 / 225 | 11 studies | 4 | 86 | Direct V3.5 rerun; staged discrimination and allocation |
| Overath | 3,669 / 394 | 15 targets | 1 | 550 | Hash-pinned upstream allocation result; rank-equivalent B1/A1 |
| Bits to Binders | 11,984 / 704 | 28 teams | 2 | 1,798 | Frozen upstream weak-signal discrimination and allocation |

### 3.2 Track 2a: a favorable weak-signal contrast, not uniform superiority

On Bits to Binders, A1 selected 135 positives among 1,798 candidates, compared with 85 for B1. Precision was therefore 0.0751 versus 0.0473, an absolute difference of 2.78 percentage points and a relative difference of 58.8%. Pooled out-of-fold AUC was 0.6083 versus 0.5150, and tie-aware average precision was 0.0736 versus 0.0577. In the saved fixed-score cluster-resampling output, the stored contrast is B1 minus A1, with mean $-0.02665$ and 95% conditional percentile interval $[-0.05021,-0.00550]$ (A1 minus B1 positive in 997 of 1,000 draws). However, under the standalone 200-draw refitted standard cluster bootstrap (Supplementary Table S4), A1 minus B1 has mean $+0.01618$ and 95% interval $[-0.00481,0.03824]$ (positive in 89.5% of draws), showing that including model-refitting uncertainty spans zero even on this weak-signal, composition-dominated benchmark.

Garcia did not show the same selection difference: both A1 and B1 selected 45 positives among 86 candidates (precision 0.5233). A1 had pooled AUC 0.6979 versus 0.6912 and tie-aware AP 0.5211 versus 0.5220. Thus the same-feature comparison does not support a general cascade advantage. Overath is structurally uninformative about this contrast because its one-stage models are rank-equivalent. The theoretical bottleneck property and uniqueness theorem therefore motivate the estimator but cannot substitute for its mixed empirical results.

### 3.3 Track 2b-Budget: precision changes accompanied by composition loss

Table 2 reports the main point estimates. A2 is an allocation change applied to A1 scores, not an independent improvement in the cascade itself.

| Dataset | Rule | Positive / selected | Precision | Tie-aware AP | Pooled OOF AUC | Beta-proxy retention | Non-helical retention |
|---|---|---:|---:|---:|---:|---:|---:|
| Garcia | B1 additive | 45/86 | 0.5233 | 0.5220 | 0.6912 | 5/23 = 0.2174 | 21/69 = 0.3043 |
| Garcia | A1 global | 45/86 | 0.5233 | 0.5211 | 0.6979 | 7/23 = 0.3043 | 22/69 = 0.3188 |
| Garcia | A2 equal quota | **51/86** | **0.5930** | 0.5211$^\dagger$ | 0.6979$^\dagger$ | 2/23 = 0.0870 | 8/69 = 0.1159 |
| Garcia | A3 double-CF Platt | 35/86 | 0.4070 | 0.4663 | 0.6593 | 12/23 = 0.5217 | 39/69 = 0.5652 |
| Overath | B1 / A1 global | 114/550 | 0.2073 | 0.1946 | 0.7368 | 0/26 | 0/15 |
| Overath | A2 equal target quota | **163/550** | **0.2964** | 0.1946$^\dagger$ | 0.7368$^\dagger$ | 1/26 = 0.0385 | 0/15 |
| Bits to Binders | B1 additive | 85/1,798 | 0.0473 | 0.0577 | 0.5150 | 493/1,645 = 0.2997 | 880/2,773 = 0.3173 |
| Bits to Binders | A1 global | 135/1,798 | 0.0751 | 0.0736 | 0.6083 | 502/1,645 = 0.3052 | 836/2,773 = 0.3015 |
| Bits to Binders | A2 equal team quota | **149/1,798** | **0.0829** | 0.0736$^\dagger$ | 0.6083$^\dagger$ | 222/1,645 = 0.1350 | 474/2,773 = 0.1709 |

$^\dagger$A2's AP and AUC columns retain the global A1 score and therefore describe within-candidate discrimination, not the changed allocation. The selection-equivalent percentile-score AP/AUC values are 0.5531/0.6937 for Garcia, 0.3319/0.7428 for Overath, and 0.0731/0.5703 for Bits to Binders. Jaccard equality with A2 is an observed identity on these three tables under the implemented rounding and tie handling, not a general theorem that mid-rank normalization always produces equal integer quotas.

On Garcia, A2 yielded six more positives than B1: precision increased by 6.98 percentage points, or 13.33% relative. Yet beta-proxy retention fell from A1's 7/23 to 2/23, and non-helical retention fell from 22/69 to 8/69. On Overath, A2 yielded 49 more positives than B1/A1: 0.2964 versus 0.2073, a relative difference of 42.98%. This result belongs solely to cluster normalization/allocation.

These point contrasts have substantial uncertainty. For A2 minus A1, the rule-recomputed 95% conditional cluster-resampling intervals were $[-0.1154,0.2084]$ for Garcia, $[-0.0542,0.2147]$ for Overath, and $[-0.0212,0.0424]$ for Bits to Binders. All include zero; the 200-draw refitted standard cluster bootstrap yielded consistent zero-spanning 95% intervals ($[-0.0657,0.3425]$, $[-0.0449,0.2335]$, and $[-0.0215,0.0642]$, respectively; Supplementary Table S4). The corresponding bootstrap-derived normal-approximation MDE80 scales were 0.2315, 0.1922, and 0.0454, respectively; they indicate limited precision, not equivalence or a null effect. In Garcia, removing the Dou_2018 study reversed the A2 minus A1 point contrast from $+0.0698$ to $-0.0380$. The small number of study clusters and this sign change preclude a robust-precision claim.

The Overath drop-one-target diagnostic did not change sign: the 15 fixed-score contrasts ranged from $+0.0504$ to $+0.1320$. This summarizes sensitivity to removing observed targets, not 15 independently refitted validations. It does not imply precision increased within every target. The separate saved within-target paired diagnostic among 13 targets with selections in both arms had mean difference $-0.0411$ and exact sign-flip $p=0.751$, a different estimand from pooled selection.

For the narrow group-shuffle diagnostic, no permuted statistic reached the observed statistic in 200 draws on any table. On Overath, the observed A4-block-percentile minus A1 precision difference was 0.0891, versus a permuted mean of 0.00048 and a 2.5–97.5% permuted range of $[-0.0091,0.0109]$. Across the other two tables, Garcia gave an observed difference of 0.0349 versus a permuted mean of $-0.0535$ (2.5–97.5% range $[-0.0933,-0.0116]$), whereas Bits to Binders gave a negative observed difference of $-0.0239$ (because A4-block-percentile underperformed A1) versus a permuted mean of $-0.0503$ (range $[-0.0523,-0.0484]$); thus 0/200 exceedances on Bits to Binders reflects only being less negative than random cluster permutation, not a positive gain over A1. This is evidence against that particular random-partition null; it neither identifies calibration shift as the causal mechanism nor tests A2 superiority over B1.

![Figure 1. Fixed-budget discrimination and Garcia proxy retention. Panel a displays saved pooled out-of-fold precision for B1, A1, A2, and the post-hoc A4-block percentile diagnostic. Panel b displays the six-point discrete Garcia reserve-and-fill proxy-retention curves (left axis) alongside precision at the 15% budget (right axis). Ribbons are historical 500-fold within-study row-resampling percentiles with models fixed, not paired superiority intervals or cross-cluster guarantees. Exact values are supplied in the accompanying CSV tables.](../outputs/figures/fig1_cascade_v3_5_discrimination_budget.svg)

### 3.4 The quota ceiling motivates, but does not validate, proxy retention

Three of the four evaluated composition-recovery comparisons could not attain an illustrative 25% improvement over A1 within their fixed 15% equal-quota families: Garcia non-helical ($R_{\max}=26/69=0.3768$ versus required $0.3986$), Bits to Binders beta proxy ($524/1,645=0.3185$ versus $0.3815$), and Bits to Binders non-helical ($702/2,773=0.2532$ versus $0.3768$). The fourth, Garcia beta proxy, remained feasible. These are direct applications of the finite quota identity to the observed counts, not universal impossibility results for other budgets or allocation rules.

The Garcia reserve-and-fill results expose a trade-off rather than a free improvement. At $\phi_{\min}=0.20$, beta-proxy retention increased from A2's 2/23 to 5/23, a relative increase of 150% but only three additional proxy candidates. Non-helical retention increased from 8/69 to 15/69. Precision was 47/86 = 0.5465, below A2's 51/86 = 0.5930 by 4.65 percentage points, and above B1/A1's 45/86 = 0.5233 by 2.33 points. At the other grid points, precision ranged from 0.5349 to 0.5814 as requested proxy retention increased; the complete six-point curve is in Supplementary Table S2 and the CSV table view.

At $\phi_{\min}=0.20$, the historical fixed-score 500-draw intervals were $[0.4767,0.6573]$ for precision, $[0.2000,0.2963]$ for beta-proxy retention, and $[0.2000,0.2391]$ for non-helical retention. They do not include retraining or selection of the operating point and are not paired intervals for A2 differences. The small proxy denominators and reserved-slot construction further limit population interpretation. These outcomes support a descriptive precision–composition trade-off, not recovery of measured beta-sheet or beta-barrel structures.

### 3.5 Exploratory ablations identify what did not work

The post-hoc A4-block percentile rule had precision 0.5581 on Garcia and 0.0512 on Bits to Binders. It did not resolve the composition constraint and was worse than A1 on Bits to Binders discrimination (AUC 0.4654 versus 0.6083). The raw domain-prior feature assignment had the lowest tie-aware AP among all 60 admissible Garcia assignments (0.4689) and the lowest precision among all 15 admissible Bits to Binders assignments (0.0250). This exhaustive, refitted enumeration is a negative sensitivity analysis for the tested block sizes and static pipeline, not a proof that every alternative feature partition fails.

Double-cross-fitted Platt scaling also did not supply a free improvement: Garcia A3 precision was 0.4070, although its composition-proxy retention was higher. Together with the A2 results, these observations reject a simple narrative in which either calibration or quota normalization alone simultaneously optimizes precision and composition.

![Figure 2. Exact fixed-quota ceilings and fixed-score influence diagnostics. Panel a compares the attainable equal-quota ceiling with an illustrative +25% target on the three infeasible tested legs. Panel b shows Overath A2 minus A1 after dropping each target, and Panel c shows Garcia A2 minus A1 after dropping each study (highlighting the Dou_2018 sign reversal from +6.98 pp to -3.80 pp); models are not refitted and subsets are not independent validation folds.](../outputs/figures/fig2_cascade_v3_5_quota_influence.svg)

## 4. Limitation: cross-cluster risk control is unevaluable, not successful

The former Track 2b-Cert is not a contribution of this manuscript. We retain only the diagnostic necessary to prevent an empty selection set from being misread as successful risk control. The historical analysis used nested threshold grids and binomial/Beta–Binomial learn-then-test calibration, with within-cluster and leave-cluster-out evaluation distinguished. Its conditional mathematical transport assumptions are not established by the present data.

Across all eight nominal alpha settings (0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50), all three leave-cluster-out analyses selected zero rows and had zero coverage: Garcia 0/570, Overath 0/3,669, and Bits to Binders 0/11,984. No nonempty certificate was produced. FDR and pooled FDP therefore have empty selection denominators, and the false-certificate rate over nonempty certificates is unevaluable; all are recorded as NA rather than zero. Abstention is a valid possible output of the procedure, but “zero false certificates among three abstained datasets” is not a measured zero error rate. This observation alone neither rules out implementation errors nor identifies a unique cause.

A within-cluster Garcia contrast at $\alpha=0.30$ selected 22 of 234 rows in its sole nonempty fold, with one observed false discovery, hence selective FDP $1/22=0.0455$. That observed fraction is not a population FDR guarantee and cannot compensate for leave-cluster-out abstention. The recorded V3.5 protocol disposition remains **HOLD 16/22** because risk-control evaluability, coverage, and pooled-FDP checks fail; narrowing the paper's contribution does not convert that gate into GO.

We do not pursue new thresholds, alternative splits, or cluster-power rescue experiments in this manuscript. Any future certification study would require new cluster-level data or independent evidence and a separately reviewed protocol.

## 5. Discussion

The central practical lesson is a separation of statistical objects. First-failure outcomes identify stage hazards under a specified observation model, while a terminal binary label leaves those hazards on an unidentifiable ridge. That information distinction is exact even when a particular staged regression fails to outperform a simpler baseline. Conversely, a favorable Bits to Binders contrast does not validate the parametric model across datasets, as the Garcia comparison demonstrates.

Likewise, equal quotas are neither generally beneficial nor generally harmful. Their effect depends on the raw-score calibration, group-specific outcome distributions, integer rounding, and the composition of the selected pool. The finite quota ceiling explains why no within-cluster reranking can repair some composition losses without changing the allocation family. The reserve-and-fill heuristic illustrates one way to expose that trade-off; its empirical curve is not the exact continuous KKT solution, and its proxy endpoints are not structural measurements.

The most defensible present use of these results is therefore methodological and diagnostic: specify the estimand, compare against a same-feature baseline, distinguish score discrimination from allocation, and show what the selected pool loses as well as what it gains. Prospective use would need an independently specified operating rule and new experimental or cluster-level evaluation.

### Scope limitations

1. **Retrospective and post-hoc.** Public static tables, prior analyses, multiple comparison rows, and a historical operating point limit confirmatory interpretation. No new independent benchmark or wet-lab experiment was performed.
2. **Limited cluster precision.** Garcia has 11 study clusters, Overath 15 targets, and Bits to Binders 28 teams. The principal A2 precision intervals include zero, and Garcia's point contrast is sensitive to one study. Resampling holds fitted models fixed and omits model- and rule-selection uncertainty.
3. **Pooled rather than externally validated estimands.** Cluster-held-out predictions and double cross-fitting control particular leakage routes but do not prove prospective transport to a new study or target. Percentile methods are batch-transductive and undefined for an isolated row without a reference cluster.
4. **Different endpoint structures.** Overath is one-stage and rank-equivalent for B1/A1. Bits to Binders is a low-prevalence, weak-signal table. These are not three interchangeable confirmations of multistage superiority.
5. **Composition proxies only.** Chou–Fasman flags have small denominators and do not measure actual structural diversity, developability, binding novelty, or clinical utility.
6. **Theory–implementation gap.** Uniqueness applies only to stage-separable additive aggregators; quantile results require regular continuous distributions; regression identifiability additionally requires design-rank conditions. Discrete ties, integer budgets, and the reserve-and-fill order are outside those idealized guarantees.
7. **No risk or generative claim.** Cross-cluster risk control is unevaluable under universal abstention. No new SolubleMPNN execution, decoder LoRA/DPO, generative alignment, or real-model confirmation is included. The overall recorded Cascade gate remains HOLD, not submission clearance.

## Data availability

The analysis uses the public supporting table of [Garcia et al. (PMC12817478)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12817478/), the [Overath et al. Zenodo record 15722219](https://zenodo.org/records/15722219), and the [Bits to Binders Zenodo record 22015801](https://zenodo.org/records/22015801). Analysis sizes and exclusions are given in Section 2.1. The external [MGnify/RFdiffusion record](https://zenodo.org/records/19411306) is discussed only as a historical overlap/exclusion audit and is not used as independent evidence. SHA256 pins for the six public/upstream input files are in `data_manifests/cascade_v35_upstream_pins.json` and recorded in `.cache_local/cascade_gate1a_v3_5.json`.

## Code and reporting availability

The local working tree contains the V3.5 CPU entry point `projects/topo_expr_rc/scripts/run_gate1_v35_cpu.py`, its protocol and pin manifests, frozen result JSON files, deterministic tests, and the reporting-only renderer `scripts/render_cascade_v3_5_figures.py`. V3.5 vector figures are accompanied by exact CSV table views in `manuscripts/v3_5_tables/`. The [companion supplement](supplementary_cascade_v3_5.tex) contains the restricted proofs and extended statistical diagnostics. Historical V3.4 manuscripts and outputs remain available for audit rather than being overwritten. This statement documents local reproducibility materials; it does not assert a reviewed public code release or a validated container/Slurm execution.

## References

1. Garcia, M., Dixit, S. M. & Rocklin, G. J. Evaluating zero-shot prediction of monomeric protein design success by AlphaFold, ESMFold, and ProteinMPNN. *Protein Science* **35**(2), e70453 (2026). DOI: `10.1002/pro.70453`. Supporting data: [PMC12817478](https://pmc.ncbi.nlm.nih.gov/articles/PMC12817478/).
2. Overath, M. D. et al. Predicting Experimental Success in De Novo Binder Design: A Meta-Analysis of 3,766 Experimentally Characterised Binders. *bioRxiv* `10.1101/2025.08.14.670059` (2025). Supporting data: [Zenodo record 15722219](https://zenodo.org/records/15722219).
3. Kosonocky, C. W. et al. Validation and analysis of 12,000 AI-driven CAR-T designs in the Bits to Binders competition. *Molecular Systems Biology* **22**(11), 1688–1712 (2026). DOI: `10.1038/s44320-026-00246-1`. Supporting data: [Zenodo record 22015801](https://zenodo.org/records/22015801).
4. Cho, Y. et al. Accurate protein stability prediction for small domains using mega-scale experiments. *bioRxiv* `10.64898/2026.05.19.726285` (2026). Supporting data: [Zenodo record 19411306](https://zenodo.org/records/19411306). Used only for the historical overlap/exclusion audit.
