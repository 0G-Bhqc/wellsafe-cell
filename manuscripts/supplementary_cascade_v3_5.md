# Supplementary Information for Multiplicative Staged Scoring and Budget-Constrained Pareto Allocation for Protein Design Funnels

- **Author:** Jihui Guo, School of Computer Science, Nanjing University of Information Science & Technology
- **Version:** V3.5 discriminative-only companion, 2 December 2026
- **Scope:** Track 2a and Track 2b-Budget only. This supplement does not carry forward V3.4 LTT propositions as empirical contributions, certification claims, or generative-alignment results. All empirical intervals below are historical model-conditional diagnostics. Mathematical proofs have received an internal adversarial review in this rewrite, but no independent external mathematical audit or submission clearance.
- **Companion files:** [LaTeX source](supplementary_cascade_v3_5.tex), [compiled PDF](supplementary_cascade_v3_5.pdf), and [main manuscript](cascade_crc_ncs_v3_5.md).

## S1. Chain rule, first-failure likelihood, and information

Let $\Omega=E_0\supseteq E_1\supseteq\cdots\supseteq E_M$ and $s_m(v)=P(E_m\mid E_{m-1},v)$. Because $E_m\subseteq E_{m-1}$,
$$P(E_m\mid v)=P(E_m\mid E_{m-1},v)P(E_{m-1}\mid v),$$
so telescoping gives $P(E_M\mid v)=\prod_m s_m(v)$ without stage independence. Setting $s_m=\sigma(v_m)$ is an additional model assumption. If $K=k\le M$ denotes first failure and $K=M+1$ survival, then $P(K=k\mid v)=(\prod_{m<k}s_m)(1-s_k)$ and $P(K=M+1\mid v)=\prod_m s_m$. This exact occupancy algebra does not justify imputing ambiguous or missing $K$; the implementation excludes such records from the staged likelihood.

**Proposition S1 (hazard information).** Let $h_m=1-s_m\in(0,1)$, $A_{m-1}=\prod_{\ell<m}(1-h_\ell)$, and $P_k=A_{k-1}h_k$ for $k\le M$, $P_{M+1}=A_M$. For $m<k$, $\partial P_k/\partial h_m=-P_k/(1-h_m)$, $\partial P_k/\partial h_k=A_{k-1}$, and $\partial P_k/\partial h_m=0$ for $m>k$. Hence
$$\sum_{k=1}^{M+1}\frac{\nabla_hP_k\,\nabla_hP_k^\top}{P_k}=\operatorname{diag}\left(\frac{A_{m-1}}{h_m(1-h_m)}\right).$$
Indeed, the $m$th diagonal contribution from outcomes $k>m$ is $h_m^2/(1-h_m)^2\sum_{k>m}P_k=h_m^2A_m/(1-h_m)^2=A_{m-1}h_m^2/(1-h_m)$; outcome $k=m$ adds $A_{m-1}^2/P_m=A_{m-1}/h_m$; their sum is $A_{m-1}/[h_m(1-h_m)]$.

For $m<n$, write $D_{mn}=\sum_kP_k^{-1}(\partial_{h_m}P_k)(\partial_{h_n}P_k)$. Outcomes $k\le m$ have zero derivative in $h_n$; outcomes $k>n$ contribute $A_n/[(1-h_m)(1-h_n)]$. Outcomes $m<k<n$ have zero derivative in $h_n$. The remaining outcome $k=n$ contributes $-A_{n-1}/(1-h_m)$. Since $A_n=A_{n-1}(1-h_n)$, these last two terms cancel, so $D_{mn}=0$. All diagonal entries are positive for interior $h$.

For terminal $Y=\mathbf1\{K=M+1\}$ and $\theta=A_M$, the Fisher matrix is $\nabla_h\theta\,\nabla_h\theta^\top/[\theta(1-\theta)]$, rank one. The $(M-1)$-dimensional contrast ridge does not imply that a particular regression's coefficient matrix has dimension $M$.

For $v_{im}=\beta_m^\top\tilde{x}_i$, $s_{im}=\sigma(v_{im})$ and $h_{im}=1-s_{im}$, a scalar logit has $dv/dh=-1/[h(1-h)]$. The coefficient block is consequently
$$I_m(\beta)=\sum_i A_{i,m-1}s_{im}(1-s_{im})\tilde{x}_i\tilde{x}_i^\top,$$
and different stages occupy separate blocks. Positive-definiteness requires full column rank of each stage's weighted design matrix. Ridge optimization does not replace this condition with a proof of correct specification or unpenalized MLE existence.

## S2. Cauchy–Pexider order-equivalence uniqueness

**Proof of main Theorem 1.** For sufficiency, if $g_m(z)=c\log\sigma(z)+b_m$ with $c>0$, then $S(v)=c\log P(v)+\sum_m b_m$.

For necessity, transform $u_m=-\log\sigma(v_m)=\log(1+e^{-v_m})\in(0,\infty)$ and write $\tilde g_m(u_m)=g_m(-\log(e^{u_m}-1))$. Global order equivalence becomes
$$\sum_m\tilde g_m(u_m)\ge\sum_m\tilde g_m(u'_m)\iff\sum_m u_m\le\sum_m u'_m.$$
On every hyperplane $\sum_m u_m=s$, the additive score is constant, so $\sum_m\tilde g_m(u_m)=\Psi(\sum_m u_m)$ for a strictly decreasing $\Psi:(0,\infty)\to\mathbb R$. Fixing $M-1$ coordinates at one shows that each $\tilde g_m$ is strictly decreasing.

Define $\Delta_{j,\delta}(x)=\tilde g_j(x+\delta)-\tilde g_j(x)$ for $x,\delta>0$. For any distinct coordinates $j\ne k$ (holding all remaining $M-2$ coordinates fixed at one when $M\ge3$) and any $x,y,\delta>0$, comparing $(x+\delta,y)$ with $(x,y+\delta)$ on the same sum-level hyperplane gives $\Delta_{j,\delta}(x)=\Delta_{k,\delta}(y)$. Fixing $x$ and varying $y$ shows that $\Delta_{k,\delta}(y)$ is independent of its base point $y$, and because $(j,k)$ is any distinct pair (requiring only $M\ge2$), the common increment is independent of the coordinate as well. Thus there is a single function $f:(0,\infty)\to\mathbb R$ such that $\tilde g_m(x+\delta)-\tilde g_m(x)=f(\delta)$ for every coordinate $m\in\{1,\dots,M\}$ and all $x,\delta>0$. Strict decrease of each $\tilde g_m$ implies $f(\delta)<0$ and, for $0<\delta_1<\delta_2$, $f(\delta_2)-f(\delta_1)=\tilde g_m(x+\delta_2)-\tilde g_m(x+\delta_1)<0$, so $f$ is strictly decreasing.

To establish additivity directly from base-point independence, for any $a,u,v>0$,
$$f(u+v)=\tilde g_j(a+u+v)-\tilde g_j(a)=[\tilde g_j(a+u+v)-\tilde g_j(a+u)]+[\tilde g_j(a+u)-\tilde g_j(a)]=f(v)+f(u).$$
Let $c=-f(1)>0$. Additivity gives $f(r)=-cr$ for all positive rationals $r\in\mathbb Q_{>0}$. For arbitrary $\delta>0$, rational sequences $r_n\uparrow\delta$ and $t_n\downarrow\delta$ and strict decrease of $f$ give $-ct_n=f(t_n)<f(\delta)<f(r_n)=-cr_n$, hence $f(\delta)=-c\delta$. Set $b_m=\tilde g_m(1)+c$. For $u>1$, $\tilde g_m(u)-\tilde g_m(1)=f(u-1)=-c(u-1)$ gives $\tilde g_m(u)=-cu+b_m$; for $u=1$, $\tilde g_m(1)=-c+b_m$ holds by definition; and for $u\in(0,1)$, $\tilde g_m(1)-\tilde g_m(u)=f(1-u)=-c(1-u)$ gives $\tilde g_m(u)=\tilde g_m(1)+c(1-u)=-cu+b_m$. Hence $\tilde g_m(u)=-cu+b_m$ on all of $(0,\infty)$, so $g_m(z)=c\log\sigma(z)+b_m$. Uniqueness of $c$ and $b_m$ follows by varying one coordinate at a time. The transfer of increments between two distinct coordinates requires $M\ge2$; for $M=1$, any strictly decreasing $\tilde g_1$ satisfies order equivalence without this affine form. $\square$

The result is deliberately restricted to $\sum_mg_m(v_m)$. An arbitrary strictly increasing $h(P(v))$ preserves ordering but is generally nonadditive across stages. For $S_{\mathrm{cas}}=\sum_m\log\sigma(v_m)$, $\partial_{v_m}S_{\mathrm{cas}}=1-\sigma(v_m)$ and $\sup_{v_{-j}}S_{\mathrm{cas}}=\log\sigma(v_j)$. The latter is a conditional supremum; globally $\sup_vS_{\mathrm{cas}}=0$.

## S3. Quantile dominance, quota ceiling, and ideal KKT

### S3.1 Regularity and common global threshold

For each stratum $\tau$, assume $\pi_\tau>0$, $\sum_\tau\pi_\tau=1$, a score distribution with a continuous density strictly positive on a connected support interval (e.g., $\mathbb R$) so that its survival function $\bar F_\tau$ is a continuous strictly decreasing bijection onto $(0,1)$, and a continuous strictly increasing raw-score posterior $p_\tau(s)$ with endpoint limits zero and one. Let $q_\tau=\bar F_\tau(t_\tau)$ and $\psi_\tau(q)=p_\tau(\bar F_\tau^{-1}(q))$ with its continuous endpoint extension ($\psi_\tau(0)=1$, $\psi_\tau(1)=0$). Under connected positive-density support and strictly increasing $p_\tau$, $\psi_\tau$ is automatically continuous and strictly decreasing on $(0,1)$ because $\bar F_\tau^{-1}$ is continuous and strictly decreasing (connected positive-density support rules out atoms, zero-density plateaus, and inverse-quantile jumps). The global allocation arises from one common raw-score threshold, so $\sum_\tau\pi_\tau q_\tau^{\mathrm{glob}}=\phi$. Define $H(q)=\sum_\tau\pi_\tau\int_0^{q_\tau}\psi_\tau(u)du$ on $\mathcal Q_\phi$. Fixed coverage makes maximizing precision equivalent to maximizing $H$. Atoms and ties are outside this strict formulation.

### S3.2 Proof of quantile dominance

If there is a separator $p^*$ with $\psi_\tau(q_\tau^{\mathrm{glob}})\ge p^*$ for positive global quotas and $\le p^*$ for quotas below one, then, using $\sum_\tau\pi_\tau(q_\tau^{\mathrm{glob}}-q_\tau)=0$,
$$H(q^{\mathrm{glob}})-H(q)=\sum_\tau\pi_\tau\int_{q_\tau}^{q_\tau^{\mathrm{glob}}}(\psi_\tau(u)-p^*)du\ge0.$$
Strict decrease gives strict positivity whenever $q\ne q^{\mathrm{glob}}$. Conversely, if $\psi_\beta(q_\beta^{\mathrm{glob}})>\psi_\alpha(q_\alpha^{\mathrm{glob}})$ for $q_\beta^{\mathrm{glob}}<1$ and $q_\alpha^{\mathrm{glob}}>0$, choose $\epsilon>0$ small and perturb
$$q_\beta(\epsilon)=q_\beta^{\mathrm{glob}}+\epsilon/\pi_\beta,\qquad q_\alpha(\epsilon)=q_\alpha^{\mathrm{glob}}-\epsilon/\pi_\alpha.$$
Continuity implies that the integrand $\psi_\beta(q_\beta^{\mathrm{glob}}+v/\pi_\beta)-\psi_\alpha(q_\alpha^{\mathrm{glob}}-v/\pi_\alpha)$ is positive near zero, giving $H(q(\epsilon))>H(q^{\mathrm{glob}})$. This establishes existence of a better feasible allocation, not universal superiority of group thresholds.

If $p_\tau=p_0$ for every group, then $\psi_\tau(q)=p_0(\bar F_\tau^{-1}(q))$ and $p_0(t)$ is a common boundary posterior for $q^{\mathrm{glob}}$. Equal quantiles therefore strictly lose whenever $q^{\mathrm{quant}}\ne q^{\mathrm{glob}}$.

### S3.3 Exact finite-integer quota ceiling

Let $n_{\mathcal T}>0$, $0\le q_g\le n_g$ integer, and $n_{\mathcal T,g}=|\mathcal T\cap\mathcal C_g|$. For any selection $\widehat{\mathcal S}$ with exactly $q_g$ members in cluster $g$,
$$|\widehat{\mathcal S}\cap\mathcal T\cap\mathcal C_g|\le\min(q_g,n_{\mathcal T,g}).$$
Summing and dividing by $n_{\mathcal T}$ gives $R_{\max}=\sum_g\min(q_g,n_{\mathcal T,g})/n_{\mathcal T}$. Prioritizing stratum members within each cluster attains the bound. For $R_{A1}>0$ and $\gamma\ge0$, if $R_{\max}<(1+\gamma)R_{A1}$, no within-cluster reranking at those fixed quotas can attain relative improvement $\gamma$. Changing quotas or using explicit stratum reservations is outside this statement.

**Table S1. Frozen observed quota-ceiling applications.** The illustrative +25% target is $1.25R_{A1}$, not a biologically established requirement. These three comparisons are infeasible within the stated fixed-quota family only.

| Dataset | Proxy | $R_{\max}$ | $R_{A1}$ | $1.25R_{A1}$ |
|---|---|---:|---:|---:|
| Garcia | Non-helical | 26/69 = 0.3768 | 22/69 = 0.3188 | 0.3986 |
| Bits to Binders | Beta proxy | 524/1,645 = 0.3185 | 502/1,645 = 0.3052 | 0.3815 |
| Bits to Binders | Non-helical | 702/2,773 = 0.2532 | 836/2,773 = 0.3015 | 0.3768 |

### S3.4 Proof of the ideal continuous KKT result

Each $H_\tau(q_\tau)=\int_0^{q_\tau}\psi_\tau(u)du$ is strictly concave because $\psi_\tau$ strictly decreases. The weighted sum is strictly concave, and the feasible set is compact, convex, and nonempty under $0\le a_\tau<1$ and $\sum_\tau\pi_\tau a_\tau<\phi<1$. Thus a unique maximizer exists. Slater's condition licenses the KKT multipliers
$$\psi_\tau(q_\tau^*)=\lambda^*-\nu_\tau^*+\xi_\tau^*,\qquad\nu_\tau^*,\xi_\tau^*\ge0,$$
with $\nu_\tau^*(q_\tau^*-a_\tau)=0$ and $\xi_\tau^*(1-q_\tau^*)=0$.

Since $\phi<1$, some $q_\tau^*<1$ has $\xi_\tau^*=0$ and $\lambda^*\ge\psi_\tau(q_\tau^*)>0$. If any $q_\tau^*=1>a_\tau$, then $\nu_\tau^*=0$ and $0=\psi_\tau(1)=\lambda^*+\xi_\tau^*>0$, a contradiction. All upper bounds are inactive. Since $\phi>\sum_\tau\pi_\tau a_\tau$, some $q_\tau^*>a_\tau$ has $\nu_\tau^*=0$ and $\lambda^*=\psi_\tau(q_\tau^*)<1$. If any $q_\tau^*=0$, then $1=\psi_\tau(0)=\lambda^*-\nu_\tau^*\le\lambda^*<1$, another contradiction. Therefore $0<q_\tau^*<1$, $\lambda^*\in(0,1)$, and $\psi_\tau(q_\tau^*)=\lambda^*-\nu_\tau^*$; the optimum may still sit at $a_\tau>0$.

Under the extra common-calibration assumption $p_\tau=\Phi$, let $t_\tau^*=\bar F_\tau^{-1}(q_\tau^*)$, $\tau_0=\Phi^{-1}(\lambda^*)$, and $\mu_\tau^*=\Phi^{-1}(\lambda^*)-\Phi^{-1}(\lambda^*-\nu_\tau^*)$. Applying $\Phi^{-1}$ gives $t_\tau^*=\tau_0-\mu_\tau^*$, with $\mu_\tau^*>0$ only when the positive floor is active. This formula is not available for generally miscalibrated raw scores.

The code's reserve-and-fill rule does not solve this continuous program. It uses integer rounding, a sequential beta/non-helical reservation, and a fixed $0.75U+0.25\hat p$ fill. No multiplier is estimated, no global discrete optimality is proved, and budget conflict can truncate the second target. Any historical oracle allocation code that uses evaluated labels is likewise not evidence of implementable KKT performance.

## S4. Complete descriptive Pareto and uncertainty records

**Table S2. Garcia six-point discrete reserve-and-fill curve.** The V3.5 direct rerun reproduces these observed values. Intervals are historical V3.4 500-fold within-study row-resampling percentiles with all model and Platt scores held fixed. They are not paired contrasts, prospective guarantees, or whole-pipeline intervals.

| $\phi_{\min}$ | Precision | Precision 95% interval | Beta retention | Beta 95% interval | Non-helical retention |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.5814 | [0.5055, 0.6977] | 0.0870 | [0.0000, 0.2095] | 0.1449 |
| 0.05 | 0.5814 | [0.5000, 0.6977] | 0.0870 | [0.0526, 0.2095] | 0.1449 |
| 0.10 | 0.5698 | [0.5000, 0.6860] | 0.1304 | [0.1000, 0.2095] | 0.1594 |
| 0.15 | 0.5581 | [0.4884, 0.6744] | 0.1739 | [0.1500, 0.2305] | 0.1739 |
| 0.20 | 0.5465 | [0.4767, 0.6573] | 0.2174 | [0.2000, 0.2963] | 0.2174 |
| 0.25 | 0.5349 | [0.4535, 0.6395] | 0.2609 | [0.2500, 0.3773] | 0.2754 |

At the historical $\phi_{\min}=0.20$ point, beta retention is 5/23 versus A2's 2/23, non-helical retention is 15/69 versus 8/69, and precision is 47/86 versus A2's 51/86. The non-helical 95% resampling interval is $[0.2000,0.2391]$. The absolute precision cost is 4/86 = 0.0465. All complete values are in `manuscripts/v3_5_tables/table2_garcia_pareto.csv`.

**Table S3. Historical rule-recomputed cluster-resampling contrasts for A2 minus A1.** Models are not refitted; intervals include zero and are not confirmatory tests. MDE80 is a rough normal approximation derived from interval width.

| Dataset | Point contrast | Resampling mean | 95% interval | Positive draws | MDE80 scale |
|---|---:|---:|---:|---:|---:|
| Garcia | 0.0698 | 0.0471 | [-0.1154, 0.2084] | 65.6% | 0.2315 |
| Overath | 0.0891 | 0.0685 | [-0.0542, 0.2147] | 80.1% | 0.1922 |
| Bits to Binders | 0.0078 | 0.0076 | [-0.0212, 0.0424] | 67.3% | 0.0454 |

The implementation samples clusters with replacement but retains the original group identifier for repeated copies. Percentile/quota calculations therefore merge repeated copies of a cluster instead of treating them as independent new clusters. These are implementation-specific, fixed-score conditional resampling diagnostics, not ideal standard cluster-bootstrap intervals. The resampling means can differ from the original point contrasts.

For the B2B Track 2a contrast, the saved output stores B1 minus A1, with mean $-0.02665$. Its 95% interval is $[-0.05021,-0.00550]$. Thus 997/1,000 A1-minus-B1 draws are positive. This is a conditional resampling proportion, not a Bayesian or frequentist probability of prospective success.

**Table S4. Standalone refitted standard cluster-bootstrap contrasts (200 draws, seed 20261202).** To address both model-refitting uncertainty and repeated-copy group merging in Table S3, `scripts/run_cascade_refitted_cluster_bootstrap.py` samples whole clusters with replacement, assigns distinct synthetic cluster IDs `0..G-1` to drawn copies, and refits out-of-original-cluster preprocessing, B1, and A1 models in every draw (zero degenerate draws and zero excluded folds across all three datasets). Including refitting uncertainty widens the Bits to Binders `A1 - B1` interval so that it includes zero (`[-0.00481, 0.03824]`, 89.5% positive), while `A2 - A1` continues to include zero on all three benchmarks; complete values are in `manuscripts/v3_5_tables/table4_refitted_cluster_bootstrap.csv`.

| Dataset | Contrast | Point contrast | Refitted mean | 95% interval | Positive draws |
|---|---|---:|---:|---:|---:|
| Garcia | `A2 - A1` | 0.0698 | 0.1267 | [-0.0657, 0.3425] | 85.0% |
| Garcia | `A1 - B1` | 0.0000 | -0.0303 | [-0.2354, 0.1090] | 31.5% |
| Garcia | `A2 - B1` | 0.0698 | 0.0963 | [-0.1273, 0.3156] | 84.0% |
| Overath | `A2 - A1` | 0.0891 | 0.0954 | [-0.0449, 0.2335] | 89.0% |
| Overath | `A1 - B1` | 0.0000 | 0.0000 | [0.0000, 0.0000] | 1.0% |
| Overath | `A2 - B1` | 0.0891 | 0.0955 | [-0.0449, 0.2335] | 89.0% |
| Bits to Binders | `A2 - A1` | 0.0078 | 0.0178 | [-0.0215, 0.0642] | 79.0% |
| Bits to Binders | `A1 - B1` | 0.0278 | 0.0162 | [-0.0048, 0.0382] | 89.5% |
| Bits to Binders | `A2 - B1` | 0.0356 | 0.0339 | [0.0010, 0.0703] | 97.5% |

The Overath 15-target influence range for A2 minus A1 is $[0.05037,0.13196]$. For each target, the model scores are left unchanged and both selection rules and budget are recomputed on the remaining rows. The subsets overlap; no new model is trained. Garcia instead has one sign reversal when Dou_2018 is omitted ($0.0698\to-0.0380$).

The group-shuffle null permutes the cluster labels used by the percentile map, not the model scores or outcomes. On Overath the observed difference is 0.0891, the permuted mean is 0.00048, and the 2.5–97.5% permuted range is $[-0.0091,0.0109]$. On Garcia the observed difference is 0.0349 versus permuted mean $-0.0535$ (range $[-0.0933,-0.0116]$), and on Bits to Binders the observed difference is negative ($-0.0239$) versus permuted mean $-0.0503$ (range $[-0.0523,-0.0484]$). In each of the three tables, 0/200 permuted statistics reached the observed statistic. A plus-one convention would give $1/201=0.00498$ for this narrow randomization diagnostic. It does not test A2 superiority, certify risk, or identify a causal calibration mechanism.

## S5. Numerical implementation boundary

The mathematical score is evaluated as $-\sum_m\operatorname{logaddexp}(0,-v_m)$, not by a universal clipping interval. The fitting objective separately clips stage logits to $[-30,30]$, and the convenience success-probability method clips to $[-50,50]$. These are distinct numerical operations, not part of the uniqueness theorem. A finite optimizer objective is not a mathematical proof of identifiability or correctness.

The current V3.5 record is a local, CPU-only descriptive baseline. Garcia is directly recomputed; other result inputs and all historical bootstrap/assignment products are explicitly distinguished in the main text. Input hashes authenticate file identity only. No new real-model, container/Slurm, wet-lab, or risk-certification evidence is claimed.
