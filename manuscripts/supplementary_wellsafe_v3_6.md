# Companion Supplement: WellSafe-Cell V3.6

**Supplement to:** *Physical Floor Support Projection, Mean-Delta Baselines, and Leak-Free Conformal Abstention Boundaries in WellSafe-Cell*  
**Evidence Status:** Confirmatory real-model evaluation across three frozen backbones (`PCA-HVG`, `scGPT`, `SE-600M`; SCNet DCU jobs `130149296` and `130149007`, SIF `65137da0...`, `0.78387 GPUh`), three public datasets (`Replogle K562<->RPE1`, `X-Atlas PIE HCT116<->HEK293T`, `Arc VCC 2025 H1`), and official `cell-eval2` (`v0.22.0`) under a strict 4-way `fit / tune / cal / test` split (`zero cal reuse`) and `B = 1,000` cluster-bootstrap 95% CIs. Recorded verdict: **`PIVOT (19/24 passed, 0 BLOCKED)`**, paired with descriptive **`GO (38/38)`** on `Replogle` Level 1 seen targets. Historical Gate 0 V3.4 (`Tahoe-100M` and semi-synthetic `HEK293T_Batch72`) is strictly segregated into Section S4. Zero `Cascade-CRC` material appears in this document.

---

## S1. Complete Mathematical Proofs for Theorems 1A, 1B, and 1C (PRM-Verified V3.6)

### S1.1 Product Hilbert Space and Regularity Conditions (R1.1–R1.4)

Let $(\Omega, \mathcal{F}, \mathbb{P})$ be a complete probability space and $\mathcal{G} = \{1, \dots, G\}$ be the finite gene index set equipped with uniform counting measure $\nu_G(\{g\}) = 1/G$. Define $\mathcal{H} \triangleq L^2(\Omega \times \mathcal{G}, \mathbb{P} \otimes \nu_G)$ with inner product $\langle X, Z \rangle_{\mathcal{H}} \triangleq \frac{1}{G}\sum_{g=1}^G \mathbb{E}[X_g Z_g]$ and norm $\|X\|_{\mathcal{H}} \triangleq \sqrt{\langle X, X \rangle_{\mathcal{H}}}$. For cell lines $\mathcal{C} = \{1, \dots, M\}$ ($M \ge 2$, $\eta_M \triangleq \frac{1}{M-1}$) across replicate wells $w \in \{1, \dots, W\}$ ($W \ge 2$), the co-cultured split-plot model $Y_{c,w} = \mu_p + \gamma_{c,p} + u_w + e_{c,w}$ satisfies (R1.1)–(R1.4): conditional orthogonality of $(u_w, e_{c,w})$ given $\mathcal{G}_{\mathrm{bio}} = \sigma(\mu_p, \{\gamma_{c,p}\}_{c=1}^M)$, mutual orthogonality across components and wells, variances $(\sigma_\mu^2, \sigma_\gamma^2, \sigma_u^2, \sigma_{e,\mathrm{eff}}^2)$ with $\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2 > 0$ ($\sigma_Y^2 \triangleq \sigma_\mu^2 + \sigma_\gamma^2 + \sigma_u^2 + \sigma_{e,\mathrm{eff}}^2 > 0$), and Regime I ($\langle \gamma_{c,p}, \gamma_{c',p}\rangle_{\mathcal{H}} = 0$ for $c \neq c'$) vs. Regime II ($\sum_{c=1}^M \gamma_{c,p} \equiv 0$ pointwise).

### S1.2 Zero-Sketch Proof of Theorem 1A and Corrected Split-Plot Moment Identities

**Lemma S1 (Oracle Correlation Ceiling).** Under (R1.1)–(R1.3), let $\mathcal{F}_{\mathrm{bio}} \triangleq \{\hat{f} \in \mathcal{H} : \hat{f}\text{ is }\mathcal{G}_{\mathrm{bio}}\text{-measurable}\}$. Then $C_{\mathrm{oracle}} \triangleq \sup_{\hat{f} \in \mathcal{F}_{\mathrm{bio}}} \rho_{\mathcal{H}}(\hat{f}, Y_{c,w}) = \sqrt{(\sigma_\mu^2 + \sigma_\gamma^2)/\sigma_Y^2} = \sqrt{\rho_{\mathcal{H}}(Y_{c,w}, Y_{c,w'})}$ ($w \neq w'$). *(Proof unchanged from V3.5 via tower property and Cauchy–Schwarz at $\hat{f}^* = \mu_p + \gamma_{c,p}$.)*

**Proof of Theorem 1A (Both Regimes and Tight Disjoint-Well Bound).** Expand $\bar{Y}_{-c,w} = \mu_p + \bar{\gamma}_{-c,p} + u_w + \bar{e}_{-c,w}$, where $\|\bar{e}_{-c,w}\|_{\mathcal{H}}^2 = \eta_M\sigma_{e,\mathrm{eff}}^2$ and $\langle \bar{e}_{-c,w}, e_{c,w} \rangle_{\mathcal{H}} = 0$.
- *Regime I (Random Effects)*: $\|\bar{\gamma}_{-c,p}\|_{\mathcal{H}}^2 = \eta_M\sigma_\gamma^2$, $D_1 \triangleq \sigma_\mu^2 + \eta_M\sigma_\gamma^2 + \sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2 > 0$, $\rho_{\mathrm{same}}^{\mathrm{RE}} = (\sigma_\mu^2 + \sigma_u^2)/\sqrt{\sigma_Y^2 D_1}$, so $\rho_{\mathrm{same}}^{\mathrm{RE}} > C_{\mathrm{oracle}} \iff (\sigma_\mu^2 + \sigma_u^2)^2 / D_1 > \sigma_\mu^2 + \sigma_\gamma^2$. For the disjoint-well estimator $\bar{Y}_{-c,-w} = \frac{1}{W-1}\sum_{w' \neq w} \bar{Y}_{-c,w'}$, cross-well independence gives $\langle \bar{Y}_{-c,-w}, Y_{c,w} \rangle_{\mathcal{H}} = \sigma_\mu^2$ and
$$\rho_{\mathrm{disjoint}}^{\mathrm{RE}} = \frac{\sigma_\mu^2}{\sqrt{\sigma_Y^2 \left[\sigma_\mu^2 + \eta_M\sigma_\gamma^2 + (\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)/(W-1)\right]}} \le \sqrt{\frac{\sigma_\mu^2}{\sigma_Y^2}} \le C_{\mathrm{oracle}},$$
because $\sigma_\mu^2 \le \sigma_\mu^2 + \eta_M\sigma_\gamma^2 + (\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)/(W-1) \le \sigma_Y^2$ for all $M, W \ge 2$ (replacing the bracket by $\sigma_\mu^2$ yields $\sigma_\mu/\sigma_Y = \sqrt{\sigma_\mu^2/\sigma_Y^2} \le C_{\mathrm{oracle}}$, whereas V3.5 erroneously claimed $\le \sigma_\mu^2/\sigma_Y^2 \le C_{\mathrm{oracle}}^2$, which reverses when $\sigma_\mu^2 < \sigma_Y^2$).
- *Regime II (Zero-Sum ANOVA)*: $\bar{\gamma}_{-c,p} = -\eta_M\gamma_{c,p}$ gives $D_2 \triangleq \sigma_\mu^2 + \sigma_u^2 + \eta_M^2\sigma_\gamma^2 + \eta_M\sigma_{e,\mathrm{eff}}^2 > 0$, $\rho_{\mathrm{same}}^{\mathrm{AN}} = (\sigma_\mu^2 + \sigma_u^2 - \eta_M\sigma_\gamma^2)/\sqrt{\sigma_Y^2 D_2}$, and
$$\rho_{\mathrm{disjoint}}^{\mathrm{AN}} = \frac{\sigma_\mu^2 - \eta_M\sigma_\gamma^2}{\sqrt{\sigma_Y^2 \left[\sigma_\mu^2 + \eta_M^2\sigma_\gamma^2 + (\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)/(W-1)\right]}}.$$
Both super-ceiling conditions converge to $\sigma_u^2 > \sigma_\gamma^2$ as $M \to \infty$, and $\rho_{\mathrm{same}} > 0$ under null drug activity ($\sigma_\mu^2 = \sigma_\gamma^2 = 0$) whenever $\sigma_u^2 > 0$. $\square$

**Proposition S2 (Corrected Crossed Split-Plot Moment Unbiasedness & Regime Boundary).** On a balanced co-cultured panel ($M \ge 2, W \ge 2$) with $e_{c,w} \sim (0, \sigma_e^2/N_{c,w})$, let $h_w \triangleq \frac{1}{M}\sum_{c=1}^M N_{c,w}^{-1}$, $\bar{Y}_w \triangleq \frac{1}{M}\sum_{c=1}^M Y_{c,w}$, $s_w \triangleq \frac{1}{M-1}\sum_{c=1}^M \|Y_{c,w} - \bar{Y}_w\|^2$, and $V_{\mathrm{well}} \triangleq \frac{1}{W-1}\sum_{w=1}^W \|\bar{Y}_w - \bar{Y}\|^2$.
1. *Exact cancellation of $\bar{\gamma}_{\cdot,p}$ in $V_{\mathrm{well}}$:* Because all $M$ lines appear in every well $w$, $\bar{Y}_w = \mu_p + \bar{\gamma}_{\cdot,p} + u_w + \bar{e}_{\cdot,w}$ and $\bar{Y} = \mu_p + \bar{\gamma}_{\cdot,p} + \bar{u} + \bar{e}_{\cdot,\cdot}$, so $\bar{Y}_w - \bar{Y} = (u_w - \bar{u}) + (\bar{e}_{\cdot,w} - \bar{e}_{\cdot,\cdot})$ cancels $\bar{\gamma}_{\cdot,p}$ identically. Hence
$$\mathbb{E}[V_{\mathrm{well}}] = \sigma_u^2 + \frac{\sigma_e^2}{MW}\sum_{w=1}^W h_w$$
(removing the spurious $+\sigma_\gamma^2/M$ term printed in V3.5 and previously subtracted in `operators.py`). Likewise, $\bar{Y} - \mu_p = \bar{\gamma}_{\cdot,p} + \bar{u} + \bar{e}_{\cdot,\cdot}$ yields $\operatorname{Var}(\bar{Y} - \mu_p) = \frac{\sigma_\gamma^2}{M} + \frac{1}{W}\bigl(\sigma_u^2 + \frac{\sigma_e^2}{M}\bar{h}\bigr)$ in `sigma_mu2_plugin`.
2. *Within-well interaction moment:* Under Regime I random effects, $\mathbb{E}[s_w] = \sigma_\gamma^2 + \sigma_e^2 h_w$; under Regime II zero-sum ANOVA ($\sum_{c=1}^M \gamma_{c,p} \equiv 0$, $\bar{\gamma}_{\cdot,p} = 0$), $\mathbb{E}[s_w] = \frac{M}{M-1}\sigma_\gamma^2 + \sigma_e^2 h_w$. When $\operatorname{Var}_w(h_w) > 0$ and $W \ge 5$, OLS of $s_w$ on $(1, h_w)$ yields unbiased method-of-moments estimators $(\hat{\sigma}_\gamma^2, \hat{\sigma}_e^2, \hat{\sigma}_u^2)$.

### S1.3 Theorem 1B Proof

*(Unchanged from V3.5: forward row-differencing annihilates column means to produce an order-$(K-1)$ invertible upper-triangular minor, forcing $\operatorname{rank}(\Gamma^{(p)}) \ge K - 1$; Euclidean projection onto the closed convex cone translate $\prod_g [-b_{c^*,g}, +\infty)$ contracts $\ell_2$ error with zero parameters and eliminates all $b_{c^*,g} + \hat{z}_g < 0$ support violations.)*

### S1.4 Step-FDP Breakdown (Proposition S4) and Five-Step Proof of $k_{\min}$-Guarded Theorem 1C

**Proposition S4 (Closed-Interval and `gCRC` Breakdown).** *(Unchanged from V3.5: under strict-open $\{s_{i,g} > \lambda\}$, empirical-risk monotonized `gCRC` yields $\mathbb{E}[\mathrm{FDP}_{\mathrm{test}}(\hat{\lambda}_+)] = 0.980 \gg 0.685$ on the 3-well counterexample, whereas sample-envelope CRC yields $1/3 = 0.333 \le 0.685$.)*

**Five-Step Tie-Free Proof of Theorem 1C ($k_{\min}$-guarded, univariate OOF $\hat{w}(x)$) on $\overline{\mathbb{R}} = [-\infty, +\infty]$.**
Fix $k_{\min} \ge 1$ (`min_selected_genes`). For well $i$, sort distinct finite gene scores as $-\infty = t_0 < t_1 < \dots < t_m < t_{m+1} = +\infty$. Under $\widehat{S}_\lambda^{(k_{\min})}(i) = \{g : s_{i,g} > \lambda\}\,\mathbf{1}\{|\{g : s_{i,g} > \lambda\}| \ge k_{\min}\}$, $\widehat{S}_\lambda^{(k_{\min})}(i)$ is constant on each half-open interval $[t_k, t_{k+1})$ ($0 \le k \le m-1$) and empty on $[t_m, +\infty]$, so $\mathrm{FDP}_i^{(k_{\min})}(\lambda)$ and $L_i^{(k_{\min})}(\lambda) \triangleq \sup_{\lambda' \in [\lambda, +\infty]} \mathrm{FDP}_i^{(k_{\min})}(\lambda')$ are non-increasing, everywhere right-continuous on $\overline{\mathbb{R}}$, and bounded by $B(\lambda) = \mathbf{1}\{\lambda < +\infty\}$ with $L_i^{(k_{\min})}(+\infty) = B(+\infty) = 0$.
1. *Infimum Attainability & $+\infty$ Abstention:* For fixed measurable $\hat{w} : \mathcal{X} \to [w_{\min}, M_{\max}]$ fitted independently of $(X_{1:n}, Y_{1:n})$ and test labels, $G_n(\lambda) = \sum_{i=1}^n \hat{w}(X_i)L_i^{(k_{\min})}(\lambda) + \hat{w}(x)B(\lambda)$ is right-continuous with $G_n(+\infty) = 0 \le \alpha W_n(x)$, attaining $\hat{\lambda} \in \overline{\mathbb{R}}$ with $G_n(\hat{\lambda}) \le \alpha W_n(x)$. Whenever $\hat{w}(x)/W_n(x) > \alpha$, every finite $\lambda < +\infty$ has $G_n(\lambda) \ge \hat{w}(x) > \alpha W_n(x)$, forcing $\hat{\lambda} = +\infty$ ($\widehat{S}_{+\infty}^{(k_{\min})} = \emptyset$).
2. *Scale Invariance:* Replacing $\hat{w}$ with $\tilde{w}(x) = \hat{w}(x)/\mathbb{E}_{P_{\mathrm{cal}}}[\hat{w}(X)]$ leaves $\hat{\lambda}(Z_{1:n}; x)$ invariant.
3. *Symmetric Oracle Dominance:* Defining $\lambda^*(z_{1:n+1}) \triangleq \inf\{\lambda \in \overline{\mathbb{R}} : \sum_{k=1}^{n+1} \tilde{w}(x_k)L_k^{(k_{\min})}(\lambda) \le \alpha \sum_{k=1}^{n+1} \tilde{w}(x_k)\}$, $L_{n+1}^{(k_{\min})} \le B$ gives $\lambda^*(z_{1:n+1}) \le \hat{\lambda}(z_{1:n}; x_{n+1})$ and monotonicity gives $\tilde{w}(x_{n+1})L_{n+1}^{(k_{\min})}(\hat{\lambda}) \le \tilde{w}(x_{n+1})L_{n+1}^{(k_{\min})}(\lambda^*)$.
4. *Fubini Coordinate Transposition (Exact Symmetry):* Because $\hat{w}(x)$ is a **univariate** fixed OOF function (unlike test-centered bivariate kernels), every coordinate transposition $\tau_k$ swapping $k$ and $n+1$ preserves both $P_{\mathrm{cal}}^{n+1}$ and $\lambda^*(Z_{1:n+1})$ identically, yielding $\mathbb{E}_{P_{\mathrm{cal}}^n \otimes Q_{\mathrm{test}}}[L_{n+1}^{(k_{\min})}(\hat{\lambda})] \le \alpha$.
5. *Total-Variation Coupling:* $\mathrm{FDP}_{n+1}^{(k_{\min})} \le L_{n+1}^{(k_{\min})} \in [0, 1]$ yields $\mathbb{E}_{P_{\mathrm{cal}}^n \otimes P_{\mathrm{test}}}[\mathrm{FDP}_{n+1}^{(k_{\min})}(\hat{\lambda})] \le \alpha + d_{\mathrm{TV}}(P_{\mathrm{test}}, Q_{\mathrm{test}})$. $\square$

---

## S2. V3.6 4-Way Split Sizes & `tune`-Selected Hyperparameters (Zero `cal` Reuse)

**Table S1. Per-panel `tune`-selected hyperparameters across all 15 `(panel × backbone)` V3.6 confirmatory runs** (22 learnable scalars in `A2+A3`; `cal` is never accessed during selection).

| Panel | Split `(fit/tune/cal/test)` | Backbone | `B0` $\lambda$ | Top-$K$ | `A3` Reg. | WCRC `l2_reg` | Max $w$ | Min sel. ($k_{\min}$) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Replogle K562->RPE1` | `915 / 291 / 502 / 475` | `pca_hvg` | 1,000 | 250 | 0.0001 | 0.5 | 5.0 | 3 |
| `Replogle K562->RPE1` | `915 / 291 / 502 / 475` | `scgpt` | 1,000 | 250 | 0.001 | 0.5 | 5.0 | 3 |
| `Replogle K562->RPE1` | `915 / 291 / 502 / 475` | `se600m` | 5,000 | 250 | 0.0001 | 50.0 | 5.0 | 3 |
| `Replogle RPE1->K562` | `939 / 281 / 448 / 515` | `pca_hvg` | 100 | 25 | 0.0001 | 50.0 | 5.0 | 3 |
| `Replogle RPE1->K562` | `939 / 281 / 448 / 515` | `scgpt` | 5,000 | 25 | 10.0 | 50.0 | 5.0 | 3 |
| `Replogle RPE1->K562` | `939 / 281 / 448 / 515` | `se600m` | 5,000 | 25 | 10.0 | 50.0 | 5.0 | 3 |
| `X-Atlas HCT116->HEK293T` | `1721 / 374 / 634 / 548` | `pca_hvg` | 1,000 | 250 | 0.0001 | 10.0 | 5.0 | 3 |
| `X-Atlas HCT116->HEK293T` | `1721 / 374 / 634 / 548` | `scgpt` | 5,000 | 250 | 0.0001 | 0.5 | 5.0 | 3 |
| `X-Atlas HCT116->HEK293T` | `1721 / 374 / 634 / 548` | `se600m` | 20,000 | 250 | 0.0001 | 50.0 | 5.0 | 3 |
| `X-Atlas HEK293T->HCT116` | `1667 / 440 / 635 / 535` | `pca_hvg` | 5,000 | 50 | 0.0001 | 0.5 | 5.0 | 3 |
| `X-Atlas HEK293T->HCT116` | `1667 / 440 / 635 / 535` | `scgpt` | 100,000 | 50 | 0.0001 | 10.0 | 5.0 | 3 |
| `X-Atlas HEK293T->HCT116` | `1667 / 440 / 635 / 535` | `se600m` | 100,000 | 50 | 0.0001 | 10.0 | 5.0 | 3 |
| `Arc VCC H1->H1_VAL` | `89 / 26 / 31 / 44` | `pca_hvg` | 100,000 | 2,000 | 0.0001 | 0.5 | 5.0 | 3 |
| `Arc VCC H1->H1_VAL` | `89 / 26 / 31 / 44` | `scgpt` | 100,000 | 2,000 | 10.0 | 0.5 | 5.0 | 3 |
| `Arc VCC H1->H1_VAL` | `89 / 26 / 31 / 44` | `se600m` | 20,000 | 2,000 | 10.0 | 0.5 | 5.0 | 3 |

---

## S3. Complete V3.6 15-Panel × 8-Row, 4-Quadrant, and `cell-eval2` Audits

Exact CSVs (`manuscripts/v3_6_wellsafe_tables/`) contain all 120 ablation rows (`Mean_Delta` + `B0..Full` with 95% cluster CIs) and 24 `cell-eval2` rows.

**Table S2. Complete 4-quadrant slope audit (`A1 -> A3`) and support-violation elimination across all 15 runs.**

| Panel | Backbone | Silent | `B0->A1` viol. | Up×Hi (`A1->A3`) | Up×Lo (`A1->A3`) | Dn×Hi (`A1->A3`) | Dn×Lo (`A1->A3`) | Up×Hi Gain (95% CI) |
|---|---|---:|---:|---|---|---|---|---|
| `Replogle K->R` | `pca_hvg` | 0 | $0\to 0$ | $0.3329\to 0.3677$ | $0.1984\to 0.2108$ | $0.4150\to 0.4648$ | $-0.1558\to -0.1706$ | $+10.45\%$ `[+8.58, +11.96]` |
| `Replogle K->R` | `scgpt` | 0 | $0\to 0$ | $0.3554\to 0.3529$ | $0.2036\to 0.2013$ | $0.4234\to 0.4209$ | $-0.1838\to -0.1824$ | $-0.71\%$ `[-1.44, -0.23]` |
| `Replogle K->R` | `se600m` | 0 | $0\to 0$ | $0.3848\to 0.3928$ | $0.2202\to 0.2228$ | $0.5020\to 0.5171$ | $-0.1925\to -0.1988$ | $+2.07\%$ `[+1.29, +2.63]` |
| `Replogle R->K` | `pca_hvg` | 0 | $0\to 0$ | $0.1464\to 0.1437$ | $0.0693\to 0.0684$ | $0.3592\to 0.3575$ | $-0.6978\to -0.6946$ | $-1.88\%$ `[-3.05, -0.53]` |
| `Replogle R->K` | `scgpt` | 0 | $0\to 0$ | $0.1089\to 0.1077$ | $0.0389\to 0.0385$ | $0.1588\to 0.1578$ | $-0.3680\to -0.3642$ | $-1.07\%$ `[-2.19, -0.17]` |
| `Replogle R->K` | `se600m` | 0 | $0\to 0$ | $0.1375\to 0.1357$ | $0.0489\to 0.0484$ | $0.3683\to 0.3663$ | $-0.4271\to -0.4201$ | $-1.33\%$ `[-2.35, -0.25]` |
| `X-Atlas H->K` | `pca_hvg` | 10,524 | $3,253\to 0$ | $0.1139\to 0.0986$ | $0.0126\to 0.0128$ | $0.0772\to 0.0678$ | $0.1073\to 0.1186$ | $-13.43\%$ `[-31.13, -7.61]` |
| `X-Atlas H->K` | `scgpt` | 10,524 | $1,572\to 0$ | $0.1344\to 0.1269$ | $0.0035\to 0.0044$ | $0.0908\to 0.0867$ | $0.2970\to 0.2594$ | $-5.54\%$ `[-13.41, -3.03]` |
| `X-Atlas H->K` | `se600m` | 10,524 | $2,702\to 0$ | $0.1351\to 0.1298$ | $0.0077\to 0.0086$ | $0.0965\to 0.0936$ | $0.2588\to 0.2385$ | $-3.88\%$ `[-12.78, -1.11]` |
| `X-Atlas K->H` | `pca_hvg` | 11,729 | $1,732\to 0$ | $0.0094\to 0.0080$ | $0.0079\to 0.0076$ | $0.0057\to 0.0051$ | $0.0000\to 0.0000$ | $-14.47\%$ `[-21.04, -3.00]` |
| `X-Atlas K->H` | `scgpt` | 11,729 | $150\to 0$ | $0.0122\to 0.0101$ | $0.0077\to 0.0074$ | $0.0087\to 0.0074$ | $0.0000\to 0.0000$ | $-17.16\%$ `[-25.99, -13.39]` |
| `X-Atlas K->H` | `se600m` | 11,729 | $669\to 0$ | $0.0126\to 0.0108$ | $0.0074\to 0.0072$ | $0.0077\to 0.0068$ | $0.0000\to 0.0000$ | $-14.23\%$ `[-18.40, -7.19]` |
| `Arc VCC H1` | `pca_hvg` | 1,848 | $0\to 0$ | $0.0043\to 0.0039$ | $0.0272\to 0.0262$ | $0.0250\to 0.0241$ | $0.0125\to 0.0123$ | $-10.14\%$ `[-82.43, +0.70]` |
| `Arc VCC H1` | `scgpt` | 1,848 | $0\to 0$ | $0.0049\to 0.0049$ | $0.0284\to 0.0284$ | $0.0234\to 0.0234$ | $0.0120\to 0.0119$ | $-0.94\%$ `[-9.49, +0.80]` |
| `Arc VCC H1` | `se600m` | 1,848 | $333\to 0$ | $0.0071\to 0.0070$ | $0.0388\to 0.0388$ | $0.0329\to 0.0328$ | $0.0085\to 0.0084$ | $-0.84\%$ `[-7.79, -0.03]` |

**Table S3. Complete V3.6 far-shift ($d_{\cos}>0.5$, $\alpha=0.10$) conformal summary across all 15 runs.**

| Panel ($n_{\mathrm{far}}$) | Backbone | `Mean-Delta` $r_{\mathrm{p}}$ | `A1` $r_{\mathrm{p}}$ | `A3` Top-$K$ FDP | `A4/A5` Mn / Pl / Abs | `Full` Mean FDP | `Full` Pooled FDP (`FP/Sel`) | `Full` Abs. ($n_{\mathrm{abs}}$) | `ESS_cal` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Replogle K->R` (465) | `pca_hvg` | 0.5614 | 0.6716 | 0.4387 | 0.0839 / 0.0833 / 0.2946 | 0.0871 | 0.0966 (390/4,039) | 0.3140 (146) | 422.0 |
| `Replogle K->R` (465) | `scgpt` | 0.5614 | 0.6207 | 0.4547 | 0.0648 / 0.1136 / 0.4624 | 0.0741 | 0.1358 (514/3,786) | 0.4903 (228) | 454.5 |
| `Replogle K->R` (465) | `se600m` | 0.5614 | 0.6634 | 0.4502 | 0.0557 / 0.0909 / 0.4796 | 0.0667 | 0.1074 (437/4,068) | 0.4753 (221) | 469.5 |
| `Replogle R->K` (295) | `pca_hvg` | 0.2511 | 0.4676 | 0.8732 | 0.0000 / 0.0000 / 1.0000 | 0.1019 | 0.5244 (612/1,167) | 0.8237 (243) | 374.8 |
| `Replogle R->K` (295) | `scgpt` | 0.2511 | 0.3942 | 0.8937 | 0.0000 / 0.0000 / 1.0000 | 0.0617 | 0.6296 (447/710) | 0.9085 (268) | 384.7 |
| `Replogle R->K` (295) | `se600m` | 0.2511 | 0.4700 | 0.8738 | 0.0000 / 0.0000 / 1.0000 | 0.0690 | 0.4505 (337/748) | 0.8644 (255) | 373.3 |
| `X-Atlas H->K` (548) | `pca_hvg` | 0.1665 | 0.1769 | 0.9855 | 0.0043 / 0.6000 / 0.9945 | 0.1502 | 0.9385 (6,606/7,039) | 0.8412 (461) | 632.0 |
| `X-Atlas H->K` (548) | `scgpt` | 0.1665 | 0.1888 | 0.9849 | 0.0018 / 1.0000 / 0.9982 | 0.0799 | 0.9247 (3,207/3,468) | 0.9161 (502) | 593.6 |
| `X-Atlas H->K` (548) | `se600m` | 0.1665 | 0.1840 | 0.9848 | 0.0119 / 0.8571 / 0.9836 | 0.1206 | 0.9470 (5,543/5,853) | 0.8741 (479) | 630.4 |
| `X-Atlas K->H` (463) | `pca_hvg` | 0.0423 | 0.0676 | 0.9965 | 0.0000 / 0.0000 / 1.0000 | 0.0931 | 0.8810 (629/714) | 0.9050 (419) | 504.6 |
| `X-Atlas K->H` (463) | `scgpt` | 0.0423 | 0.0864 | 0.9976 | 0.0022 / 1.0000 / 0.9978 | 0.1843 | 0.9915 (5,749/5,798) | 0.8143 (377) | 534.0 |
| `X-Atlas K->H` (463) | `se600m` | 0.0423 | 0.0857 | 0.9966 | 0.0000 / 0.0000 / 1.0000 | 0.1772 | 0.9840 (4,503/4,576) | 0.8207 (380) | 527.0 |
| `Arc VCC H1` (33) | `pca_hvg` | 0.1594 | 0.1594 | 0.6887 | 0.0000 / 0.0000 / 1.0000 | 0.0000 | 0.0000 (0/0) | 1.0000 (33) | 23.9 |
| `Arc VCC H1` (33) | `scgpt` | 0.1594 | 0.1640 | 0.6867 | 0.0000 / 0.0000 / 1.0000 | 0.0000 | 0.0000 (0/0) | 1.0000 (33) | 22.7 |
| `Arc VCC H1` (33) | `se600m` | 0.1594 | 0.1748 | 0.6757 | 0.0000 / 0.0000 / 1.0000 | 0.0061 | 0.0556 (1/18) | 0.9394 (31) | 21.4 |

**Table S4. Complete 24-row official `cell-eval2` (`v0.22.0`) scores on `Arc VCC 2025 H1` (`44/44` targets, including `Mean_Delta`).**

| Backbone | Row | Jaccard (95% CI) | Rel. vs. `Mean_Delta` | MCC | Recall | Top-50 | NMAE | Dir. Prec. | Dir. Reach | Dir. Fid. |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_hvg` | `Mean_Delta` | 0.1388 `[0.1121, 0.1660]` | +0.00% | 0.1428 | 0.3125 | 0.0818 | 0.9611 | 0.5947 | 0.0562 | -0.5373 |
| `pca_hvg` | `B0` / `A1` / `A2` | 0.1388 `[0.1121, 0.1660]` | -0.00% | 0.1428 | 0.3125 | 0.0818 | 0.9611–0.9612 | 0.5947 | 0.0562 | -0.5374 |
| `pca_hvg` | `A3` | 0.1389 `[0.1121, 0.1660]` | +0.11% | 0.1431 | 0.3133 | 0.0827 | 0.9609 | 0.5949 | 0.0562 | -0.5360 |
| `pca_hvg` | `A4` / `A5` / `Full` | 0.0000 `[0.0, 0.0]` | -100.00% | -1.0000 | 0.0000 | 0.0000 | 0.9609 | 0.0000 | 0.0562 | 0.0000 |
| `scgpt` | `B0` / `A1` / `A2` / `A3` | 0.1396 `[0.1127, 0.1667]` | +0.61% | 0.1446 | 0.3162 | 0.0877 | 0.9579 | 0.5971 | 0.0529 | -0.5279 |
| `scgpt` | `A4` / `A5` | 0.0000 `[0.0, 0.0]` | -100.00% | -1.0000 | 0.0000 | 0.0000 | 0.9579 | 0.0000 | 0.0529 | 0.0000 |
| `scgpt` | `Full` | 0.0001 `[0.0, 0.0002]` | -99.94% | -0.9529 | 0.0001 | 0.0000 | 0.9579 | 0.5000 | 0.0529 | -0.0182 |
| `se600m` | `B0` (`SE+ST`) | 0.1448 `[0.1145, 0.1746]` | +4.31% | 0.1529 | 0.3285 | 0.0955 | 0.9442 | 0.6142 | 0.0595 | -0.4831 |
| `se600m` | `A1` / `A2` / `A3` | 0.1448 `[0.1146, 0.1747]` | +4.34% | 0.1530 | 0.3285 | 0.0964 | 0.9442 | 0.6142 | 0.0595 | -0.4831 |
| `se600m` | `A4` / `A5` | 0.0000 `[0.0, 0.0]` | -100.00% | -1.0000 | 0.0000 | 0.0000 | 0.9442 | 0.0000 | 0.0595 | 0.0000 |
| `se600m` | `Full` | 0.0001 `[0.0, 0.0004]` | -99.89% | -0.9522 | 0.0001 | 0.0009 | 0.9442 | 0.5000 | 0.0595 | -0.0182 |

---

## S4. Historical Gate 0 V3.4 Audit Separation (`Tahoe-100M` and Semi-Synthetic `Batch72`)

Historical `gate_0_v3_4` (`outputs/wellsafe_gate0_v3_4.json`, Protocol V3.4 `GO 6/6`) remains strictly segregated from V3.6 confirmatory claims. Note that `Tahoe-100M` (`97` drugs, `1.2275 GB` cache) is the co-cultured multi-line split-plot regime where Theorem 1A and Proposition S2 apply; `operator` fixes in V3.6 remove the spurious $-\hat{\sigma}_\gamma^2/M$ subtraction in `weighted_variance_components` and `stabilized_variance_components_v34`.

**Table S5. Segregated historical Gate 0 V3.4 criteria (`manuscripts/v3_6_wellsafe_tables/table5_gate_verdict_and_historical_gate0.csv`).**

| Audit Item | Observed Value | Threshold / Context | Verdict |
|---|---:|---:|---|
| `tahoe_disk_gb_max` | 1.2275 GB | $\le 5.0$ GB (`97` Tahoe drugs) | `PASS` (hist.) |
| `tahoe_c_oracle_unit_interval_valid` | `True` ($0/97$ vs $60/97$) | `True` | `PASS` (hist.) |
| `tahoe_mosaic_drop_mae_max` | 0.0119 | $\le 0.025$ (V3.3: `0.4069`) | `PASS` (hist.) |
| `real_cell_semisynthetic_theorem_1a_r2_min` | 0.9986 (RE) / 0.9988 (ANOVA) | $\ge 0.90$ ($36$ Batch72 panels) | `PASS` (hist.) |
| `unweighted_shift_fdp_violation_observed` | `True` (`0.1990 > 0.10`) | `True` ($2{,}231$ X-Atlas perts) | `PASS` (hist.) |
| `per_perturbation_weighted_crc_far_fdp_max_at_alpha_0_10` | 0.0387 | $\le 0.12$ ($77$ shifted semi-syn.) | `PASS` (hist.) |
| `batch72_wcrc_pooled_fdp` (disclosure) | 0.7500 (`18/24`) | `abs = 0.7013` (`54/77`), `ESS = 12.05` | Disclosed |

---

## S5. V3.6 Gate 1 Criterion Verdict and Cryptographic Provenance Registry

**Table S6. V3.6 confirmatory gate evaluation (`PIVOT 19/24 passed, 0 BLOCKED`).**

| Category / Criterion | Observed Value | Operator / Threshold | Passed |
|---|---:|---:|---|
| Preconditions 0–11 + Reviewed Model Identity + Checkpoints (17 checks) | Pinned hashes, Slurm, `0.78387 GPUh`, `3014.192 s` | Exact manifest/Slurm checks | `True` (17/17) |
| `a1_naive_floor_clip_must_be_explicit_baseline` | `True` | `== True` | `True` |
| `downregulated_silent_gene_false_deg_reduction_min_relative` | `1.0` (`100%` support viol.) | `>= 0.80` | `True` |
| `upregulated_deg_residual_slope_gain_over_a1_min_relative` (`A3`) | `-0.1716` | `>= 0.25` | `False` |
| `far_perturbation_empirical_fdp_max_at_alpha_0_10` (Mean FDP) | `0.1843` (`X-Atlas K->H scGPT`) | `<= 0.12` | `False` |
| `far_perturbation_pooled_fdp_max_at_alpha_0_10` | `0.9915` (`X-Atlas K->H scGPT`) | `<= 0.12` | `False` |
| `far_perturbation_abstention_rate_max` | `1.0` (`Arc PCA/scGPT`) | `<= 0.85` | `False` |
| `cell_eval2_jaccard_relative_gain_over_se_st_min` | `-0.9990` (`0.0001` vs `0.1448`) | `>= 0.35` | `False` |

**Table S7. Cryptographic SHA256 and SCNet provenance ledger (`.cache_local/wellsafe_gate1_confirmation_v3_6.json`).**

| Artifact / Field | Recorded Value / SHA256 |
|---|---|
| `input_manifest_sha256` (21 files) | `566c4a52ff7a39b0a10c8d9d4912584162cd2f36452c129a6fab2e74c5099f1d` |
| `model_manifest_sha256` (2 checkpoints) | `11ff648616f09e68e511276a301c21f5c11d26aa43df9a09695cd8bdbc7b853a` |
| `split_manifest_sha256` (`wellsafe_v35_split_manifest.json`) | `b16b82f5a56335c7cd4ad3805592852f79f9bb542c4493af7c084395841b8334` |
| `code_sha256` (4 audited V3.6 modules) | `d3e86ca1f4a7cb1844d623ae0d4a2b8e441dd9587a195736bbddf8ddaab874cd` |
| `container_image_sha256` (Apptainer SIF) | `65137da07a836feb65d2c08b8e56a5a7aed366151d67cd6028765c205be3f44c` |
| `scgpt/best_model.pt` (`205,385,258 B`) | `6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922` |
| `se600m/model.safetensors` (`2,860,276,816 B`) | `3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de` |
| SCNet Jobs / Compute / Total Wall | `scgpt:130149296` (`0.076313 GPUh`, `274.727s`), `se600m:130149007` (`0.707557 GPUh`, `2547.204s`), downstream V3.6 CPU `192.261s` (`seed=3501`), total `3014.192s` |
