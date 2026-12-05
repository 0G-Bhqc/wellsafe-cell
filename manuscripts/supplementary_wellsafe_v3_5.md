# Companion Supplement: WellSafe-Cell V3.5

**Supplement to:** *Physical Floor Projection, Cross-Context Transfer Diagnostics, and Conformal Abstention Boundaries in WellSafe-Cell*  
**Evidence Status:** Confirmatory real-model evaluation across three frozen backbones (`PCA-HVG`, `scGPT`, `SE-600M`; SCNet DCU jobs `130149296` and `130149007`, SIF `65137da0...`, `0.78387 GPUh`), three public datasets (`Replogle K562<->RPE1`, `X-Atlas PIE HCT116<->HEK293T`, `Arc VCC 2025 H1`), and official `cell-eval2` (`v0.22.0`). Recorded verdict: **`PIVOT (20/24 passed, 0 BLOCKED)`**, paired with descriptive **`GO (38/38)`** on `Replogle` Level 1 seen targets. Historical Gate 0 V3.4 (`Tahoe-100M` and semi-synthetic `HEK293T_Batch72`) is strictly segregated into Section S4. Zero `Cascade-CRC` material appears in this document.

---

## S1. Complete Mathematical Proofs for Theorems 1A, 1B, and 1C

### S1.1 Product Hilbert Space and Regularity Conditions (R1.1–R1.4)

Let $(\Omega, \mathcal{F}, \mathbb{P})$ be a complete probability space and $\mathcal{G} = \{1, \dots, G\}$ be the finite gene index set equipped with uniform counting measure $\nu_G(\{g\}) = 1/G$. Define the product Hilbert space $\mathcal{H} \triangleq L^2(\Omega \times \mathcal{G}, \mathbb{P} \otimes \nu_G)$ with inner product and norm:

$$\langle X, Z \rangle_{\mathcal{H}} \triangleq \frac{1}{G}\sum_{g=1}^{G} \mathbb{E}[X_g Z_g], \qquad \|X\|_{\mathcal{H}} \triangleq \sqrt{\langle X, X \rangle_{\mathcal{H}}},$$

and correlation $\rho_{\mathcal{H}}(X, Z) \triangleq \langle X, Z \rangle_{\mathcal{H}} / (\|X\|_{\mathcal{H}}\|Z\|_{\mathcal{H}}) \in [-1, 1]$ whenever $\|X\|_{\mathcal{H}}, \|Z\|_{\mathcal{H}} > 0$ ($\rho_{\mathcal{H}} \triangleq 0$ otherwise). For cell lines $\mathcal{C} = \{1, \dots, M\}$ ($M \ge 2$, $\eta_M \triangleq \frac{1}{M-1}$) across replicate wells $w \in \{1, \dots, W\}$ ($W \ge 2$), the signed perturbation decomposition $Y_{c,w} = \mu_p + \gamma_{c,p} + u_w + e_{c,w}$ satisfies:

- **(R1.1 Conditional Orthogonality)**: With $\mathcal{G}_{\mathrm{bio}} \triangleq \sigma(\mu_p, \{\gamma_{c,p}\}_{c=1}^M)$, $\mathbb{E}[u_w \mid \mathcal{G}_{\mathrm{bio}}] = 0$ and $\mathbb{E}[e_{c,w} \mid \mathcal{G}_{\mathrm{bio}}] = 0$.
- **(R1.2 Component Orthogonality & Cross-Well Independence)**: $\langle \mu_p, \gamma_{c,p} \rangle_{\mathcal{H}} = 0$, $\langle u_w, e_{c,w} \rangle_{\mathcal{H}} = 0$, $\langle e_{c,w}, e_{c',w} \rangle_{\mathcal{H}} = 0$ for $c \neq c'$, and $\langle u_w, u_{w'} \rangle_{\mathcal{H}} = \langle e_{c,w}, e_{c',w'} \rangle_{\mathcal{H}} = 0$ for $w \neq w'$.
- **(R1.3 Non-Degenerate Noise)**: $\|\mu_p\|_{\mathcal{H}}^2 = \sigma_\mu^2$, $\|\gamma_{c,p}\|_{\mathcal{H}}^2 = \sigma_\gamma^2$, $\|u_w\|_{\mathcal{H}}^2 = \sigma_u^2$, $\|e_{c,w}\|_{\mathcal{H}}^2 = \sigma_{e,\mathrm{eff}}^2$ with $\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2 > 0$, hence $\sigma_Y^2 \triangleq \sigma_\mu^2 + \sigma_\gamma^2 + \sigma_u^2 + \sigma_{e,\mathrm{eff}}^2 > 0$.
- **(R1.4 Interaction Regimes)**: Regime I (super-population random effects): $\langle \gamma_{c,p}, \gamma_{c',p} \rangle_{\mathcal{H}} = 0$ for $c \neq c'$. Regime II (finite-panel zero-sum ANOVA): $\sum_{c=1}^M \gamma_{c,p}(\omega) \equiv 0$ pointwise on $\Omega$.

### S1.2 Zero-Sketch Proof of Theorem 1A and Balanced Heteroskedastic Moments

**Lemma S1 (Oracle Correlation Ceiling).** Under (R1.1)–(R1.3), let $\mathcal{F}_{\mathrm{bio}} \triangleq \{\hat{f} \in \mathcal{H} : \hat{f}\text{ is }\mathcal{G}_{\mathrm{bio}}\text{-measurable}\}$. Then for every $c \in \mathcal{C}$ and $w \neq w'$:

$$C_{\mathrm{oracle}} \triangleq \sup_{\hat{f} \in \mathcal{F}_{\mathrm{bio}}} \rho_{\mathcal{H}}(\hat{f}, Y_{c,w}) = \sqrt{\frac{\sigma_\mu^2 + \sigma_\gamma^2}{\sigma_Y^2}} = \sqrt{\rho_{\mathcal{H}}(Y_{c,w}, Y_{c,w'})}.$$

*Proof.* Write $s_{c,p} \triangleq \mu_p + \gamma_{c,p} \in \mathcal{F}_{\mathrm{bio}}$, so $\|s_{c,p}\|_{\mathcal{H}}^2 = \sigma_\mu^2 + \sigma_\gamma^2$ by (R1.2). By the tower property and (R1.1), for every $\hat{f} \in \mathcal{F}_{\mathrm{bio}}$, $\langle \hat{f}, u_w + e_{c,w} \rangle_{\mathcal{H}} = \frac{1}{G}\sum_{g=1}^G \mathbb{E}[\hat{f}_g \mathbb{E}[u_{w,g} + e_{c,w,g} \mid \mathcal{G}_{\mathrm{bio}}]] = 0$. Setting $\hat{f} = s_{c,p}$ and using $\langle u_w, e_{c,w} \rangle_{\mathcal{H}} = 0$ gives $\|Y_{c,w}\|_{\mathcal{H}}^2 = \sigma_Y^2 > 0$. If $\sigma_\mu^2 + \sigma_\gamma^2 = 0$, then $s_{c,p} = 0$ in $\mathcal{H}$ and $\langle \hat{f}, Y_{c,w} \rangle_{\mathcal{H}} = 0$ for all $\hat{f} \in \mathcal{F}_{\mathrm{bio}}$. If $\sigma_\mu^2 + \sigma_\gamma^2 > 0$, Cauchy–Schwarz yields $\rho_{\mathcal{H}}(\hat{f}, Y_{c,w}) = \langle \hat{f}, s_{c,p} \rangle_{\mathcal{H}} / (\|\hat{f}\|_{\mathcal{H}}\sigma_Y) \le \|s_{c,p}\|_{\mathcal{H}}/\sigma_Y = \sqrt{(\sigma_\mu^2 + \sigma_\gamma^2)/\sigma_Y^2}$, with equality at $\hat{f}^* = s_{c,p}$. Finally, for $w \neq w'$, $\langle Y_{c,w}, Y_{c,w'} \rangle_{\mathcal{H}} = \|s_{c,p}\|_{\mathcal{H}}^2 = \sigma_\mu^2 + \sigma_\gamma^2$, giving $\rho_{\mathcal{H}}(Y_{c,w}, Y_{c,w'}) = C_{\mathrm{oracle}}^2$. $\square$

**Proof of Theorem 1A (Both Regimes and Exact Disjoint-Well Drop).** Expand $\bar{Y}_{-c,w} = \mu_p + \bar{\gamma}_{-c,p} + u_w + \bar{e}_{-c,w}$, where $\|\bar{e}_{-c,w}\|_{\mathcal{H}}^2 = \eta_M^2(M-1)\sigma_{e,\mathrm{eff}}^2 = \eta_M\sigma_{e,\mathrm{eff}}^2$ and $\langle \bar{e}_{-c,w}, e_{c,w} \rangle_{\mathcal{H}} = 0$.

- *Regime I (Random Effects)*: $\|\bar{\gamma}_{-c,p}\|_{\mathcal{H}}^2 = \eta_M\sigma_\gamma^2$ and $\langle \bar{\gamma}_{-c,p}, \gamma_{c,p} \rangle_{\mathcal{H}} = 0$. Hence $\|\bar{Y}_{-c,w}\|_{\mathcal{H}}^2 = D_1 \triangleq \sigma_\mu^2 + \eta_M\sigma_\gamma^2 + \sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2 > 0$ and $\langle \bar{Y}_{-c,w}, Y_{c,w} \rangle_{\mathcal{H}} = \sigma_\mu^2 + \sigma_u^2 \ge 0$, so $\rho_{\mathrm{same}}^{\mathrm{RE}} = (\sigma_\mu^2 + \sigma_u^2)/\sqrt{\sigma_Y^2 D_1}$. Canceling $1/\sigma_Y > 0$ and squaring non-negative terms yields $\rho_{\mathrm{same}}^{\mathrm{RE}} > C_{\mathrm{oracle}} \iff (\sigma_\mu^2 + \sigma_u^2)^2 / D_1 > \sigma_\mu^2 + \sigma_\gamma^2$. For the disjoint-well estimator $\bar{Y}_{-c,-w} = \frac{1}{W-1}\sum_{w' \neq w} \bar{Y}_{-c,w'}$, cross-well independence of $u_{w'}$ and $\bar{e}_{-c,w'}$ scales their squared norms by $(W-1)^{-1}$ while eliminating $u_w$ from the inner product, yielding $\langle \bar{Y}_{-c,-w}, Y_{c,w} \rangle_{\mathcal{H}} = \sigma_\mu^2$ and

$$\rho_{\mathrm{disjoint}}^{\mathrm{RE}} = \frac{\sigma_\mu^2}{\sqrt{\sigma_Y^2 \left[\sigma_\mu^2 + \eta_M\sigma_\gamma^2 + (\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)/(W-1)\right]}} \le \frac{\sigma_\mu^2}{\sigma_Y^2} \le C_{\mathrm{oracle}}^2 \le C_{\mathrm{oracle}}.$$

- *Regime II (Zero-Sum ANOVA)*: Pointwise $\sum_{c'=1}^M \gamma_{c',p} = 0$ implies $\bar{\gamma}_{-c,p} = -\eta_M\gamma_{c,p}$, so $\|\bar{\gamma}_{-c,p}\|_{\mathcal{H}}^2 = \eta_M^2\sigma_\gamma^2$ and $\langle \bar{\gamma}_{-c,p}, \gamma_{c,p} \rangle_{\mathcal{H}} = -\eta_M\sigma_\gamma^2$. Setting $D_2 \triangleq \sigma_\mu^2 + \sigma_u^2 + \eta_M^2\sigma_\gamma^2 + \eta_M\sigma_{e,\mathrm{eff}}^2 > 0$ and $z \triangleq \sigma_\mu^2 + \sigma_u^2 - \eta_M\sigma_\gamma^2 \in \mathbb{R}$, $\rho_{\mathrm{same}}^{\mathrm{AN}} = z / \sqrt{\sigma_Y^2 D_2}$. Since $R_0 = \sqrt{\sigma_\mu^2 + \sigma_\gamma^2} \ge 0$, $z/\sqrt{D_2} > R_0$ fails whenever $z \le 0$ and is equivalent to $(z)_+^2/D_2 > R_0^2$ when $z > 0$. Analogously, $\rho_{\mathrm{disjoint}}^{\mathrm{AN}}$ drops $\sigma_u^2$ from the numerator and scales well noise by $(W-1)^{-1}$:

$$\rho_{\mathrm{disjoint}}^{\mathrm{AN}} = \frac{\sigma_\mu^2 - \eta_M\sigma_\gamma^2}{\sqrt{\sigma_Y^2 \left[\sigma_\mu^2 + \eta_M^2\sigma_\gamma^2 + (\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)/(W-1)\right]}}.$$

Under null drug activity ($\sigma_\mu^2 = \sigma_\gamma^2 = 0$), both regimes yield $\rho_{\mathrm{same}} = \sigma_u^2 / \sqrt{(\sigma_u^2 + \sigma_{e,\mathrm{eff}}^2)(\sigma_u^2 + \eta_M\sigma_{e,\mathrm{eff}}^2)} > 0$ whenever $\sigma_u^2 > 0$. Both super-ceiling inequalities converge to $\sigma_u^2 > \sigma_\gamma^2$ as $M \to \infty$, and under bounded fourth moments and weak pathway block covariance, Chebyshev's inequality and the Delta method give $|\hat{r}_G - \rho_{\mathcal{H}}| = O_p(G^{-1/2})$. $\square$

**Proposition S2 (Balanced Heteroskedastic Moment Unbiasedness & Non-REML Boundary).** On a balanced panel ($M \ge 2, W \ge 2$) with cell-count-scaled residual error $e_{c,w} \sim (0, \sigma_e^2/N_{c,w})$, let $h_w \triangleq \frac{1}{M}\sum_{c=1}^M N_{c,w}^{-1}$ ($\sigma_{e,\mathrm{eff}}^2 = \frac{\sigma_e^2}{W}\sum_{w=1}^W h_w$), $\bar{Y}_w \triangleq \frac{1}{M}\sum_{c=1}^M Y_{c,w}$, $s_w \triangleq \frac{1}{M-1}\sum_{c=1}^M \|Y_{c,w} - \bar{Y}_w\|^2$, and $V_{\mathrm{well}} \triangleq \frac{1}{W-1}\sum_{w=1}^W \|\bar{Y}_w - \bar{Y}\|^2$. Then $\mathbb{E}[s_w] = \sigma_\gamma^2 + \sigma_e^2 h_w$ and $\mathbb{E}[V_{\mathrm{well}}] = \sigma_u^2 + \frac{\sigma_\gamma^2}{M} + \frac{\sigma_e^2}{MW}\sum_{w=1}^W h_w$. When $\operatorname{Var}_w(h_w) > 0$ and $W \ge 5$, OLS of $s_w$ on $(1, h_w)$ yields unbiased method-of-moments estimators $(\hat{\sigma}_\gamma^2, \hat{\sigma}_e^2, \hat{\sigma}_u^2)$; when $h_w$ is constant across wells, $\sigma_\gamma^2$ and $\sigma_e^2$ are non-identifiable; when $W < 5$ (e.g., $W=2$ in `Tahoe-100M`), two-point OLS requires non-negative moment projection (`stabilized_variance_components_v34`). At fixed $M$, $\operatorname{Var}(\hat{\sigma}_\gamma^2) = O(1/M)$ does not shrink with $W$.

### S1.3 Zero-Sketch Proof of Theorem 1B and Noisy Floor Risk Separation

**Proof of Theorem 1B (Staircase Rank Lower Bound and Convex Floor Contraction).** Relabel the homogeneous subpanel and staircase genes as $c_i = i, g_j = j$ ($1 \le i,j \le K$), with $\alpha_i(p) = \alpha(p) > 0$ and $b_{i,j} < \alpha(p)d_j \iff i \le j$. Extract $\widetilde{\Gamma} \triangleq \Gamma^{(p)}_{1:K, 1:K-1} \in \mathbb{R}^{K \times (K-1)}$, where $\Gamma^{(p)}_{\cdot, j} = \Delta^{(p)}_{\cdot, j} - \bar{\Delta}_j \mathbf{1}_M$ and $\bar{\Delta}_j = \frac{1}{M}\sum_{c=1}^M \Delta_{c,p,j}$ averages over all $M$ lines (including arbitrary $\alpha_c(p)$ on the remaining $M-K$ lines). Define the forward row-difference operator $L \in \mathbb{R}^{(K-1)\times K}$ by $(Lz)_k = z_{k+1} - z_k$. Because $L\mathbf{1}_K = 0$, $D \triangleq L\widetilde{\Gamma} = L\Delta^{(p)}_{1:K, 1:K-1} \in \mathbb{R}^{(K-1)\times(K-1)}$ annihilates $\bar{\Delta}_j$ identically. For $k > j$, $k+1 > k > j \implies b_{k,j}, b_{k+1,j} \ge \alpha(p)d_j \implies \Delta_{k,p,j} = \Delta_{k+1,p,j} = -\alpha(p)d_j \implies D_{k,j} = 0$. For $k = j$, $b_{j,j} < \alpha(p)d_j \le b_{j+1,j} \implies \Delta_{j,p,j} = -b_{j,j}$ and $\Delta_{j+1,p,j} = -\alpha(p)d_j \implies D_{j,j} = b_{j,j} - \alpha(p)d_j < 0$. Thus $D$ is upper triangular with strictly negative diagonal, $\det(D) = \prod_{j=1}^{K-1}(b_{j,j} - \alpha(p)d_j) \neq 0$, and $K - 1 = \operatorname{rank}(D) \le \operatorname{rank}(\widetilde{\Gamma}) \le \operatorname{rank}(\Gamma^{(p)})$. By Eckart–Young–Mirsky, any rank-$r$ ($r < K-1$) approximation $\widehat{\Gamma}$ satisfies $\|\Gamma^{(p)} - \widehat{\Gamma}\|_F^2 \ge \sum_{k=r+1}^{K-1}\sigma_k^2(\Gamma^{(p)}) > 0$. Finally, since $\Delta_{c^*,p} \in \mathcal{K}_{c^*} \triangleq \prod_{g=1}^G [-b_{c^*,g}, +\infty)$ is a closed convex cone translate, the obtuse-angle inequality $\langle \mathcal{P}_{\mathcal{K}_{c^*}}(\hat{z}) - \hat{z}, \Delta_{c^*,p} - \mathcal{P}_{\mathcal{K}_{c^*}}(\hat{z}) \rangle \ge 0$ gives:

$$\|\hat{z} - \Delta_{c^*,p}\|_2^2 \ge \|\mathcal{P}_{\mathcal{K}_{c^*}}(\hat{z}) - \Delta_{c^*,p}\|_2^2 + \sum_{g:\hat{z}_g < -b_{c^*,g}}(-b_{c^*,g} - \hat{z}_g)^2,$$

eliminating all $b_{c^*,g} + \hat{z}_g < 0$ violations with zero free parameters. $\square$

**Proposition S3 (Noisy Basal Floor Bias, Silent Symmetry, and Pooled EB Risk Separation).** Let $\hat{b}_{c,g} = b_{c,g} + \varepsilon_{c,g}$ with $\mathbb{E}[\varepsilon_{c,g}] = 0$ and $\operatorname{Var}(\varepsilon_{c,g}) = v_g = \sigma_g^2/N_c$, and write $\phi_x(u) = \max(x, -u)$.
1. *Conditional Jensen Shift under Hypothesis (H1): $x_g \perp \varepsilon_{c^*,g}$*: Because $u \mapsto \phi_x(u)$ is convex and $1$-Lipschitz, $0 \le \mathbb{E}[\phi_{x_g}(\hat{b}_{c^*,g}) \mid x_g] - \phi_{x_g}(b_{c^*,g}) \le \mathbb{E}|\varepsilon_{c^*,g}| \le \sqrt{v_g}$. When $x_g$ depends on $\hat{b}_{c^*,g}$, H1 need not hold and sign reversal is possible.
2. *True Silent Genes ($b_{c^*,g} = 0$, $\Delta_{c^*,p,g} = 0$)*: Under $x_g \ll -|\hat{b}_{c^*,g}|$ with Gaussian noise, $\hat{P}_g = -\varepsilon_{c^*,g}$ has symmetric zero mean $\mathbb{E}[\hat{P}_g] = 0$ and absolute noise floor $\mathbb{E}|\hat{P}_g| = \sigma_g\sqrt{2/(\pi N_c)}$.
3. *Bayes vs. Frequentist EB Shrinkage*: Under gene-centered conjugate pooling $b_{c,g} \sim \mathcal{N}(\mu_g, \tau^2)$ with control-only $\hat{\mu}_g = \frac{1}{M}\sum_{c=1}^M \hat{b}_{c,g}$ and $\hat{\tau}^2 = \max(0, \frac{1}{G}\sum_{g=1}^G \widehat{\operatorname{Var}}_c(\hat{b}_{\cdot,g}) - \bar{v})$, $\tilde{b}_{c,g} = \kappa_g \hat{b}_{c,g} + (1-\kappa_g)\mu_g$ ($\kappa_g = \tau^2/(\tau^2 + v_g) \in (0,1)$) achieves strict *integrated Bayes MSE shrinkage* $\mathbb{E}_{b,\varepsilon}[(\tilde{b}_{c,g} - b_{c,g})^2] = \kappa_g v_g < v_g$, whereas frequentist MSE at fixed $b$ equals $\kappa_g^2 v_g + (1-\kappa_g)^2(\mu_g - b)^2$ (improving over $v_g$ iff $|\mu_g - b| \le \sqrt{v_g(1+\kappa_g)/(1-\kappa_g)}$).

### S1.4 Step-FDP Breakdown Counterexamples and Five-Step Proof of Theorem 1C

**Proposition S4 (Closed-Interval and Monotonized `gCRC` Finite-Sample Breakdown).**
1. *Closed-Interval Failure*: Take $G=1, \mathcal{H}_0=\{1\}$, $s_1 \equiv 2.0$, $\alpha = 0.20, n = 10$. Under $\{s_g \ge \lambda\}$, $\overline{\mathrm{FDP}}^{\mathrm{closed}}(\lambda) = \mathbf{1}\{\lambda \le 2.0\}$, so $\{\lambda : (10\overline{\mathrm{FDP}}^{\mathrm{closed}}(\lambda)+1)/11 \le 0.20\} = (2.0, +\infty)$ has infimum $\hat{\lambda} = 2.0$, yielding $\widehat{S}_{2.0}^{\mathrm{closed}} = \{1\}$ and test $\mathrm{FDP} = 1.00 \gg 0.20$.
2. *Empirical-Risk Monotonized `gCRC` Breakdown ($G=100, n+1=3$)*: Define $\hat{\lambda}_+ \triangleq \inf\{ \lambda_0 \in \Lambda : \forall \lambda \ge \lambda_0,\ \frac{1}{n+1}(\sum_{i=1}^{n}\mathrm{FDP}_i(\lambda) + 1) \le \alpha \}$ on $\Lambda = \{1, 2, 3, 5\}$ at $\alpha = 0.685$ ($3\alpha - 1 = 1.055$), with three exchangeable 100-gene wells under strict-open $\{s_{i,g} > \lambda\}$:
   - Well 1: $6$ TP at $2.5$, $5$ FP at $2.5$, $89$ FP at $1.5 \implies \mathrm{FDP}_1 = (0.94, 5/11, 0, 0)$ ($L_1 = \mathrm{FDP}_1$).
   - Well 2: $55$ TP at $1.5$, $44$ FP at $1.5$, $1$ FP at $2.5 \implies \mathrm{FDP}_2 = (0.45, 1.00, 0, 0)$ ($L_2 = (1.00, 1.00, 0, 0)$).
   - Well 3: $19$ TP at $2.5$, $36$ TP at $1.5$, $44$ FP at $1.5$, $1$ FP at $3.5 \implies \mathrm{FDP}_3 = (0.45, 0.05, 1.00, 0)$ ($L_3 = (1.00, 1.00, 1.00, 0)$).

   Across all $3!$ permutations:
   - Well 1 test: $\mathrm{FDP}_2 + \mathrm{FDP}_3 = (0.90, 1.05, 1.00, 0) \le 1.055 \implies \hat{\lambda}_+ = 1 \implies \mathrm{FDP}_1(1) = 0.94$ (whereas $L_2 + L_3 = (2.00, 2.00, 1.00, 0) \le 1.055 \implies \hat{\lambda}_{\mathrm{env}} = 3 \implies \mathrm{FDP}_1(3) = 0$).
   - Well 2 test: $\mathrm{FDP}_1 + \mathrm{FDP}_3$ at $\lambda \ge 2$ is $(5/11 + 0.05, 1.00, 0) \le 1.055 \implies \hat{\lambda}_+ = 2 \implies \mathrm{FDP}_2(2) = 1.00$ (whereas $L_1 + L_3 = (1.94, 16/11, 1.00, 0) \implies \hat{\lambda}_{\mathrm{env}} = 3 \implies \mathrm{FDP}_2(3) = 0$).
   - Well 3 test: $\mathrm{FDP}_1 + \mathrm{FDP}_2$ at $\lambda \ge 3$ is $(0, 0) \le 1.055 \implies \hat{\lambda}_+ = 3 \implies \mathrm{FDP}_3(3) = 1.00$ (and $L_1 + L_2 = (1.94, 16/11, 0, 0) \implies \hat{\lambda}_{\mathrm{env}} = 3 \implies \mathrm{FDP}_3(3) = 1.00$).

   Thus $\mathbb{E}[\mathrm{FDP}_{\mathrm{test}}(\hat{\lambda}_+)] = (0.94 + 1.00 + 1.00)/3 = \mathbf{0.980 \gg 0.685}$, whereas compactified per-sample envelope CRC yields $(0 + 0 + 1)/3 = \mathbf{0.333 \le 0.685}$.

**Five-Step Tie-Free Proof of Theorem 1C on $\overline{\mathbb{R}} = [-\infty, +\infty]$.**
Sort distinct finite gene scores of well $i$ as $-\infty = t_0 < t_1 < \dots < t_m < t_{m+1} = +\infty$. Under strict-open $\widehat{S}_\lambda(i) = \{g : s_{i,g} > \lambda\}$, $\mathrm{FDP}_i(\lambda)$ and $L_i(\lambda) = \sup_{\lambda' \in [\lambda, +\infty]} \mathrm{FDP}_i(\lambda')$ are constant on $[t_k, t_{k+1})$ ($0 \le k \le m-1$, including $\lambda = -\infty$) and $0$ on $[t_m, +\infty]$, hence non-increasing, everywhere right-continuous on $\overline{\mathbb{R}}$, and bounded by $B(\lambda) = \mathbf{1}\{\lambda < +\infty\}$ ($L_i(+\infty) = B(+\infty) = 0$).
1. *Infimum Attainability & $+\infty$ Abstention*: For $W_n(x) > 0$, $G_n(\lambda) = \sum_{i=1}^n \hat{w}(x_i)L_i(\lambda) + \hat{w}(x)B(\lambda)$ satisfies $G_n(+\infty) = 0 \le \alpha W_n(x)$ and is right-continuous, so $G_n(\hat{\lambda}) \le \alpha W_n(x)$. Whenever $\hat{w}(x)/W_n(x) > \alpha$, every finite $\lambda < +\infty$ has $G_n(\lambda) \ge \hat{w}(x) > \alpha W_n(x)$, forcing $\hat{\lambda}(Z_{1:n}; x) = +\infty$ ($\widehat{S}_{+\infty} = \emptyset$).
2. *Scale Invariance*: For $\tilde{w}(x) = \hat{w}(x)/\mathbb{E}_{P_{\mathrm{cal}}}[\hat{w}(X)]$ ($\mathbb{E}_{P_{\mathrm{cal}}}[\tilde{w}(X)] = 1$) and $dQ_{\mathrm{test}} = \tilde{w}\,dP_{\mathrm{cal}}$, $\hat{\lambda}(Z_{1:n}; x)$ is invariant to replacing $\hat{w}$ with $\tilde{w}$.
3. *Symmetric Oracle Threshold Dominance*: Define $\lambda^*(z_{1:n+1}) = \inf\{\lambda \in \overline{\mathbb{R}} : \sum_{k=1}^{n+1}\tilde{w}(x_k)L_k(\lambda) \le \alpha \sum_{k=1}^{n+1}\tilde{w}(x_k)\}$ ($\lambda^* = +\infty$ if sum is $0$). Right-continuity ensures feasibility at $\lambda^*$, and $L_{n+1} \le B$ gives $\lambda^*(z_{1:n+1}) \le \hat{\lambda}(z_{1:n}; x_{n+1})$, so monotonicity gives $\tilde{w}(x_{n+1})L_{n+1}(\hat{\lambda}(z_{1:n}; x_{n+1})) \le \tilde{w}(x_{n+1})L_{n+1}(\lambda^*(z_{1:n+1}))$.
4. *Fubini Coordinate Transposition (Zero Tie-Free Assumption)*: Under $(Z_1, \dots, Z_{n+1}) \stackrel{\mathrm{i.i.d.}}{\sim} P_{\mathrm{cal}}$, every transposition $\tau_k$ swapping $k$ and $n+1$ preserves both $P_{\mathrm{cal}}^{n+1}$ and $\lambda^*$, so averaging over $k=1,\dots,n+1$ yields $\mathbb{E}_{P_{\mathrm{cal}}^n \otimes Q_{\mathrm{test}}}[L_{n+1}(\hat{\lambda}(Z_{1:n}; \widetilde{X}_{n+1}))] \le \frac{1}{n+1}\mathbb{E}_{P_{\mathrm{cal}}^{n+1}}[\sum_{k=1}^{n+1} \tilde{w}(X_k)L_k(\lambda^*(Z_{1:n+1}))] \le \alpha$.
5. *Total-Variation Shift Coupling*: $\mathrm{FDP}_{n+1} \le L_{n+1} \in [0, 1]$ and variational duality yield $\mathbb{E}_{P_{\mathrm{cal}}^n \otimes P_{\mathrm{test}}}[\mathrm{FDP}_{n+1}(\hat{\lambda})] \le \alpha + d_{\mathrm{TV}}(P_{\mathrm{test}}, Q_{\mathrm{test}})$. $\square$

---

## S2. Frozen Backbone Specifications, Leakage Safeguards, and Selected Hyperparameters

1. **Duplicate gene symbol resolution**: In `Replogle` Level 2 ($7,049$ shared genes), duplicate gene symbols retain the probe with maximum `var['std']`, breaking exact ties lexicographically by Ensembl ID ($2$ symbol collisions removed in `K562`, $1$ in `RPE1`).
2. **SCNet DCU extraction & container lock**: `scGPT` (`TransformerModel`, 12 layers, 8 heads, 512-d, 51 bins, `max_seq_len=1200`, `60,697` vocab, `use_fast_transformer=False`, `fp32`; Slurm `130149296`, `274.727 s`, `0.076313 GPUh`) and `SE-600M` (`StateEmbeddingModel`, 16 layers, 16 heads, `d_model=2048`, ESM-2 `5120`-d, pure-PyTorch SDPA in `fp16`, golden parity diff `8.56e-05`; Slurm `130149007`, `2547.204 s`, `0.707557 GPUh`) were extracted under Apptainer SIF `65137da0...` (`0.78387 GPUh` total).
3. **Fit-centered Arc VCC H1 cosine shift**: To prevent `ARC_H1_VAL` embedding leakage into weight kernels, $d_{\cos}$ is computed in fit-centered ESM-2 target-embedding space relative to the `28` calibration targets, classifying `36/44` validation targets as far-shifted ($d_{\cos} > 0.5$; vs. `28/44` in the expression-space manifest summary).

**Table S1. Per-panel selected hyperparameters across all 15 `(panel × backbone)` Phase D confirmatory runs** (22 learnable scalars in `A2+A3` under a 30-scalar cap).

| Panel | Backbone | `B0` Ridge $\lambda$ | Top-$K$ | `A3` Reg. | WCRC BW mult | Max weight | Min sel. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Replogle K562->RPE1` | `pca_hvg` | 100 | 250 | 0.0001 | 1.25 | 5.0 | 3 |
| `Replogle K562->RPE1` | `scgpt` | 1,000 | 250 | 0.01 | 1.25 | 5.0 | 3 |
| `Replogle K562->RPE1` | `se600m` | 5,000 | 250 | 10.0 | 1.25 | 5.0 | 5 |
| `Replogle RPE1->K562` | `pca_hvg` | 10 | 50 | 10.0 | 0.35 | 5.0 | 5 |
| `Replogle RPE1->K562` | `scgpt` | 1,000 | 50 | 0.0001 | 0.85 | 5.0 | 3 |
| `Replogle RPE1->K562` | `se600m` | 5,000 | 25 | 0.0001 | 0.35 | 5.0 | 3 |
| `X-Atlas HCT116->HEK293T` | `pca_hvg` | 5,000 | 250 | 10.0 | 0.35 | 5.0 | 3 |
| `X-Atlas HCT116->HEK293T` | `scgpt` | 20,000 | 250 | 10.0 | 0.35 | 5.0 | 3 |
| `X-Atlas HCT116->HEK293T` | `se600m` | 100,000 | 250 | 10.0 | 0.35 | 5.0 | 3 |
| `X-Atlas HEK293T->HCT116` | `pca_hvg` | 1,000 | 10 | 10.0 | 0.35 | 5.0 | 3 |
| `X-Atlas HEK293T->HCT116` | `scgpt` | 20,000 | 250 | 0.0001 | 0.85 | 5.0 | 3 |
| `X-Atlas HEK293T->HCT116` | `se600m` | 100,000 | 100 | 0.0001 | 0.35 | 5.0 | 3 |
| `Arc VCC H1->H1_VAL` | `pca_hvg` | 1,000 | 2,000 | 10.0 | 0.35 | 5.0 | 3 |
| `Arc VCC H1->H1_VAL` | `scgpt` | 100,000 | 2,000 | 0.001 | 0.35 | 5.0 | 3 |
| `Arc VCC H1->H1_VAL` | `se600m` | 100,000 | 2,000 | 0.001 | 0.35 | 5.0 | 3 |

---

## S3. Complete 15-Panel × 7-Row, 4-Quadrant, and Official `cell-eval2` Audits

Exact machine-readable companion CSVs are located in `manuscripts/v3_5_wellsafe_tables/` (`table1`–`table5`, 105 confirmatory rows + 21 `cell-eval2` rows + 8 Replogle L1 rows + 36 Gate Verdict / Gate 0 audit rows). Tables S2–S4 summarize the 4-quadrant failure of `A3`, the far-shift conformal comparison (`A4` vs `A5` vs `Full`), and the full `cell-eval2` breakdown.

**Table S2. Complete 4-quadrant slope audit (`A1 -> A3`) and silent-gene physical floor elimination across all 15 pairs.**

| Panel | Backbone | Silent ($b\le 0.05$) | `B0->A1/A3` viol. | Up×Hi (`A1->A3`) | Up×Lo (`A1->A3`) | Dn×Hi (`A1->A3`) | Dn×Lo (`A1->A3`) | Up×Hi Rel. Gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Replogle K->R` | `pca_hvg` | 0 | $0\to 0$ | $0.4563\to 0.4349$ | $0.3026\to 0.2881$ | $0.5456\to 0.5208$ | $-0.0444\to -0.0435$ | $-4.69\%$ |
| `Replogle K->R` | `scgpt` | 0 | $0\to 0$ | $0.3660\to 0.3626$ | $0.2036\to 0.2006$ | $0.4604\to 0.4571$ | $-0.1213\to -0.1199$ | $-0.93\%$ |
| `Replogle K->R` | `se600m` | 0 | $0\to 0$ | $0.3979\to 0.3958$ | $0.2243\to 0.2227$ | $0.5184\to 0.5161$ | $-0.1957\to -0.1933$ | $-0.53\%$ |
| `Replogle R->K` | `pca_hvg` | 0 | $0\to 0$ | $0.1700\to 0.1670$ | $0.0716\to 0.0708$ | $0.3775\to 0.3744$ | $-0.9353\to -0.9314$ | $-1.80\%$ |
| `Replogle R->K` | `scgpt` | 0 | $0\to 0$ | $0.1245\to 0.1234$ | $0.0367\to 0.0363$ | $0.1885\to 0.1883$ | $-0.4872\to -0.4832$ | $-0.91\%$ |
| `Replogle R->K` | `se600m` | 0 | $0\to 0$ | $0.1568\to 0.1555$ | $0.0465\to 0.0461$ | $0.3535\to 0.3544$ | $-0.6185\to -0.6118$ | $-0.87\%$ |
| `X-Atlas H->K` | `pca_hvg` | 10,524 | $915\to 0$ | $0.0879\to 0.0821$ | $0.0045\to 0.0047$ | $0.0654\to 0.0613$ | $0.1064\to 0.1007$ | $-6.57\%$ |
| `X-Atlas H->K` | `scgpt` | 10,524 | $482\to 0$ | $0.1223\to 0.1152$ | $0.0066\to 0.0071$ | $0.0865\to 0.0821$ | $0.1988\to 0.1775$ | $-5.82\%$ |
| `X-Atlas H->K` | `se600m` | 10,524 | $232\to 0$ | $0.1117\to 0.1060$ | $0.0035\to 0.0042$ | $0.0835\to 0.0795$ | $0.1678\to 0.1555$ | $-5.11\%$ |
| `X-Atlas K->H` | `pca_hvg` | 11,729 | $9,199\to 0$ | $0.0217\to 0.0158$ | $0.0085\to 0.0081$ | $0.0161\to 0.0119$ | $0.0000\to 0.0000$ | $-27.22\%$ |
| `X-Atlas K->H` | `scgpt` | 11,729 | $1,138\to 0$ | $0.0160\to 0.0132$ | $0.0067\to 0.0066$ | $0.0112\to 0.0099$ | $0.0000\to 0.0000$ | $-17.25\%$ |
| `X-Atlas K->H` | `se600m` | 11,729 | $863\to 0$ | $0.0146\to 0.0126$ | $0.0056\to 0.0056$ | $0.0077\to 0.0068$ | $0.0000\to 0.0000$ | $-13.52\%$ |
| `Arc VCC H1` | `pca_hvg` | 1,848 | $0\to 0$ | $0.0122\to 0.0121$ | $0.0253\to 0.0252$ | $0.0205\to 0.0204$ | $0.0043\to 0.0042$ | $-0.68\%$ |
| `Arc VCC H1` | `scgpt` | 1,848 | $0\to 0$ | $0.0153\to 0.0153$ | $0.0264\to 0.0264$ | $0.0160\to 0.0161$ | $0.0030\to 0.0030$ | $+0.09\%$ |
| `Arc VCC H1` | `se600m` | 1,848 | $140\to 0$ | $0.0141\to 0.0141$ | $0.0260\to 0.0262$ | $0.0170\to 0.0173$ | $-0.0027\to -0.0026$ | $+0.44\%$ |

**Table S3. Far-shift ($d_{\cos} > 0.5$, $\alpha = 0.10$) comparison between `A3` Top-$K$, `A4/A5` (LTT/gCRC), and `Full WellSafe-Cell` across all 15 runs.**

| Panel ($n_{\mathrm{far}}$) | Backbone | `A3` $r_{\mathrm{pool}}$ | `A3` Top-$K$ FDP | `A4/A5` Mean FDP | `A4/A5` Pooled FDP | `A4/A5` Abs. | `Full` Mean FDP | `Full` Pooled FDP (`FP/Sel`) | `Full` Abs. ($n_{\mathrm{abs}}$) | Med. ESS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Replogle K->R` (465) | `pca_hvg` | 0.6847 | 0.4392 | 0.0792 | 0.1006 | 0.3247 | 0.0709 | 0.0967 (521/5,389) | 0.3978 (185) | 454.0 |
| `Replogle K->R` (465) | `scgpt` | 0.6261 | 0.4543 | 0.0583 | 0.1114 | 0.5226 | 0.0546 | 0.1119 (242/2,162) | 0.5462 (254) | 460.3 |
| `Replogle K->R` (465) | `se600m` | 0.6717 | 0.4457 | 0.0703 | 0.0905 | 0.3978 | 0.0570 | 0.0978 (401/4,102) | 0.5075 (236) | 459.0 |
| `Replogle R->K` (295) | `pca_hvg` | 0.4728 | 0.9027 | 0.0000 | 0.0000 | 1.0000 | 0.0034 | 1.0000 (5/5) | 0.9966 (294) | 52.9 |
| `Replogle R->K` (295) | `scgpt` | 0.4055 | 0.9211 | 0.0000 | 0.0000 | 1.0000 | 0.0023 | 0.6667 (2/3) | 0.9966 (294) | 235.8 |
| `Replogle R->K` (295) | `se600m` | 0.4784 | 0.8729 | 0.0000 | 0.0000 | 1.0000 | 0.0079 | 0.5833 (7/12) | 0.9864 (291) | 58.5 |
| `X-Atlas H->K` (548) | `pca_hvg` | 0.1961 | 0.9814 | 0.0036 | 0.7500 | 0.9945 | 0.0018 | 1.0000 (3/3) | 0.9982 (547) | 194.3 |
| `X-Atlas H->K` (548) | `scgpt` | 0.1919 | 0.9837 | 0.0018 | 0.5000 | 0.9964 | 0.0000 | 0.0000 (0/0) | 1.0000 (548) | 185.6 |
| `X-Atlas H->K` (548) | `se600m` | 0.2068 | 0.9814 | 0.0109 | 0.8182 | 0.9854 | 0.0000 | 0.0000 (0/0) | 1.0000 (548) | 193.6 |
| `X-Atlas K->H` (463) | `pca_hvg` | 0.0592 | 0.9948 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 (0/0) | 1.0000 (463) | 159.2 |
| `X-Atlas K->H` (463) | `scgpt` | 0.0839 | 0.9979 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 (0/0) | 1.0000 (463) | 463.0 |
| `X-Atlas K->H` (463) | `se600m` | 0.0860 | 0.9973 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 (0/0) | 1.0000 (463) | 172.4 |
| `Arc VCC H1` (36) | `pca_hvg` | 0.1632 | 0.6998 | 0.0278 | 1.0000 | 0.9722 | 0.0000 | 0.0000 (0/0) | 1.0000 (36) | 9.25 |
| `Arc VCC H1` (36) | `scgpt` | 0.1694 | 0.6987 | 0.0000 | 0.0000 | 0.9722 | 0.0000 | 0.0000 (0/0) | 1.0000 (36) | 9.11 |
| `Arc VCC H1` (36) | `se600m` | 0.1834 | 0.6883 | 0.0000 | 0.0000 | 0.9722 | 0.0000 | 0.0000 (0/0) | 1.0000 (36) | 9.56 |

**Table S4. Complete 21-row official `cell-eval2` (`v0.22.0`) evaluation on `Arc VCC 2025 H1` (`44/44` targets resolved).**

| Backbone | Row | Jaccard | Rel. vs. `SE+ST` | Sig. MCC | Sig. Recall | Top-50 ov. | LFC NMAE | Dir. Prec. | Dir. Reach | Dir. Fid. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_hvg` | `B0` / `A1` | 0.1405 | $-4.08\%$ | 0.1467 | 0.3261 | 0.0959 | 0.9544 | 0.5971 | 0.0611 | $-0.5248$ |
| `pca_hvg` | `A2` / `A3` | 0.1405 | $-4.08\%$ | 0.1467 | 0.3261 | 0.0959 | 0.9545 | 0.5971 | 0.0611 | $-0.5248$ |
| `pca_hvg` | `A4_unweighted_ltt` | 0.0000 | $-100.0\%$ | $-0.9773$ | 0.0000 | 0.0000 | 0.9545 | 0.0000 | 0.0611 | $-3.4545$ |
| `pca_hvg` | `A5_gcrc` | 0.0000 | $-100.0\%$ | $-0.9773$ | 0.0000 | 0.0000 | 0.9545 | 0.0000 | 0.0611 | $-3.4545$ |
| `pca_hvg` | `Full_WellSafe_Cell` | 0.0000 | $-100.0\%$ | $-1.0000$ | 0.0000 | 0.0000 | 0.9545 | 0.0000 | 0.0611 | 0.0000 |
| `scgpt` | `B0` / `A1` | 0.1412 | $-3.65\%$ | 0.1467 | 0.3180 | 0.1005 | 0.9493 | 0.6019 | 0.0622 | $-0.5179$ |
| `scgpt` | `A2` | 0.1412 | $-3.65\%$ | 0.1467 | 0.3180 | 0.1005 | 0.9494 | 0.6019 | 0.0622 | $-0.5179$ |
| `scgpt` | `A3` | 0.1411 | $-3.66\%$ | 0.1467 | 0.3179 | 0.1000 | 0.9493 | 0.6018 | 0.0622 | $-0.5188$ |
| `scgpt` | `A4_unweighted_ltt` | 0.000023 | $-99.98\%$ | $-0.9766$ | 0.000023 | 0.0000 | 0.9493 | 0.0000 | 0.0622 | $-1.0364$ |
| `scgpt` | `A5_gcrc` | 0.000023 | $-99.98\%$ | $-0.9766$ | 0.000023 | 0.0000 | 0.9493 | 0.0000 | 0.0622 | $-1.0364$ |
| `scgpt` | `Full_WellSafe_Cell` | 0.0000 | $-100.0\%$ | $-1.0000$ | 0.0000 | 0.0000 | 0.9493 | 0.0000 | 0.0622 | 0.0000 |
| `se600m` | `B0 (SE+ST)` / `A1` | 0.1465 | $0.00\%$ | 0.1571 | 0.3378 | 0.1127 | 0.9407 | 0.6134 | 0.0611 | $-0.4844$ |
| `se600m` | `A2` | 0.1465 | $0.00\%$ | 0.1571 | 0.3378 | 0.1127 | 0.9408 | 0.6134 | 0.0611 | $-0.4844$ |
| `se600m` | `A3` | 0.1464 | $-0.07\%$ | 0.1567 | 0.3342 | 0.1118 | 0.9407 | 0.6133 | 0.0610 | $-0.4863$ |
| `se600m` | `A4_unweighted_ltt` | 0.000045 | $-99.97\%$ | $-0.9763$ | 0.000045 | 0.0000 | 0.9407 | 0.0000 | 0.0610 | $-1.0364$ |
| `se600m` | `A5_gcrc` | 0.000045 | $-99.97\%$ | $-0.9763$ | 0.000045 | 0.0000 | 0.9407 | 0.0000 | 0.0610 | $-1.0364$ |
| `se600m` | `Full_WellSafe_Cell` | 0.0000 | $-100.0\%$ | $-1.0000$ | 0.0000 | 0.0000 | 0.9407 | 0.0000 | 0.0610 | 0.0000 |

---

## S4. Historical Gate 0 V3.4 Audit Separation (`Tahoe-100M` and Semi-Synthetic `Batch72`)

Historical `gate_0_v3_4` (`outputs/wellsafe_gate0_v3_4.json`, Protocol V3.4 `GO 6/6`) is retained solely as historical audit evidence and is never mixed into Phase D confirmation counts (`PIVOT 20/24`). Importantly, Phase D established that the V3.4 semi-synthetic `Batch72` pathway-gate gain (`+65.6%` across $36$ panels resampled from $375$ `HEK293T_Batch72` cells) does **not** generalize to genuine unseen-target biological transfers (`-27.2%` to `+0.4%`), and Gate 0 `WCRC` (`77` shifted semi-synthetic perturbations) already exhibited the same divergence between mean FDP (`0.0387`) and pooled FDP (`0.7500`, `18/24` across `23` active perturbations; `54/77` abstained, `0.7013`).

**Table S5. Segregated historical Gate 0 V3.4 criteria and `Batch72` WCRC disclosure (`manuscripts/v3_5_wellsafe_tables/table5_gate_verdict_and_historical_gate0.csv`).**

| Audit Item | Observed Value | Threshold / Context | Verdict |
|---|---:|---:|---|
| `tahoe_disk_gb_max` | 1.2275 GB | $\le 5.0$ GB (`97` Tahoe drugs) | `PASS` (hist.) |
| `tahoe_c_oracle_unit_interval_valid` | `True` ($0/97$ violations vs $60/97$) | `True` | `PASS` (hist.) |
| `tahoe_mosaic_drop_mae_max` | 0.0119 | $\le 0.025$ (V3.3 baseline $0.4069$) | `PASS` (hist.) |
| `real_cell_semisynthetic_theorem_1a_r2_min` | 0.9986 (RE) / 0.9988 (ANOVA) | $\ge 0.90$ ($36$ panels, $375$ cells) | `PASS` (hist.) |
| `unweighted_shift_fdp_violation_observed` | `True` ($0.1990 > 0.10$) | `True` ($2,231$ X-Atlas perts) | `PASS` (hist.) |
| `per_perturbation_weighted_crc_far_fdp_max_at_alpha_0_10` | 0.0387 | $\le 0.12$ ($77$ shifted semi-syn.) | `PASS` (hist.) |
| `batch72_wcrc_pooled_fdp` (disclosure) | 0.7500 (`18/24`) | `abs = 0.7013` ($54/77$), `ESS = 12.05` | Disclosed |

---

## S5. Gate 1 Criterion Verdict and Cryptographic Provenance Registry

**Table S6. Phase D confirmatory gate evaluation (`gate_1_frozen_model_confirmation_v3_5` = `PIVOT 20/24 passed, 0 BLOCKED`).**

| Category / Criterion | Observed Value | Operator / Threshold | Passed |
|---|---:|---:|---|
| Preconditions 0–11 + Reviewed Model Identity + Checkpoints (17 checks) | Pinned hashes, Slurm, `0.78387 GPUh`, `3011.963 s` | All exact manifest/Slurm checks | `True` (17/17) |
| `a1_naive_floor_clip_must_be_explicit_baseline` | `True` | `== True` | `True` |
| `downregulated_silent_gene_false_deg_reduction_min_relative` | `1.0` (`100%` cleared) | `>= 0.80` | `True` |
| `far_perturbation_empirical_fdp_max_at_alpha_0_10` (Mean FDP) | `0.07086` (`PCA-HVG K->R`) | `<= 0.12` | `True` |
| `upregulated_deg_residual_slope_gain_over_a1_min_relative` (`A3`) | `-0.2722` (min across 15 pairs) | `>= 0.25` | `False` |
| `far_perturbation_pooled_fdp_max_at_alpha_0_10` | `1.0` (`Replogle R->K`, `X-Atlas H->K`) | `<= 0.12` | `False` |
| `far_perturbation_abstention_rate_max` | `1.0` (`X-Atlas`, `Arc`) | `<= 0.85` | `False` |
| `cell_eval2_jaccard_relative_gain_over_se_st_min` | `-1.0` (`Full 0.0000` vs `SE+ST 0.1465`) | `>= 0.35` | `False` |

**Table S7. Cryptographic SHA256 and SCNet provenance ledger (`configs/model_identity_v3_5.json` & `.cache_local/wellsafe_gate1_confirmation_v3_5.json`).**

| Artifact / Field | Recorded Value / SHA256 |
|---|---|
| `input_manifest_sha256` (21 files) | `566c4a52ff7a39b0a10c8d9d4912584162cd2f36452c129a6fab2e74c5099f1d` |
| `model_manifest_sha256` (2 checkpoints) | `11ff648616f09e68e511276a301c21f5c11d26aa43df9a09695cd8bdbc7b853a` |
| `split_manifest_sha256` (`wellsafe_v35_split_manifest.json`) | `b16b82f5a56335c7cd4ad3805592852f79f9bb542c4493af7c084395841b8334` |
| `code_sha256` (4 audited Python modules) | `502059f9fe19d61245fe30b6b404682ac1860be3e9464138fecc0e3c16d45ad3` |
| `container_image_sha256` (Apptainer SIF) | `65137da07a836feb65d2c08b8e56a5a7aed366151d67cd6028765c205be3f44c` |
| `scgpt/best_model.pt` (`205,385,258 B`) | `6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922` |
| `se600m/model.safetensors` (`2,860,276,816 B`) | `3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de` |
| SCNet Jobs / Compute / Total Wall | `scgpt:130149296` (`0.076313 GPUh`, `274.727s`), `se600m:130149007` (`0.707557 GPUh`, `2547.204s`), downstream CPU `190.032s` (`seed=3501`), total `3011.963s` |

Reproducibility verification commands:
```bash
~/.venv-shared/bin/python scripts/render_wellsafe_v3_5_tables_and_figures.py
~/.venv-shared/bin/python scripts/evaluate_gate.py --project wellsafe_cell --gate gate_1_frozen_model_confirmation_v3_5
~/.venv-shared/bin/pytest -q
~/.venv-shared/bin/python scripts/check_env.py
```
