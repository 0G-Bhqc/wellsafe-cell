# WellSafe-Cell V5.0 — Reviewer #2 Pre-Rebuttal Anticipated FAQ

Prepared alongside the *Nature Methods* (Analysis) submission (`manuscripts/wellsafe_cell_v5_0.pdf`, `manuscripts/supplementary_wellsafe_v5_0.pdf`) with exact verified artifact pointers on branch `paper1/wellsafe-stage2`.

---

### Q1. Why were `Arc State ST` and `GEARS` trained in pseudobulk-adapted from-scratch mode instead of running full single-cell pretrained `.h5ad` checkpoints?
- **Pre-emptive Disclosure:** Stated explicitly in **Discussion** (p. 7), **Supplement S2**, and **Table 2** footnote (`†`).
- **Response:** The primary goal of Stage 2 is a controlled architectural comparison under an **identical, zero-leakage pseudobulk input contract** across all 14 models where no validation-target single-cell expression distribution (`Arc VCC H1` `.h5ad`) can leak into pretrained weights or covariates. Accordingly, `CPA+ESM2`, `State-PB`, `Arc State ST` (`arc-state 0.9.0`, `LlamaBidirectionalModel`, `SamplesLoss("energy", blur=0.05)`, native counts `ReLU`), and `GEARS` (`cell-gears 0.1.2`, GO + fit-only co-expression GNN) isolate architectural inductive biases (residual additive decoder vs. energy-loss counts-space transformer vs. GO-graph message passing) on equal statistical footing (`run_colab_trackb.py`, `stage2_colab_trackb_metrics.json`). Theorem 1B immediately confirms the architectural signature of this contrast: `Arc State ST`'s native counts `ReLU` emits **0** silent-gene violations, whereas unconstrained additive `GEARS` emits **2,575,982** on `X-Atlas K->H`. Future work can layer native single-cell checkpoint evaluation on top of the same `fit/tune/cal/test` split ledger once single-cell `.h5ad` storage constraints are lifted.

---

### Q2. Why does `RBF SE-600M` have a paired bootstrap 95% CI excluding zero (`[+0.0024, +0.0203]`) vs. `Mean-Delta` yet yield two-sided Wilcoxon signed-rank `p = 0.0884` (`q_BH = 0.1389`)?
- **Exact Evidence:** `outputs/stage2/stage2_v5_paired_and_multiseed.json` & `manuscripts/v5_nature_tables/table_v5_arc_paired_wilcoxon.csv` (paired over `44` targets, `B = 1,000`).
- **Response:** These two statistics measure complementary distributional properties across the `n = 44` targets. `Mean-Delta` difference `d_t = J_RBF(t) - J_MD(t)` is positively skewed (a modest number of well-embedded targets gain substantially in Jaccard, pulling the mean `+0.0103` and bootstrap CI of the mean above zero), whereas the non-parametric Wilcoxon signed-rank test evaluates whether ranked wins consistently outnumber losses across the 44 targets (`p = 0.0884`, `q_BH = 0.1389 > 0.05`). Meanwhile, `RBF SE-600M` **does** achieve statistically significant paired Wilcoxon rank improvement over `Linear SE-600M` (`+0.0043 [+0.0013, +0.0087]`, `p = 0.0164`, `q_BH = 0.0301`), demonstrating genuine nonlinear readout value on frozen foundation embeddings alongside an unbroken rank-consistent `Mean-Delta` baseline. Reporting both tests prevents cherry-picking parametric vs. non-parametric significance.

---

### Q3. Why does Theorem 1C (`WCRC`, `alpha = 0.10`) report controlled Mean FDP (`<= 0.10` on `Replogle`, low on `X-Atlas`) while `Pooled FDP` spikes to `0.8810–1.0000` on `X-Atlas PIE`? Does this indicate a bug in `WCRC`?
- **Exact Evidence:** **Proposition 1D**, **Supplement S1.3 (`Proposition S1.3`)**, **Extended Data Fig. 2b**, `projects/regulon_rank_cp/src/wellsafe_prop1d.py`, `manuscripts/v5_nature_tables/table_v5_prop1d_zero_deg_audit.csv`, and `tests/test_wellsafe_v5_prop1d.py`.
- **Response:** There is no implementation bug; it is a fundamental mathematical boundary proven by **Proposition 1D** and verified symbolically via `SymPy` and empirically to `4.16e-17` across all 65 `(model, panel)` audits:
  1. Marginally over all `test` perturbations, abstained targets (`R_i = 0`) contribute `FDP_i = 0`, so `E[FDP_i] = (1 - a) * E[FDP_i | R_i > 0]`.
  2. Therefore, controlling marginal `Mean FDP <= alpha = 0.10` imposes only an active-call ceiling `U(alpha, a) = min(1, alpha / (1 - a))`, which **saturates vacuously at `1.0`** once abstention reaches `a* = 1 - alpha = 0.90`.
  3. Because `X-Atlas PIE` contains `p_0 = 48.9%` (`H->K`) and `38.0%` (`K->H`) perturbations with **zero** true DEGs (`|H_{1,i}| = 0`), any active Top-`K` call (`r > 0`) on a zero-DEG perturbation suffers `FDP_i = 1.0`, forcing `PooledFDP = E[FDP_i | R_i > 0] >= p_{0|active}` (reaching `0.951–0.981` under finite-sample shift `d_TV > 0`). This directly motivates conditional active-call calibration (Song *et al.*, 2026) or zero-activity pre-screening.

---

### Q4. Why is `Theorem 1A` (`Tahoe-100M`) segregated into Stage 0 / Supplement S4 rather than tested as part of the 14-model Stage 2 cross-architecture leaderboard?
- **Exact Evidence:** **Figure 1a**, **Results** (p. 2), **Supplement S1.2**, and **Supplement Table S3**.
- **Response:** `Tahoe-100M` (and `HEK293T_Batch72`) exhibits co-cultured multi-line split-plot well sharing (`u_w` across `M` lines), under which cross-line mosaics `\bar{Y}_{-c,w}` mathematically surpass `C_oracle` while disjoint-well correlation collapses to `rho_disjoint` (`Theorem 1A`). Mixing co-cultured split-plot assays with single-line-per-well screens (`Replogle`, `X-Atlas`, `Arc VCC H1`) would confound shared plate noise with cross-context gene-regulatory generalization. Segregating `Theorem 1A` to historical Stage 0 / Supplement S3 (`Table S3`: `GO 6/6`, `0/97` `C_oracle` violations, `R^2 >= 0.9986`) preserves epistemic hygiene while keeping both regimes rigorously connected under one framework.

---

### Q5. Are three training seeds (`3501–3503`) on one frozen split seed (`split_seed=3501`) sufficient to establish reproducibility?
- **Exact Evidence:** **Extended Data Fig. 1**, **Supplement Table S2**, `outputs/stage2/stage2_multiseed_stability.json`, and `manuscripts/v5_nature_tables/table_v5_multiseed_stability.csv`.
- **Response:** Across all 20 `(model, panel)` pairs covering 4 stochastic neural families (`MLP scGPT`, `MLP SE-600M`, `CPA+ESM2`, `State-PB`), raw pooled Pearson standard deviations across 3 independent random weight initializations and mini-batch trajectories fall within `[0.0001, 0.0049]` for 19/20 pairs (and `0.1002 +/- 0.0163` for `MLP scGPT` on small `n_test = 44` `Arc VCC H1`), while `Arc VCC H1` `cell-eval2` Jaccard spreads stay within `SD <= 0.0021`—far below the gap to `Mean-Delta` (`0.1388`) and `RBF SE-600M` (`0.1491`). Pre-`A1` silent-gene violations recur persistently in every seed (`993,021 +/- 23,720` for `State-PB` on `X-Atlas K->H`), dropping to `0.0 +/- 0.0` post-`A1` across all seeds. Meanwhile, holding `split_seed=3501` fixed guarantees exact SHA256 pairing (`input_manifest_sha256 = 566c4a52...`) with all Stage 2 deterministic linear/kernel and `cell-eval2` benchmarks.
