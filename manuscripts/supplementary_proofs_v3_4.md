# Supplementary Information: Zero-Sketch Mathematical Proofs, Counterexamples, and Extended Empirical Audits for *WellSafe-Cell* and *Cascade-CRC*

> **V3.5 EVIDENCE NOTICE (2026-12-01).** This is frozen V3.4 supplementary material retained for audit, not submission clearance. Theorem 1A's `R² = 0.9986` numerical demonstration is an in-sample semi-synthetic self-consistency check on 36 panels resampled from 375 real HEK293T_Batch72 cells; it is not a real plate/well measurement. Cascade WP2-3 is a CPU sequence-composition surrogate, not SolubleMPNN. The active V3.5 protocol, measured real-data descriptive baseline, HOLD/BLOCKED dispositions and container boundaries are in [`docs/20`](../docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md). No V3.4 historical metric has been silently rewritten. The rebuilt annotated PDF is `supplementary_proofs_v3_4_v3_5_notice.pdf`; see [`V3_5_EVIDENCE_ERRATA.md`](V3_5_EVIDENCE_ERRATA.md).

> **SCOPE CORRECTION (2026-12-02; option A).** Current Paper 2 is limited to purely discriminative Track 2a + Track 2b-Budget. Table S1's Theorem 2B entry and Section S2.4's conditional LTT propositions remain historical mathematical material; they are not validated cross-cluster empirical contributions. All three leave-cluster-out evaluations abstain across all alpha values, so their false-certificate rate and FDR are unevaluable, not zero. See [docs/21](../docs/21_V3.5_Cascade_留出簇零覆盖诊断_20261202.md). The original proof body is unchanged; this notice is not V3.5 submission clearance.

- **Author**: Jihui Guo (School of Computer Science, Nanjing University of Information Science & Technology)
- **Companion LaTeX & Compiled PDF**: `manuscripts/supplementary_proofs_v3_4.tex`, `manuscripts/supplementary_proofs_v3_4.pdf`
- **Embedded Extended Data Figures**:
  - `outputs/figures/figS1_wellsafe_tahoe_reconciliation_and_gcrc_counterexample.pdf`
  - `outputs/figures/figS2_cascade_overath_loco_and_assignment_null.pdf`

## Structure Overview

### Table S1: Mathematical Regularity Traps & Exact V3.4 Closures
Summarizes the 5 core analytical and finite-sample pitfalls resolved across Theorems 1A–1C and 2A–2B:
1. **Theorem 1A**: Finite-panel zero-sum $\sum_c \gamma_{c,p} = 0$ induces negative cross-line correlation $\bar{\gamma}_{-c} = -\eta_M \gamma_c$; squaring $z \le 0$ introduces spurious roots; and empirical correlation drop $r_{\mathrm{same}} - r_{\mathrm{disjoint}}$ equals $\rho_{\mathrm{same}} - \rho_{\mathrm{disjoint}}$ ($\le \rho_{\mathrm{same}} - C_{\mathrm{oracle}}^2$) rather than $\rho_{\mathrm{same}} - C_{\mathrm{oracle}}$.
2. **Theorem 1B & Proposition S1.3**: Forward row-differencing $L\mathbf{1}_K = 0$ cancels column means across all $M-K$ heterogeneous lines to guarantee $\operatorname{rank}(\Gamma^{(p)}) \ge K-1$; separates integrated Bayes MSE shrinkage ($\kappa_g v_g < v_g$) from pointwise frequentist MSE under the $\le 30$-scalar guardrail.
3. **Theorem 1C & Proposition S1.5**: Constructs an explicit $G=100, n+1=3$ exchangeable-well counterexample breaking empirical-risk-monotonized `gCRC` ($\mathbb{E}[\mathrm{FDP}] = 0.980 > \alpha = 0.685$ vs `0.333` for sample-envelope CRC), and proves tie-free finite-sample validity on $\overline{\mathbb{R}} = [-\infty, +\infty]$ via Fubini coordinate transposition and $+\infty$ abstention.
4. **Theorem 2A & Proposition S2.1**: Establishes independence-free probability chain survival, rank-$M$ multinomial Fisher identifiability of first-failure stage labels (vs rank-$1$ binary outcomes), and 5-step derivative-free Cauchy–Pexider uniqueness on $\mathbb{R}^M$ for all $M \ge 2$.
5. **Theorem 2B & Propositions S2.4.1–S2.4.2**: Proves density-division-free quantile dominance IFF, interior concave KKT Pareto shifts ($q_\tau^* \in (0, 1)$), unlabeled cold-start pre-anchoring $m_{\min}(\alpha,\delta) = \lceil \ln\delta/\ln(1-\alpha)\rceil$, Poisson-binomial / Beta-Binomial lower-tail conditions (`A6-SU`, `A6`), and anti-conservativeness of in-fold ICC peeking (`0.161–0.392` vs `0.000`).

### Table S2: Per-Study Intra-Cluster Pairwise Decoy Win-Rate Breakdown (`outputs/cascade_gate1b_lora_smoke.json`)

| Study Cluster | Positives | High-pLDDT Decoys | Intra-Cluster Pairs | Base Win Rate | Aligned Win Rate | Delta Win Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Koepnick_2019` | `52` | `58` | `3,016` | `0.7192` | `0.7165` | `-0.0027` |
| `Koga_2021` | `39` | `23` | `897` | `0.4125` | **`0.6756`** | **`+0.2631`** |
| `Minami_2021` | `26` | `13` | `338` | `0.4112` | **`0.5000`** | **`+0.0888`** |
| `Lin_2015` | `19` | `13` | `247` | `0.4453` | `0.3806` | `-0.0648` |
| `Dou_2018` | `9` | `19` | `171` | `0.6316` | `0.5088` | `-0.1228` |
| `Koga_2012` | `10` | `16` | `160` | `0.7188` | `0.5000` | `-0.2188` |
| `Sakuma_2021` | `21` | `7` | `147` | `0.3061` | **`0.3333`** | **`+0.0272`** |
| `Marcos_2017` | `39` | `3` | `117` | `0.7521` | `0.7436` | `-0.0085` |
| `Jacobs_2016` | `5` | `7` | `35` | `0.5429` | `0.4857` | `-0.0571` |
| `Huang_2016` | `4` | `8` | `32` | `0.7500` | **`0.8750`** | **`+0.1250`** |
| `Marcos_2018` | `1` | `8` | `8` | `0.7500` | **`1.0000`** | **`+0.2500`** |
| **Pooled Total** | **`225`** | **`175`** | **`5,168`** | **`0.6178`** | **`0.6552`** | **`+0.0373`** |
