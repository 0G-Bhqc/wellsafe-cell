# WellSafe-Cell V6.0 — Reviewer #2 Pre-Rebuttal Anticipated FAQ

Prepared alongside the *Nature Methods* (Analysis) V6.0 submission (`manuscripts/wellsafe_cell_v6_0.pdf`, `manuscripts/supplementary_wellsafe_v6_0.pdf`) with exact verified artifact pointers on branch `paper1/wellsafe-stage2`.

---

### Q1. How do Arc's official native single-cell `State` checkpoints compare against controlled pseudobulk baselines under identical leak-free evaluation?
- **Exact Evidence:** **Table 1**, **Figure 5a–b**, **Supplement Table S4**, `manuscripts/v6_nature_tables/table_v6_official_native_state_audit.csv`, and `outputs/stage2/stage2_v6_official_native_state_audit.json`.
- **Response:** Rather than stopping at pseudobulk-adapted `State-PB` or `Arc State ST`, V6.0 directly evaluates Arc Institute's released native single-cell checkpoints (`arcinstitute/ST-SE-Replogle` and `arcinstitute/ST-HVG-Replogle`) across `5,759 x 2 = 11,518` zero-shot perturbation evaluations over four human cell lines (`K562`, `RPE1`, `HepG2`, `Jurkat`) using identical SHA256 4-way cluster splits (`40/15/20/25`, `seed=3501`). `ST-SE` genuinely outperforms fit-only `Mean-Delta` in per-target Pearson on 3/4 cell lines (`K562`: `0.3669` vs. `0.2445`, `q_BH=2.34e-6`; `HepG2`: `0.4449` vs. `0.2980`, `q_BH=1.05e-7`; `Jurkat`: `0.4560` vs. `0.3942`, `q_BH=4.27e-3`), proving single-cell pretraining with frozen `SE-600M` gene embeddings extracts transferable signal—yet `ST-SE` still loses `RPE1` (`0.3767` vs. `0.4610`, `q_BH=3.36e-5`), and removing `SE-600M` (`ST-HVG`) collapses performance below `Mean-Delta` on 4/4 lines (`RPE1`: `0.1451`, `q_BH=4.87e-29`).

---

### Q2. Why do native `ST-SE` and `ST-HVG` emit zero negative gene violations while leaking `35.7%–72.8%` uncalibrated DE FDP, and why does `CA-WCRC` abstain on native `State` at `delta = 0.05`?
- **Exact Evidence:** **Theorem 1B**, **Theorem 1D**, **Table 1**, **Extended Data Table 4**, **Supplement S1.3 (`Theorem S1.4`)**, and `projects/regulon_rank_cp/src/wellsafe_cawcrc.py`.
- **Response:** Native `State` operates in non-negative counts space with `ReLU` output heads, satisfying Theorem 1B's non-negativity invariant by construction (`0` violations across all `11,518 x 2,000` predictions), whereas additive delta-space models violate it millions of times per panel until `A1` floor projection fixes them (`2,575,982 -> 0`). For differential expression, native `pred_fdr < 0.05` calls rely on parametric single-cell tests miscalibrated under unseen perturbation shift (`35.72%–55.44%` pooled FDP for `ST-SE`, `61.55%–72.84%` for `ST-HVG`), and standard `Full_WCRC` (`alpha=0.10`) still leaks `17.35%–35.34%` due to Proposition 1D's `(1-a)` denominator dilution. Theorem 1D (`CA-WCRC`) removes `(1-a)` dilution cleanly (`AUC = 0.79–0.91` on `tune`), reaching `p_bet = 0.095` on `ST-SE HepG2` (`n_cal = 257`) and `0.111` on `RPE1` (`n_cal = 281`) across calibration splits spanning `n_cal = 257–283` (`K562 = 258`, `HepG2 = 257`, `RPE1 = 281`, `Jurkat = 283`) at `alpha = 0.20`—just shy of `delta = 0.05`—so Ville's fixed-sequence test honestly abstains rather than issuing an uncertified guarantee.

---

### Q3. Doesn't using fixed-sequence testing in Theorem 1D (`CA-WCRC`) suffer from peeking on `cal` or multiple-testing inflation across the `(tau, lambda)` ladder?
- **Exact Evidence:** **Supplement S1.3 (`Theorem S1.4`)**, **Extended Data Fig. 3b**, `projects/regulon_rank_cp/src/wellsafe_cawcrc.py`, and `tests/test_wellsafe_v6_cawcrc.py`.
- **Response:** No. First, the entire `(tau_j, lambda_j)` Pareto ladder (`J <= 16`) and Stage 1 logistic gate `pi_hat(X)` are frozen strictly on `tune` with zero access to `cal` or `test`. Second, predictable regularized Kelly bets `lambda_i^(j)` use only `(Z_1, ..., Z_{i-1})` initialized from active `tune` moments (`s1^(0), s2^(0), n_0`), ensuring `{K_m^(j)}` is an exact nonnegative supermartingale with `E[K_n^(j)] <= 1` under `H_{0,j}`. Third, testing stops at the very first failure `j* = min{j : p_bet^(j) > delta}`, so at most one true null hypothesis is ever tested, giving exact finite-sample `FWER <= delta` without Bonferroni penalty—verified via `SymPy` and Monte Carlo in `tests/test_wellsafe_v6_cawcrc.py`.

---

### Q4. Do the V5/V6 conclusions depend on one lucky cluster split (`split_seed = 3501`) or single-seed neural initialization?
- **Exact Evidence:** **Extended Data Fig. 1**, **Extended Data Fig. 3a**, **Supplement Tables S2–S3**, `manuscripts/v6_nature_tables/table_v6_multisplit_robustness.csv`, and `outputs/stage2/stage2_v6_cawcrc_and_multisplit.json`.
- **Response:** No. Three independent random training seeds (`3501–3503`) hold `Arc VCC H1` `cell-eval2` Jaccard SD `<= 0.0021`, and three independent cluster-disjoint hashes (`split_seed 3501–3503`, `135` evaluations across SCNet Jobs `130500083`, `130500104`, `130500121`) preserve model rankings, guarantee `0` post-`A1` physical violations across `135/135` audits, replicate positive `CA-WCRC` (`alpha=0.20`) certifications on `Replogle K->R` (`1/3–2/3` splits at mean pooled FDP `0.0867–0.1983`), and yield `0/3` false certifications across all noisy/zero-DEG panels.

---

### Q5. Why does the compute ledger (`Table S6`) include aborted/timed-out SCNet jobs (`130456825` and `130459880`) alongside the final parallel runs (`130500083`, `130500104`, `130500121`)?
- **Exact Evidence:** **Methods (p. 7)**, **Supplement Table S6**, and `manuscripts/v6_nature_tables/table_v6_compute_ledger.csv`.
- **Response:** Full compute provenance demands reporting every cloud GPU/DCU allocation, including failed or walltime-capped attempts (`130456825`: `359s`, `TypeError`; `130459880`: `7228s`, `123/140` prior to 2h walltime), before splitting across three 1-DCU jobs (`8537.9s` combined). Even including every aborted/timed-out allocation, total audited Stage 2–V6.0 compute is **9.473563 GPUh <= 50.0 GPUh**, with `0 B` retained large caches locally.
