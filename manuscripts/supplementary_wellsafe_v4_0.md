# Companion Supplement: WellSafe-Cell V4.0 (Stage 2 Multi-Architecture Evaluation)

- **Author:** Jihui Guo, School of Computer Science, Nanjing University of Information Science & Technology
- **Scope:** Companion mathematical proofs, exact `tune`-selected hyperparameters, complete 14-model across 5-panel audits, segregated Stage 1 V3.6 (`PIVOT 19/24`) & Gate 0 V3.4 (`GO 6/6`) records, and SCNet + Colab cloud compute / zero-local-cache provenance.
- **Stage 2 Cloud Compute:** `4.417122 GPUh` (`SCNet Jobs 130188310, 130188330, 130190511` [`3.783845 GPUh`] + `Colab Tesla T4 Track B` [`0.633277 GPUh`], plus `0.052958 GPUh` A3 smoke and `0.78387 GPUh` Stage 1 extraction; budget cap `50.0 GPUh`), `0 B` retained large weights/arrays locally and full ephemeral Colab workspace cleanup.

## S1. Complete Mathematical Proofs for Theorems 1A, 1B, and 1C (PRM-Verified)

Full step-by-step measure-theoretic and finite-sample proofs of Theorems 1A (co-cultured split-plot super-ceiling and disjoint-well correlation drop in Regimes I and II, plus unbiased variance-component estimators via $\mathbb{E}[V_{\mathrm{well}}] = \sigma_u^2 + \frac{\sigma_e^2}{MW}\sum_w h_w$), 1B (staircase rank lower bound $\ge K-1$ and parameter-free Euclidean floor contraction), and 1C (compactified $k_{\min}$-guarded strict-open univariate OOF weighted CRC on $\overline{\mathbb{R}} = [-\infty, +\infty]$ without tie-free, gene-independence, or smoothness assumptions) match V3.6 verbatim and are typeset in [supplementary_wellsafe_v4_0.pdf](supplementary_wellsafe_v4_0.pdf).

## S2. Architecture Specifications and Exact `tune`-Selected Hyperparameters

All models fit strictly on `fit`, select hyperparameters solely on `tune` MSE, calibrate once on `cal`, and evaluate on `test`:

| Panel (`fit/tune/cal/test`) | `RBF PCA / scGPT / SE` ($\gamma_{\mathrm{mult}}, \mathrm{reg}$) | `MLP scGPT / SE` ($h$, drop, wd) | `CPA+ESM2` ($h$, drop, $\mathrm{adv}$, wd) | `State-PB` ($h, L$, drop, wd) | `scGPT-FT` | Track B (`Arc State ST` / `GEARS`) |
|---|---|---|---|---|---|---|
| `Replogle K->R` (`915/291/502/475`) | `(1,.1) / (.25,.1) / (.5,.1)` | `(512,.3,.01) / (512,.3,.01)` | `(512, 0.3, 0.1, 0.01)` | `(384, 4, 0.3, 0.01)` | `n_unfreeze=4` | `(256,4,.01)` / `lr=1e-3` |
| `Replogle R->K` (`939/281/448/515`) | `(1,1) / (.25,1) / (1,1)` | `(512,.3,.01) / (512,.3,.01)` | `(512, 0.3, 0.1, 0.01)` | `(384, 4, 0.3, 0.01)` | `n_unfreeze=2` | `(256,4,.01)` / `lr=1e-3` |
| `X-Atlas H->K` (`1721/374/634/548`) | `(.25,1) / (.25,10) / (.5,10)` | `(512,.3,.01) / (256,.2,1e-4)` | `(512, 0.3, 0.1, 0.01)` | `(384, 4, 0.3, 0.01)` | `n_unfreeze=2` | `(192,4,.001)` / `lr=1e-3` |
| `X-Atlas K->H` (`1667/440/635/535`) | `(.25,10) / (.25,100) / (.25,10)` | `(512,.3,.01) / (512,.3,.01)` | `(512, 0.3, 0.1, 0.01)` | `(384, 4, 0.3, 0.01)` | `n_unfreeze=2` | `(192,4,.001)` / `lr=5e-4` |
| `Arc VCC H1` (`89/26/31/44`) | `(.25,100) / (2,100) / (.25,1)` | `(512,.3,.01) / (512,.3,.01)` | `(384, 0.2, 0.05, 0.001)` | `(384, 4, 0.3, 0.01)` | `n_unfreeze=2` | `(192,4,.001)` / `lr=5e-4` |

## S3. Complete Stage 2 Audits Across All 5 Panels and 14 Models

Exact per-panel, per-model records live in:
- [table1_stage2_5panel_cross_arch_leaderboard.csv](v4_stage2_wellsafe_tables/table1_stage2_5panel_cross_arch_leaderboard.csv)
- [table2_stage2_arc_vcc_cell_eval2_vs_meandelta.csv](v4_stage2_wellsafe_tables/table2_stage2_arc_vcc_cell_eval2_vs_meandelta.csv)
- [table3_stage2_theorem1b_a1_cross_arch_invariance.csv](v4_stage2_wellsafe_tables/table3_stage2_theorem1b_a1_cross_arch_invariance.csv)
- [table4_stage2_theorem1c_wcrc_cross_arch_audit.csv](v4_stage2_wellsafe_tables/table4_stage2_theorem1c_wcrc_cross_arch_audit.csv)

## S4. Segregated Stage 1 V3.6 (`PIVOT 19/24`) and Historical Gate 0 V3.4 (`GO 6/6`)

- **Historical `gate_0_v3_4` (`GO 6/6`):** Multi-line co-cultured `Tahoe-100M` (`97` drugs, `1.2275 GB`, `0/97` $C_{\mathrm{oracle}}$ violations, mosaic drop MAE $\le 0.0119$) and `36` semi-synthetic `HEK293T_Batch72` panels ($R^2 \ge 0.9986$; disclosed Batch72 WCRC pooled FDP `0.7500` at `70.1%` abstention, `ESS = 12.05`).
- **`Replogle` Level 1 seen-target baseline (`GO 38/38`):** `B3_pca_ridge` reaches pooled $r = 0.5985$ (`K562 -> RPE1`) and $0.4598$ (`RPE1 -> K562`) across `426` held-out canonical targets.
- **Stage 1 V3.6 Gate 1 (`PIVOT 19/24, 0 BLOCKED`):** All `17` cryptographic/Slurm preconditions, explicit `A1` baseline, and `100%` silent-gene violation elimination pass; 5 criteria fail (`A3` 22-scalar pathway slope `-17.16%` to `+10.45% < +25%`, `mean_fdp_max 0.1843 > 0.12`, `pooled_fdp_max 0.9915 > 0.12`, `abstention_max 1.0 > 0.85`, `cell-eval2` gain `-0.9990 < 0.35`).

## S5. Stage 2 Cloud Compute Ledger and Zero-Local-Cache Audit

| Stage | Cloud Job / ID | Device | Wall (s) | GPUh | Cumulative Stage 2 GPUh | Local Large Cache |
|---|---|---|---:|---:|---:|---:|
| Stage 1 V3.6 baseline | `scgpt:130149296, se600m:130149007` | SCNet DCU (`kshdtest01`) | 3014.192 | 0.783870 | 0.000000 | 0 B |
| Stage 2 Job A1 (`ws_s2_a1_nonlin`) | `130188310` | SCNet DCU (`kshdtest01`) | 1314.551 | 0.365153 | 0.365153 | 0 B |
| Stage 2 Job A2 (`ws_s2_a2_cpa_stpb`) | `130188330` | SCNet DCU (`kshdtest01`) | 621.954 | 0.172765 | 0.537918 | 0 B |
| Stage 2 Job A3 (`ws_s2_a3_scgpt_all`, full; +190.65s smoke) | `130190511` | SCNet DCU (`kshdtest01`) | 11685.337 | 3.245927 | 3.783845 | 0 B |
| Stage 2 Track B (`run_colab_trackb.py`) | `colab_Tesla_T4` (ephemeral) | Colab `Tesla T4` (`cuda`) | 2279.797 | 0.633277 | **4.417122** | 0 B |
