# Cross-Architecture Physical Support Invariance, the Mean-Delta Ceiling, and Leak-Free Conformal Abstention in WellSafe-Cell

- **Author:** Jihui Guo, School of Computer Science, Nanjing University of Information Science & Technology
- **Version:** V4.0 Stage 2 Multi-Architecture Manuscript, 6 December 2026
- **Target venue:** *Nature Methods Analysis* / *Nature Machine Intelligence*
- **Evidence status (Stage 2 Tracks A & B complete, 14 models, zero local cache):** Evaluated across **14 models in 5 architecture families** (`Mean-Delta`; V3.6 linear ridge `PCA-HVG` / `scGPT` / `SE-600M`; fit-only nonlinear `RBF` / `MLP` residual heads; cloud end-to-end `CPA+ESM2`, `State-PB`, `scGPT-FT`; and single-cell/graph community models `Arc State ST` [`arc-state 0.9.0`] and `GEARS` [`cell-gears 0.1.2`]) on five unseen-target cross-context panels across `Replogle K562 <-> RPE1`, `X-Atlas PIE HCT116 <-> HEK293T`, and `Arc VCC 2025 H1` scored with official `cell-eval2` (`v0.22.0`), strict 4-way `fit / tune / cal / test` splitting (`zero cal reuse`), and `B = 1,000` perturbation-cluster Bootstrap 95% confidence intervals. Stage 2 cloud compute totaled **4.417122 GPUh** (SCNet Slurm `130188310`, `130188330`, `130190511` [`3.783845 GPUh`] plus Colab Tesla T4 Track B [`0.633277 GPUh`]; alongside `0.052958 GPUh` A3 smoke and `0.78387 GPUh` Stage 1 extraction; budget cap `50.0 GPUh`) with zero local model weights or large caches and full ephemeral Colab workspace cleanup. Stage 1 V3.6 (`PIVOT 19/24`, `Replogle` Level 1 `GO 38/38`) and historical Gate 0 V3.4 (`GO 6/6`) stay segregated in Supplement S4.
- **Companion materials:** [LaTeX source](wellsafe_cell_v4_0.tex), [compiled PDF](wellsafe_cell_v4_0.pdf), [V4.0 supplement](supplementary_wellsafe_v4_0.md) ([PDF](supplementary_wellsafe_v4_0.pdf)), [Stage 2 CSV tables](v4_stage2_wellsafe_tables/), and [multimodel summary JSON](../outputs/stage2/wellsafe_stage2_multimodel_summary.json).

## Abstract

Whether nonlinear residual heads, end-to-end fine-tuned foundation models, or single-cell/graph community perturbation models break the constant `Mean-Delta` ceiling under leak-free evaluation—and whether physical support projection and conformal abstention generalize beyond frozen linear probes—remains an open empirical test for virtual-cell modeling. We scale **WellSafe-Cell V4.0** to **14 models across 5 architecture families** (constant `Mean-Delta`, three V3.6 frozen linear ridge probes, five fit-only nonlinear `RBF` kernel and residual `MLP` heads, three SCNet-trained end-to-end perturbation architectures: `CPA+ESM2`, bidirectional `State-PB`, and last-layer fine-tuned `scGPT-FT`, and two Colab Track B community models: energy-loss single-cell `Arc State ST` and GO-graph `GEARS`) evaluated across five unseen-target cross-context panels (`Replogle`, `X-Atlas PIE`, and `Arc VCC 2025 H1` scored via official `cell-eval2`) under strict 4-way `fit / tune / cal / test` splitting and `1,000`-draw cluster-bootstrap 95% confidence intervals (`4.417122 GPUh` total Stage 2 cloud compute, zero local cache).

First, `RBF SE-600M` achieves the highest `Arc VCC H1` `cell-eval2` Wilcoxon Jaccard (**0.1491** [`0.1163–0.1805`], `+7.44%` over `Mean-Delta` `0.1388` [`0.1121–0.1660`] and `+3.00%` over `SE-600M B0` `0.1448`), and `RBF` heads lead three of five panels in pooled Pearson (`0.6811`, `0.4714`, `0.1999`), yet overlapping 95% CIs show that **no tested model statistically separates above `Mean-Delta` on `Arc VCC H1`**: GO-graph `GEARS` scores `0.1391` [`0.1099–0.1670`] (`+0.23%` vs. `Mean-Delta`), while `scGPT-FT` (`0.1360`), `CPA+ESM2` (`0.1341`), `State-PB` (`0.1297`), over-parameterized residual `MLP`s (`0.1161–0.1191`), and `Arc State ST` (`0.0661` [`0.0521–0.0796`]) tie or trail `Mean-Delta` under cluster-disjoint transfer. Second, zero-parameter physical floor projection $\mathcal{P}_{\ge -b_{\mathrm{tgt}}}$ (Theorem 1B) is strictly invariant across all 14 architectures: unconstrained additive-residual `GEARS` emits up to **2,575,982** silent-gene violations on `X-Atlas` (followed by `State-PB` `967,627` and `MLP SE-600M` `916,359`; `5,588–14,697` on `Arc VCC`), all **100%** eliminated by `A1` (mean $\ell_2^2$ contraction up to `0.5300`) while preserving honest Top-$K$ false-DEG parity (`0.0%–0.54%`), whereas `Arc State ST` incurs zero violations owing to its native counts-space `ReLU` output layer. Third, Theorem 1C univariate out-of-fold weighted conformal risk control (`WCRC`, $\alpha = 0.10$) adapts cleanly across all 5 model families: on high-SNR `Replogle K562 -> RPE1`, it suppresses raw Top-$K$ pooled FDP (`0.4387–0.6506`) down to `0.0000–0.2022` (`31.4%–100.0%` abstention), while enforcing `90.9%–100.0%` abstention across end-to-end, `Arc State ST`, and `GEARS` predictors on sparse/low-SNR `X-Atlas` and `Arc VCC` panels and exposing residual pooled-FDP spikes (up to `1.0000`) whenever unselective calls slip through.

## 1. Introduction

Predicting transcriptional changes $\Delta_{c^*,p} \in \mathbb{R}^G$ in unseen cellular contexts $c^*$ or under held-out genetic targets $p$ is central to virtual-cell modeling [1–4]. Prior benchmarks demonstrated that linear probes on frozen foundation models [5, 6] frequently struggle to exceed constant-mean baselines [7] and suffer from calibration leakage, unphysical negative predictions, and covariate-shifted false discoveries [8, 9]. In Stage 1 (**WellSafe-Cell V3.6**), strict 4-way `fit / tune / cal / test` splitting, explicit `Mean-Delta` baselines, physical floor projection (Theorem 1B), and univariate OOF weighted conformal risk control (Theorem 1C) yielded a disciplined **PIVOT (19/24)** verdict.

Here we test two falsifiable hypotheses across **14 models in 5 architecture families** under strict zero-local-cache cloud evaluation (`4.417122 GPUh <= 50.0 GPUh`): (H1) whether nonlinear residual heads, SCNet end-to-end models (`CPA+ESM2` [17, 18], `State-PB` [6], `scGPT-FT` [5]), or Colab Track B community predictors (`Arc State ST` [6], `GEARS` [19]) break the `Mean-Delta` ceiling under leak-free 4-way cluster splits, and (H2) whether Theorem 1B physical support projection and Theorem 1C univariate OOF `WCRC` maintain cross-architecture invariance and governance utility.

## 2. Methods

### 2.1 Strict 4-way `fit / tune / cal / test` protocol and public panels

All panels inherit V3.6's SHA256-pinned perturbation tables (`input_manifest_sha256 = 566c4a52...`) and cluster-disjoint 4-way splits (`cal` reserved solely for one-shot conformal calibration):

- **Replogle GWPS (`K562 <-> RPE1`, `7,049` genes) [1]:** `48` Ward training clusters split `38/10`: `K562 -> RPE1` (`915 fit / 291 tune / 502 cal / 475 test`, `465` far relative to `fit`) and `RPE1 -> K562` (`939 / 281 / 448 / 515`, `295` far); `0` silent genes ($\min b_{\mathrm{tgt}} = 0.0711$ K562, $0.0894$ RPE1).
- **X-Atlas/Orion PIE (`HCT116 <-> HEK293T`) [2]:** Training clusters split `48/12`: `HCT116 -> HEK293T` (`1,721 / 374 / 634 / 548`, `548` far; `10,524` silent genes at $b_{\mathrm{tgt}} \le 0.05$) and `HEK293T -> HCT116` (`1,667 / 440 / 635 / 535`, `463` far; `11,729` silent genes); sparse official DEG truth (median `1.0` DEG; `48.9%` and `38.0%` zero-DEG targets).
- **Arc VCC 2025 H1 (`ARC_H1 -> ARC_H1_VAL`) [3, 6]:** `ARC_H1` (`146` targets) hashes deterministically into `89 fit / 26 tune / 31 cal` against `44` held-out validation perturbations in `ARC_H1_VAL` (`1,848` silent genes, median `1,942` DEGs, `33/44` far in fit-centered ESM-2 space), scored via official `cell-eval2` (`v0.22.0`) with `1,000`-draw cluster Bootstrap CIs.

### 2.2 Fourteen models across five architecture families

1. **Baseline Anchor (1 model):** `Mean-Delta` ($\mu_{y,\mathrm{fit}}$), the zero-feature constant training mean.
2. **Linear Ridge Probes (V3.6, 3 models):** `Linear PCA-HVG`, `Linear scGPT`, and `Linear SE-600M` fitted on `fit` with $\lambda \in \{10,\dots,10^5\}$ selected on `tune`.
3. **Fit-Only Nonlinear Residual Heads (SCNet Job A1 `130188310`, `0.365153 GPUh`, 5 models):** Dual RBF kernel ridge models (`RBF PCA-HVG`, `RBF scGPT`, `RBF SE-600M`) predicting $y - \mu_{y,\mathrm{fit}}$ with $(\gamma_{\mathrm{mult}}, \mathrm{reg})$ tuned strictly on `tune` MSE; plus 2-hidden-layer LayerNorm+GELU+Dropout residual MLPs (`MLP scGPT`, `MLP SE-600M`) trained atop V3.6 `B0`.
4. **End-to-End Perturbation Architectures (SCNet Jobs A2 `130188330` [`0.172765 GPUh`] & A3 `130190511` [`3.245927 GPUh` full + `0.052958 GPUh` smoke], 3 models):** `CPA+ESM2` (4-layer basal/decoder + 3-layer pert encoder, `n_latent = 84`, gradient-reversal adversarial disentanglement), `State-PB` (`StatePseudobulkTransformer`: 4-layer, 8-head pre-norm bidirectional Transformer over `[basal, pert, basal+pert]` tokens), and `scGPT-FT` (fine-tuning top `2/4` Transformer layers of `scGPT-human` + `pert_flag_emb` via frozen-prefix `no_grad()` checkpointing, `micro_batch_size = 4`, `grad_accum_steps = 4`, up to `28` epochs tuned on `tune`).
5. **Single-Cell / Graph Community Perturbation Models (Colab Track B `Tesla T4`, `0.633277 GPUh`, 2 models):** `Arc State ST` (`PertSetsPerturbationModel`, `arc-state 0.9.0` [6], 4-layer, 8-head `LlamaBidirectionalModel`, `cell_set_len = 8`, `SamplesLoss("energy", blur=0.05)`, AMP FP16 with native counts-space `ReLU` output) and `GEARS` (`GEARS_Model`, `cell-gears 0.1.2` [19], `Enrichr` `GO_Biological_Process_2023` Jaccard $>0.1$ GO-GNN over `14,698` gene symbols + `fit`-only chunked top-`8` co-expression GNN, `hidden_size = 64`). Ephemeral Colab storage was wiped immediately after downloading predictions and metrics.

### 2.3 Theorems 1A, 1B, and 1C

Theorems 1A (split-plot super-ceiling paradox, segregated to multi-line designs such as `Tahoe-100M`), 1B (staircase rank lower bound and parameter-free Euclidean floor projection $\mathcal{P}_{\ge -b_{\mathrm{tgt}}}$), and 1C (compactified $k_{\min}$-guarded univariate OOF weighted CRC at $\alpha = 0.10$) are preserved verbatim from V3.6 (`wellsafe_stage2_eval.py`, `B = 1,000` cluster-bootstrap CIs).

## 3. Results

### 3.1 Five-panel cross-architecture transferability versus `Mean-Delta`

| Model | Family | `Replogle K->R` | `Replogle R->K` | `X-Atlas H->K` | `X-Atlas K->H` | `Arc VCC H1` |
|---|---|---:|---:|---:|---:|---:|
| `Mean-Delta` | Anchor | 0.5614 [.469,.662] | 0.2511 [.197,.318] | 0.1665 [.102,.222] | 0.0423 [.008,.072] | 0.1594 [.107,.205] |
| `Linear PCA-HVG` | Linear | 0.6716 [.562,.751] | 0.4676 [.343,.564] | 0.1769 [.094,.241] | 0.0676 [.046,.087] | 0.1594 [.107,.205] |
| `Linear scGPT` | Linear | 0.6207 [.522,.696] | 0.3942 [.305,.460] | 0.1888 [.089,.263] | **0.0864** [.057,.105] | 0.1640 [.111,.212] |
| `Linear SE-600M` | Linear | 0.6634 [.562,.738] | 0.4700 [.344,.570] | 0.1840 [.098,.253] | 0.0857 [.059,.103] | **0.1748** [.121,.229] |
| `RBF PCA-HVG` | Nonlin. | **0.6811** [.580,.752] | 0.4513 [.345,.520] | 0.1714 [.086,.237] | 0.0730 [.051,.091] | 0.1595 [.107,.205] |
| `RBF scGPT` | Nonlin. | 0.6178 [.509,.697] | 0.4162 [.316,.484] | 0.1886 [.088,.260] | 0.0755 [.046,.097] | 0.1607 [.109,.207] |
| `RBF SE-600M` | Nonlin. | 0.6600 [.560,.731] | **0.4714** [.340,.568] | **0.1999** [.113,.266] | 0.0840 [.058,.101] | 0.1689 [.109,.231] |
| `MLP scGPT` | Nonlin. | 0.6125 [.514,.686] | 0.3496 [.259,.414] | 0.1704 [.075,.250] | 0.0618 [.037,.080] | 0.0927 [.043,.157] |
| `MLP SE-600M` | Nonlin. | 0.6607 [.558,.735] | 0.4003 [.277,.505] | 0.1344 [.059,.214] | 0.0515 [.027,.071] | 0.1062 [.068,.152] |
| `CPA+ESM2` | End2End | 0.5522 [.463,.650] | 0.2412 [.188,.308] | 0.1637 [.100,.219] | 0.0401 [.007,.069] | 0.1474 [.099,.191] |
| `State-PB` | End2End | 0.5600 [.468,.659] | 0.2153 [.171,.268] | 0.1476 [.090,.197] | 0.0259 [.007,.043] | 0.1456 [.099,.186] |
| `scGPT-FT` | End2End | 0.5540 [.466,.645] | 0.2504 [.197,.314] | 0.1686 [.100,.226] | 0.0452 [.017,.071] | 0.1526 [.103,.196] |
| `Arc State ST` | SC/Graph | 0.3529 [.254,.447] | 0.0166 [.012,.021] | 0.0623 [.003,.117] | 0.0022 [-.003,.007] | 0.0310 [.018,.045] |
| `GEARS` | SC/Graph | 0.5354 [.446,.633] | 0.2933 [.197,.382] | 0.1362 [.086,.185] | 0.0262 [.002,.047] | 0.1447 [.082,.224] |

![Figure 1. Stage 2 cross-architecture pooled Pearson comparison across 14 models and 5 unseen-target panels.](../outputs/figures/fig1_wellsafe_stage2_cross_arch_performance.svg)

### 3.2 Official `cell-eval2` benchmark on Arc VCC 2025 H1 (`44/44` targets)

| Model | Jaccard (95% CI) | Rel. vs `Mean-Delta` | Rel. vs `SE-600M B0` | Top-50 ov. | Dir. prec. | LFC NMAE | `Full` Abs. |
|---|---|---:|---:|---:|---:|---:|---:|
| `Mean-Delta` | 0.1388 [0.1121, 0.1660] | 0.00% | -4.13% | 0.0818 | 0.5947 | 0.9611 | — |
| `Linear PCA-HVG` | 0.1388 [0.1121, 0.1660] | -0.00% | -4.13% | 0.0818 | 0.5947 | 0.9611 | 100.0% |
| `Linear scGPT` | 0.1396 [0.1127, 0.1667] | +0.61% | -3.54% | 0.0877 | 0.5971 | 0.9579 | 100.0% |
| `Linear SE-600M` | 0.1448 [0.1145, 0.1746] | +4.31% | 0.00% | 0.0955 | 0.6142 | **0.9442** | 93.9% |
| `RBF PCA-HVG` | 0.1388 [0.1121, 0.1657] | -0.01% | -4.14% | 0.0827 | 0.5941 | 0.9614 | 100.0% |
| `RBF scGPT` | 0.1392 [0.1124, 0.1664] | +0.27% | -3.87% | 0.0855 | 0.5979 | 0.9602 | 100.0% |
| **`RBF SE-600M`** | **0.1491** [0.1163, 0.1805] | **+7.44%** | **+3.00%** | **0.1070** | **0.6157** | 0.9531 | 97.7% |
| `MLP scGPT` | 0.1161 [0.0893, 0.1419] | -16.36% | -19.82% | 0.0405 | 0.5596 | 1.3445 | 79.5% |
| `MLP SE-600M` | 0.1191 [0.0922, 0.1445] | -14.16% | -17.71% | 0.0268 | 0.5692 | 1.4887 | 100.0% |
| `CPA+ESM2` | 0.1341 [0.1084, 0.1596] | -3.41% | -7.40% | 0.0564 | 0.5904 | 0.9664 | 100.0% |
| `State-PB` | 0.1297 [0.1048, 0.1553] | -6.53% | -10.39% | 0.0486 | 0.5890 | 0.9658 | 100.0% |
| `scGPT-FT` | 0.1360 [0.1096, 0.1624] | -2.01% | -6.06% | 0.0682 | 0.5915 | 0.9615 | 100.0% |
| `Arc State ST` | 0.0661 [0.0521, 0.0796] | -52.38% | -54.34% | 0.0036 | 0.5022 | 4.6735 | 100.0% |
| `GEARS` | 0.1391 [0.1099, 0.1670] | +0.23% | -3.91% | 0.0882 | 0.5784 | 1.0265 | 93.2% |

![Figure 2. Official cell-eval2 DE Jaccard (95% cluster CIs), Top-50 overlap, and direction precision on Arc VCC 2025 H1.](../outputs/figures/fig2_wellsafe_stage2_arc_cell_eval2_ci.svg)

### 3.3 Cross-architecture invariance of Theorem 1B (`A1`) and Theorem 1C (`WCRC`)

Unconstrained neural and graph-residual decoders emit up to three orders of magnitude more silent-gene physical support violations than linear ridge probes: on `X-Atlas HEK293T -> HCT116` (`11,729` silent genes), `GEARS` produces **2,575,982** violations (highest across all 14 architectures), `State-PB` `967,627`, `MLP SE-600M` `916,359`, `MLP scGPT` `656,516`, `scGPT-FT` `542,247`, and `CPA+ESM2` `483,971`; on `X-Atlas HCT116 -> HEK293T`, `GEARS` produces `1,772,302`, `MLP SE-600M` `870,244`, `State-PB` `667,937`, `MLP scGPT` `520,782`, `CPA+ESM2` `299,433`, and `scGPT-FT` `281,511`; on `Arc VCC H1`, `MLP SE-600M` produces `14,697` (mean $\ell_2^2$ contraction `0.5300`), `MLP scGPT` `13,013` (`0.4730`), `GEARS` `5,588` (`0.0032`), `State-PB` `2,956`, `CPA+ESM2` `2,492`, and `scGPT-FT` `2,010`. By contrast, `Arc State ST` produces `0` violations due to its native counts-space `ReLU` output layer. Zero-parameter `A1` eliminates **100%** of silent-gene violations across all 14 architectures while honestly bounding Top-$K$ false-DEG reduction at `0.0%–0.54%`.

Across all 13 calibrated models under Theorem 1C univariate OOF `WCRC` ($\alpha = 0.10$), `Replogle K562 -> RPE1` raw Top-$K$ pooled FDP (`0.4387–0.6506`) drops to `0.0000–0.2022` (`Mean FDP 0.0000–0.0887`) with SNR-adaptive abstention (`31.4%–52.0%` for linear/nonlinear heads; `59.1%–100.0%` for end-to-end and Track B models). On low-SNR `X-Atlas` and small-$n_{\mathrm{cal}}$ `Arc VCC H1`, `Full_WCRC` triggers `100%` abstention on all three end-to-end models and `Arc State ST` on `Arc` and `X-At K->H` (`FDP = 0.0`) and `90.9%–93.1%` abstention on `GEARS`, while diagnosing pooled-FDP spikes up to `1.0000` (`GEARS` on `X-At K->H`, `Arc State ST` on `X-At H->K`, `RBF scGPT` `0.9994`) when isolated sparse false discoveries pass calibration.

![Figure 3. Cross-architecture invariance of Theorem 1B physical support projection and Theorem 1C univariate OOF WCRC risk control.](../outputs/figures/fig3_wellsafe_stage2_a1_and_wcrc_invariance.svg)

## 4. Discussion and Limitations

1. `RBF SE-600M` attains the strongest overall unseen-target performance (`Arc VCC` Jaccard `0.1491`, `+7.44%` vs `Mean-Delta`), yet no tested architecture among all 14 models across 5 families statistically separates above `Mean-Delta` on `Arc VCC H1` under strict 4-way cluster splits, while end-to-end neural decoders (`CPA+ESM2`, `State-PB`, `scGPT-FT`), single-cell `Arc State ST` (`0.0661`), and GO-graph `GEARS` (`0.1391`) either trail or match `Mean-Delta`.
2. Zero-parameter `A1` support projection is substantially more consequential for neural and graph-residual decoders (zeroing up to `2.58e6` violations per panel for `GEARS` and `9.68e5` for `State-PB`) than for ridge probes, while `WCRC` provides cross-architecture calibration and honest abstention.
3. Colab Track B ran on a `15 GiB` `Tesla T4` (with AMP FP16 and chunked `fit`-only co-expression graph construction for `X-Atlas`) rather than an L4 GPU, and sparse-DEG `X-Atlas` pooled-FDP stability remains an open avenue for follow-up conformal calibration research.

## References

1. Replogle, J. M. *et al.* *Cell* **185**, 2559–2575 (2022). DOI: 10.1016/j.cell.2022.05.013.
2. Huang, A. *et al.* *bioRxiv* 10.1101/2025.06.11.659105 (2025).
3. Roohani, Y. *et al.* *Cell* (2025). DOI: 10.1016/j.cell.2025.06.008.
4. Zhang, J. M. *et al.* *bioRxiv* 10.1101/2025.02.20.639398 (2025).
5. Cui, H. *et al.* *Nature Methods* (2024). DOI: 10.1038/s41592-024-02201-0.
6. Adduri, A. K. *et al.* *bioRxiv* 10.1101/2025.06.26.661135 (2025).
7. Ahlmann-Eltze, C., Huber, W. K. & Anders, S. *Nature Methods* (2025). DOI: 10.1038/s41592-025-02772-6.
8. Huang, X. *arXiv:2611.01604* (2026).
9. Zhang, Z. *et al.* *arXiv:2611.05849* (2026).
10. Angelopoulos, A. N. *et al.* *arXiv:2208.02814* (2022/2024).
11. Prinster, D. *et al.* *ICML* (2026), *arXiv:2603.02196*.
12. Angelopoulos, A. N. *arXiv:2602.20151* (2026).
13. Tibshirani, R. J. *et al.* *NeurIPS* (2019), *arXiv:1904.06019*.
14. Guan, L. *Biometrika* **110**, 33–50 (2023).
15. Song, Z., Jin, Y. & Candès, E. J. *arXiv:2605.20726* (2026).
16. Angelopoulos, A. N. *et al.* *Ann. Appl. Stat.* (2025). DOI: 10.1214/24-aoas1998.
17. Lotfollahi, M. *et al.* *Molecular Systems Biology* (2023). DOI: 10.15252/msb.202211517.
18. Lin, Z. *et al.* *Science* **379**, 1123–1130 (2023). DOI: 10.1126/science.ade2574.
19. Roohani, Y., Huang, K. & Leskovec, J. *Nature Biotechnology* (2024). DOI: 10.1038/s41587-023-01905-6.
