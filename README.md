# WellSafe-Cell V6.1 — Nature Methods Analysis submission package

**Current status (2026-12-13): `v1.0.3` is public; submission-ready `v1.0.4` figure-legibility and terminology correction package prepared locally pending release authorization.**  
The package is located at [`manuscripts/WellSafe_Cell_Submission_Ready`](manuscripts/WellSafe_Cell_Submission_Ready/) and contains the main manuscript, Supplementary Information, cover letter, completed Reporting Summary, eight vector figures (PDF/SVG), Source Data with full SHA256 indexing, and the Croissant 1.1 manifest. Public release has not yet been confirmed by the author; do not publish a GitHub release or Zenodo record without authorization.

## Reproduction and verification

```sh
python scripts/render_wellsafe_stage2_tables_and_figures.py
python scripts/render_wellsafe_v5_nature_assets.py --mode full
python scripts/render_wellsafe_v6_nature_assets.py --mode full
python scripts/audit_v6_manuscript_integrity.py
python scripts/verify_v6_bibliography.py
python -m pytest -q
```

The authoritative data hierarchy is documented in [`05_Source_Data/DATA_VERSION_HIERARCHY.md`](manuscripts/WellSafe_Cell_Submission_Ready/05_Source_Data/DATA_VERSION_HIERARCHY.md): V4 governs pseudobulk leaderboard/support/standard WCRC; V5 governs Arc paired and multi-seed analyses; V6 governs native State and CA-WCRC.

---

# AI4S_LifeSci_2027 — V3.5 双论文止损定稿与容器化验证（Phase E 收口）

**当前状态（2026-12-05，tag: `v3.5-phase-e-complete`）**：依据 [`docs/22`](docs/22_V3.5_双论文后续推进与止损执行方案_20261202.md) 执行选项 A 硬止损后，**Paper 1 (`WellSafe-Cell`)** 与 **Paper 2 (`Cascade-CRC`)** 的 V3.5 定稿手稿、补充材料、确定性导出 CSV 表、出版级矢量图、门禁评估与 SCNet 超算溯源均已收口。两篇工作稿均严格锁定已证实范围与失败边界，**不将 `PIVOT`、`FIX` 或 `HOLD` 改写为 `GO`**。

- V3.2/V3.4 的代码、结果、手稿和图（含 `wellsafe_cell_nmi_v3_4.*`、`cascade_crc_ncs_v3_4.*`、`supplementary_proofs_v3_4.*`）保留在原地作为历史审计证据，未被覆盖。
- **Paper 1 (`WellSafe-Cell`)**：
  - `Replogle K562 <-> RPE1` Level 1 `seen-target` 描述性线性基线保持 **GO (38/38)**；
  - Level 2 / `unseen-target` 确认门 `gate_1_frozen_model_confirmation_v3_5` 已在 SCNet DCU 完成全量真实骨干验证（`pca_hvg`、`scgpt:130149296`、`se600m:130149007`，SIF `65137da0...`，`0.78387 GPUh`）× 3 套真实公开数据 × 7 行消融及官方 `cell-eval2`（44/44 靶标），裁决为 **PIVOT (20/24 passed, 0 BLOCKED)**。按选项 A 止损重写为 [V3.5 主稿 PDF](manuscripts/wellsafe_cell_v3_5.pdf)（9 页）与 [补充材料 PDF](manuscripts/supplementary_wellsafe_v3_5.pdf)（6 页），范围锁定为**物理非负投影 + 跨上下文可迁移性诊断（含 A3 通路门阴性发现）+ 高/低信噪比共形弃权边界**。
- **Paper 2 (`Cascade-CRC`)**：
  - 按 **Track 2a + Track 2b-Budget 纯判别双轨**定稿：[V3.5 主稿 PDF](manuscripts/cascade_crc_ncs_v3_5.pdf)（10 页）与 [补充材料 PDF](manuscripts/supplementary_cascade_v3_5.pdf)（5 页）；三个留出簇 LTT 均 `coverage = 0, n_selected = 0`，故 `gate_1a_v3_5_cpu_dual_track` 保持 **HOLD (16/22 passed)**；
  - 真实 `SolubleMPNN` LoRA/DPO 门 `gate_1b_real_solublempnn_v3_5` 已在 SCNet 执行（Slurm `130079537`，`0.429222 GPUh`，SIF `65137da0...`，Overath `3,669` 复合物 / `198,970` 配对 15 折 LOTO，`ESS = 1469.77`），因折外 decoy 胜率增益 `-0.06437 < +0.08` 裁决为 **FIX (21/22 passed)**，正式触发选项 A 锁定纯判别双轨。

## 快速入口

| 内容 | 入口 |
|---|---|
| **后续推进与止损执行总方案** | [docs/22](docs/22_V3.5_双论文后续推进与止损执行方案_20261202.md) |
| **WellSafe-Cell V3.5 主稿与补充材料** | [主稿 Markdown](manuscripts/wellsafe_cell_v3_5.md) · [PDF](manuscripts/wellsafe_cell_v3_5.pdf) · [补充 Markdown](manuscripts/supplementary_wellsafe_v3_5.md) · [补充 PDF](manuscripts/supplementary_wellsafe_v3_5.pdf) · [CSV 表](manuscripts/v3_5_wellsafe_tables/table2_gate1_7row_ablation_all_panels.csv) |
| **Cascade-CRC V3.5 主稿与补充材料** | [主稿 Markdown](manuscripts/cascade_crc_ncs_v3_5.md) · [PDF](manuscripts/cascade_crc_ncs_v3_5.pdf) · [补充 Markdown](manuscripts/supplementary_cascade_v3_5.md) · [补充 PDF](manuscripts/supplementary_cascade_v3_5.pdf) · [CSV 表](manuscripts/v3_5_tables/table1_discrimination_budget.csv) |
| V3.5 证据勘误与历史对比 | [V3.5 证据勘误](manuscripts/V3_5_EVIDENCE_ERRATA.md) · [docs/20](docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md) · [docs/21](docs/21_V3.5_Cascade_留出簇零覆盖诊断_20261202.md) |
| 现行门禁协议与评估入口 | [WellSafe V3.5](projects/regulon_rank_cp/gate_protocol_v3.5.json) · [Cascade V3.5](projects/topo_expr_rc/gate_protocol_v3.5.json) · [`scripts/evaluate_gate.py`](scripts/evaluate_gate.py) |
| 确定性表图重绘（Paper 1 & Paper 2） | [`scripts/render_wellsafe_v3_5_tables_and_figures.py`](scripts/render_wellsafe_v3_5_tables_and_figures.py) · [`scripts/render_cascade_v3_5_figures.py`](scripts/render_cascade_v3_5_figures.py) |
| 真实模型与 CPU 验证入口 | `run_gate1_replogle_v35.py` · `run_gate1_frozen_model_confirmation_v35.py` · `run_gate1_v35_cpu.py` · [SCNet 脚本](scripts/scnet/run_v35_neural_real.sh) |
| 历史手稿（冻结 V3.4 基线） | [wellsafe_cell_nmi_v3_4.pdf](manuscripts/wellsafe_cell_nmi_v3_4.pdf) · [cascade_crc_ncs_v3_4.pdf](manuscripts/cascade_crc_ncs_v3_4.pdf)（仅作历史审计） |

## 复现与全量自检命令

```sh
~/.venv-shared/bin/python scripts/render_wellsafe_v3_5_tables_and_figures.py
~/.venv-shared/bin/python scripts/evaluate_gate.py --project wellsafe_cell --gate gate_1_frozen_model_confirmation_v3_5 --metrics .cache_local/wellsafe_gate1_confirmation_v3_5.json --out .cache_local/wellsafe_gate1_confirmation_v3_5_evaluation.json
~/.venv-shared/bin/pytest -q
~/.venv-shared/bin/python scripts/check_env.py
```

## 关键边界

- 缺少官方源码/权重/身份钉扎时，确认性门禁严格返回 `BLOCKED`；已钉扎身份仅代表模型与数据溯源完整，不代表正结果放行（当前 WellSafe Gate 1 = `PIVOT 20/24`，Cascade Gate 1a = `HOLD 16/22`，Gate 1b = `FIX 21/22`）。
- 有符号的 Replogle `X` 不作为原始非负表达；`Batch72` 半合成重抽样（Gate 0 V3.4 `GO 6/6`）与 Phase D 真实模型结果严格隔离，不混入任何确认性胜率或斜率声明。
- FDP 必须同时披露平均逐扰动 FDP、池化（pooled）FDP、弃权率与有效选择数；全弃权/零覆盖不能解释为“风险受控”。
- 100% 干实验，不包含新湿实验；仓库内严禁硬编码私有云盘绝对路径。
