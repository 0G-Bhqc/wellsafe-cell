# AI4S_LifeSci_2027 工程推进总路线图与量化门禁判断准则

> **现行 V3.5（2026-12-05，Phase E 双论文收口完成）**：**后续五阶段执行与止损总方案请直接查看 [`docs/22`](docs/22_V3.5_双论文后续推进与止损执行方案_20261202.md)**。执行与投稿证据以 [V3.5 容器化说明](docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md) 和两套 `gate_protocol_v3.5.json` 为准。双线全部真实模型与公开表确认实验已执行并钉扎溯源（SCNet SIF `65137da0...`）：**WellSafe-Cell** 的 Replogle L1 描述基线为 **GO (38/38)**，真实骨干 `PCA-HVG` / `scGPT` / `SE-600M` × 3 公开集 × 官方 `cell-eval2` 的 Phase D 确认门为 **PIVOT (20/24 passed, 0 BLOCKED)**（已按选项 A 止损重写为 `wellsafe_cell_v3_5.*`）；**Cascade-CRC** 的纯 CPU 双轨 `gate_1a` 保持 **HOLD (16/22)**（留出簇零覆盖），真实 `SolubleMPNN` LoRA/DPO `gate_1b`（Slurm `130079537`，`0.429222 GPUh`）为 **FIX (21/22)**（decoy 胜率增益 `-0.06437 < +0.08`），已触发选项 A 锁定为纯判别 `cascade_crc_ncs_v3_5.*`。所有旧版 V3.2/V3.4 门仅作历史审计回放，严格禁止将 `PIVOT`/`HOLD`/`FIX` 改写为 `GO`。

> **历史 V3.4 门禁状态（2026-11-30，保留供测试基线）**：
> - **Track 1 (`WellSafe-Cell`)**：[`gate_protocol_v3.4.json`](projects/regulon_rank_cp/gate_protocol_v3.4.json) 下 **`gate_0_v3_4 = GO（6/6 全绿）`**（97 药 `C_oracle` 100% 落入 `[0,1]`、Tahoe 混养跌落 MAE `0.0119`、基于 375 个真实 HEK293T_Batch72 细胞重采样的半合成裂区自洽检查 1A `R^2 = 0.9986`、逐微扰包络加权 CRC 远箱 `FDP = 0.0387 <= 0.12`），且 WP1-3 七行消融脚本 [`run_gate1_pca_hvg.py`](projects/regulon_rank_cp/scripts/run_gate1_pca_hvg.py) 已通过半合成 Batch72 烟雾验证（`22/30` 参数、上调斜率增益 `+65.6%`、沉默假下调削减 `100%`；不是全谱系或真实模型验证）。
> - **Track 2 (`Cascade-CRC`)**：在 [`gate_protocol_v3.4.json`](projects/topo_expr_rc/gate_protocol_v3.4.json) 下将固定预算帕累托校准（Track 2B-Budget）与自适应零伪证书 LTT（Track 2B-Cert）正式解绑，**`gate_1a_v3_4 = GO（6/6 全绿）`**，并增设 SCNet **5 GPUh `SolubleMPNN` LoRA 止损门**（[`scripts/scnet/`](scripts/scnet/)）。V3.2/V3.3 过程笔记与冗余副本已于 2026-12-02 清理，当前仅保留测试与数学推导必需文件（`docs/05,06,19`）。

> **核心定位**：将 [V3.2 定稿蓝图](docs/05_V3.2_双篇核心定理体系与离线公开表消融定稿_20261128.md) 与现行 V3.5 机读协议（[`wellsafe_cell`](projects/regulon_rank_cp/gate_protocol_v3.5.json) / [`cascade_crc`](projects/topo_expr_rc/gate_protocol_v3.5.json)）转化为**完全不依赖 Google 生态（无 Google Drive 硬编码路径、无 Colab/Google Docs/Sheets 绑定）**、可在任意 macOS/Linux 本地工作站或通用 Slurm HPC 集群上通过 Git + Python + Makefile 独立推进的科研工程项目。

---

## 一、 去 Google 生态与平台无关工程规范（Platform-Agnostic Principles）

| 工程维度 | 严格禁止（旧态/锁定风险） | 标准做法（本项目强制规范） | 本仓落地载体 |
| :--- | :--- | :--- | :--- |
| **代码与文档管理** | 依赖专有在线文档（Google Docs / Sheets）或私有云盘绝对路径 | 全量采用纯文本 **Git + Markdown + LaTeX + JSON/YAML**；任何脚本禁止硬编码 `/Users/.../GoogleDrive/...` 或特定云盘路径 | `.gitignore`、`docs/`、`ROADMAP_AND_GATES.md` |
| **数据与缓存存储** | 把数百 GB 原始 `.parquet`/`.h5ad` 直接写入网盘或项目源码目录 | 全部通过环境变量 `AI4S_DATA_DIR` / `AI4S_CACHE_DIR` / `HF_HOME` 解耦，指向本地 NVMe 或集群 `$SCRATCH`；按 `manifest` 流式下载聚合 | `.env.example`、`configs/runtime.yaml`、`data_manifests/` |
| **算力与调度执行** | 绑定 Colab Notebook 交互单元或特定云商私有 SDK | 统一使用标准 **CLI Python (`pyproject.toml`) + `Makefile`**；通过 `AI4S_PROFILE` 在 `local_cpu` / `linux_gpu` / `slurm_hpc` 三档无缝切换 | `Makefile`、`configs/runtime.yaml`、`scripts/` |
| **实验记录与门禁审计** | 人工口头汇报或截图判定实验是否过关 | 每次运行导出标准 `metrics.json` 与 `experiment_log.tsv`，由 `scripts/evaluate_gate.py` 对照现行 `gate_protocol_v3.5.json` 自动输出 **GO / FIX / PIVOT / HOLD / BLOCKED** 裁决；V3.2/V3.4 仅作历史回放 | `scripts/evaluate_gate.py`、`projects/*/gate_protocol_v3.5.json` |

---

## 二、 双轨总体时间表与止损切换结构（已锁定生命科学 AI4S 顶刊优先口径）

### 当前 Paper 2 定稿口径与 Track 2b-Cert 局限性（2026-12-02）

**决策：采用选项 A，撤回跨簇风险控制主张，Paper 2 只保留纯判别双轨。** 两条贡献线为 **Track 2a（多阶段对数级联判别）**与 **Track 2b-Budget（固定预算等配额校准与序列组成代理 Pareto 分配）**。V3.4 的 Track 2b-Cert 仅保留为历史审计记录，不再列入当前标题、摘要、贡献或投稿放行条件；V3.5 的 **HOLD 16/22** 不得因此改写为 GO。

- **可交付证据**：Garcia 15% 等配额精度 `0.5233 -> 0.5930`（相对 `B1` `+13.33%`）；Garcia `phi_min=0.20` Pareto 分配的 β-proxy 保留率 `0.0870 -> 0.2174`（`+150%`，精度 `0.5465`）。这些是交叉拟合后的池化/全局判别与分配度量，不是风险证书；后者是序列组成代理，不是独立结构测定的 β-桶召回。
- **簇内/跨簇对照**：Garcia 簇内 `alpha=0.30` 时 A1 选择 `22/234`、coverage `0.0940`、FDR `0.0455`，仅作为该设置的描述性结果。Garcia、Overath、Bits to Binders 的留出簇 LTT 在全部 alpha 档均 `n_selected=0`、coverage `0.0`、FDR 不可评估。
- **论文局限性原文口径**：当前公开表上的跨簇阈值迁移未产生任何可选集合，故跨簇风险控制未验证。零选择不能支持“零伪证书率 `0/3`”或风险受控结论；空分母必须记为 `None`。
- **止损**：本论文不再通过放宽阈值、更换留出划分或簇级调参挽救 Track 2b-Cert，避免将全弃权换成无依据的假证书。只有未来出现新的簇级数据或独立信号、并重新审查协议时，才可另开确认性研究；不阻塞当前纯判别 Paper 2。

完整实测表见 [`docs/21`](docs/21_V3.5_Cascade_留出簇零覆盖诊断_20261202.md)。按本范围重写的 [V3.5 主稿](manuscripts/cascade_crc_ncs_v3_5.md)、[LaTeX/PDF](manuscripts/cascade_crc_ncs_v3_5.pdf) 与 [判别专用补充材料](manuscripts/supplementary_cascade_v3_5.md) 已形成；保留 V3.4 冻结手稿与勘误供审计。正文呈现点估计、历史条件重采样、图表和零覆盖限制，不把历史 `500×` 重抽样改写为新运行；**HOLD 16/22 不变，仍无投稿放行或独立数学审计**。

### 原双轨总体安排（历史计划，受上述现行范围约束）

- **主攻组合 A（100% 离线公开表纯干实验，0 湿实验、0 基因合成）**：
  1. **Track 2 — `Cascade-CRC`（最优先纯 CPU 突破）**（目录：[`projects/topo_expr_rc/`](projects/topo_expr_rc/)）：首选 ***Nature Computational Science***，备选 ***Molecular Systems Biology***（可选先挂 bioRxiv/arXiv 或冲 RECOMB 2028）；算力总上限 **70 GPUh**。**核心边界**：Layer 3（`SolubleMPNN`/`ESM3-open-1.4B` 离线似然审计）拆为独立 `gate_1b`，不阻塞纯 CPU 核心 `gate_1a`；**统一从范围移除 `Adaptyv EGFR 601`**，严格锁定 `Garcia (570)`、`Overath (3,676 行，3,669 行有标签)`、`Bits to Binders (12,000)` 与 `MGnify (1.8M)`。
  2. **Track 1 — `WellSafe-Cell`（超算 / Colab GPU 并行推进）**（目录：[`projects/regulon_rank_cp/`](projects/regulon_rank_cp/)）：首选 ***Nature Machine Intelligence***，备选 ***Nature Methods*** / ***Genome Biology***（可选 RECOMB 2028）；算力总上限 **150 GPUh**。完整覆盖 `Tahoe-100M`、`X-Atlas/Orion`、`Replogle` 与 `Arc VCC 2025 H1`（`cell-eval2`）。
- **后续执行总方案（已完成 Phases A–E，详见 [`docs/22`](docs/22_V3.5_双论文后续推进与止损执行方案_20261202.md)）**：
  - **Phase A（已完成，tag `v3.5-cascade-audit-clean`）**：Git 基线 + Paper 2 PDF 逐页终审 + 真重拟合标准 Cluster Bootstrap；
  - **Phase B / B2（已完成，SCNet `130079537`，`0.429222 GPUh`）**：Apptainer 容器验收 + `SolubleMPNN` LoRA/DPO 15 折 LOTO 执行 `gate_1b`（**FIX 21/22**，`winrate_gain = -0.06437 < +0.08`，触发选项 A 锁定纯判别 Paper 2）；
  - **Phase C–D（已完成，tag `v3.5-phase-d-complete`，SCNet `130149296` / `130149007`，`0.78387 GPUh`）**：Paper 1 官方 `scGPT` / `SE-600M` / `cell-eval2` 审查钉扎、`unseen-target` 拆分与 7 行确认门执行（**PIVOT 20/24**，触发选项 A）；
  - **Phase E（已完成，tag `v3.5-phase-e-complete`）**：Paper 1 V3.5（9 页主稿 + 6 页补充 + 5 张精确 CSV + 3 组矢量图）重写与逐页 PDF 审校 + 双论文 V3.5 收口验证。
- **机动备选线（Plan B）**：若任一主线在 **Gate 0 或 Gate 1** 连续 2 轮 FIX 仍触发 **PIVOT（止损转向）**，按 [`docs/22`](docs/22_V3.5_双论文后续推进与止损执行方案_20261202.md) 执行降级或切换备选方案（`CFC-Boltz`）。

---

## 三、 分阶段详细推进步骤与量化判断准则（Go / Fix / Pivot）

每次推进一个 Gate 只能做出三种裁决之一：
- **GO（放行）**：全部必达阈值一次性满足，冻结当前阶段产物并进入下一阶段。
- **FIX（限期修复）**：核心理论方向成立，但存在工程解析 bug、超参微调或单组未达标，允许在**不超过该阶段剩余 GPUh 预算**内修复重测（最多 2 轮）。
- **PIVOT（止损转向）**：核心定理经验前提被证伪、连续 2 轮 FIX 仍未过线、或预算耗尽仍无显著增益，立即终止该分支并启用备选策略/机动线。

---

### Phase 0（第 1 周）：去生态基础设施与数学核验（Gate -1）

#### 推进步骤
1. **初始化本地/集群独立工作环境**：
   - 将仓库通过标准 Git 托管（任意 Git 服务器或本地 bare 仓库），复制 `.env.example` 为 `.env`，将 `AI4S_DATA_DIR` 与 `AI4S_CACHE_DIR` 指向高速本地盘或 HPC `$SCRATCH`。
2. **环境与零锁定自检**：
   - 执行 `make check-env`（调用 `scripts/check_env.py`），校验 Python ≥ 3.10、核心科学计算包、V3.2 历史 manifest、V3.4 可选的审计协议与两份现行 `gate_protocol_v3.5.json` 完整性，并全仓扫描确保代码与配置中零硬编码 Google Drive 路径。
3. **核心定理最小数值单元测试**：
   - 执行 `make test`（对 `tests/` 全目录运行 pytest，包含 `tests/test_core_theorems.py`、V3.4 历史回放与 V3.5 证据契约测试），在纯 CPU 上验证定理 1A/1B/1C 与定理 2A/2B 算子及 `evaluate_gate.py` 裁决逻辑。

#### Gate -1 判断准则

| 检验项 | GO（放行）条件 | FIX 条件 | PIVOT / 阻断条件 |
| :--- | :--- | :--- | :--- |
| `make check-env` | 退出码 `0`，所有 JSON 协议校验通过，零硬编码云盘路径 | 缺包或环境变量未配置（10 分钟内补装/配置） | 核心 Python 环境不可用 |
| `make test` | `tests/` 全目录 pytest **100% 通过**（含定理算子、V3.4 历史回放与 V3.5 证据契约） | 单一数值容差边界需修正 | 核心定理算子与 `05_V3.2` 公式存在数学矛盾（需回溯 `06_V3.2`） |

---

### Phase 1（第 2–4 周）：数据摄取、防泄漏清洗与核心前提验证（Gate 0）

> **预算红线**：Paper 1 ≤ **15 GPUh**；Paper 2 ≤ **10 GPUh**（小表仅需 CPU）。

#### Track 1 (`WellSafe-Cell`) 推进步骤
1. **Tahoe-100M 流式孔级聚合（本地磁盘 `< 5 GB`）**：
   - 通过 `datasets` 流式读取 `tahoebio/Tahoe-100M`，严禁全量拉取 `429 GB` 原始 Parquet。
   - 强制调用 [`projects/regulon_rank_cp/src/hygiene.py`](projects/regulon_rank_cp/src/hygiene.py)：
     1. 切片 `genes[1:]`, `expressions[1:]` 剥离首元素 CLS 占位符（值 `-2`）；
     2. 剔除损坏板 `plate13`；
     3. 严格按物理孔主键 `sample=smp_XXXX` + 同板 `DMSO_TF` 对照聚合伪批量差分矩阵。
2. **X-Atlas/Orion 与 Replogle 下载与划分**：
   - `X-Atlas/Orion` 流式过滤 `pass_guide_filter == 1`，以 `gene_target == 'Non-Targeting'` 为同 GEM 批次对照（`< 2 GB`）；留出整条细胞系 + 未见通路簇（`cosine distance > 0.5`）。
   - `Replogle` 下载 `K562`/`RPE1` `.h5ad`（`< 4 GB`），建立跨谱系（`K562 <-> RPE1`）留出折。
3. **验证定理 1A（超神谕悖论）与定理 1C 反例前提**：
   - 在 `Tahoe-100M` 上分别计算**同孔留出**与**异孔留出（Well-Disjoint）**下基线相关性跌落幅度，并与 `operators.py` 中随机效应/零和 ANOVA 闭式公式预测值做回归对账；
   - 在距离偏移分箱（`cos > 0.5`）上复现未加权 LTT / 经验风险单调化 `gCRC` 的经验 FDP 违约现象。

#### Track 1 Gate 0 判断准则

| 检验指标 | GO（放行） | FIX（限期修复） | PIVOT（止损/调整） |
| :--- | :--- | :--- | :--- |
| 数据卫生与磁盘占用 | `Tahoe` 缓存 `< 5 GB`，`plate13` 与 CLS `-2` 100% 清除，零跨拆分孔泄漏 | 缓存超标或个别基因 ID 未对齐（清理脚本重跑） | 源仓库关键元数据字段缺失无法还原物理孔 |
| **定理 1A 闭式预测拟合度** | 跨药物预测跌落 vs 实测跌落 **$R^2 \ge 0.85$** | $0.70 \le R^2 < 0.85$（检查是否混入同板对照偏差或未去除低 UMI 孔） | **$R^2 < 0.70$**（表明 $\sigma_u^2 > \sigma_\gamma^2$ 方差结构不成立，需重构方差假设或切 Plan B） |
| **偏移下现有校准器违约复现** | 未加权 LTT 与 `gCRC` 在 `cos > 0.5` 远端箱实测 FDP $> \alpha$（如 $> 0.15$ at $\alpha=0.10$） | 仅在极端分箱违约，需核对距离度量与 `K` 设定 | 所有常规未加权方法在漂移下已自动满足 $\le \alpha$（缺少核心风险痛点） |

---

#### Track 2 (`Cascade-CRC`) 推进步骤
1. **四大静态表精确下载与去泄漏清洗（全量 `< 3.6 GB`，可单机 CPU 完成）**：
   - `Garcia (2026)`：`PRO-35-e70453-s002.csv`（`147.1 KB`），强制使用 `hygiene.py` 剔除 44 条已入 RCSB PDB 的 NMR 结构，锁定 **570 条 PDB-unseen 净子集**（Leave-One-Study-Out）。
   - `Overath (2025)`：直接从 Zenodo `15722219` 下载预计算 >200 维特征 CSV（**0 PyRosetta 依赖**），按靶点序列相似度 `< 30%` 划分 Leave-Target-Cluster-Out。
   - `Bits to Binders (2026)`：下载 Zenodo `22015801`（`573 MB`），保留四/三阶段标签与预计算特征，按 **Leave-Team/Generator-Out** 划分。
   - `MGnify 1.8M (2026)`：下载 Zenodo `19411306` 主表（`2.2 GB`）及 `figures.zip`（`715.6 MB`），过滤与目标测试集序列相似度 `>= 30%` 的同源域，形成严格不交外部锚点集 $\mathcal{D}_{\text{ext}}$。
2. **验证定理 2A/2B 前提诊断**：
   - 验证多阶段存活瓶颈（如 K+E 富集螺旋在高 `pLDDT` 下的停滞/不结合失败率）；
   - 检验跨拓扑校准偏置 $\Delta_{\text{cal}} \neq 0$（统计显著性检验）及**无标签分位强行拉齐（A2）**导致等覆盖率精确度回落。

#### Track 2 Gate 0 判断准则

| 检验指标 | GO（放行） | FIX（限期修复） | PIVOT（止损/调整） |
| :--- | :--- | :--- | :--- |
| 数据去泄漏与依赖 | Garcia 严格为 **570 行**，Overath **0 PyRosetta**，MGnify `< 30%` 序列去重完成 | 列名映射或阈值字段解析异常 | 数据源下架或关键阶段标签缺失 |
| **跨拓扑校准失配 $\Delta_{\text{cal}} \neq 0$** | 至少 2 个基准上不同拓扑同分位真实命中率差异显著（$p < 0.01$） | 仅在细粒度拓扑下显著（检查样本量与拓扑合并粒度） | 各拓扑校准曲线完全重合（$\Delta_{\text{cal}} \approx 0$，全局阈值已最优） |
| **无标签分位拉齐退化（定理 2B 引理）** | 无标签分位拉齐在等覆盖率下 Precision 低于 `global-eq` | 仅在特定参与率 $\phi$ 区间略低 | 无标签分位拉齐全面显著超越有标签锚定（违背引理前提） |

> **状态（2026-11-29）：Gate 0 = GO**。Garcia 570 行、$\Delta_{\rm cal}$ 两项基准 $p=2.51\times10^{-5}$ / $1.26\times10^{-47}$、oracle 校准后分位拉齐在 15% 均退化（$0.765<0.784$ / $0.324<0.415$，Overath 6 个参与率全部退化）。MGnify 主表（2.23 GB）、训练索引（137.9 MB）与 `figures.zip`（715.6 MB）均已下载并 MD5 校验。$\mathcal D_{\rm ext}$ 锚定只能用 RFdiffusion binder 子集（599 行/86 正例）；dark matter 子集与 Garcia 重叠 553/570，已排除。锚定加载/拟合已实现（WP2-2），但序列不交性未核实，**未用于** $\varepsilon_n\equiv0$。

---

### Phase 2（第 5–10 周）：核心算子实现与防稻草人消融矩阵（Gate 1）

> **预算红线**：Paper 1 ≤ **65 GPUh**；Paper 2 ≤ **45 GPUh**。
> **执行铁律**：必须严格按 `docs/05_V3.2` 的 7 行防稻草人消融矩阵顺序逐行构建与评测，禁止跳过强公平基线（Track 1 的 `A1`；Track 2 的 `B1` 与 `global-eq`）。

#### Track 1 (`WellSafe-Cell`) 推进步骤
1. **冻结上游表征**：接入 `SE-600M` / `scGPT` / `PCA-HVG` 冻结嵌入（禁止微调 backbone 以防混杂参数自由度）。
2. **按顺序实现 7 行消融栈**：
   - `B0`：未裁剪跨系均值 / `SE+ST` 固定 Top-K；
   - `A1`（最强零参公平基线）：`B0` + 物理非负硬投影 $\mathcal{P}_{\ge -b_{c^*,g}}$（验证定理 1B 零参收益）；
   - `A2`：`A1` + 靶基因基态存在门 $g_{\text{target}}(b_{c^*,p})$；
   - `A3`：`A2` + 跨基因共享正向通路门 $\psi_\theta$（总可学习标量参数严格 **$\le 30$**）；
   - `A4`：`A3` + 未加权 LTT / 可交换 `ConfPert`；
   - `A5`：`A3` + 经验风险单调化 `gCRC`（Prinster et al., 2026）；
   - `Full WellSafe-Cell`：`A3` + 紧化实轴 $[-\infty, +\infty]$ 严格开区间右连续包络加权 CRC（含微扰距离 × 基态谱双轴核均值匹配密度比加权与 $\hat{\lambda}=+\infty$ 自动弃权）。
3. **运行自动化门禁审计**：将 7 行结果写入 `metrics_gate1.json`，执行：
   `python scripts/evaluate_gate.py --project wellsafe_cell --gate gate_1 --metrics outputs/wellsafe_gate1.json`

#### Track 1 Gate 1 量化通过标准（历史 V3.2 回放；现行 V3.5 见 [docs/20](docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md)）

| 门禁协议字段 | 必须满足的量化阈值 | 未达标时动作（FIX vs PIVOT） |
| :--- | :--- | :--- |
| `a1_naive_floor_clip_must_be_explicit_baseline` | `true`（必须显式汇报 `A1`） | **FIX**：补跑 `A1`，缺此行直接无效 |
| `upregulated_deg_residual_slope_gain_over_a1_min_relative` | 相对 `A1` 上调 DEG 残差斜率相对提升 **$\ge +25\%$**（`>= 0.25`） | 若 `+15%..+25%`：**FIX**（检查 $\psi_\theta$ 通路先验图与特征归一化）；若 `< +10%`：**PIVOT**（正向通路门无效，重设特征或放弃） |
| `downregulated_silent_gene_false_deg_reduction_min_relative` | 近沉默基因假下调 DEG 减少 **$\ge 80\%$**（`>= 0.80`） | 检查基态 $b_{c^*,g}$ 估计噪声分位数；理论应接近 `100%` |
| `far_perturbation_empirical_fdp_max_at_alpha_0_10` | 远端微扰（`cos > 0.5`）经验 FDP **$\le 0.12$**（在 $\alpha = 0.10$ 下） | 若 `0.12..0.15`：**FIX**（检查核均值匹配密度比带宽与截断权重方差）；若 `> 0.15` 或弃权率 `> 85%`：**PIVOT** |
| `cell_eval2_jaccard_relative_gain_over_se_st_min` | `cell-eval2` `JACCARD` 相对 `SE+ST` 提升 **$\ge +35\%$**（`>= 0.35`） | 检查异孔标准差匹配与 Top-K 选集边界 |

---

#### Track 2 (`Cascade-CRC`) 推进步骤
1. **按顺序实现 7 行消融栈（全组严格使用同一套多阶段静态特征）**：
   - `B0`：单结构分（`ESMFold`/`AF` `pLDDT`）+ `global-eq`；
   - `B1`（最强线性公平基线）：同特征加和逻辑回归 $w^\top v$ + Global Fixed-Seq LTT；
   - `B2`：`BoltzGen` 最坏秩聚合 $\max_m \text{rank}_m$；
   - `A1`：对数级联 $\sum_m \log\sigma(v_m)$ + `global-eq` 等覆盖率神谕（隔离定理 2A 增益）；
   - `A2`：对数级联 + 无标签分位拉齐（验证定理 2B 陷阱）；
   - `A3`：对数级联 + `HG-CRC` 树裁剪对照（$N_{\min}=30$）；
   - `Full Cascade-CRC`：分阶段删失乘积似然对数级联 + 外部 `MGnify` $\Delta G$ 锚定（$\varepsilon_n \equiv 0$）+ 帕累托保底偏移二项固定序列 LTT。
2. **开源生成策略离线对数似然审计（无新序列采样）**：
   - 在 `Bits to Binders` / `Garcia` / `MGnify` 已有正例与高分废片对上，计算微调/对齐后 `SolubleMPNN` 与 `ESM3-open-1.4B` 的精确条件对数似然 $\log \pi_\theta(s \mid x)$ 对反转率（Pairwise Win Rate）与 SNIS 期望值。
3. **运行自动化门禁审计**：
   `py -m scripts.evaluate_gate --project cascade_crc --gate gate_1 --metrics outputs/cascade_gate1_full.json --out outputs/gate1_full_evaluation.json`（Gate 1a + 1b 合并后的五项判定）

#### Track 2 Gate 1 量化通过标准（历史 V3.2 回放；现行 V3.5 见 [docs/20](docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md)）

| 门禁协议字段 | 必须满足的量化阈值 | 未达标时动作（FIX vs PIVOT） |
| :--- | :--- | :--- |
| `same_feature_logistic_regression_b1_must_be_explicit_baseline` | `true`（必须显式汇报同特征 `B1`） | **FIX**：补跑同特征 `B1` |
| `equal_coverage_15pct_precision_gain_over_b1_and_global_eq_min_relative` | 等参与率 `Part=15%` 下相对 `B1` 与 `global-eq` 的精确度相对提升 **$\ge +12\%$**（`>= 0.12`） | 若 `+5%..+12%`：**FIX**（排查阶段删失似然正则与锚点映射 $\hat{h}_\tau$）；若 `< +5%`：**PIVOT**（考虑转投 AAAI 或切换 `CFC-Boltz`） |
| `beta_barrel_and_non_helical_recall_gain_over_global_eq_min_relative` | $\beta$-桶 / 非螺旋拓扑召回率相对 `global-eq` 提升 **$\ge +25\%$**（`>= 0.25`） | **FIX**：调高帕累托最低保留约束 $\phi_{\min,\beta}$ 并检查 `Figure 3` 前沿斜率 |
| `held_out_group_selective_fdr_violation_rate_max_at_delta_0_10` | 留出靶点/拓扑最坏组在 $\delta=0.10$ 下选择性 FDR 违约率 **$\le 0.10$** | 若 `> 0.10`：**FIX**（核查 $\mathcal{D}_{\text{ext}}$ 与 $\mathcal{D}_{\text{cal}}$ 的 `<30%` 序列去重，确保 $\varepsilon_n \equiv 0$ 严格成立） |
| `logged_table_pairwise_loglik_winrate_gain_over_base_mpnn_min` | 离线正负例配对对数似然胜率相对基础 MPNN 提升 **$\ge +15\%$**（`>= 0.15`） | 若 `+8%..+15%`：**FIX**（调整 KL 温度 $\beta$ 与对数级联截断下界）；若 `< +8%`：可降级为纯判别式校准投稿，或重训对齐头 |

> **状态（2026-11-29）：Gate 1a = PIVOT（2/5，exit 2）**。可部署 A2 行的 15% 精度增益 +13.3%（Garcia 0.5930 vs 0.5233）过线；β/非螺旋代理召回增益 −71.4% 未过；留出组 FDR 判据因嵌套 LTT **全程弃权（coverage=0）** 而不可评估（描述性分组违约率 Garcia 0.875、B2B 1.000）；逐对胜率已在 WP2-3 执行并失败（−0.0208）。`Full_cascade_kkt` 的 KKT 配额使用被评测行标签，只作 oracle 上界（Garcia P=0.7209，但 β 召回 0.0435）。B2B 在阶段编码修正后 A1 有弱排序信号（OOF AUC 0.608、AP 0.0736 ≈ 1.25× 正例率），但 @15% 精度仅 0.075、FDR 0.925，**尾部不可认证**。
>
> **WP2-2b 覆盖率优先扫描（2026-11-29，三张表）**：$\alpha=0.15$ 在留出组与组内两种视角、四个得分、1%–50% 九个 $q$ 上**全部零覆盖**（Garcia / B2B / Overath）；组内 Garcia 到 $\alpha=0.20$ 才有 5.1% 覆盖（P=1.000, FDR=0），$\alpha=0.30$ 时 9.4%（P=0.955, FDR=0.045）；Overath 仅 $\alpha=0.5$ 经单阈值出现约 2%；B2B 在 $\alpha\le0.5$ 全零。留出组零覆盖同时来自固定序列头部中断与跨簇阈值不迁移（Garcia 校准折 7/11 通过、留出组 FDR 0.670；Overath 全部 $q\times\alpha$ 为 0/15）。强正向描述性结果：Overath 的逐靶点等配额 A2 在 $q=1\%$ 把 precision 从 0.000 提到 0.676（FDR 0.324），@15% 为 0.207→0.296。**覆盖率优先不能救回 Gate 1a；A2 是排序修正，不是风险证书。**
>
> **WP2-3 / Gate 1b 离线胜率审计（2026-11-29，零 GPU 代理）**：用表内已登录列（B2B 的 LigandMPNN `mean_of_probs` 取对数 + ESM-2 条件 LL；Garcia 的 MPNN Score）计算零样本级联倾斜 $\pi_{\rm base}e^{\beta S_{\rm cas}}$ 的配对胜率。折内重拟合、同簇 β 选择、高分废片主口径：Garcia +28.7%（CI −9.3%..+97.8%，n=86，β 贴边），B2B **−2.1%**（CI −10.4%..+5.9%）；取最差表 **−0.0208**，未过 +0.15。B2B 同队 macro AUC 0.4955→0.4966；全部非 Up 负例上的 +13.9%/+29.0% 是回收阶段混杂。合并后 `gate_1` = **PIVOT（2/5，exit 2）**。该审计是协议对齐模型的代理（`protocol_object_measured=false`），GPU LoRA/DPO 对齐头仍未执行，不能当作对齐模型的上界。
>
> **WP2-2c / A4-block 后验消融（2026-11-29，零 GPU）**：验证"每关独立特征子集 + 簇内校准"。结论是**规则族的可行性否定**，不是调参失败：`A4_global_pct` 与 A2 的选择集 Jaccard=1.000（三表，代数恒等）；`A4_block_pct` 的 Garcia 精度 +6.7%（<12%）、β −42.9%、非螺旋 −50.0%，B2B 三项全负（−31.9% / −62.0% / −52.8%）；每关特征块使 B2B AUC 从 0.608 降到 0.380，Garcia 簇内 macro AUC 仅 +0.008 且落在 60 个分配零分布内，冻结的领域分配在 AP（Garcia）与精度（B2B）上都是 60/15 个合法分配中的最小值。等配额上界 $R_{\max}$ 显示 15% 下四条判据腿有**三条**不可达（Garcia 非螺旋 0.3768<0.3986；B2B β 0.3185<0.3815、非螺旋 0.2532<0.3768），故 `status=INFEASIBLE_AT_15PCT_FOR_EQUAL_RATE`。A2 自身的簇 bootstrap 95% CI 也跨零（+0.047 [−0.115,+0.208]，MDE80=0.232）。Gate 1 维持 PIVOT（1b 独立失败 −0.0208）。

---

### Phase 3（第 11–18 周）：统计压力测试、可复现冻结与投稿交付（Gate 2）

> **预算红线**：Paper 1 ≤ **40 GPUh**（含消融余量共 ≤ 150 GPUh）；Paper 2 ≤ **15 GPUh**（总量 ≤ 70 GPUh）。

#### 推进步骤
1. **500 次分层重抽样与置信区间**：对全量主表（Table 1/2/3）运行 500 次分层 Bootstrap（`AI4S_SEED` 固定种子），生成均值与 95% 置信区间，检验边界条件（A1–A3 与 B1–B3）敏感性。
2. **出版级矢量图表渲染**：使用 `matplotlib`/`seaborn`（色盲友好 Okabe-Ito / NPG 色板，$\ge 8\text{ pt}$ 字体，显式单位与误差棒）输出 PDF/SVG 矢量图存入 `outputs/figures/`：
   - Track 1：方差相图（Fig 1）、同孔 vs 异孔对账散点（Fig 2）、奇异值谱对比（Fig 3）；
   - Track 2：线性 vs 双曲级联相图（Fig 1–2）、Price of Topological Diversity 帕累托曲线（Fig 3）。
3. **LaTeX 成稿与红队终审**：直接以 [`docs/05`](docs/05_V3.2_双篇核心定理体系与离线公开表消融定稿_20261128.md) 的 9 页章节预算与 [`docs/06`](docs/06_V3.2_五大核心定理附录级逐行数学证明底稿_20261128.md) 的逐行证明组织 LaTeX，核对所有数值与 `outputs/` 生成的 JSON 完全一致（严禁手工改数）。

#### Gate 2（投稿放行）判断准则

| 审计维度 | GO（允许投稿）条件 | 拦截规则（HOLD / FIX） |
| :--- | :--- | :--- |
| **自动化门禁全绿** | `evaluate_gate.py` 对 `gate_0` 与 `gate_1` 均返回 `PASS` | 任一指标退化立即回退排查，禁止带病投稿 |
| **纯干实验边界合规** | 正文与附录 100% 为离线公开表回测，零虚构湿实验或自循环代理指标 | 发现任何未屏蔽标签泄漏或自打分表达立即重写 |
| **一键复现验证** | 在全新目录按 `README.md` + `Makefile` 重新运行核心脚本与 `pytest` 全绿 | 存在路径硬编码或未固定随机种子导致的指标漂移 |

---

## 四、 风险台账与高发排雷速查表

1. **Tahoe-100M 首元素 `-2` 陷阱**：未执行 `genes[1:]`, `expressions[1:]` 会把 CLS marker 算作基因表达极值，直接污染方差估计（`hygiene.py` 已内置防呆）。
2. **Tahoe `plate13` 坏板污染**：未剔除 `plate13` 会人为放大 $\sigma_u^2$，必须显式过滤。
3. **Garcia 44 条已入 PDB 结构泄漏**：评估 `AF2`/`AF3`/`ESMFold` 时未过滤已入 PDB 的 44 条 NMR 设计会导致伪高 AUC，必须严格锁定 **570 条 PDB-unseen 子集**。
4. **Overath PyRosetta 许可证阻塞**：切勿重跑其 GitHub 原始特征提取脚本，直接拉取 Zenodo `15722219` 已算好的 >200 维特征 CSV。
5. **算力失控止损**：任一项目单阶段超出 `configs/runtime.yaml` 规定 GPUh 上限 20% 仍未通过 Gate，必须暂停运行并触发人工架构复盘或切换至 `CFC-Boltz`。
