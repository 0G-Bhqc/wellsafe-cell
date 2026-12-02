# AI4S_LifeSci_2027 — V3.5 容器化证据分级验证

**当前状态（2026-12-01）**：V3.5 已进入协议、门禁、真实公开表基线、溯源与 Apptainer/Slurm 执行配置。它是**可执行的验证方案升级，不是双论文已完成真实模型验证或投稿放行**。

- V3.2/V3.4 的代码、结果、手稿和图保留为历史审计证据，未被覆盖。
- WellSafe-Cell 已实际运行 Replogle K562 ↔ RPE1 双向、seen-target 目标级留出的描述性线性基线（B0–B3）；V3.5 门禁 **GO 38/38** 仅表示真实表读取、拆分审计、描述性指标与哈希完整，**不表示神经模型、unseen-target 泛化或 cell-eval2 通过**。
- Cascade-CRC 的 Paper 2 当前按 **Track 2a + Track 2b-Budget 纯判别双轨**定稿（2026-12-02，选项 A）；Track 2b-Cert 已降级为局限性，跨簇风险控制未验证。三个留出簇证书覆盖率均为 0、选择数为 0，故 V3.5 门禁仍为 **HOLD 16/22**，不是投稿放行。真实 SolubleMPNN decoder LoRA/DPO **未运行**。
- 缺少模型、骨架、输入或评测适配器时明确 `BLOCKED`，不再因文件存在或 checkpoint 参数而误标真实执行。确认性门禁还要求 `configs/model_identity_v3_5.json` 中已审查的 checkpoint/输入/模型清单/SIF 钉扎；当前未钉扎，故保持 BLOCKED。

## 快速入口

| 内容 | 入口 |
|---|---|
| **后续推进与止损执行方案** | [docs/22](docs/22_V3.5_双论文后续推进与止损执行方案_20261202.md) |
| V3.5 执行与证据边界 | [docs/20](docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md) |
| Cascade 留出簇零覆盖诊断 | [docs/21](docs/21_V3.5_Cascade_留出簇零覆盖诊断_20261202.md) |
| 真实 Replogle 描述性基线 | `python -m projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 --data-dir data --out .cache_local/wellsafe_replogle_baseline_v3_5.json` |
| 真实公开表 Cascade 判别双轨与弃权审计 | `python -m projects.topo_expr_rc.scripts.run_gate1_v35_cpu --data-dir data --a4-json outputs/cascade_a4.json --coverage-sweep outputs/coverage_sweep.json --out .cache_local/cascade_gate1a_v3_5.json` |
| 现行门禁 | [WellSafe V3.5](projects/regulon_rank_cp/gate_protocol_v3.5.json) · [Cascade V3.5](projects/topo_expr_rc/gate_protocol_v3.5.json) |
| 超算 CPU / 模型预检 | [scripts/scnet/](scripts/scnet/run_v35_wellsafe_replogle.sh) · [容器说明](docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md) |
| Cascade Paper 2 判别专用 V3.5 工作稿 | [主稿 Markdown](manuscripts/cascade_crc_ncs_v3_5.md) · [PDF](manuscripts/cascade_crc_ncs_v3_5.pdf) · [补充材料](manuscripts/supplementary_cascade_v3_5.md)（HOLD 16/22，非投稿放行） |
| 历史手稿（V3.4 测试基线） | [wellsafe_cell_nmi_v3_4.pdf](manuscripts/wellsafe_cell_nmi_v3_4.pdf)（非当前投稿放行）· [V3.5 证据勘误](manuscripts/V3_5_EVIDENCE_ERRATA.md) |

```sh
uv run --offline --no-project --python 3.12 --with anndata --with pyarrow --with pytest --with matplotlib --with scipy --with pandas --with numpy python -m pytest -q tests/
```

统计容器需先生成带哈希的锁文件，再构建 SIF。模型专用镜像在官方源码、许可证、权重、预处理与 golden-output 审查前故意不可构建。详见 docs/20；没有在本机声称已构建镜像或提交超算作业。

## 关键边界

- 有符号的 Replogle `X` 不作为原始非负表达；`fold_expr/control_expr` 不作为全基因独立 DEG 真值。
- 真实表基线不等于真实 scGPT/SE-600M；Garcia 的 MPNN Score/氨基酸组成不等于 SolubleMPNN。
- FDP 必须同时披露平均逐扰动、pooled、弃权率与有效选择数；全弃权/零覆盖不是有效证书。
- 100% 干实验，不包含新湿实验；本次没有提交 Git、上传项目数据或启动远程超算作业。
