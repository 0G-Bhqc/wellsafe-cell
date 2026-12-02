## 当前 Paper 2 范围（2026-12-02）

**按纯判别双轨定稿：Track 2a（多阶段对数级联判别）+ Track 2b-Budget（固定预算等配额校准与序列组成代理 Pareto 分配）。** 这是当前写作范围决定，不等于 V3.5 门禁已转为 GO 或手稿已获投稿放行。正文与补充材料见 [V3.5 主稿](../../manuscripts/cascade_crc_ncs_v3_5.md)、[编译 PDF](../../manuscripts/cascade_crc_ncs_v3_5.pdf) 与 [判别专用补充材料](../../manuscripts/supplementary_cascade_v3_5.md)；V3.4 保留为历史审计版本。

- Track 2a：报告分阶段删失对数级联的排序与固定预算判别表现；Bits to Binders 上 A1 相对同特征 `B1` 的 Precision@15% 为 `0.0751` 对 `0.0473`（相对增益 `+58.8%`），OOF AUC 为 `0.6083` 对 `0.5150`。
- Track 2b-Budget：Garcia 15% 等配额相对同特征 `B1` 的精度增益为 `+13.33%`（`0.5233 -> 0.5930`）；`phi_min=0.20` 的 Pareto 分配将 **β-proxy 保留率**从 `0.0870` 提至 `0.2174`（相对增益 `+150%`），同时精度为 `0.5465`。该指标不是独立湿实验的 β-桶结构召回率。
- 两条轨道保留的是交叉拟合后的池化/全局判别或分配度量；部分划分使用留一簇得分，但这不等同于跨簇有限样本 FDR 保证。

## 局限性：Track 2b-Cert 不再作为投稿贡献

依据 [留出簇零覆盖诊断](../../docs/21_V3.5_Cascade_留出簇零覆盖诊断_20261202.md)，**跨簇风险控制未验证，从论文的贡献、标题和摘要中撤回；不把它作为待调参即可通过的门。**

| 设置 | 选择情况 | 可以得出的结论 |
|---|---|---|
| Garcia 簇内 LTT，`alpha=0.30` | A1 选择 `22/234`，coverage `0.0940`，FDR `0.0455` | 仅是该设置下的簇内描述性结果 |
| Garcia / Overath / Bits to Binders 留出簇 LTT，全部 alpha 档 | 每表均 `n_selected=0`、coverage `0.0`、FDR 不可评估 | 跨簇全部弃权，不能声称风险控制或零伪证书率 |

三个留出数据集均无非空证书，因而跨留出簇的伪证书风险不可评估；FDR 与 pooled FDP 的选择分母为空，必须报告为不可评估而非 `0.0`。`0/3` 只描述三个均弃权的数据集，不是实测零伪证书率。继续调阈值只会把弃权换成未经支持的证书，不能解决跨簇信号或簇级样本量不足。除非未来获得新的簇级数据或独立证据并重新审查协议，本论文不再尝试通过更换划分或调参挽救 Track 2b-Cert。既有 LTT 代码和 V3.5 **HOLD 16/22** 保留为负结果与审计证据，不删除、不改判为 GO。

## 执行与证据边界

- 目标期刊：Nature Computational Science（目标，不表示接收或投稿就绪）。
- 现行协议：[gate_protocol_v3.5.json](gate_protocol_v3.5.json)。
- `run_gate1_v35_cpu.py` 重新计算 Garcia 公共表双轨，并以 `data_manifests/cascade_v35_upstream_pins.json` 钉扎的 `cascade_a4.json`、`coverage_sweep.json` 读取既有 Overath/LTT 结果；不是全原始表从零复跑。V3.5 门禁当前为 **HOLD 16/22**。
- 留出簇零伪证书必须与覆盖率、弃权率一起披露；三个留出数据集均为 `coverage=0`、`n_selected=0`，因此 cross-holdout 风险控制不可评估，不能作为有效风险控制通过。
- 真实 SolubleMPNN 需固定骨架、真实逐残基条件 log-prob、decoder LoRA/DPO 和折外评测；缺输入一律 BLOCKED，5 GPUh 增益不足 +0.08 则止损。
- V3.4 `run_gate1b_lora_smoke.py` 仅允许显式 `--smoke-cpu` 代理；真实确认门见 `run_gate1b_real_solublempnn_v35.py`。

容器与执行边界见 [V3.5 执行说明](../../docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md)。
