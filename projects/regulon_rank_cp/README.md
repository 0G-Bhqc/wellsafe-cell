# WellSafe-Cell — V3.5 真实对象验证

- 目标期刊：Nature Machine Intelligence（目标，不表示接收或投稿就绪）。
- 现行协议：[gate_protocol_v3.5.json](gate_protocol_v3.5.json)。
- 真实公开表入口：`scripts/run_gate1_replogle_v35.py`，K562 ↔ RPE1，唯一 Ensembl 基因对齐、显式删除非有限基因列、对照/未映射/低细胞数 QC、canonical target 聚合与 target 级 60/20/20 留出。B0–B3 为描述性线性基线；测试靶标真值不参与拟合、校准或选择。
- 描述性 `GO`（`gate_1_real_replogle_baseline_v3_5`，38/38）只代表真实表 `seen-target` 基线、拆分审计、描述性指标与证据哈希完整；不表示 `unseen-target` 泛化、原超神谕命题或神经模型通过。
- 真实冻结骨干（`pca_hvg`、`scgpt:130149296`、`se600m:130149007`，SIF `65137da0...`，`0.78387 GPUh`）× 3 套真实公开数据集（`Replogle K562<->RPE1`、`X-Atlas PIE HCT116<->HEK293T`、`Arc VCC 2025 H1`）× 7 行消融 + 官方 `cell-eval2` 已通过 `run_gate1_frozen_model_confirmation_v35.py` 完成确认门评测，裁决为 **`PIVOT`（20/24 passed, 0 BLOCKED）**。依据 `docs/22` 选项 A 止损重写为 [`manuscripts/wellsafe_cell_v3_5.pdf`](../../manuscripts/wellsafe_cell_v3_5.pdf) 与 [`manuscripts/supplementary_wellsafe_v3_5.pdf`](../../manuscripts/supplementary_wellsafe_v3_5.pdf)；缺前置核验或未钉扎时仍严格返回 `BLOCKED`。
- V3.4 `run_gate1_full_embeddings.py` 是半合成 `Batch72` 历史诊断，需 `--legacy-diagnostic`，已严格隔离于主结论之外。

超算步骤和统计披露见 [V3.5 执行说明](../../docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md)。
