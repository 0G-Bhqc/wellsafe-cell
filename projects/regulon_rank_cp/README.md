# WellSafe-Cell — V3.5 真实对象验证

- 目标期刊：Nature Machine Intelligence（目标，不表示接收或投稿就绪）。
- 现行协议：[gate_protocol_v3.5.json](gate_protocol_v3.5.json)。
- 真实公开表入口：`scripts/run_gate1_replogle_v35.py`，K562 ↔ RPE1，唯一 Ensembl 基因对齐、显式删除非有限基因列、对照/未映射/低细胞数 QC、canonical target 聚合与 target 级 60/20/20 留出。B0–B3 为描述性线性基线；测试靶标真值不参与拟合、校准或选择。
- 描述性 `GO`（当前 38/38）只代表真实表基线、拆分审计、描述性指标与证据哈希完整；不表示 seen-target 之外的 unseen-target 泛化、原超神谕命题、物理 floor、神经模型或真实 cell-eval2 通过。
- 真实 scGPT/SE-600M 需官方冻结表示、checkpoint/输入溯源和真实任务适配；缺失由 `run_gate1_frozen_model_confirmation_v35.py` 输出 BLOCKED。
- V3.4 `run_gate1_full_embeddings.py` 是半合成 Batch72 历史诊断，需 `--legacy-diagnostic`，无投稿放行资格。

超算步骤和统计披露见 [V3.5 执行说明](../../docs/20_V3.5_容器化真实模型验证与执行说明_20261201.md)。
