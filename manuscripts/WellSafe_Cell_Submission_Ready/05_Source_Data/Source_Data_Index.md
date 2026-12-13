# Source Data Index

All paths are relative to the submission package. SHA256 digests are computed over the exact packaged bytes.

## Version hierarchy

- **V4**: authoritative for the five-panel pseudobulk leaderboard, A1 support audit, Arc cell-eval2 table, and standard Full_WCRC audit (Extended Data Tables 1–3; Figs. 2–4).
- **V5**: authoritative for Arc paired Wilcoxon inference, three-seed stability, and Proposition 1D zero-DEG audits (Extended Data Figs. 1–2; Table S2).
- **V6**: authoritative for official native State outputs, CA-WCRC, multi-split robustness, split/usage audit, and compute ledger (Table 1; Fig. 5; Extended Data Table 4; Tables S3–S6).
- Diagnostic `raw_pooled_pearson` fields in the V6 CA-WCRC table belong to the CA-WCRC rerun and are not used to populate the V4 Extended Data Table 1 point estimates.

## Files

| Path | Version | Scope | Bytes | SHA256 |
|---|---|---:|---:|---|
| `05_Source_Data/stage2_arc_cell_eval2.json` | V4 | Arc cell-eval2 JSON | 77230 | `1f0cb2e257e60c97b83718657dc40fc5c499c4c3bbfc379a53022052d2ed5ff8` |
| `05_Source_Data/stage2_colab_trackb_metrics.json` | V4 | Track B metrics | 128326 | `44f40a836cd4ed50d9d7a131507fcf431b35d76870da5ac8c97f2fb7d4e6e4d3` |
| `05_Source_Data/stage2_cpa_state_pb_metrics.json` | V4 | SCNet metrics | 127737 | `b0c60a13a547f81b51a54b8ad24e02822f4bb45f86566db6bdd9d8a746222ef4` |
| `05_Source_Data/stage2_multiseed_stability.json` | V5 | multi-seed stability JSON | 34948 | `dd8375d5a6206e3b29a2d9f263f59d8fa3c758fd66c9141e14d7712dd4943070` |
| `05_Source_Data/stage2_nonlinear_heads_metrics.json` | V4 | nonlinear head metrics | 320845 | `77113fcb8ef40d4ff93ee73382064eba265a97975f7eac3b3f1689dc29f2aa17` |
| `05_Source_Data/stage2_scgpt_ft_metrics.json` | V4 | scGPT-FT metrics | 64055 | `830e06c17ccb49f738fe92338689b9b2a3d7aac5ab5782cc83047b44fad8ec78` |
| `05_Source_Data/stage2_v5_paired_and_multiseed.json` | V5 | paired and multi-seed JSON | 96171 | `74b95baa60eb8249e7c8519cd39fc39cb11aac43c302c57beed9080a4aea705d` |
| `05_Source_Data/stage2_v6_cawcrc_and_multisplit.json` | V6 | CA-WCRC and multi-split JSON | 892714 | `70c2f2741ea9c4614137b3beeb47213ef9b0cc367ef7d7e086aad4a8a7d56171` |
| `05_Source_Data/stage2_v6_official_native_state_audit.json` | V6 | native State JSON | 355739 | `a3f7dcad4c075b97cb6dc0bcb4baa982a77439c8f43164ab23cc655b12a31379` |
| `05_Source_Data/stage2_v6_split_3501.json` | V6 | multi-split seed 3501 | 201950 | `f5d2dd3a177793a3c8f1d0d4849589fc19c32ee74d4175d5b5fb357e8f00327f` |
| `05_Source_Data/stage2_v6_split_3502.json` | V6 | multi-split seed 3502 | 200599 | `33c097a16086e6465d479121e8f24735ca32659c2e13446800722163678523aa` |
| `05_Source_Data/stage2_v6_split_3503.json` | V6 | multi-split seed 3503 | 199505 | `f891dfeb03c2e186a1de180bc40dbff6f0ce04379c39cb644eeca785339ac21d` |
| `05_Source_Data/table1_stage2_5panel_cross_arch_leaderboard.csv` | V4 | pseudobulk leaderboard / support / standard WCRC | 20832 | `14e40f7f584a4d91d8e39ce01c90f0672b5800f5809562288af2520aa586ed12` |
| `05_Source_Data/table2_stage2_arc_vcc_cell_eval2_vs_meandelta.csv` | V4 | Arc cell-eval2 | 5488 | `bb3314f875b8c28ac8df90b680182a9078fa1baf2b50a9d46f5c966978e5a2fc` |
| `05_Source_Data/table3_stage2_theorem1b_a1_cross_arch_invariance.csv` | V4 | A1 silent-gene support audit | 10553 | `3c24c7a63e422575a1b37f547ac524fa57091d8e84b97e6e5caff1c5e26f3ded` |
| `05_Source_Data/table4_stage2_theorem1c_wcrc_cross_arch_audit.csv` | V4 | standard WCRC audit | 62753 | `ca7add8aeff4399bda397a5efb88efa635cc2534b4eaee8e344b1fe2be7605ed` |
| `05_Source_Data/table5_stage2_compute_and_zero_cache_ledger.csv` | V4 | Stage 2 compute ledger | 954 | `82c6c9d8848bb491ceec6e30250479b4d7891f8ec54675a1531683b051ddf15a` |
| `05_Source_Data/table_v5_arc_paired_wilcoxon.csv` | V5 | Arc paired Wilcoxon | 2954 | `63b77edd5b8a4f156d80d5a4109d22d18c8245d034fab32892c0b50c32859853` |
| `05_Source_Data/table_v5_compute_ledger.csv` | V5 | V5 compute ledger | 1168 | `305478fb2ca18bab3b4bdbd0fc15e978df22fb9be6b2203f5b08f99374ef9d60` |
| `05_Source_Data/table_v5_multiseed_stability.csv` | V5 | multi-seed stability | 3269 | `69bfdc8edb9b9d8d426633d955a9398db38f0e1fc195774a72efdbbb610d450a` |
| `05_Source_Data/table_v5_prop1d_zero_deg_audit.csv` | V5 | Proposition 1D zero-DEG audit | 13375 | `d4434af5ebff39020b634deba33d106f933f7d103406d65e6abfc8ffcd9aa071` |
| `05_Source_Data/table_v6_cawcrc_vs_wcrc_5panels.csv` | V6 | CA-WCRC vs WCRC | 13886 | `1f8a623a2896d9283d130ebc03e0bd2db99d09e67cec9db1a7114c4c86bb0132` |
| `05_Source_Data/table_v6_compute_ledger.csv` | V6 | GPU compute ledger | 1650 | `0e87b9970f2120689d7964192495f3874804a3d0c465c7a2d52ec625c379726c` |
| `05_Source_Data/table_v6_cpu_compute_ledger.csv` | V6 | CPU compute timings | 277 | `7ca8f842fd54f64c51309344887f33ffd119fffabd445af96b14d24ff6c1eadf` |
| `05_Source_Data/table_v6_multisplit_robustness.csv` | V6 | multi-split robustness | 6729 | `1d772e92ee8c6ddc3426fae0687799e52970d2f3b665879cd13016f3add82ebc` |
| `05_Source_Data/table_v6_official_native_state_audit.csv` | V6 | native State audit | 5462 | `560187812825527a3b9abcf0eaf2fdd7f7e08c9300040c8d106d797db7ce6f52` |
| `05_Source_Data/table_v7_cawcrc_multisplit_matrix.csv` | V6 | CA-WCRC multi-split matrix | 26502 | `d1ae8486af796c45acf80cdc42000b5b8bbb1ff5dfebce94a16c171554d14afd` |
| `05_Source_Data/table_v7_split_and_usage_audit.csv` | V6 | split and usage audit | 3344 | `6fba7aacd7d14b22f00e51e06b7415091c4396b5bc63c15f75eaadc9f87300ee` |
| `05_Source_Data/v6_verified_references.json` | V6 | verified bibliography metadata | 30775 | `4205048b47f0bbb708448735597f062839bc7d611446c9b6dd1ba24e18a4acc5` |
| `05_Source_Data/wellsafe_stage2_multimodel_summary.json` | V6 | Stage 2 summary | 6643 | `527afa6980a987105ca8256bee1ba281e690d687027182fe13fde4336671572b` |
