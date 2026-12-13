# Data version hierarchy

The submission package uses a scoped version hierarchy rather than a single mixed table:

1. **V4 frozen tables** govern the five-panel pseudobulk leaderboard, A1 silent-gene support audit, Arc `cell-eval2` comparison, and standard `Full_WCRC` audit. These support Extended Data Tables 1–3 and Figs. 2–4.
2. **V5 frozen tables** govern Arc paired Wilcoxon inference, multi-seed stability, and Proposition 1D zero-DEG audits. These support Extended Data Figs. 1–2 and Table S2.
3. **V6 frozen tables** govern official native `State` outputs, `CA-WCRC`, multi-split robustness, split/usage auditing, and compute accounting. These support Table 1, Fig. 5, Extended Data Table 4, and Tables S3–S6.

The V6 CA-WCRC rerun contains diagnostic pooled-Pearson fields. They are preserved in Source Data for auditability but are not used to replace the frozen V4 leaderboard estimates. All packaged files are indexed by package-relative path, byte size, and full SHA256 digest in `Source_Data_Index.csv`.
