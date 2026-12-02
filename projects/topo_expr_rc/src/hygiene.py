"""Mandatory benchmark leakage guards for Garcia (2026), Overath (2025), and Bits to Binders (2026)."""

from __future__ import annotations

from typing import Sequence
import pandas as pd


def filter_garcia_pdb_unseen(
    df: pd.DataFrame,
    nmr_col: str = "in_pdb_nmr",
    expected_clean_rows: int | None = 570,
) -> pd.DataFrame:
    """
    Exclude the 44 designs with solved NMR structures in RCSB PDB per Garcia et al. (2026) §4.1.
    """
    if nmr_col not in df.columns:
        raise ValueError(f"Expected PDB/NMR flag column '{nmr_col}' in Garcia DataFrame.")
    clean = df[~df[nmr_col].astype(bool)].copy()
    if expected_clean_rows is not None and len(clean) != expected_clean_rows:
        raise ValueError(
            f"Expected {expected_clean_rows} PDB-unseen Garcia rows, got {len(clean)}."
        )
    return clean


def assert_group_disjoint(
    train_groups: Sequence[str],
    cal_groups: Sequence[str],
    test_groups: Sequence[str],
) -> None:
    """Enforce zero study/target-cluster/team overlap across train/cal/test splits."""
    s_tr, s_cal, s_te = set(train_groups), set(cal_groups), set(test_groups)
    if s_tr & s_cal or s_tr & s_te or s_cal & s_te:
        raise AssertionError("Group leakage detected across leave-group-out splits.")
