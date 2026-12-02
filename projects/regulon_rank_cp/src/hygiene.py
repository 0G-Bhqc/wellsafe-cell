"""Mandatory data-hygiene guards for Tahoe-100M and X-Atlas/Orion."""

from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd


def strip_cls_marker(
    genes: Sequence[int] | np.ndarray,
    expressions: Sequence[float] | np.ndarray,
    cls_marker_value: float = -2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strip index-0 CLS marker token (-2) from Tahoe-100M gene/expression vectors.
    Raises ValueError if index 0 does not look like the expected CLS marker or is empty.
    """
    g = np.asarray(genes)
    e = np.asarray(expressions, dtype=np.float64)
    if g.ndim != 1 or e.ndim != 1 or len(g) != len(e):
        raise ValueError("genes and expressions must be 1D arrays of equal length.")
    if len(g) < 2:
        raise ValueError("Vector too short to contain CLS token plus gene entries.")
    if float(e[0]) != float(cls_marker_value):
        raise ValueError(
            f"Expected CLS marker expression {cls_marker_value} at index 0, got {e[0]}. "
            "Check whether CLS token was already stripped to prevent double-slicing."
        )
    return g[1:], e[1:]


def filter_tahoe_samples(
    sample_meta: pd.DataFrame,
    plate_col: str = "plate",
    sample_col: str = "sample",
    excluded_plates: tuple[str, ...] = ("plate13",),
) -> pd.DataFrame:
    """Exclude corrupted plates (default: plate13) and validate physical-well keys."""
    if plate_col not in sample_meta.columns or sample_col not in sample_meta.columns:
        raise ValueError(f"Expected columns '{plate_col}' and '{sample_col}' in sample metadata.")
    cleaned = sample_meta[~sample_meta[plate_col].isin(excluded_plates)].copy()
    if cleaned.empty:
        raise ValueError("No valid Tahoe samples remain after plate filtering.")
    return cleaned


def assert_well_disjoint(
    train_wells: Sequence[str],
    cal_wells: Sequence[str],
    test_wells: Sequence[str],
) -> None:
    """Enforce zero physical-well overlap across train / calibration / test splits."""
    s_tr, s_cal, s_te = set(train_wells), set(cal_wells), set(test_wells)
    if s_tr & s_cal or s_tr & s_te or s_cal & s_te:
        raise AssertionError("Physical well leakage detected across train/cal/test splits.")
