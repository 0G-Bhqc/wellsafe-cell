"""Offline ingestion for the WellSafe-Cell Gate 0 public static subsets.

Every loader reads a local path derived from ``AI4S_DATA_DIR`` (or an explicit
``data_dir`` argument); nothing here hardcodes a machine-specific location and
nothing performs a network request.  Fetch with ``scripts/fetch_wellsafe.py``.
Expected layout (pre-registered in docs/14 §1)::

    <data_dir>/raw/tahoe/sample_metadata.parquet        # 1,344 wells, 14 plates
    <data_dir>/raw/tahoe/drug_metadata.parquet
    <data_dir>/raw/tahoe/cell_line_metadata.parquet
    <data_dir>/raw/tahoe/gene_metadata.parquet
    <data_dir>/raw/tahoe/plate_plate{1..12,14}.parquet  # 2,000-gene linear deltas
    <data_dir>/raw/tahoe/control_expression.parquet     # per (line, plate, gene) DMSO mean
    <data_dir>/raw/x_atlas/gene_metadata.parquet        # token -> symbol
    <data_dir>/raw/x_atlas/{HCT116_Batch106,HCT116_Batch8,HEK293T_Batch30,HEK293T_Batch74,HEK293T_Batch72}.parquet
    <data_dir>/raw/x_atlas/guide_library.csv
    <data_dir>/raw/replogle/K562_gwps_normalized_bulk_01.h5ad
    <data_dir>/raw/replogle/rpe1_normalized_bulk_01.h5ad

Schema facts verified against the downloaded files on 2026-11-30:

* Tahoe ``sample_metadata``: one drug per well; ``drugname_drugconc`` is a
  stringified ``[(name, dose, 'uM')]`` list (names may carry trailing spaces).
  Design audit: each drug is titrated 0.05/0.5/5.0 uM across a plate TRIPLET;
  same-dose replicate plates exist for 97 drugs and require plates 1-12+14.
* Tahoe ``cell_eval`` wide matrices: columns ``cell_line`` (Cellosaurus CVCL),
  ``treatment`` (same stringified list), then 2,000 gene-symbol columns holding
  ``mean(treated) - mean(control)`` on the linear normalized scale.  These are
  ALREADY gene-indexed pseudobulk deltas -- ``strip_cls_marker`` must NOT be
  applied to them (it guards raw expression_data vectors whose index-0 entry
  is the CLS marker -2).
* Tahoe ``control_expression``: long format ``feature, ref_mean, plate (int),
  cell_line, ref_lib_mean, ref_lib_median, ref_n_cells``; 62,710 genes x 50
  lines x 14 plates.  All 2,000 panel symbols join exactly.
* X-Atlas per-GEM-batch parquets: sparse per-cell rows ``gene_token_id`` /
  ``gene_expression`` (raw counts, equal-length lists), ``sample`` (= batch,
  constant within file), ``gene_target`` (NTC literal ``Non-Targeting``),
  ``guide_target`` (pipe-joined pair), ``pass_guide_filter`` (pre-filtered to
  1 upstream; keep the defensive filter).
* Replogle: official normalized pseudobulk h5ad from figshare Plus 20029387
  (manifest audit: Dataverse 7458695/7458694 are GEARS-filtered essential zips,
  not the genome-wide pseudobulk).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .hygiene import filter_tahoe_samples

TAHOE_DIR = Path("raw/tahoe")
XATLAS_DIR = Path("raw/x_atlas")
REPLOGLE_DIR = Path("raw/replogle")

TAHOE_PLATES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14)
XATLAS_BATCHES: tuple[str, ...] = (
    "HCT116_Batch106",
    "HCT116_Batch8",
    "HEK293T_Batch30",
    "HEK293T_Batch74",
)
XATLAS_SMOKE_BATCH = "HEK293T_Batch72"


def data_root(data_dir: str | os.PathLike[str] | None = None) -> Path:
    root = Path(data_dir) if data_dir is not None else Path(os.environ.get("AI4S_DATA_DIR", "./data"))
    if not root.exists():
        raise FileNotFoundError(
            f"Data directory {root} does not exist. Run: python -m scripts.fetch_wellsafe"
        )
    return root


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m scripts.fetch_wellsafe (see docs/14 §1)."
        )
    return path


def parse_treatment(value: str) -> tuple[str, float]:
    """Parse Tahoe's stringified ``[(name, dose, 'uM')]`` into (stripped name, dose)."""
    entries = ast.literal_eval(value)
    if len(entries) != 1:
        raise ValueError(f"Expected single-drug well, got {value!r}")
    name, dose, unit = entries[0]
    if unit != "uM":
        raise ValueError(f"Unexpected dose unit in {value!r}")
    return str(name).strip(), float(dose)


def load_tahoe_design(data_dir: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """sample_metadata with plate13 removed and (drug, dose) parsed.

    Returns one row per physical well with columns
    ``sample, plate, drug, dose`` plus the original QC columns.
    """
    root = data_root(data_dir)
    sm = pd.read_parquet(_require(root / TAHOE_DIR / "sample_metadata.parquet"))
    sm = filter_tahoe_samples(sm, plate_col="plate", sample_col="sample", excluded_plates=("plate13",))
    parsed = sm["drugname_drugconc"].map(parse_treatment)
    sm = sm.assign(
        drug=parsed.map(lambda t: t[0]),
        dose=parsed.map(lambda t: t[1]),
    )
    return sm.reset_index(drop=True)


def tahoe_replicate_plan(design: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered plate/dose selection (docs/14 §1): per drug, the dose with
    the most same-dose replicate plates (ties -> lowest dose).

    Returns one row per drug with ``drug, dose, plates (tuple), n_plates``;
    only drugs with >= 2 replicate plates (DMSO_TF excluded).
    """
    treated = design[design["drug"] != "DMSO_TF"]
    rows = []
    for (drug, dose), sub in treated.groupby(["drug", "dose"]):
        plates = tuple(sorted(set(sub["plate"]), key=lambda p: int(p.removeprefix("plate"))))
        if len(plates) >= 2:
            rows.append({"drug": drug, "dose": dose, "plates": plates, "n_plates": len(plates)})
    plan = pd.DataFrame(rows)
    if plan.empty:
        return plan
    plan = plan.sort_values(["drug", "n_plates", "dose"], ascending=[True, False, True])
    return plan.drop_duplicates("drug", keep="first").reset_index(drop=True)


def load_tahoe_plate(
    plate: int,
    data_dir: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """One ``cell_eval`` wide delta matrix with parsed ``drug``/``dose`` columns.

    Gene columns are the 2,000-symbol panel; values are linear-scale pseudobulk
    deltas (already gene-indexed -- no CLS slicing applies).
    """
    root = data_root(data_dir)
    path = _require(root / TAHOE_DIR / f"plate_plate{plate}.parquet")
    df = pd.read_parquet(path)
    parsed = df["treatment"].map(parse_treatment)
    df = df.assign(drug=parsed.map(lambda t: t[0]), dose=parsed.map(lambda t: t[1]))
    return df


def tahoe_panel_genes(data_dir: str | os.PathLike[str] | None = None) -> list[str]:
    root = data_root(data_dir)
    schema = pd.read_parquet(_require(root / TAHOE_DIR / "plate_plate1.parquet")).columns
    return [c for c in schema if c not in ("cell_line", "treatment")]


def load_tahoe_control(
    genes: list[str],
    plates: tuple[int, ...] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """DMSO control means restricted to the panel genes (and optional plates).

    Returns long format ``cell_line, plate (int), feature, ref_mean, ref_n_cells``.
    """
    root = data_root(data_dir)
    path = _require(root / TAHOE_DIR / "control_expression.parquet")
    ctrl = pd.read_parquet(path, columns=["feature", "plate", "cell_line", "ref_mean", "ref_n_cells"])
    ctrl = ctrl[ctrl["feature"].isin(set(genes))]
    if plates is not None:
        ctrl = ctrl[ctrl["plate"].isin(set(plates))]
    return ctrl.reset_index(drop=True)


def reconstruct_tahoe_treated(
    delta_row: pd.Series,
    control_means: np.ndarray,
) -> np.ndarray:
    """docs/14 C1.1: Y_lin = max(0, ref_mean + delta) on the linear scale.

    ``delta_row`` holds the 2,000 panel gene values in the same order as
    ``control_means``.  The log1p transform is applied by the caller.

    NOTE (docs/14 §8 addendum): superseded as the Theorem 1A input -- the
    cell_eval delta is control-subtracted, which removes the shared well
    effect u_w by construction.  The theorem input is the RAW treated
    pseudobulk from ``load_tahoe_pdex_raw``.  Kept for provenance/audit.
    """
    delta = delta_row.to_numpy(dtype=np.float64)
    if delta.shape != control_means.shape:
        raise ValueError("delta / control gene order mismatch")
    return np.maximum(0.0, control_means + delta)


def load_tahoe_pdex_raw(
    genes: list[str],
    data_dir: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """RAW treated pseudobulk (pdex ``target_mean``) aggregated to the panel.

    Fetch with ``python -m scripts.fetch_tahoe_pdex``.  One row per
    (cell_line, drug, dose, plate); the 2,000 gene columns hold the raw
    treated mean on the linear normalized scale (NOT control-subtracted),
    plus ``target_cells`` (treated cell count from ``target_membership``)
    and ``n_genes_rows`` (panel completeness; must equal len(genes)).
    """
    root = data_root(data_dir)
    path = root / TAHOE_DIR / "pdex_panel_raw.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m scripts.fetch_tahoe_pdex (docs/14 §8)."
        )
    df = pd.read_parquet(path)
    missing = [g for g in genes if g not in df.columns]
    if missing:
        raise ValueError(f"pdex panel missing {len(missing)} genes, e.g. {missing[:5]}")
    return df


def effective_n_cells(n_control: float, n_treated: float) -> float:
    """docs/14 C1.3 branch 1: harmonic mean of control and treated counts.

    Used once the raw pdex table supplies real treated counts
    (``target_membership``); the control-only approximation branch applies
    only when treated counts are unavailable.
    """
    if not (n_control > 0 and n_treated > 0):
        return float("nan")
    return 2.0 / (1.0 / n_control + 1.0 / n_treated)


def load_x_atlas_gene_map(data_dir: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    root = data_root(data_dir)
    gm = pd.read_parquet(_require(root / XATLAS_DIR / "gene_metadata.parquet"))
    return gm


def x_atlas_pseudobulk(
    batch: str,
    data_dir: str | os.PathLike[str] | None = None,
    min_cells: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Aggregate one X-Atlas GEM batch to per-(gene_target) pseudobulk.

    Defensive ``pass_guide_filter == 1``; counts summed per token across cells
    (vectorized COO accumulation), then mapped to gene symbols.  Returns
    ``(pseudobulk, cell_counts, symbols)`` where pseudobulk rows are gene
    targets (including ``Non-Targeting``), columns are gene symbols (raw summed
    counts), and cell_counts has columns ``gene_target, n_cells``.  Targets
    with < min_cells cells are dropped.
    """
    root = data_root(data_dir)
    path = _require(root / XATLAS_DIR / f"{batch}.parquet")
    df = pd.read_parquet(
        path,
        columns=["gene_token_id", "gene_expression", "sample", "gene_target", "pass_guide_filter"],
    )
    df = df[df["pass_guide_filter"] == 1].reset_index(drop=True)
    gm = load_x_atlas_gene_map(data_dir)
    token_to_symbol = dict(zip(gm["gene_token_id"], gm["gene_name"]))
    symbols = sorted(set(token_to_symbol.values()))
    sym_idx = {s: i for i, s in enumerate(symbols)}

    target_codes, target_names = pd.factorize(df["gene_target"], sort=True)
    n_targets = len(target_names)
    lengths = df["gene_token_id"].map(len).to_numpy()
    row_idx = np.repeat(np.arange(len(df)), lengths)
    tokens = np.concatenate(df["gene_token_id"].to_numpy())
    values = np.concatenate(df["gene_expression"].to_numpy()).astype(np.float64)
    tok_series = pd.Series(tokens)
    sym_for_tok = tok_series.map(token_to_symbol)
    col_idx = sym_for_tok.map(sym_idx).to_numpy()
    valid = ~pd.isna(col_idx)
    t_rows = target_codes[row_idx[valid]]
    g_cols = col_idx[valid].astype(np.int64)
    vals = values[valid]
    flat = t_rows * len(symbols) + g_cols
    agg = np.bincount(flat, weights=vals, minlength=n_targets * len(symbols))
    agg = agg.reshape(n_targets, len(symbols))
    counts = np.bincount(target_codes, minlength=n_targets)
    keep = counts >= min_cells
    pb = pd.DataFrame(agg[keep], index=target_names[keep], columns=symbols)
    cc = pd.DataFrame({"gene_target": target_names[keep], "n_cells": counts[keep]})
    return pb, cc, symbols


def load_replogle(
    lineage: str,
    data_dir: str | os.PathLike[str] | None = None,
):
    """Load one Replogle normalized pseudobulk h5ad (``k562`` or ``rpe1``).

    Returns an AnnData; obs carries per-perturbation metadata.  Imported lazily
    so the Tahoe/X-Atlas paths do not require anndata.
    """
    import anndata as ad

    fname = {
        "k562": "K562_gwps_normalized_bulk_01.h5ad",
        "rpe1": "rpe1_normalized_bulk_01.h5ad",
    }[lineage.lower()]
    root = data_root(data_dir)
    return ad.read_h5ad(_require(root / REPLOGLE_DIR / fname))