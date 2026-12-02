"""Offline ingestion for the four public Cascade-CRC static tables.

Every loader reads a local path derived from ``AI4S_DATA_DIR`` (or an explicit
``data_dir`` argument); nothing here hardcodes a machine-specific location and
nothing performs a network request.  Expected layout (see
``data_manifests/public_wetlab_benchmarks_manifest_v3.2.json``)::

    <data_dir>/raw/garcia/PRO-35-e70453-s002.csv
    <data_dir>/raw/overath/final_dataset.csv
    <data_dir>/raw/bits_to_binders/12k_all_metrics.csv
    <data_dir>/raw/bits_to_binders/12k_all_results.csv
    <data_dir>/raw/mgnify/<main table>.csv                 # 2,287,291 rows, dG anchor
    <data_dir>/raw/mgnify/mgnify_training_index.csv        # optional

Schema facts verified against the downloaded files on 2026-11-29:

* Garcia: 614 rows x 20 columns.  The PDB-leakage flag is the boolean column
  ``pdb`` (True 44 / False 570); ``NMR`` is a *stage* label (True 87 / False 55 /
  NaN 472).  Stage columns ``Expressed``/``Soluble``/``Monomeric``/``CD`` are
  partially censored: a measured ``False`` is followed by NaN downstream, but
  ``CD`` is sometimes measured while ``Monomeric`` is NaN, so only rows whose
  observed prefix is contiguous are usable for the staged likelihood.
* Overath: 3,676 rows x 312 columns; ``target_id`` is the pre-established
  target cluster (15 targets), ``binder`` is the binary label (394 True, 3,275
  False, 7 NaN).
* Bits to Binders: ``12k_all_metrics.csv`` (12,000 x 433, join key
  ``global_id``) and ``12k_all_results.csv`` (12,000 x 34); 29 team labels, of
  which ``Leah_labs`` (16 rows) is the organiser, leaving 28 competitor teams.
  Stage labels: ``leah_12k_twist_dna_detected`` -> ``leah_12k_detected`` ->
  ``leah_12k_Significant`` (``fourclass`` in {Up, Down, Not Sig, Not Recovered}).
* MGnify anchor: the main table (2.23 GB, 2,287,291 rows x 38 cols) carries the
  thermodynamic stability anchor: ``deltaG`` (kcal/mol), its 95% CI, the
  ``aa_seq``/``aa_seq_full`` sequences, ``split``, and the ``mgnify`` membership
  flag.  The file name is not stable across mirrors, so it is discovered by glob
  in ``raw/mgnify/``; the small ``mgnify_training_index.csv`` is kept separate.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .hygiene import filter_garcia_pdb_unseen

GARCIA_RELPATH = Path("raw/garcia/PRO-35-e70453-s002.csv")
OVERATH_RELPATH = Path("raw/overath/final_dataset.csv")
B2B_METRICS_RELPATH = Path("raw/bits_to_binders/12k_all_metrics.csv")
B2B_RESULTS_RELPATH = Path("raw/bits_to_binders/12k_all_results.csv")
MGNIFY_INDEX_RELPATH = Path("raw/mgnify/mgnify_training_index.csv")

GARCIA_STAGES: tuple[str, ...] = ("Expressed", "Soluble", "Monomeric", "CD")
B2B_STAGES: tuple[str, ...] = ("recovered", "enriched")
B2B_ORGANISER_TEAM = "Leah_labs"


def data_root(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the data root from an argument or ``AI4S_DATA_DIR`` (default ./data)."""
    if data_dir is not None:
        return Path(data_dir)
    return Path(os.environ.get("AI4S_DATA_DIR", "./data"))


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing static table {path}. Fetch it with scripts/fetch_benchmarks.py "
            "and point AI4S_DATA_DIR at the download root."
        )
    return path


def load_garcia(data_dir: str | os.PathLike[str] | None = None, clean: bool = True) -> pd.DataFrame:
    """Load the Garcia (2026) monomer table and drop the 44 PDB/NMR-leaked designs."""
    df = pd.read_csv(_require(data_root(data_dir) / GARCIA_RELPATH))
    if clean:
        df = filter_garcia_pdb_unseen(df, nmr_col="pdb", expected_clean_rows=570)
    return df.reset_index(drop=True)


def garcia_stage_outcome(
    df: pd.DataFrame,
    stages: Sequence[str] = GARCIA_STAGES,
) -> np.ndarray:
    """Encode the first failure stage for the Garcia multi-stage assay.

    Returns an integer array with ``k`` in ``1..M`` for a first failure at stage
    ``k`` (1-based), ``M + 1`` for a full survival, and ``-1`` for rows that are
    ambiguous (all stages missing, or a later stage measured after an earlier
    missing stage).  Only the contiguous-prefix rows (561/614 in the raw table,
    and a subset of the 570 PDB-unseen rows) are usable by
    ``staged_conditional_survival_loglik``.
    """
    mat = df[list(stages)].to_numpy(dtype=object)
    n, m = mat.shape
    outcome = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        seen_missing = False
        failed = False
        for j in range(m):
            val = mat[i, j]
            if pd.isna(val):
                seen_missing = True
                continue
            if seen_missing:
                # A later stage was measured after an earlier missing one.
                failed = True
                break
            if bool(val) is False:
                outcome[i] = j + 1
                failed = True
                break
        if failed:
            continue
        if seen_missing and not np.any([bool(v) is False for v in mat[i] if not pd.isna(v)]):
            outcome[i] = -1
        else:
            outcome[i] = m + 1
    return outcome


def load_overath(
    data_dir: str | os.PathLike[str] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the Overath (2025) binder table (312 pre-computed feature columns).

    The default column subset keeps the join keys, labels, sequences and the
    AF2/AF3/ColabFold/Boltz-1 confidence metrics needed by Gate 0; pass
    ``columns=None`` for the full table.
    """
    if columns is None:
        columns = (
            "binder_id",
            "target_id",
            "source",
            "binder",
            "A_seq",
            "A_length",
            "B_seq",
            "B_length",
            "af2_plddt_binder",
            "af2_plddt_target",
            "af2_plddt_total",
            "af2_pae_interaction",
            "af2_pae_binder",
            "af3_iptm_avg",
            "af3_ptm_avg",
            "colab_iptm_avg",
            "colab_ptm_avg",
            "boltz1_iptm_avg",
            "boltz1_complex_plddt_avg",
        )
    return pd.read_csv(_require(data_root(data_dir) / OVERATH_RELPATH), usecols=list(columns))


def load_bits_to_binders(
    data_dir: str | os.PathLike[str] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the Bits to Binders 12k metrics and merge the stage/outcome labels.

    The merge key is ``global_id`` (12,000 unique ids in both tables).  The
    ``team`` column is taken from the results table; ``Leah_labs`` is flagged as
    the organiser rather than a competitor team.
    """
    root = data_root(data_dir)
    metrics = pd.read_csv(_require(root / B2B_METRICS_RELPATH), usecols=columns)
    results_cols = [
        "global_id",
        "team",
        "fourclass",
        "leah_12k_twist_dna_detected",
        "leah_12k_detected",
        "leah_12k_Significant",
        "leah_12k_isup",
        "leah_12k_final_score",
        "dna_sequence",
    ]
    results = pd.read_csv(_require(root / B2B_RESULTS_RELPATH), usecols=results_cols)
    results = results.rename(columns={"team": "team_results"})
    merged = metrics.merge(results, on="global_id", how="left", validate="one_to_one")
    if "team" not in merged.columns:
        merged["team"] = merged["team_results"]
    merged["is_organiser_team"] = merged["team"].eq(B2B_ORGANISER_TEAM)
    return merged


def bits_to_binders_stage_outcome(df: pd.DataFrame) -> np.ndarray:
    """Two-stage outcome for the 12k minibinders: recovered (1) -> enriched (2).

    Returns ``1`` for not recovered (including designs whose DNA was never
    detected), ``2`` for recovered-but-not-enriched, ``3`` for an enriched hit
    (``fourclass == "Up"``), and ``-1`` for missing stage information.
    ``Down`` designs are significant but depleted, so they count as a failure
    to enrich (stage 2 failure).

    The recovery boundary is ``leah_12k_detected``.  ``leah_12k_twist_dna_detected``
    is only the upstream DNA-detection gate: 4,985 rows are DNA-detected but
    *not* recovered, and treating those as stage-2 failures would fit the
    enrichment logit on a mixture of never-recovered and recovered designs.
    """
    recovered = df["leah_12k_detected"].astype("boolean")
    is_up = df["fourclass"].eq("Up")
    outcome = np.full(len(df), -1, dtype=np.int64)
    known = recovered.notna()
    rec = recovered.fillna(False).to_numpy(dtype=bool)
    outcome[known & ~rec] = 1
    outcome[known & rec & ~is_up.to_numpy()] = 2
    outcome[known & rec & is_up.to_numpy()] = 3
    return outcome


def mgnify_main_path(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Locate the MGnify dG main table by glob (its file name varies by mirror)."""
    mgnify_dir = data_root(data_dir) / "raw/mgnify"
    candidates = [
        p for p in sorted(mgnify_dir.glob("*.csv"))
        if p.name != MGNIFY_INDEX_RELPATH.name
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one MGnify main .csv in {mgnify_dir}, found "
            f"{[p.name for p in candidates]}. Fetch it with scripts/fetch_benchmarks.py."
        )
    return candidates[0]


def load_mgnify_main(
    data_dir: str | os.PathLike[str] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the MGnify thermodynamic-stability anchor (2,287,291 rows).

    The default subset keeps the sequence, the dG point estimate and its 95% CI,
    the predefined ``split`` and the ``mgnify`` membership flag; pass
    ``columns=None`` for all 38 columns.  This is a ~2.2 GB text table, so load
    only the columns a downstream step needs.
    """
    if columns is None:
        columns = ("aa_seq", "deltaG", "deltaG_95CI", "split", "mgnify", "train_name", "lib")
    return pd.read_csv(mgnify_main_path(data_dir), usecols=list(columns))


def load_mgnify_index(data_dir: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Load the MGnify training index if the optional external anchor is present."""
    return pd.read_csv(_require(data_root(data_dir) / MGNIFY_INDEX_RELPATH))


def check_gate0_inputs(data_dir: str | os.PathLike[str] | None = None) -> dict[str, object]:
    """Report presence and row counts of the Gate 0 tables without loading features."""
    root = data_root(data_dir)
    report: dict[str, object] = {"data_root": str(root), "files": {}}
    counts: dict[str, int] = {}
    for name, rel in (
        ("garcia", GARCIA_RELPATH),
        ("overath", OVERATH_RELPATH),
        ("bits_to_binders_metrics", B2B_METRICS_RELPATH),
        ("bits_to_binders_results", B2B_RESULTS_RELPATH),
        ("mgnify_index", MGNIFY_INDEX_RELPATH),
    ):
        path = root / rel
        entry = {"path": str(path), "exists": path.exists()}
        if path.exists():
            entry["size_bytes"] = path.stat().st_size
            rows = sum(1 for _ in path.open("rb")) - 1
            entry["rows"] = rows
            counts[name] = rows
        report["files"][name] = entry
    try:
        main_path = mgnify_main_path(root)
        report["files"]["mgnify_main"] = {
            "path": str(main_path),
            "exists": True,
            "size_bytes": main_path.stat().st_size,
            "rows": None,  # ~2.2 GB; counting lines would dominate this check
        }
    except FileNotFoundError:
        report["files"]["mgnify_main"] = {"path": None, "exists": False}
    report["counts"] = counts
    report["gate0_ready"] = all(
        report["files"][k]["exists"]
        for k in ("garcia", "overath", "bits_to_binders_metrics", "bits_to_binders_results")
    )
    return report