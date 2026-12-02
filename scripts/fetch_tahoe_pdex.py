#!/usr/bin/env python3
"""Stream the Tahoe pdex raw treated pseudobulk for the Gate 0 drug panel.

The precomputed ``cell_eval`` deltas are control-subtracted, which removes the
shared well effect u_w by construction -- Theorem 1A needs the RAW treated
pseudobulk ``target_mean`` from the companion ``pdex`` table (40.6 GB single
parquet).  This script HTTP-range-reads ONLY the row groups whose (plate,
target) ranges intersect the pre-registered 97-drug replicate plan, fetches
ONLY the 6 projected column chunks (coalesced at <=64 KB gaps, ~2.15 GB total
transfer vs 9.6 GB contiguous spans), filters to the 2,000-gene panel, and
lands just the aggregated per-(cell_line, drug, dose, plate) means + treated
cell counts (~200 MB; disk cap 5 GB).

Engineering (docs/14 addendum, semantics unchanged):
* keep-alive ``requests`` sessions, one per worker thread; the resolved CDN
  URL is reused until it expires (403 -> re-resolve), avoiding a 302 per read;
* 12 worker threads (probed aggregate ~4.5 MB/s vs 0.68 MB/s single curl);
* per-row-group footer is rebuilt fresh (6 column chunks) instead of
  deep-copying the full 13,045-rg footer;
* panel-gene filter runs in pyarrow C before any pandas materialization;
  ``target`` strings parsed once per unique value (~5 per rg).

No full file is ever written.  Deterministic; resume via per-rg cache shards
(format identical to the serial version, so old shards remain valid).

Usage:
    python -m scripts.fetch_tahoe_pdex            # stream + aggregate
    python -m scripts.fetch_tahoe_pdex --verify-only
"""

from __future__ import annotations

import argparse
import ast
import copy
import io
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.regulon_rank_cp.src.ingest import (  # noqa: E402
    load_tahoe_design,
    tahoe_panel_genes,
    tahoe_replicate_plan,
)

PDEX_URL = (
    "https://huggingface.co/datasets/tahoebio/tahoe-de-rhaister/resolve/main/"
    "pdex/all_plates_pdex.parquet"
)
PDEX_SIZE = 40_600_729_141
COLS = ["feature", "target_mean", "target_membership", "target", "cell_line", "plate"]
CACHE = Path(".cache_local/pdex")
GAP_COALESCE = 65_536   # bytes; join projected column chunks across <=64 KB holes
WORKERS = 12            # probed: 12 keep-alive sessions ~4.5 MB/s aggregate

_KEY_DTYPE = [("line", "U32"), ("drug", "U128"), ("dose", "f8"), ("plate", "i4"), ("cells", "f8")]


# ---- network ---------------------------------------------------------------

def _range_bytes(start: int, end: int, dest: Path, max_rounds: int = 8) -> bytes:
    """One-shot HTTP range GET via curl (footer bootstrap only)."""
    for attempt in range(1, max_rounds + 1):
        proc = subprocess.run(
            [
                "curl", "-sL", "--fail", "--retry", "4", "--retry-delay", "3",
                "--retry-all-errors", "--connect-timeout", "30",
                "--max-time", "600",
                "-r", f"{start}-{end}",
                "-o", str(dest), PDEX_URL,
            ],
            capture_output=True,
        )
        if proc.returncode == 0 and dest.exists() and dest.stat().st_size == end - start + 1:
            return dest.read_bytes()
        wait = min(60, 2 ** attempt)
        print(f"[RETRY] range {start}-{end}: curl exit {proc.returncode}; wait {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"range {start}-{end} failed after {max_rounds} rounds")


_tls = threading.local()


def _net_state():
    if not hasattr(_tls, "session"):
        s = requests.Session()
        s.headers["User-Agent"] = "wellsafe-research-fetch/1.0"
        _tls.session = s
        _tls.cdn = None
    return _tls


def _get_range(start: int, end: int, max_rounds: int = 7) -> bytes:
    """Keep-alive range GET; reuse the resolved CDN URL until it expires."""
    st = _net_state()
    length = end - start + 1
    last = "?"
    for attempt in range(1, max_rounds + 1):
        url = st.cdn or PDEX_URL
        try:
            r = st.session.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(30, 300),
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(60, 2 ** attempt))
            continue
        try:
            if r.status_code == 206:
                data = r.content
                st.cdn = r.url
                if len(data) == length:
                    return data
                last = f"206 length {len(data)} != {length}"
            elif r.status_code == 202:      # async preparation, retry
                last = "202"
                time.sleep(min(30, 2 * attempt))
                continue
            elif r.status_code == 429:
                last = "429"
                time.sleep(min(120, 10 * attempt))
                continue
            elif r.status_code in (401, 403, 410):  # presigned URL expired
                st.cdn = None
                last = str(r.status_code)
            elif r.status_code == 200:      # range ignored -- NEVER read body
                st.cdn = None
                last = "200 (range ignored)"
            else:
                st.cdn = None
                last = str(r.status_code)
        finally:
            r.close()
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"range {start}-{end} failed after {max_rounds} rounds (last: {last})")


# ---- footer / row-group selection -------------------------------------------

_THRIFT_MOD = None


def _thrift():
    global _THRIFT_MOD
    if _THRIFT_MOD is None:
        import thriftpy2
        import fastparquet

        pth = Path(fastparquet.__file__).parent / "parquet.thrift"
        _THRIFT_MOD = thriftpy2.load(str(pth), module_name="parquet_thrift")
        sys.modules["parquet_thrift"] = _THRIFT_MOD
    return _THRIFT_MOD


def load_footer(data_dir: Path) -> object:
    """Fetch + parse the pdex parquet footer (15.7 MB), cached locally."""
    from thriftpy2.protocol import TCompactProtocol
    from thriftpy2.transport import TMemoryBuffer

    parquet = _thrift()
    CACHE.mkdir(parents=True, exist_ok=True)
    fmd_path = CACHE / "pdex_fmd.pkl"
    if fmd_path.exists():
        return pickle.loads(fmd_path.read_bytes())
    footer_len_probe = _range_bytes(PDEX_SIZE - 8, PDEX_SIZE - 1, CACHE / "tail8.bin")
    flen = struct.unpack("<I", footer_len_probe[:4])[0]
    footer = _range_bytes(PDEX_SIZE - flen - 8, PDEX_SIZE - 1, CACHE / "footer.bin")
    proto = TCompactProtocol(TMemoryBuffer(footer[:flen]))
    fmd = parquet.FileMetaData()
    fmd.read(proto)
    fmd_path.write_bytes(pickle.dumps(fmd))
    return fmd


def _drug_of(raw: bytes) -> str | None:
    try:
        return str(ast.literal_eval(raw.decode())[0][0]).strip()
    except Exception:
        return None


def needed_row_groups(fmd, plan: pd.DataFrame) -> list[int]:
    needed: dict[int, set[str]] = {}
    for r in plan.itertuples(index=False):
        for p in r.plates:
            needed.setdefault(int(p.removeprefix("plate")), set()).add(r.drug)
    out = []
    for i, g in enumerate(fmd.row_groups):
        d = {cc.meta_data.path_in_schema[0]: cc for cc in g.columns}
        pl = struct.unpack("<i", d["plate"].meta_data.statistics.min_value)[0]
        if pl not in needed:
            continue
        tmin = d["target"].meta_data.statistics.min_value
        tmax = d["target"].meta_data.statistics.max_value
        dmin, dmax = _drug_of(tmin), _drug_of(tmax)
        if dmin is None or dmax is None:
            continue
        if any(dmin <= drug <= dmax for drug in needed[pl]):
            out.append(i)
    return out


def rg_byte_range(fmd, rg_idx: int) -> tuple[int, int]:
    """Byte span of the projected columns of one row group (contiguous read)."""
    g = fmd.row_groups[rg_idx]
    starts, ends = [], []
    for cc in g.columns:
        if cc.meta_data.path_in_schema[0] not in COLS:
            continue
        md = cc.meta_data
        start = md.data_page_offset
        if md.dictionary_page_offset is not None and md.dictionary_page_offset > 0:
            start = min(start, md.dictionary_page_offset)
        starts.append(start)
        ends.append(start + md.total_compressed_size)
    return min(starts), max(ends) - 1


def _keep_intervals(g, gap: int = GAP_COALESCE) -> list[tuple[int, int]]:
    """Coalesced [start, end) byte intervals of the projected column chunks."""
    iv = []
    for cc in g.columns:
        md = cc.meta_data
        if md.path_in_schema[0] not in COLS:
            continue
        s = md.data_page_offset
        if md.dictionary_page_offset is not None and md.dictionary_page_offset > 0:
            s = min(s, md.dictionary_page_offset)
        iv.append((s, s + md.total_compressed_size))
    iv.sort()
    out = []
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s - ce <= gap:
            ce = max(ce, e)
        else:
            out.append((cs, ce))
            cs, ce = s, e
    out.append((cs, ce))
    return out


# ---- synthetic single-row-group parquet --------------------------------------

class _SegmentParquetFile:
    """Read one row group's projected columns from coalesced byte segments.

    The fetched segments are concatenated after a 4-byte PAR1 prefix; each
    kept column chunk's offsets are rebased to its segment's position in the
    concatenation.  A fresh minimal FileMetaData (6 chunks, pruned schema)
    avoids deep-copying the full 13,045-row-group footer per call.
    """

    def __init__(self, segments: list[tuple[int, bytes]], fmd, rg_idx: int):
        from thriftpy2.protocol import TCompactProtocol
        from thriftpy2.transport import TMemoryBuffer

        parquet = _thrift()
        g = fmd.row_groups[rg_idx]
        bases = []
        pos = 4
        for _, data in segments:
            bases.append(pos)
            pos += len(data)

        def rebase(o: int) -> int:
            for (s, data), base in zip(segments, bases):
                if s <= o < s + len(data):
                    return base + (o - s)
            raise ValueError(f"offset {o} outside fetched segments")

        keep = set(COLS)
        new_cols, total_c, total_u = [], 0, 0
        for cc in g.columns:
            md0 = cc.meta_data
            if md0.path_in_schema[0] not in keep:
                continue
            md = copy.deepcopy(md0)
            if md.dictionary_page_offset is not None and md.dictionary_page_offset > 0:
                md.dictionary_page_offset = rebase(md0.dictionary_page_offset)
            md.data_page_offset = rebase(md0.data_page_offset)
            new_cols.append(parquet.ColumnChunk(file_offset=md.data_page_offset, meta_data=md))
            total_c += md.total_compressed_size
            total_u += md.total_uncompressed_size
        rg = parquet.RowGroup(columns=new_cols, total_byte_size=total_u,
                              num_rows=g.num_rows, total_compressed_size=total_c)
        keep_idx = [i for i, s in enumerate(fmd.schema) if s.name == "root" or s.name in keep]
        schema = [copy.deepcopy(fmd.schema[i]) for i in keep_idx]
        schema[0].num_children = len(schema) - 1
        orders = None
        if fmd.column_orders is not None:
            orders = [copy.deepcopy(fmd.column_orders[i - 1]) for i in keep_idx if i > 0]
        fmd2 = parquet.FileMetaData(
            version=fmd.version, num_rows=g.num_rows, schema=schema,
            row_groups=[rg], created_by=fmd.created_by, column_orders=orders,
        )
        buf = TMemoryBuffer()
        fmd2.write(TCompactProtocol(buf))
        footer = buf.getvalue()
        blob = b"PAR1" + b"".join(d for _, d in segments)
        self._bio = io.BytesIO(blob + footer + struct.pack("<I", len(footer)) + b"PAR1")
        self._pf = pq.ParquetFile(self._bio)

    def read_row_group(self, i: int, columns: list[str]):
        return self._pf.read_row_group(i, columns=columns)


# ---- per-row-group aggregation ------------------------------------------------

def _aggregate_rg(tab, genes: list[str], gene_set: pa.Array, gidx: dict[str, int],
                  needed_pairs: set[tuple[int, str]]):
    """panel filter (pyarrow C) -> unique-target parse -> per-condition sums."""
    mask = pc.is_in(tab.column("feature"), value_set=gene_set)
    tab = tab.filter(mask)
    keys_l, sums_l, counts_l = [], [], []
    if tab.num_rows == 0:
        return keys_l, sums_l, counts_l
    df = tab.to_pandas()
    tvals = df["target"].to_numpy()
    u, inv = np.unique(tvals, return_inverse=True)
    parsed = [ast.literal_eval(x)[0] for x in u]
    drugs_u = np.array([str(t[0]).strip() for t in parsed])
    doses_u = np.array([float(t[1]) for t in parsed])
    df = df.assign(drug=drugs_u[inv], dose=doses_u[inv])
    df = df[[(int(p), d) in needed_pairs for p, d in zip(df["plate"], df["drug"])]]
    for (line, drug, dose, plate), sub in df.groupby(["cell_line", "drug", "dose", "plate"]):
        s = np.zeros(len(genes))
        idx = sub["feature"].map(gidx).to_numpy()
        np.add.at(s, idx, sub["target_mean"].to_numpy(dtype=np.float64))
        cells = float(sub["target_membership"].max())
        keys_l.append((line, drug, float(dose), int(plate), cells))
        sums_l.append(s)
        counts_l.append(len(sub))
    return keys_l, sums_l, counts_l


def _save_shard(shard: Path, keys_l, sums_l, counts_l, n_genes: int) -> None:
    if keys_l:
        np.savez_compressed(
            shard,
            keys=np.array(keys_l, dtype=_KEY_DTYPE),
            sums=np.stack(sums_l),
            counts=np.array(counts_l, dtype=np.int64),
        )
    else:
        np.savez_compressed(
            shard,
            keys=np.zeros(0, dtype=_KEY_DTYPE),
            sums=np.zeros((0, n_genes)),
            counts=np.zeros(0, dtype=np.int64),
        )


def _process_rg(rg_idx: int, fmd, genes, gene_set, gidx, needed_pairs, shard_dir: Path) -> bool:
    """Fetch + aggregate one row group into its cache shard. True if cached."""
    shard = shard_dir / f"rg{rg_idx:05d}.npz"
    if shard.exists():
        return True
    segments = [(s, _get_range(s, e - 1)) for s, e in _keep_intervals(fmd.row_groups[rg_idx])]
    pf = _SegmentParquetFile(segments, fmd, rg_idx)
    tab = pf.read_row_group(0, columns=COLS)
    keys_l, sums_l, counts_l = _aggregate_rg(tab, genes, gene_set, gidx, needed_pairs)
    _save_shard(shard, keys_l, sums_l, counts_l, len(genes))
    return False


def stream_aggregate(data_dir: Path, plan: pd.DataFrame, genes: list[str],
                     workers: int = WORKERS) -> Path:
    """Range-read needed rgs in parallel, then merge shards deterministically."""
    fmd = load_footer(data_dir)
    rgs = needed_row_groups(fmd, plan)
    print(f"[INFO] {len(rgs)} row groups to stream ({workers} workers)", flush=True)
    gene_set = pa.array(sorted(set(genes)))
    gidx = {g: i for i, g in enumerate(genes)}
    needed_pairs: set[tuple[int, str]] = set()
    for r in plan.itertuples(index=False):
        for p in r.plates:
            needed_pairs.add((int(p.removeprefix("plate")), r.drug))

    shard_dir = CACHE / "rg_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = cached = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_process_rg, i, fmd, genes, gene_set, gidx, needed_pairs, shard_dir): i
                for i in rgs}
        for fut in as_completed(futs):
            try:
                was_cached = fut.result()
            except Exception as exc:
                print(f"[FAIL] rg {futs[fut]}: {exc}", flush=True)
                raise
            done += 1
            cached += int(was_cached)
            if done % 100 == 0 or done == len(rgs):
                el = time.time() - t0
                fresh = done - cached
                rate = fresh / el if el > 0 else 0.0
                eta = (len(rgs) - done) / rate / 60 if rate > 0 else float("inf")
                print(f"[INFO] {done}/{len(rgs)} rgs ({cached} cached), {el/60:.1f} min, "
                      f"ETA {eta:.1f} min", flush=True)

    # deterministic merge over rgs in order (identical to the serial version)
    agg: dict[tuple[str, str, float, int], dict] = {}
    for rg_idx in rgs:
        z = np.load(shard_dir / f"rg{rg_idx:05d}.npz", allow_pickle=False)
        for key, s, c in zip(z["keys"], z["sums"], z["counts"]):
            kk = (str(key[0]), str(key[1]), float(key[2]), int(key[3]))
            a = agg.setdefault(kk, {"sum": np.zeros(len(genes)), "n": 0.0, "cells": 0.0})
            a["sum"] += s
            a["n"] += c
            a["cells"] = max(a["cells"], float(key[4]))

    rows = []
    for (line, drug, dose, plate), a in agg.items():
        if a["n"] <= 0:
            continue
        # pdex is one row per (cell_line, treatment, gene, plate): each panel
        # gene occurs exactly once per condition (n_genes_rows == len(genes)),
        # so the per-gene mean IS the per-gene sum.  Dividing by the total row
        # count would scale every value down by len(genes) (a units bug).
        rows.append({"cell_line": line, "drug": drug, "dose": dose, "plate": plate,
                     "n_genes_rows": a["n"], "target_cells": a["cells"],
                     **{g: a["sum"][i] for i, g in enumerate(genes)}})
    out = pd.DataFrame(rows)
    dest = data_dir / "raw/tahoe/pdex_panel_raw.parquet"
    out.to_parquet(dest, index=False)
    print(f"[OK] {len(out)} conditions -> {dest} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream Tahoe pdex raw pseudobulk for Gate 0.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("AI4S_DATA_DIR", "./data")))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    dest = args.data_dir / "raw/tahoe/pdex_panel_raw.parquet"
    if args.verify_only:
        if dest.exists():
            df = pd.read_parquet(dest)
            print(f"[OK] {len(df)} conditions, {dest.stat().st_size/1e6:.1f} MB")
            return 0
        print("[FAIL] missing pdex_panel_raw.parquet")
        return 1
    plan = tahoe_replicate_plan(load_tahoe_design(args.data_dir))
    genes = tahoe_panel_genes(args.data_dir)
    stream_aggregate(args.data_dir, plan, genes, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())