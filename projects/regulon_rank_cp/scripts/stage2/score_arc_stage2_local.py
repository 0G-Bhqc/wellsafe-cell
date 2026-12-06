"""Score Stage 2 Arc VCC H1 predictions locally with official cell-eval2 + B=1000 Bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.regulon_rank_cp.scripts.stage2.common_stage2 import (
    cosine_distance_to_nearest,
    load_esm2_dict,
)
from projects.regulon_rank_cp.src.wellsafe_stage2_eval import score_arc_predictions_cell_eval2


def _read_v36_arc_refs(table4_csv: Path) -> tuple[float | None, float | None]:
    if not table4_csv.exists():
        return None, None
    mean_delta_j, se_st_j = None, None
    with table4_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("backbone") == "se600m" and row.get("row") == "Mean_Delta":
                mean_delta_j = float(row["de_wilcoxon_sig_jaccard"])
                se_st_j = float(row["se_st_baseline_jaccard"])
                break
    return mean_delta_j, se_st_j


def _load_arc_eval_metadata(
    arc_raw_dir: Path,
    official_root: Path,
    seed: int,
) -> dict[str, Any]:
    pre = arc_raw_dir / "preprocessed"
    arc_meta = json.loads((pre / "meta.json").read_text(encoding="utf-8"))
    ctx_ids = np.load(pre / "ctx_ids.npy")
    pert_ids = np.load(pre / "pert_ids.npy")
    ctrl_means = np.load(pre / "ctrl_means.npy")
    fdr = np.load(pre / "fdr.npy")
    tested = np.load(pre / "tested.npy")

    id2p = {int(v): k for k, v in arc_meta["pert_to_id"].items()}
    arc_genes = list(arc_meta["genes"])
    tr_cid = int(arc_meta["context_to_id"]["ARC_H1"])
    va_cid = int(arc_meta["context_to_id"]["ARC_H1_VAL"])
    tr_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == tr_cid)[0]}
    va_pmap = {id2p[int(pert_ids[r])]: int(r) for r in np.where(ctx_ids == va_cid)[0]}

    tr_all = sorted(tr_pmap.keys())
    va_all = sorted(va_pmap.keys())
    fit_t, tune_t, cal_t = [], [], []
    for t in tr_all:
        hv = int(hashlib.sha256(f"{seed}:arc_4way:{t}".encode("utf-8")).hexdigest()[:8], 16) % 20
        if hv < 13:
            fit_t.append(t)
        elif hv < 16:
            tune_t.append(t)
        else:
            cal_t.append(t)

    def _deg(pmap: dict[str, int], ts: list[str]) -> np.ndarray:
        idx = [pmap[t] for t in ts]
        return tested[idx].astype(bool) & (fdr[idx] < 0.05)

    pe, _ = load_esm2_dict(official_root)
    mu_pe = np.stack([pe[t] for t in fit_t]).mean(axis=0)
    p_fit_se = np.stack([pe[t] for t in fit_t]) - mu_pe[None, :]
    p_tune_se = np.stack([pe[t] for t in tune_t]) - mu_pe[None, :]
    p_cal_se = np.stack([pe[t] for t in cal_t]) - mu_pe[None, :]
    p_val_se = np.stack([pe[t] for t in va_all]) - mu_pe[None, :]

    return {
        "b_ctrl": np.maximum(0.0, np.asarray(ctrl_means[tr_cid], dtype=np.float64)),
        "va_all": va_all,
        "genes": arc_genes,
        "deg_tune": _deg(tr_pmap, tune_t),
        "deg_cal": _deg(tr_pmap, cal_t),
        "deg_val": _deg(va_pmap, va_all),
        "dcos_tune": cosine_distance_to_nearest(p_tune_se, p_fit_se),
        "dcos_cal": cosine_distance_to_nearest(p_cal_se, p_fit_se),
        "dcos_val": cosine_distance_to_nearest(p_val_se, p_fit_se),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-npz", type=Path, nargs="+", required=True)
    ap.add_argument("--arc-raw-dir", type=Path, required=True)
    ap.add_argument("--official-root", type=Path, required=True)
    ap.add_argument("--table4-ref-csv", type=Path, default=_REPO_ROOT / "manuscripts/v3_6_wellsafe_tables/table4_arc_vcc_cell_eval2.csv")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=3501)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--delete-preds", action="store_true")
    ap.add_argument("--merge-existing", action="store_true", help="Merge scored models into existing out-json if present.")
    args = ap.parse_args()

    meta = _load_arc_eval_metadata(args.arc_raw_dir, args.official_root, args.seed)
    mean_delta_j, se_st_j = _read_v36_arc_refs(args.table4_ref_csv)
    de_real_parquet = args.arc_raw_dir / "de/competition_val.parquet"
    cell_eval2_src = args.official_root / "cell-eval2/src"

    scored: dict[str, Any] = {}
    if args.merge_existing and args.out_json.exists():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        if isinstance(prev.get("models"), dict):
            scored.update(prev["models"])
    for npz_path in args.preds_npz:
        obj = np.load(npz_path, allow_pickle=False)
        models = sorted({k.rsplit("__", 1)[0] for k in obj.files if k.endswith("__val")})
        for model_name in models:
            print(f"[cell-eval2] scoring {model_name} from {npz_path.name} ...", flush=True)
            scored[model_name] = score_arc_predictions_cell_eval2(
                model_name=model_name,
                b_ctrl=meta["b_ctrl"],
                va_all=meta["va_all"],
                genes=meta["genes"],
                deg_cal=meta["deg_cal"],
                deg_val=meta["deg_val"],
                pred_tune=np.asarray(obj[f"{model_name}__tune"], dtype=np.float64),
                pred_cal=np.asarray(obj[f"{model_name}__cal"], dtype=np.float64),
                pred_val=np.asarray(obj[f"{model_name}__val"], dtype=np.float64),
                dcos_tune=meta["dcos_tune"],
                dcos_cal=meta["dcos_cal"],
                dcos_val=meta["dcos_val"],
                deg_tune=meta["deg_tune"],
                de_real_parquet=de_real_parquet,
                cell_eval2_src=cell_eval2_src,
                mean_delta_ref_jaccard=mean_delta_j,
                se_st_ref_jaccard=se_st_j,
                seed=args.seed,
                n_boot=args.n_boot,
            )

    payload = {
        "stage": "stage2_arc_cell_eval2_local",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "mean_delta_ref_jaccard": mean_delta_j,
        "se_st_ref_jaccard": se_st_j,
        "models": scored,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PASS] wrote {args.out_json} ({len(scored)} models)", flush=True)

    if args.delete_preds:
        for npz_path in args.preds_npz:
            if npz_path.exists():
                npz_path.unlink()
                print(f"[CLEAN] deleted temporary predictions {npz_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
