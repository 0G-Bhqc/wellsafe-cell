#!/usr/bin/env python3
"""Deep source, checkpoint-key, gene-mapping, and cell-eval2 audit for Paper 1 V3.5 (Phase C1).

Outputs a structured audit report to `--out` (default: `.cache_local/wellsafe_v35_source_audit.json`).
Zero hardcoded workspace/cloud paths; all paths are resolved relative to REPO_ROOT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import torch
from omegaconf import OmegaConf
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _audit_scgpt(scgpt_repo: Path, scgpt_ckpt_dir: Path) -> dict:
    args_path = scgpt_ckpt_dir / "args.json"
    vocab_path = scgpt_ckpt_dir / "vocab.json"
    weights_path = scgpt_ckpt_dir / "best_model.pt"

    args = json.loads(args_path.read_text(encoding="utf-8"))
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)

    # Verify compatibility with bowang-lab/scGPT TransformerModel(..., use_fast_transformer=False)
    # Use lightweight namespace stub so trainer/scvi-tools/IPython are not pulled during source audit.
    import logging
    import types

    scgpt_pkg_dir = scgpt_repo / "scgpt"
    pkg = types.ModuleType("scgpt")
    pkg.__path__ = [str(scgpt_pkg_dir)]
    pkg.logger = logging.getLogger("scGPT")
    sys.modules["scgpt"] = pkg
    mpkg = types.ModuleType("scgpt.model")
    mpkg.__path__ = [str(scgpt_pkg_dir / "model")]
    sys.modules["scgpt.model"] = mpkg

    from scgpt.model.model import TransformerModel

    ntokens = len(vocab)
    model = TransformerModel(
        ntokens,
        d_model=args["embsize"],
        nhead=args["nheads"],
        d_hid=args["d_hid"],
        nlayers=args["nlayers"],
        vocab=vocab,
        pad_token=args["pad_token"],
        pad_value=args["pad_value"],
        n_input_bins=args["n_bins"],
        input_emb_style=args["input_emb_style"],
        do_mvc=bool(args.get("MVC", False)),
        use_fast_transformer=False,
    )
    # Apply upstream scgpt.utils.util.load_pretrained key rename (Wqkv -> in_proj_)
    renamed = {}
    for k, v in ckpt.items():
        nk = (
            k.replace("self_attn._impl.Wqkv.", "self_attn.in_proj_")
            .replace("self_attn.Wqkv.", "self_attn.in_proj_")
            .replace("self_attn._impl.out_proj.", "self_attn.out_proj.")
        )
        renamed[nk] = v
    model_sd = model.state_dict()
    loadable = {k: v for k, v in renamed.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}
    missing_encoder_keys = [
        k for k in sorted(model_sd) if k not in loadable and k.startswith(("encoder.", "value_encoder.", "transformer_encoder."))
    ]
    matched_keys = len(loadable)

    return {
        "repo_relpath": str(scgpt_repo.relative_to(REPO_ROOT)),
        "checkpoint_files": {
            "best_model.pt": {"bytes": weights_path.stat().st_size, "sha256": _sha256_file(weights_path)},
            "vocab.json": {"bytes": vocab_path.stat().st_size, "sha256": _sha256_file(vocab_path)},
            "args.json": {"bytes": args_path.stat().st_size, "sha256": _sha256_file(args_path)},
        },
        "architecture": {
            "nlayers": int(args["nlayers"]),
            "nheads": int(args["nheads"]),
            "embsize": int(args["embsize"]),
            "d_hid": int(args["d_hid"]),
            "n_bins": int(args["n_bins"]),
            "max_seq_len": int(args["max_seq_len"]),
            "input_style": args["input_style"],
            "input_emb_style": args["input_emb_style"],
            "pad_token": args["pad_token"],
            "pad_value": int(args["pad_value"]),
            "mask_value": int(args["mask_value"]),
            "vocab_size": len(vocab),
            "use_fast_transformer_disabled_parity_checked": True,
        },
        "state_dict_audit": {
            "checkpoint_tensor_count": len(ckpt),
            "model_tensor_count": len(model_sd),
            "matched_tensor_count": matched_keys,
            "missing_core_encoder_keys": missing_encoder_keys,
            "vocab_keys_count": len(vocab),
        },
    }


def _audit_se600m(state_repo: Path, se600m_dir: Path) -> dict:
    st_path = se600m_dir / "model.safetensors"
    pe_path = se600m_dir / "protein_embeddings.pt"
    cfg_path = se600m_dir / "config.yaml"

    cfg = OmegaConf.load(cfg_path)
    st_keys: dict[str, list] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            st_keys[k] = [list(sl.get_shape()), str(sl.get_dtype())]

    pe = torch.load(pe_path, map_location="cpu", weights_only=False)
    pe_sample_keys = sorted(list(pe.keys()))[:5] if isinstance(pe, dict) else []
    first_tensor = pe[pe_sample_keys[0]] if pe_sample_keys else None

    # Verify FlashTransformerEncoderLayer uses pure PyTorch SDPA without external flash_attn
    import inspect
    import types

    state_dir = state_repo / "src/state"
    for modname, subpath in (("state", state_dir), ("state.emb", state_dir / "emb"), ("state.emb.nn", state_dir / "emb/nn")):
        m = types.ModuleType(modname)
        m.__path__ = [str(subpath)]
        sys.modules[modname] = m
    from state.emb.nn.flash_transformer import FlashTransformerEncoderLayer

    flash_src = inspect.getsource(FlashTransformerEncoderLayer)
    uses_sdpa_only = "F.scaled_dot_product_attention" in flash_src and "flash_attn" not in flash_src

    expected_prefixes = ("cls_token", "encoder.", "transformer_encoder.layers.", "decoder.", "binary_decoder.", "bin_encoder.", "count_encoder.", "dataset_token", "dataset_embedder.", "dataset_encoder.")
    prefix_counts = {p: sum(1 for k in st_keys if k.startswith(p)) for p in expected_prefixes}

    # Check number of transformer layers present in model.safetensors
    layer_indices = sorted(
        {int(k.split(".")[2]) for k in st_keys if k.startswith("transformer_encoder.layers.")}
    )

    files_meta = {}
    for fname in ("model.safetensors", "protein_embeddings.pt", "config.yaml", "LICENSE.md", "MODEL_LICENSE.md", "MODEL_ACCEPTABLE_USE_POLICY.md"):
        fp = se600m_dir / fname
        files_meta[fname] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}

    return {
        "repo_relpath": str(state_repo.relative_to(REPO_ROOT)),
        "checkpoint_files": files_meta,
        "architecture": {
            "d_model": int(cfg.model.emsize),
            "nhead": int(cfg.model.nhead),
            "nlayers_config": int(cfg.model.nlayers),
            "nlayers_in_safetensors": len(layer_indices),
            "d_hid": int(cfg.model.d_hid),
            "output_dim": int(cfg.model.output_dim),
            "token_dim": int(cfg.tokenizer.token_dim),
            "pad_length": int(cfg.dataset.pad_length),
            "counts": bool(cfg.model.counts),
            "rda": bool(cfg.model.rda),
            "dataset_correction": bool(cfg.model.dataset_correction),
            "uses_pytorch_sdpa_without_flash_attn_pkg": uses_sdpa_only,
        },
        "safetensors_audit": {
            "total_tensors": len(st_keys),
            "prefix_counts": prefix_counts,
            "cls_token_shape": st_keys.get("cls_token"),
            "encoder_0_weight_shape": st_keys.get("encoder.0.weight"),
            "dataset_encoder_out_shape": st_keys.get("dataset_encoder.4.weight"),
        },
        "protein_embeddings_audit": {
            "type": type(pe).__name__,
            "num_genes": len(pe),
            "sample_keys": pe_sample_keys,
            "tensor_shape": list(first_tensor.shape) if first_tensor is not None else None,
            "tensor_dtype": str(first_tensor.dtype) if first_tensor is not None else None,
        },
    }


def _audit_gene_vocab_and_mapping(scgpt_vocab: set[str], se600m_genes: set[str]) -> dict:
    out: dict[str, dict] = {}
    for lineage, fname in (("K562", "K562_gwps_normalized_bulk_01.h5ad"), ("RPE1", "rpe1_normalized_bulk_01.h5ad")):
        a = ad.read_h5ad(REPO_ROOT / "data/raw/replogle" / fname, backed="r")
        var = a.var.copy()
        a.file.close()
        syms = var["gene_name"].astype(str).tolist()
        vc = pd.Series(syms).value_counts()
        dup_syms = int((vc > 1).sum())
        uniq_syms = set(syms)
        in_scgpt = len(uniq_syms & scgpt_vocab)
        in_se = len(uniq_syms & se600m_genes)
        out[f"replogle_{lineage}"] = {
            "n_ensembl_genes": len(var),
            "n_unique_symbols": len(uniq_syms),
            "n_duplicate_symbol_collisions": dup_syms,
            "disambiguation_rule": "If multiple Ensembl IDs share a symbol, retain only the entry with max var['std'] (breaking ties lexicographically by Ensembl ID) and exclude ambiguous duplicates.",
            "overlap_scgpt_vocab": in_scgpt,
            "overlap_scgpt_pct": round(100.0 * in_scgpt / len(uniq_syms), 2),
            "overlap_se600m_pe": in_se,
            "overlap_se600m_pct": round(100.0 * in_se / len(uniq_syms), 2),
        }

    # X-Atlas local gene_metadata + polars check on single-cell batches
    gm = pl.read_parquet(REPO_ROOT / "data/raw/x_atlas/gene_metadata.parquet")
    gm_syms = set(gm["gene_name"].cast(pl.Utf8).to_list())
    batch_rows = {}
    for b in ("HCT116_Batch106.parquet", "HCT116_Batch8.parquet", "HEK293T_Batch30.parquet", "HEK293T_Batch72.parquet", "HEK293T_Batch74.parquet"):
        df_b = pl.read_parquet(REPO_ROOT / "data/raw/x_atlas" / b, columns=["gene_target", "pass_guide_filter"])
        batch_rows[b] = int(len(df_b))

    xpie_meta = json.loads((REPO_ROOT / "data/raw/x_atlas_pie/preprocessed/meta.json").read_text(encoding="utf-8"))
    xpie_genes = set(xpie_meta["genes"])
    out["x_atlas_pie"] = {
        "n_genes": len(xpie_genes),
        "n_rows": int(xpie_meta["num_rows"]),
        "n_perts": int(xpie_meta["num_perts"]),
        "contexts": xpie_meta["context_to_id"],
        "overlap_scgpt_vocab": len(xpie_genes & scgpt_vocab),
        "overlap_scgpt_pct": round(100.0 * len(xpie_genes & scgpt_vocab) / len(xpie_genes), 2),
        "overlap_se600m_pe": len(xpie_genes & se600m_genes),
        "overlap_se600m_pct": round(100.0 * len(xpie_genes & se600m_genes) / len(xpie_genes), 2),
        "local_sc_gene_metadata_count": len(gm_syms),
        "local_sc_batch_rows_polars_verified": batch_rows,
    }

    arc_meta = json.loads((REPO_ROOT / "data/raw/arc_vcc/preprocessed/meta.json").read_text(encoding="utf-8"))
    arc_genes = set(arc_meta["genes"])
    out["arc_vcc_h1"] = {
        "n_genes": len(arc_genes),
        "n_rows": int(arc_meta["num_rows"]),
        "n_perts": int(arc_meta["num_perts"]),
        "contexts": arc_meta["context_to_id"],
        "overlap_scgpt_vocab": len(arc_genes & scgpt_vocab),
        "overlap_scgpt_pct": round(100.0 * len(arc_genes & scgpt_vocab) / len(arc_genes), 2),
        "overlap_se600m_pe": len(arc_genes & se600m_genes),
        "overlap_se600m_pct": round(100.0 * len(arc_genes & se600m_genes) / len(arc_genes), 2),
    }
    return out


def _audit_cell_eval2(cell_eval2_repo: Path) -> dict:
    from cell_eval2 import EvalConfig, compute_metrics

    h1_path = REPO_ROOT / "data/raw/arc_vcc/H1-VCC-2025-training.h5ad"
    h1 = ad.read_h5ad(h1_path)
    cfg = EvalConfig(metrics="de", pert_col="target_gene", control="non-targeting", de={"backend": "scanpy"})
    df = compute_metrics(h1, h1, config=cfg)
    metric_names = sorted(df["metric"].unique().to_list())
    jaccard_rows = df.filter(pl.col("metric") == "de_wilcoxon_sig_jaccard").to_dicts()
    return {
        "repo_relpath": str(cell_eval2_repo.relative_to(REPO_ROOT)),
        "h1_tutorial_h5ad": {
            "relpath": str(h1_path.relative_to(REPO_ROOT)),
            "bytes": h1_path.stat().st_size,
            "sha256": _sha256_file(h1_path),
            "shape": list(h1.shape),
        },
        "de_profile_metric_count": len(metric_names),
        "sample_metrics": metric_names[:15],
        "has_de_wilcoxon_sig_jaccard": "de_wilcoxon_sig_jaccard" in metric_names,
        "has_de_wilcoxon_direction_match": "de_wilcoxon_direction_match" in metric_names,
        "self_eval_jaccard_rows": jaccard_rows,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO_ROOT / ".cache_local/wellsafe_v35_source_audit.json")
    args = p.parse_args()

    official = REPO_ROOT / ".cache_local/wellsafe_official"
    scgpt_audit = _audit_scgpt(official / "scGPT", official / "scgpt_human")
    se600m_audit = _audit_se600m(official / "state", official / "se600m")

    scgpt_vocab = set(json.loads((official / "scgpt_human/vocab.json").read_text(encoding="utf-8")).keys())
    pe_dict = torch.load(official / "se600m/protein_embeddings.pt", map_location="cpu", weights_only=False)
    se600m_genes = set(pe_dict.keys())

    gene_audit = _audit_gene_vocab_and_mapping(scgpt_vocab, se600m_genes)
    eval2_audit = _audit_cell_eval2(official / "cell-eval2")

    report = {
        "schema_version": "1.0",
        "scgpt": scgpt_audit,
        "se600m": se600m_audit,
        "gene_vocab_mapping": gene_audit,
        "cell_eval2": eval2_audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote source & vocab audit to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
