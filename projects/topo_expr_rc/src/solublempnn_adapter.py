"""Official SolubleMPNN adapter, decoder LoRA+DPO trainer, and trace evaluator for V3.5.

Wraps the audited upstream ``dauparas/LigandMPNN`` (``ProteinMPNN`` with
``model_type="soluble_mpnn"``), injects rank-r LoRA strictly into the 16 audited
decoder linear layers, trains fold-disjoint DPO policies from training-only
Cascade preference pairs, and measures exact held-out fixed-backbone
conditional log-probabilities.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.topo_expr_rc.src.cascade_model import FEATURE_SPECS_OVERATH, fit_staged_cascade  # noqa: E402
from projects.topo_expr_rc.src.model_prerequisites import (  # noqa: E402
    checkpoint_digest,
    hash_backbones,
    load_trace_contract,
    pairwise_dpo_tensors,
    validate_log_probability_trace,
)
from projects.topo_expr_rc.src.operators import (  # noqa: E402
    clipped_hajek_ipw,
    length_normalized_pairwise_win_rate,
)
from scripts.record_run_provenance import manifest_for_inputs, run_provenance  # noqa: E402

OFFICIAL_SOLUBLEMPNN_COMMIT = "26ec57ac976ade5379920dbd43c7f97a91cf82de"
OFFICIAL_SOLUBLEMPNN_REPO = "https://github.com/dauparas/LigandMPNN"
TRACE_OBJECT_NAME = "fixed_backbone_observed_residue_conditional_log_probability"

AUDITED_DECODER_LORA_MODULES: tuple[str, ...] = (
    "decoder_layers.0.W1",
    "decoder_layers.0.W2",
    "decoder_layers.0.W3",
    "decoder_layers.0.dense.W_in",
    "decoder_layers.0.dense.W_out",
    "decoder_layers.1.W1",
    "decoder_layers.1.W2",
    "decoder_layers.1.W3",
    "decoder_layers.1.dense.W_in",
    "decoder_layers.1.dense.W_out",
    "decoder_layers.2.W1",
    "decoder_layers.2.W2",
    "decoder_layers.2.W3",
    "decoder_layers.2.dense.W_in",
    "decoder_layers.2.dense.W_out",
    "W_out",
)


def _import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def _import_ligandmpnn(repo_dir: Path):
    resolved = str(repo_dir.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    import data_utils  # type: ignore
    import model_utils  # type: ignore

    return data_utils, model_utils


def make_lora_linear_class():
    torch, nn, F = _import_torch()

    class LoRALinear(nn.Module):
        """Zero-initialized low-rank adapter wrapping a frozen nn.Linear."""

        def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected nn.Linear base module, got {type(base)}")
            self.base = base
            for param in self.base.parameters():
                param.requires_grad_(False)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)
            device = base.weight.device
            dtype = base.weight.dtype
            self.lora_A = nn.Parameter(
                torch.empty((self.rank, base.in_features), device=device, dtype=dtype)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((base.out_features, self.rank), device=device, dtype=dtype)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x):
            out = self.base(x)
            lora_delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            return out + lora_delta

    return LoRALinear


def load_official_solublempnn(repo_dir: Path, checkpoint_path: Path, device: str):
    """Instantiate official ProteinMPNN(model_type='soluble_mpnn') with frozen weights."""
    torch, _, _ = _import_torch()
    _, model_utils = _import_ligandmpnn(repo_dir)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing official checkpoint: {checkpoint_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    k_neighbors = int(checkpoint["num_edges"])
    model = model_utils.ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=k_neighbors,
        device=device,
        atom_context_num=1,
        model_type="soluble_mpnn",
        ligand_mpnn_use_side_chain_context=0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, checkpoint


def _get_parent_and_attr(root: Any, dotted_name: str) -> tuple[Any, str]:
    parts = dotted_name.split(".")
    cur = root
    for part in parts[:-1]:
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur, parts[-1]


def inject_decoder_lora(model: Any, rank: int = 8, alpha: float = 16.0) -> list[str]:
    """Wrap all 16 audited decoder linear layers with zero-init LoRALinear."""
    torch, nn, _ = _import_torch()
    LoRALinear = make_lora_linear_class()
    for p in model.parameters():
        p.requires_grad_(False)
    injected: list[str] = []
    for name in AUDITED_DECODER_LORA_MODULES:
        parent, attr = _get_parent_and_attr(model, name)
        target = getattr(parent, attr)
        if isinstance(target, LoRALinear):
            base = target.base
        elif isinstance(target, nn.Linear):
            base = target
        else:
            raise TypeError(f"Target module '{name}' is not nn.Linear/LoRALinear: {type(target)}")
        setattr(parent, attr, LoRALinear(base, rank=rank, alpha=alpha))
        injected.append(name)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    expected_suffixes = (".lora_A", ".lora_B")
    if len(trainable) != 2 * len(AUDITED_DECODER_LORA_MODULES) or not all(
        n.endswith(expected_suffixes) for n in trainable
    ):
        raise RuntimeError(f"Unexpected trainable parameter set after LoRA injection: {trainable}")
    return injected


def reset_lora_adapters(model: Any) -> None:
    """Reinitialize injected LoRA A/B weights in-place (lora_B = 0) across folds."""
    torch, nn, _ = _import_torch()
    for name in AUDITED_DECODER_LORA_MODULES:
        parent, attr = _get_parent_and_attr(model, name)
        mod = getattr(parent, attr)
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            raise TypeError(f"Module '{name}' is not a LoRALinear wrapper.")
        with torch.no_grad():
            nn.init.kaiming_uniform_(mod.lora_A, a=math.sqrt(5))
            mod.lora_B.zero_()


def extract_lora_state_dict(model: Any) -> dict[str, Any]:
    """Return detached CPU clone of all LoRA adapter tensors."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def deterministic_randn(binder_id: str, length: int, seed: int, device: str):
    """Deterministic per-PDB decoding-order noise matching official ProteinMPNN.score()."""
    torch, _, _ = _import_torch()
    digest = hashlib.sha256(f"{int(seed)}:{binder_id}".encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(local_seed)
    return torch.randn((1, int(length)), generator=gen, dtype=torch.float32).to(device)


def featurize_complex_pdb(
    pdb_path: Path,
    binder_chain: str,
    binder_id: str,
    seed: int,
    device: str,
    repo_dir: Path,
) -> dict[str, Any]:
    """Parse a complex PDB and build exact official SolubleMPNN feature_dict."""
    torch, _, _ = _import_torch()
    data_utils, _ = _import_ligandmpnn(repo_dir)
    protein_dict, _, _, _, _ = data_utils.parse_PDB(
        str(pdb_path),
        device=device,
        chains=[],
        parse_all_atoms=False,
        parse_atoms_with_zero_occupancy=False,
    )
    chain_mask = torch.tensor(
        np.array([ch == binder_chain for ch in protein_dict["chain_letters"]], dtype=np.int32),
        device=device,
    )
    protein_dict["chain_mask"] = chain_mask
    feature_dict = data_utils.featurize(
        protein_dict,
        cutoff_for_score=8.0,
        use_atom_context=False,
        number_of_ligand_atoms=1,
        model_type="soluble_mpnn",
    )
    L = int(feature_dict["X"].shape[1])
    feature_dict["batch_size"] = 1
    feature_dict["symmetry_residues"] = [[]]
    feature_dict["randn"] = deterministic_randn(binder_id, L, seed, device)
    parsed_seq = "".join(data_utils.restype_int_to_str[int(i)] for i in feature_dict["S"][0].cpu().tolist())
    binder_indices = np.flatnonzero(chain_mask.cpu().numpy() == 1)
    binder_seq = "".join(parsed_seq[int(idx)] for idx in binder_indices)
    feature_dict["_binder_seq"] = binder_seq
    return feature_dict


def _to_device_feature_dict(cpu_feat: dict[str, Any], device: str) -> dict[str, Any]:
    torch, _, _ = _import_torch()
    out: dict[str, Any] = {}
    for k, v in cpu_feat.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _feature_dict_to_cpu(feat: dict[str, Any]) -> dict[str, Any]:
    torch, _, _ = _import_torch()
    out: dict[str, Any] = {}
    for k, v in feat.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out


def decode_from_cached_encoder(
    model: Any,
    h_V_enc: Any,
    h_E: Any,
    E_idx: Any,
    feature_dict: dict[str, Any],
    repo_dir: Path,
) -> dict[str, Any]:
    """Exact replica of ProteinMPNN.score() decoder path given frozen encoder outputs."""
    torch, _, F = _import_torch()
    _, model_utils = _import_ligandmpnn(repo_dir)

    B_decoder = int(feature_dict["batch_size"])
    S_true = feature_dict["S"]
    mask = feature_dict["mask"]
    chain_mask = feature_dict["chain_mask"]
    randn = feature_dict["randn"]
    symmetry_list_of_lists = feature_dict["symmetry_residues"]
    B, L = S_true.shape
    device = S_true.device

    chain_mask_eff = mask * chain_mask
    decoding_order = torch.argsort((chain_mask_eff + 0.0001) * torch.abs(randn))
    if not (len(symmetry_list_of_lists[0]) == 0 and len(symmetry_list_of_lists) == 1):
        raise ValueError("decode_from_cached_encoder expects non-symmetric [[]] complexes.")

    E_idx_dec = E_idx.repeat(B_decoder, 1, 1)
    permutation_matrix_reverse = F.one_hot(decoding_order, num_classes=L).float()
    order_mask_backward = torch.einsum(
        "ij, biq, bjp->bqp",
        (1 - torch.triu(torch.ones(L, L, device=device))),
        permutation_matrix_reverse,
        permutation_matrix_reverse,
    )
    mask_attend = torch.gather(order_mask_backward, 2, E_idx_dec).unsqueeze(-1)
    mask_1D = mask.view([B, L, 1, 1])
    mask_bw = mask_1D * mask_attend
    mask_fw = mask_1D * (1.0 - mask_attend)

    S_true_dec = S_true.repeat(B_decoder, 1)
    h_V = h_V_enc.repeat(B_decoder, 1, 1)
    h_E_dec = h_E.repeat(B_decoder, 1, 1, 1)
    mask_dec = mask.repeat(B_decoder, 1)

    with torch.no_grad():
        h_S = model.W_s(S_true_dec)
        h_ES = model_utils.cat_neighbors_nodes(h_S, h_E_dec, E_idx_dec)
        h_EX_encoder = model_utils.cat_neighbors_nodes(torch.zeros_like(h_S), h_E_dec, E_idx_dec)
        h_EXV_encoder = model_utils.cat_neighbors_nodes(h_V, h_EX_encoder, E_idx_dec)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

    for layer in model.decoder_layers:
        h_ESV = model_utils.cat_neighbors_nodes(h_V, h_ES, E_idx_dec)
        h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
        h_V = layer(h_V, h_ESV, mask_dec)

    logits = model.W_out(h_V)
    log_probs = F.log_softmax(logits, dim=-1)
    return {
        "S": S_true_dec,
        "log_probs": log_probs,
        "logits": logits,
        "decoding_order": decoding_order,
    }


def observed_binder_token_log_probs(feature_dict: dict[str, Any], score_dict: dict[str, Any]):
    """Gather observed residue log p(S_t | backbone) over chain_mask == 1 positions."""
    torch, _, _ = _import_torch()
    S = feature_dict["S"][0].long()
    binder_mask = feature_dict["chain_mask"][0] == 1
    log_probs_full = score_dict["log_probs"][0]
    token_lp = log_probs_full[torch.arange(S.shape[0], device=S.device), S]
    binder_lp = token_lp[binder_mask]
    # Clamp rare float32 log_softmax rounding noise (+1e-7) so contract <= 0 holds strictly
    binder_lp = torch.clamp(binder_lp, max=0.0)
    return binder_lp


def build_fold_training_pairs(
    df_labeled: pd.DataFrame,
    heldout_target: str,
    seed: int = 42,
    max_per_tail: int = 20,
    min_gap: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a training-only 1-stage Cascade reward and generate strictly fold-disjoint DPO pairs.

    Zero information (features, standardizer stats, labels) from ``heldout_target`` enters this
    computation. Returns integer indices ``(hi_idx, lo_idx, reward_margins)`` indexing
    ``df_labeled``.
    """
    targets = df_labeled["target_id"].astype(str).to_numpy()
    y = df_labeled["binder"].astype(bool).to_numpy()
    train_mask = targets != str(heldout_target)
    if not np.any(train_mask):
        raise ValueError(f"No training rows remain when holding out {heldout_target}")

    cols = []
    for col_name, sign in FEATURE_SPECS_OVERATH:
        vals = pd.to_numeric(df_labeled[col_name], errors="coerce").to_numpy(dtype=np.float64)
        tr_vals = vals[train_mask]
        finite_tr = np.isfinite(tr_vals)
        med = float(np.median(tr_vals[finite_tr])) if finite_tr.any() else 0.0
        vals = np.where(np.isfinite(vals), vals, med) * float(sign)
        tr_signed = vals[train_mask]
        mu = float(np.mean(tr_signed))
        sd = float(np.std(tr_signed))
        sd = sd if sd > 0.0 else 1.0
        cols.append((tr_signed - mu) / sd)
    X_tr = np.column_stack(cols)
    # 1-stage survival outcome: k=2 for binder (survived), k=1 for non-binder (failed)
    outcome_tr = np.where(y[train_mask], 2, 1).astype(np.int64)
    cas = fit_staged_cascade(X_tr, outcome_tr, n_stages=1)
    s_cas_tr = cas.score(X_tr)

    train_positions = np.flatnonzero(train_mask)
    train_targets = targets[train_mask]
    pair_hi: list[int] = []
    pair_lo: list[int] = []
    pair_margin: list[float] = []

    for tid in pd.unique(train_targets):
        local_idx = np.flatnonzero(train_targets == tid)
        if len(local_idx) < 6:
            continue
        order = local_idx[np.argsort(-s_cas_tr[local_idx], kind="stable")]
        m = min(int(max_per_tail), max(2, len(order) // 3))
        top_local = order[:m]
        bot_local = order[-m:]
        for hi_l in top_local:
            for lo_l in bot_local:
                gap = float(s_cas_tr[hi_l] - s_cas_tr[lo_l])
                if gap > float(min_gap):
                    margin = float(np.tanh(gap))
                    if np.isfinite(margin) and margin > 0.0:
                        pair_hi.append(int(train_positions[hi_l]))
                        pair_lo.append(int(train_positions[lo_l]))
                        pair_margin.append(margin)

    hi_arr = np.asarray(pair_hi, dtype=np.int64)
    lo_arr = np.asarray(pair_lo, dtype=np.int64)
    margin_arr = np.asarray(pair_margin, dtype=np.float64)

    heldout_set = set(np.flatnonzero(~train_mask).tolist())
    if set(hi_arr.tolist()) & heldout_set or set(lo_arr.tolist()) & heldout_set:
        raise AssertionError(f"Fold leakage detected for heldout_target={heldout_target}")

    rng = np.random.default_rng(int(seed) + abs(hash(str(heldout_target))) % 100003)
    perm = rng.permutation(len(hi_arr))
    return hi_arr[perm], lo_arr[perm], margin_arr[perm]


def load_labeled_overath_records(csv_path: Path, pdb_dir: Path) -> pd.DataFrame:
    """Load all labeled Overath rows and attach verified PDB paths."""
    df = pd.read_csv(csv_path)
    labeled = df[df["binder"].notna()].copy().reset_index(drop=True)
    pdb_paths = []
    for _, row in labeled.iterrows():
        p = pdb_dir / f"{row['binder_id']}.pdb"
        if not p.is_file():
            raise FileNotFoundError(f"Missing Overath PDB for labeled row {row['binder_id']}: {p}")
        pdb_paths.append(p)
    labeled["_pdb_path"] = pdb_paths
    return labeled


def run_golden_test(
    repo_dir: Path,
    checkpoint_path: Path,
    pdb_dir: Path,
    csv_path: Path,
    device: str = "cpu",
    seed: int = 42,
    n_samples: int = 5,
    rank: int = 8,
    alpha: float = 16.0,
) -> dict[str, Any]:
    """Verify official model scoring, sequence parity, LoRA zero-init parity, cached decoder parity, and gradients."""
    torch, _, _ = _import_torch()
    labeled = load_labeled_overath_records(csv_path, pdb_dir)
    # Pick diverse targets deterministically
    sample_rows = []
    for tid in sorted(labeled["target_id"].astype(str).unique()):
        sub = labeled[labeled["target_id"].astype(str) == tid]
        sample_rows.append(sub.iloc[0])
        if len(sample_rows) >= n_samples:
            break

    model, _ = load_official_solublempnn(repo_dir, checkpoint_path, device=device)

    per_sample: list[dict[str, Any]] = []
    max_logsumexp_err = 0.0
    max_zero_init_err = 0.0
    max_cached_dec_err = 0.0
    featurized_samples = []

    for row in sample_rows:
        feat = featurize_complex_pdb(
            Path(row["_pdb_path"]),
            binder_chain=str(row["binder_chain"]),
            binder_id=str(row["binder_id"]),
            seed=seed,
            device=device,
            repo_dir=repo_dir,
        )
        assert feat["_binder_seq"] == str(row["A_seq"]), (
            f"Sequence mismatch for {row['binder_id']}: parsed != CSV A_seq"
        )
        with torch.no_grad():
            base_out = model.score(feat, use_sequence=True)
            h_V_enc, h_E, E_idx = model.encode(feat)
            cached_out = decode_from_cached_encoder(model, h_V_enc, h_E, E_idx, feat, repo_dir=repo_dir)
        binder_mask = feat["chain_mask"][0] == 1
        lse_err = float(torch.max(torch.abs(torch.logsumexp(base_out["log_probs"][0, binder_mask], dim=-1))).item())
        dec_err = float(torch.max(torch.abs(base_out["log_probs"] - cached_out["log_probs"])).item())
        max_logsumexp_err = max(max_logsumexp_err, lse_err)
        max_cached_dec_err = max(max_cached_dec_err, dec_err)
        featurized_samples.append((row, feat, base_out))

    injected = inject_decoder_lora(model, rank=rank, alpha=alpha)
    for row, feat, base_out in featurized_samples:
        with torch.no_grad():
            lora_out = model.score(feat, use_sequence=True)
        z_err = float(torch.max(torch.abs(base_out["log_probs"] - lora_out["log_probs"])).item())
        max_zero_init_err = max(max_zero_init_err, z_err)
        tok_lp = observed_binder_token_log_probs(feat, lora_out)
        per_sample.append(
            {
                "binder_id": str(row["binder_id"]),
                "target_id": str(row["target_id"]),
                "binder_length": int(binder_mask_len := int((feat["chain_mask"][0] == 1).sum().item())),
                "mean_per_res_log_prob": float(tok_lp.mean().item()),
                "sum_log_prob": float(tok_lp.sum().item()),
            }
        )
        del binder_mask_len

    # Verify one backward pass of pairwise_dpo_tensors hits ONLY LoRA weights
    _, feat0, base0 = featurized_samples[0]
    _, feat1, base1 = featurized_samples[1]
    with torch.no_grad():
        hV0, hE0, Eidx0 = model.encode(feat0)
        hV1, hE1, Eidx1 = model.encode(feat1)
        base0_mean = observed_binder_token_log_probs(feat0, base0).mean()
        base1_mean = observed_binder_token_log_probs(feat1, base1).mean()
    out0 = decode_from_cached_encoder(model, hV0, hE0, Eidx0, feat0, repo_dir=repo_dir)
    out1 = decode_from_cached_encoder(model, hV1, hE1, Eidx1, feat1, repo_dir=repo_dir)
    delta0 = observed_binder_token_log_probs(feat0, out0).mean() - base0_mean
    delta1 = observed_binder_token_log_probs(feat1, out1).mean() - base1_mean
    loss = pairwise_dpo_tensors(delta0.unsqueeze(0), delta1.unsqueeze(0), reward_margin=0.8, beta=0.25)
    loss.backward()

    grad_lora_b_norms = [
        float(p.grad.detach().norm().item())
        for n, p in model.named_parameters()
        if n.endswith(".lora_B") and p.grad is not None
    ]
    frozen_with_grad = [
        n
        for n, p in model.named_parameters()
        if not n.endswith((".lora_A", ".lora_B")) and p.grad is not None
    ]
    if frozen_with_grad:
        raise AssertionError(f"Frozen parameters received gradients: {frozen_with_grad}")
    if len(grad_lora_b_norms) != len(AUDITED_DECODER_LORA_MODULES) or not any(g > 0.0 for g in grad_lora_b_norms):
        raise AssertionError(f"Expected non-zero LoRA gradients across 16 modules, got {grad_lora_b_norms}")
    if max_logsumexp_err >= 1e-4 or max_zero_init_err >= 1e-5 or max_cached_dec_err >= 1e-5:
        raise AssertionError(
            f"Golden tolerance exceeded: lse={max_logsumexp_err}, zero={max_zero_init_err}, dec={max_cached_dec_err}"
        )

    return {
        "status": "PASSED",
        "device": device,
        "n_samples": len(per_sample),
        "injected_lora_modules": injected,
        "max_logsumexp_abs_err": max_logsumexp_err,
        "max_zero_init_abs_err": max_zero_init_err,
        "max_cached_decoder_abs_err": max_cached_dec_err,
        "lora_b_grad_nonzero_count": int(sum(1 for g in grad_lora_b_norms if g > 0.0)),
        "dpo_loss_scalar": float(loss.detach().item()),
        "samples": per_sample,
    }


def _save_trace_npz(
    path: Path,
    per_row_log_probs: list[np.ndarray],
    rows: list[str],
    fold_ids: list[str],
    checkpoint_sha256: str,
    model_variant: str,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    lengths = np.asarray([len(lp) for lp in per_row_log_probs], dtype=np.int64)
    max_len = int(lengths.max())
    mat = np.zeros((len(per_row_log_probs), max_len), dtype=np.float64)
    for i, lp in enumerate(per_row_log_probs):
        arr = np.asarray(lp, dtype=np.float64)
        arr = np.where((arr > 0.0) & (arr < 1e-6), 0.0, arr)
        mat[i, : len(arr)] = arr
    validate_log_probability_trace(mat, lengths)
    metadata = {
        "object": TRACE_OBJECT_NAME,
        "checkpoint_sha256": checkpoint_sha256,
        "model_variant": model_variant,
        "official_repo": OFFICIAL_SOLUBLEMPNN_REPO,
        "official_commit": OFFICIAL_SOLUBLEMPNN_COMMIT,
        **(extra_meta or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        log_probs=mat,
        lengths=lengths,
        rows=np.asarray(rows, dtype=str),
        fold_ids=np.asarray(fold_ids, dtype=str),
        metadata_json=np.array(json.dumps(metadata)),
    )


def evaluate_overath_traces(
    df_labeled: pd.DataFrame,
    base_trace: dict[str, Any],
    aligned_trace: dict[str, Any],
) -> dict[str, Any]:
    """Compute Gate 1b intra-target win-rate gain and clipped Hajek IPW metrics from validated traces."""
    rows_b = list(base_trace["rows"])
    rows_a = list(aligned_trace["rows"])
    if rows_b != rows_a or rows_b != df_labeled["binder_id"].astype(str).tolist():
        raise ValueError("Trace rows do not match labeled Overath dataframe row order.")

    lengths = np.asarray(base_trace["lengths"], dtype=np.int64)
    if not np.array_equal(lengths, np.asarray(aligned_trace["lengths"], dtype=np.int64)):
        raise ValueError("Base and aligned trace lengths differ.")

    base_tot = np.asarray(base_trace["summed_log_probability"], dtype=np.float64)
    align_tot = np.asarray(aligned_trace["summed_log_probability"], dtype=np.float64)
    base_per_res = base_tot / lengths
    align_per_res = align_tot / lengths

    y = df_labeled["binder"].astype(bool).to_numpy()
    targets = df_labeled["target_id"].astype(str).to_numpy()
    plddt = pd.to_numeric(df_labeled["af2_plddt_binder"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    win_base_weighted = 0.0
    win_align_weighted = 0.0
    total_pairs = 0
    per_target: dict[str, Any] = {}
    macro_gains: list[float] = []

    for tid in sorted(pd.unique(targets)):
        tm = targets == tid
        pos_idx = np.flatnonzero(tm & y)
        neg_pool = np.flatnonzero(tm & (~y))
        if len(pos_idx) == 0 or len(neg_pool) == 0:
            continue
        plddt_cut = float(np.median(plddt[neg_pool]))
        decoy_idx = neg_pool[plddt[neg_pool] >= plddt_cut]
        if len(decoy_idx) == 0:
            decoy_idx = neg_pool

        wb = length_normalized_pairwise_win_rate(
            base_tot[pos_idx], lengths[pos_idx], base_tot[decoy_idx], lengths[decoy_idx]
        )
        wa = length_normalized_pairwise_win_rate(
            align_tot[pos_idx], lengths[pos_idx], align_tot[decoy_idx], lengths[decoy_idx]
        )
        n_pairs = int(len(pos_idx) * len(decoy_idx))
        win_base_weighted += wb * n_pairs
        win_align_weighted += wa * n_pairs
        total_pairs += n_pairs
        gain = wa - wb
        macro_gains.append(gain)
        per_target[str(tid)] = {
            "n_total": int(np.sum(tm)),
            "n_pos": int(len(pos_idx)),
            "n_high_plddt_decoys": int(len(decoy_idx)),
            "n_pairs": n_pairs,
            "winrate_base": float(wb),
            "winrate_aligned": float(wa),
            "winrate_gain_abs": float(gain),
        }

    base_wr = float(win_base_weighted / max(total_pairs, 1))
    align_wr = float(win_align_weighted / max(total_pairs, 1))
    abs_gain = align_wr - base_wr
    rel_gain = abs_gain / max(base_wr, 1e-9)

    log_ratios = align_per_res - base_per_res
    raw_weights = np.exp(np.clip(log_ratios - float(np.max(log_ratios)), -10.0, 10.0))
    ipw_val, ipw_ess = clipped_hajek_ipw(y.astype(np.float64), raw_weights, max_weight=10.0)

    return {
        "n_evaluated_complexes": int(len(df_labeled)),
        "n_targets": int(len(per_target)),
        "n_total_intra_target_pairs": int(total_pairs),
        "base_mpnn_pairwise_winrate": float(base_wr),
        "aligned_lora_pairwise_winrate": float(align_wr),
        "solublempnn_lora_decoy_winrate_gain": float(abs_gain),
        "solublempnn_lora_decoy_winrate_gain_min": float(abs_gain),
        "macro_target_winrate_gain": float(np.mean(macro_gains)) if macro_gains else 0.0,
        "pairwise_winrate_relative_gain": float(rel_gain),
        "clipped_hajek_ipw_expected_precision": float(ipw_val),
        "clipped_hajek_ipw_ess": float(ipw_ess),
        "clipped_hajek_ipw_ess_min": float(ipw_ess),
        "per_target": per_target,
    }


def train_and_evaluate_overath_loto(
    repo_dir: Path,
    checkpoint_path: Path,
    pdb_dir: Path,
    csv_path: Path,
    out_dir: Path,
    device: str = "cuda",
    seed: int = 42,
    rank: int = 8,
    alpha: float = 16.0,
    beta_dpo: float = 0.25,
    lr: float = 5e-4,
    steps_per_fold: int = 400,
    kl_reg: float = 1e-2,
    max_hours: float = 4.5,
) -> dict[str, Any]:
    """Run full 15-target LOTO real SolubleMPNN LoRA+DPO training & trace evaluation."""
    torch, _, _ = _import_torch()
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    labeled = load_labeled_overath_records(csv_path, pdb_dir)
    rows = labeled["binder_id"].astype(str).tolist()
    fold_ids = labeled["target_id"].astype(str).tolist()
    unique_targets = sorted(pd.unique(labeled["target_id"].astype(str)))

    base_sha256 = checkpoint_digest(checkpoint_path)
    backbone_sha256 = hash_backbones(pdb_dir)

    print(f"[INFO] Loading official SolubleMPNN from {checkpoint_path} onto {device}...", flush=True)
    model, _ = load_official_solublempnn(repo_dir, checkpoint_path, device=device)

    print(f"[INFO] Featurizing & base-scoring {len(labeled)} complexes...", flush=True)
    cpu_features: list[dict[str, Any]] = []
    base_lp_arrays: list[np.ndarray] = []
    base_per_res_means = np.zeros(len(labeled), dtype=np.float32)

    for idx, row in labeled.iterrows():
        feat = featurize_complex_pdb(
            Path(row["_pdb_path"]),
            binder_chain=str(row["binder_chain"]),
            binder_id=str(row["binder_id"]),
            seed=seed,
            device=device,
            repo_dir=repo_dir,
        )
        if feat["_binder_seq"] != str(row["A_seq"]):
            raise AssertionError(f"Chain A sequence mismatch for {row['binder_id']}")
        with torch.no_grad():
            sdict = model.score(feat, use_sequence=True)
            tok_lp = observed_binder_token_log_probs(feat, sdict)
        arr = tok_lp.detach().cpu().numpy().astype(np.float64)
        base_lp_arrays.append(arr)
        base_per_res_means[idx] = float(arr.mean())
        cpu_features.append(_feature_dict_to_cpu({k: v for k, v in feat.items() if k != "_binder_seq"}))
        if (idx + 1) % 500 == 0 or idx + 1 == len(labeled):
            print(f"[BASE] {idx + 1}/{len(labeled)} elapsed={time.time() - t_start:.1f}s", flush=True)

    base_traces_path = out_dir / "base_traces.npz"
    _save_trace_npz(
        base_traces_path,
        base_lp_arrays,
        rows=rows,
        fold_ids=fold_ids,
        checkpoint_sha256=base_sha256,
        model_variant="solublempnn_v_48_020_base",
        extra_meta={"backbone_manifest_sha256": backbone_sha256, "seed": int(seed)},
    )
    print(f"[INFO] Base traces saved and contract-verified: {base_traces_path}", flush=True)

    injected_modules = inject_decoder_lora(model, rank=rank, alpha=alpha)
    aligned_lp_arrays: list[np.ndarray | None] = [None] * len(labeled)
    fold_adapters: dict[str, dict[str, Any]] = {}
    fold_summary: dict[str, Any] = {}
    max_seconds = float(max_hours) * 3600.0

    for fold_num, heldout_target in enumerate(unique_targets, start=1):
        elapsed = time.time() - t_start
        if elapsed > max_seconds:
            raise TimeoutError(
                f"Elapsed {elapsed:.1f}s exceeded max_hours={max_hours:.2f} before fold {heldout_target}"
            )
        t_fold = time.time()
        reset_lora_adapters(model)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(lr),
            weight_decay=1e-2,
        )

        hi_arr, lo_arr, margin_arr = build_fold_training_pairs(labeled, heldout_target, seed=seed)
        if len(hi_arr) == 0:
            raise RuntimeError(f"Zero training preference pairs built for fold={heldout_target}")

        # Pre-cache frozen encoder states on CPU/device only for the unique training-pair PDBs
        pair_unique_idx = sorted(set(hi_arr.tolist()) | set(lo_arr.tolist()))
        enc_cache: dict[int, tuple[Any, Any, Any]] = {}
        for uidx in pair_unique_idx:
            fdev = _to_device_feature_dict(cpu_features[uidx], device)
            with torch.no_grad():
                hV, hE, Eidx = model.encode(fdev)
            enc_cache[uidx] = (hV, hE, Eidx)

        n_pairs = len(hi_arr)
        n_steps = min(int(steps_per_fold), n_pairs)
        losses: list[float] = []

        for step in range(n_steps):
            hi = int(hi_arr[step % n_pairs])
            lo = int(lo_arr[step % n_pairs])
            margin = float(margin_arr[step % n_pairs])

            optimizer.zero_grad(set_to_none=True)
            f_hi = _to_device_feature_dict(cpu_features[hi], device)
            f_lo = _to_device_feature_dict(cpu_features[lo], device)
            hV_hi, hE_hi, Eidx_hi = enc_cache[hi]
            hV_lo, hE_lo, Eidx_lo = enc_cache[lo]

            out_hi = decode_from_cached_encoder(model, hV_hi, hE_hi, Eidx_hi, f_hi, repo_dir=repo_dir)
            out_lo = decode_from_cached_encoder(model, hV_lo, hE_lo, Eidx_lo, f_lo, repo_dir=repo_dir)
            aligned_hi = observed_binder_token_log_probs(f_hi, out_hi).mean()
            aligned_lo = observed_binder_token_log_probs(f_lo, out_lo).mean()

            delta_hi = aligned_hi - float(base_per_res_means[hi])
            delta_lo = aligned_lo - float(base_per_res_means[lo])
            dpo_loss = pairwise_dpo_tensors(
                delta_hi.unsqueeze(0),
                delta_lo.unsqueeze(0),
                reward_margin=margin,
                beta=float(beta_dpo),
            )
            kl_penalty = float(kl_reg) * 0.5 * (delta_hi.pow(2) + delta_lo.pow(2))
            total_loss = dpo_loss + kl_penalty
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(float(total_loss.detach().item()))

        del enc_cache
        fold_adapters[str(heldout_target)] = extract_lora_state_dict(model)

        # Evaluate EVERY complex in the held-out target via full model.score()
        te_indices = np.flatnonzero(labeled["target_id"].astype(str).to_numpy() == heldout_target)
        with torch.no_grad():
            for tidx in te_indices:
                f_te = _to_device_feature_dict(cpu_features[int(tidx)], device)
                sdict_te = model.score(f_te, use_sequence=True)
                tok_lp_te = observed_binder_token_log_probs(f_te, sdict_te)
                aligned_lp_arrays[int(tidx)] = tok_lp_te.detach().cpu().numpy().astype(np.float64)

        fold_wall = time.time() - t_fold
        fold_summary[str(heldout_target)] = {
            "n_test": int(len(te_indices)),
            "n_train_pairs_available": int(n_pairs),
            "n_steps": int(n_steps),
            "mean_loss_first20": float(np.mean(losses[:20])),
            "mean_loss_last20": float(np.mean(losses[-20:])),
            "wall_seconds": float(fold_wall),
        }
        print(
            f"[FOLD {fold_num}/{len(unique_targets)}] {heldout_target}: n_test={len(te_indices)}, "
            f"steps={n_steps}, loss {fold_summary[str(heldout_target)]['mean_loss_first20']:.4f}"
            f"->{fold_summary[str(heldout_target)]['mean_loss_last20']:.4f} ({fold_wall:.1f}s)",
            flush=True,
        )

    assert all(arr is not None for arr in aligned_lp_arrays)
    aligned_list = [arr for arr in aligned_lp_arrays if arr is not None]

    fold_manifest_path = out_dir / "fold_manifest.json"
    fold_manifest_path.write_text(
        json.dumps(
            {
                "scheme": "15-target leave-one-target-out (LOTO)",
                "seed": int(seed),
                "lora_rank": int(rank),
                "lora_alpha": float(alpha),
                "beta_dpo": float(beta_dpo),
                "lr": float(lr),
                "steps_per_fold": int(steps_per_fold),
                "kl_reg": float(kl_reg),
                "injected_lora_modules": injected_modules,
                "folds": fold_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    aligned_ckpt_path = out_dir / "aligned_solublempnn_lora_15fold.pt"
    torch.save(
        {
            "protocol_version": "3.5.0",
            "base_checkpoint_sha256": base_sha256,
            "backbone_manifest_sha256": backbone_sha256,
            "official_repo": OFFICIAL_SOLUBLEMPNN_REPO,
            "official_commit": OFFICIAL_SOLUBLEMPNN_COMMIT,
            "lora_rank": int(rank),
            "lora_alpha": float(alpha),
            "injected_lora_modules": injected_modules,
            "fold_adapters": fold_adapters,
        },
        str(aligned_ckpt_path),
    )
    aligned_sha256 = checkpoint_digest(aligned_ckpt_path)
    if aligned_sha256 == base_sha256:
        raise RuntimeError("Aligned checkpoint hash unexpectedly equals base checkpoint hash.")

    aligned_traces_path = out_dir / "aligned_traces.npz"
    _save_trace_npz(
        aligned_traces_path,
        aligned_list,
        rows=rows,
        fold_ids=fold_ids,
        checkpoint_sha256=aligned_sha256,
        model_variant="solublempnn_v_48_020_decoder_lora_dpo_loto15",
        extra_meta={"base_checkpoint_sha256": base_sha256, "backbone_manifest_sha256": backbone_sha256, "seed": int(seed)},
    )

    base_trace = load_trace_contract(base_traces_path, base_sha256)
    aligned_trace = load_trace_contract(aligned_traces_path, aligned_sha256)
    eval_metrics = evaluate_overath_traces(labeled, base_trace, aligned_trace)

    wall_seconds = float(time.time() - t_start)
    gpu_hours_used = float(wall_seconds / 3600.0)

    input_manifest = manifest_for_inputs([csv_path], "confirmatory_real_model")
    model_manifest = manifest_for_inputs([checkpoint_path], "confirmatory_real_model")
    # Enrich model_files with required fields model_name and model_source
    ckpt_rec = model_manifest["input_files"][0]
    ckpt_rec["model_name"] = "solublempnn"
    ckpt_rec["model_source"] = f"official:{OFFICIAL_SOLUBLEMPNN_REPO}@{OFFICIAL_SOLUBLEMPNN_COMMIT}"
    model_manifest_sha256 = hashlib.sha256(
        f"{ckpt_rec['model_name']} {ckpt_rec['model_source']} {ckpt_rec['sha256']} {ckpt_rec['bytes']}".encode()
    ).hexdigest()

    runner_path = REPO_ROOT / "projects" / "topo_expr_rc" / "scripts" / "run_gate1b_real_solublempnn_v35.py"
    adapter_path = REPO_ROOT / "projects" / "topo_expr_rc" / "src" / "solublempnn_adapter.py"
    prov = run_provenance(seed=int(seed), code_files=[runner_path, adapter_path])

    metrics = {
        "protocol_version": "3.5.0",
        "project": "cascade_crc",
        "gate": "gate_1b_real_solublempnn_v3_5",
        "evidence_tier": "confirmatory_real_model",
        "protocol_object_measured": True,
        "real_decoder_lora_dpo_measured": True,
        "real_backbones_measured": True,
        "fold_disjoint_evaluation": True,
        "base_checkpoint_sha256": base_sha256,
        "aligned_checkpoint_sha256": aligned_sha256,
        "backbone_manifest_sha256": backbone_sha256,
        "lora_rank": int(rank),
        "lora_alpha": float(alpha),
        "beta_dpo": float(beta_dpo),
        "steps_per_fold": int(steps_per_fold),
        "injected_lora_modules": injected_modules,
        "device": str(device),
        "gpu_hours_used": gpu_hours_used,
        "wall_seconds": wall_seconds,
        "max_gpu_hours_cap": 5.0,
        "input_files": input_manifest["input_files"],
        "input_manifest_sha256": input_manifest["input_manifest_sha256"],
        "model_files": [ckpt_rec],
        "model_manifest_sha256": model_manifest_sha256,
        **prov,
        **eval_metrics,
        "artifacts": {
            "base_traces": str(base_traces_path),
            "aligned_traces": str(aligned_traces_path),
            "aligned_checkpoint": str(aligned_ckpt_path),
            "fold_manifest": str(fold_manifest_path),
        },
    }
    return metrics
