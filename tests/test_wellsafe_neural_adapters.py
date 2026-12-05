"""Unit & contract tests for official scGPT and SE-600M adapters (Phase C2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from projects.regulon_rank_cp.scripts.pack_wellsafe_v35_inputs import _disambiguate_ensembl_to_symbol
from projects.regulon_rank_cp.src.model_prerequisites import load_frozen_embedding
from projects.regulon_rank_cp.src.scgpt_adapter import _deterministic_bin_nonzero, _tokenize_and_bin_row
from projects.regulon_rank_cp.src.se600m_adapter import _preprocess_row_to_sentence

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / ".cache_local/wellsafe_v35_inputs"
EMB_DIR = ROOT / ".cache_local/wellsafe_v35_embeddings"


def test_scgpt_binning_and_tokenization_deterministic() -> None:
    row = np.array([0.0, 2.5, 0.1, 1.3, 4.7, 0.0, 3.2], dtype=np.float32)
    vids = np.array([10, 11, 12, 13, 14, 15, 16], dtype=np.int64)
    g1, e1 = _tokenize_and_bin_row(row, vids, cls_id=2, pad_value=-2.0, n_bins=51, max_length=6, rng=np.random.default_rng(7))
    g2, e2 = _tokenize_and_bin_row(row, vids, cls_id=2, pad_value=-2.0, n_bins=51, max_length=6, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_allclose(e1, e2)
    assert g1[0] == 2 and e1[0] == -2.0
    assert len(g1) <= 6
    binned = _deterministic_bin_nonzero(np.array([0.5, 1.5, 2.5], dtype=np.float32), n_bins=51, rng=np.random.default_rng(0))
    assert binned.min() >= 1.0 and binned.max() <= 51.0


def test_se600m_sentence_preprocessing_deterministic_and_nonnegative() -> None:
    row = np.array([-0.5, 0.0, 1.2, 3.4, 0.2, 2.1], dtype=np.float32)
    gids = np.array([100, 101, 102, 103, 104, 105], dtype=np.int64)
    s1, c1 = _preprocess_row_to_sentence(row, gids, pad_length=16, cls_token_idx=3, rng=np.random.default_rng(11))
    s2, c2 = _preprocess_row_to_sentence(row, gids, pad_length=16, cls_token_idx=3, rng=np.random.default_rng(11))
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_allclose(c1, c2)
    assert s1.shape == (16,) and c1.shape == (16,)
    assert np.all(c1 >= 0.0) and np.isfinite(c1).all()


def test_ensembl_symbol_disambiguation_prefers_higher_std_then_lex() -> None:
    import pandas as pd
    from types import SimpleNamespace

    var = pd.DataFrame(
        {"gene_name": ["SYM_A", "SYM_A", "SYM_B"], "std": [0.2, 0.8, 0.5]},
        index=["ENSG0001", "ENSG0002", "ENSG0003"],
    )
    fake_ad = SimpleNamespace(var=var)
    cols, syms = _disambiguate_ensembl_to_symbol(["ENSG0001", "ENSG0002", "ENSG0003"], fake_ad)
    assert cols == [1, 2]
    assert list(syms) == ["SYM_A", "SYM_B"]


def test_frozen_scnet_embeddings_pass_contract_when_present() -> None:
    pack_file = PACK_DIR / "pack_manifest.json"
    if not pack_file.is_file() or not EMB_DIR.is_dir():
        pytest.skip("SCNet embedding cache absent in clean CI environment")

    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    ckpts = {
        "scgpt": ("6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922", 512),
        "se600m": ("3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de", 2048),
    }
    expected_rows = {"arc_vcc": 192, "replogle": 4368, "xatlas": 6556}

    for model_name, (ckpt_sha, dim) in ckpts.items():
        for ds_name, n_rows in expected_rows.items():
            npz = EMB_DIR / f"{model_name}_{ds_name}.npz"
            if not npz.is_file():
                pytest.skip(f"Embedding extraction still pending for {npz.name}")
            in_sha = pack["packs"][ds_name]["input_sha256"]
            res = load_frozen_embedding(npz, "embedding", model_name, "official", ckpt_sha, in_sha)
            mat = res["matrix"]
            assert mat.shape == (n_rows, dim)
            assert np.isfinite(mat).all()
            norms = np.linalg.norm(mat, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-4)
            idx = np.linspace(0, len(mat) - 1, min(64, len(mat)), dtype=int)
            sub = mat[idx]
            cos = sub @ sub.T
            off = cos[~np.eye(len(sub), dtype=bool)]
            assert float(np.std(off)) > 1e-6
            assert float(np.min(off)) < 0.999999
