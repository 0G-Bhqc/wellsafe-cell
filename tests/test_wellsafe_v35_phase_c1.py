"""Phase C1 integrity tests for Paper 1 (WellSafe-Cell) model lockfiles & split manifests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.evaluate_gate import evaluate_gate

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data_manifests/wellsafe_v35_split_manifest.json"
SCGPT_SOURCE = ROOT / "containers/model-locks/scgpt.source.json"
SCGPT_LOCK = ROOT / "containers/model-locks/scgpt.lock"
SE600M_SOURCE = ROOT / "containers/model-locks/se600m.source.json"
SE600M_LOCK = ROOT / "containers/model-locks/se600m.lock"


def test_wellsafe_model_lockfiles_exist_and_pin_exact_sources() -> None:
    for path in (SCGPT_SOURCE, SCGPT_LOCK, SE600M_SOURCE, SE600M_LOCK):
        assert path.is_file(), f"Missing model lock artifact: {path}"
        assert path.stat().st_size > 100

    scgpt = json.loads(SCGPT_SOURCE.read_text(encoding="utf-8"))
    assert scgpt["model_name"] == "scgpt"
    assert scgpt["status"] == "SOURCE_WEIGHTS_AND_CONTAINER_PINNED"
    assert scgpt["official_repo"]["commit"] == "cebd6fae655b9c585a4807daa3ac31bb764f06b4"
    assert (
        scgpt["checkpoint"]["files"]["best_model.pt"]["sha256"]
        == "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922"
    )
    assert scgpt["architecture_audit"]["missing_core_encoder_keys"] == []
    assert scgpt["scnet_runtime"]["golden_test_status"] == "PASSED"

    se600m = json.loads(SE600M_SOURCE.read_text(encoding="utf-8"))
    assert se600m["model_name"] == "se600m"
    assert se600m["status"] == "SOURCE_WEIGHTS_AND_CONTAINER_PINNED"
    assert se600m["official_repo"]["commit"] == "9bbfe78a434a55205e4de834e1ea99f85f7a3add"
    assert se600m["official_evaluator"]["commit"] == "551849dc25354dff724edceb39a6108d997bf876"
    assert (
        se600m["checkpoint"]["files"]["model.safetensors"]["sha256"]
        == "3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de"
    )
    assert (
        se600m["checkpoint"]["files"]["protein_embeddings.pt"]["sha256"]
        == "a210e1cc7901513999b2bca3836ba9e2f203cd008be4e9a9d6412a2267de9748"
    )
    assert se600m["architecture_audit"]["requires_external_flash_attn_pkg"] is False


def _assert_disjoint_split(block: dict) -> None:
    tr = set(block["train_targets"])
    ca = set(block["calibration_targets"])
    te = set(block["test_targets"])
    assert len(tr) > 0 and len(ca) > 0 and len(te) > 0
    assert not (tr & ca)
    assert not (tr & te)
    assert not (ca & te)
    if "target_to_cluster" in block:
        t2c = block["target_to_cluster"]
        tr_c = {t2c[t] for t in tr}
        ca_c = {t2c[t] for t in ca}
        te_c = {t2c[t] for t in te}
        assert not (tr_c & ca_c)
        assert not (tr_c & te_c)
        assert not (ca_c & te_c)


def test_wellsafe_split_manifest_disjointness_and_far_shift_coverage() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing split manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest["split_manifest_sha256"]) == 64
    assert len(manifest["input_files"]) >= 15

    splits = manifest["splits"]

    # Replogle Level 1 & Level 2 (cos > 0.5)
    rep = splits["replogle"]
    _assert_disjoint_split(rep["level1_seen_target_cross_lineage"])
    for d in ("K562_to_RPE1", "RPE1_to_K562"):
        far_blk = rep["level2_unseen_target_far_pathway_cluster"][d]
        _assert_disjoint_split(far_blk)
        assert far_blk["far_shift_cos_threshold"] == 0.5
        assert far_blk["n_far_shift_test_targets"] >= 50
        assert set(far_blk["far_shift_test_targets"]).issubset(set(far_blk["test_targets"]))

    # X-Atlas PIE Level 1 & Level 2 (cos > 0.5)
    xat = splits["x_atlas_pie"]
    assert xat["n_shared_targets"] >= 3000
    _assert_disjoint_split(xat["level1_seen_target_cross_cell_line"])
    for d in ("HCT116_to_HEK293T", "HEK293T_to_HCT116"):
        far_blk = xat["level2_unseen_target_far_pathway_cluster"][d]
        _assert_disjoint_split(far_blk)
        assert far_blk["far_shift_cos_threshold"] == 0.5
        assert far_blk["n_far_shift_test_targets"] >= 100
        assert set(far_blk["far_shift_test_targets"]).issubset(set(far_blk["test_targets"]))

    # Arc VCC H1 strict 0 train/val overlap
    arc = splits["arc_vcc_h1"]
    assert arc["n_train_targets_arc_h1"] == 146
    assert arc["n_val_targets_arc_h1_val"] == 44
    assert arc["train_val_overlap_count"] == 0
    assert not (set(arc["train_targets"]) & set(arc["val_targets"]))


def test_wellsafe_confirmatory_gate_is_pinned_and_remains_fail_closed(tmp_path: Path) -> None:
    reg = json.loads((ROOT / "configs/model_identity_v3_5.json").read_text(encoding="utf-8"))
    gate_entry = reg["gates"]["wellsafe_cell/gate_1_frozen_model_confirmation_v3_5"]
    assert gate_entry["status"] == "PINNED"
    assert len(gate_entry["input_manifest_sha256"]) == 64
    assert len(gate_entry["model_manifest_sha256"]) == 64
    assert len(gate_entry["container_image_sha256"]) == 64
    assert set(gate_entry["models"].keys()) == {"scgpt", "se600m"}

    out = tmp_path / "blocked.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.regulon_rank_cp.scripts.run_gate1_frozen_model_confirmation_v35",
            "--out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "BLOCKED"
    report = evaluate_gate("wellsafe_cell", "gate_1_frozen_model_confirmation_v3_5", json.loads(out.read_text()))
    assert report["decision"] == "BLOCKED"
