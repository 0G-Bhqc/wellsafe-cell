"""V3.5 evidence boundaries, manifest authentication and explicit model blocks."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 import (
    canonical_target_id,
    read_real_context,
    split_target_ids,
)
from projects.regulon_rank_cp.src.model_prerequisites import blocked_payload, load_frozen_embedding
from projects.topo_expr_rc.src.model_prerequisites import validate_log_probability_trace
from scripts.evaluate_gate import _compare, evaluate_gate
from scripts.record_run_provenance import manifest_for_inputs, run_provenance, write_manifest

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / ".cache_local/wellsafe_replogle_baseline_v3_5.json"
CASCADE = ROOT / ".cache_local/cascade_gate1a_v3_5.json"


def _metrics_or_skip(path: Path) -> dict:
    if not path.is_file():
        pytest.skip(f"local real-data output is absent: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def test_target_parser_uses_canonical_ensembl_and_rejects_controls() -> None:
    assert canonical_target_id("0_A1BG_P1_ENSG00000121410") == "ENSG00000121410"
    assert canonical_target_id("10531_ZNF658_P1P2_ENST00000421176.3_ENST00000602553.1_ENSG00000186026") == "ENSG00000186026"
    assert canonical_target_id("10747_non-targeting_non-targeting_non-targeting") is None
    assert canonical_target_id("10269_ZNF286B_P1P2_nan") is None


def test_target_level_split_is_reproducible_and_disjoint() -> None:
    targets = [f"ENSG{i:011d}" for i in range(100)]
    first = split_target_ids(targets)
    second = split_target_ids(targets)
    assert first == second
    assert set(first["train"]) | set(first["calibration"]) | set(first["test"]) == set(targets)
    assert not set(first["train"]) & set(first["test"])
    assert not set(first["calibration"]) & set(first["test"])
    assert not set(first["train"]) & set(first["calibration"])


def test_read_real_context_removes_inf_gene_columns_not_entire_rows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 as runner

    n_valid = 120
    obs_names = [f"{i}_A_P1_ENSG00000000001" for i in range(n_valid)]
    obs_names += [
        "120_non-targeting_non-targeting_non-targeting",
        "121_B_P1_nan",
        "122_C_P1_ENSG00000000002",
    ]
    var_names = np.array([f"ENSG{i:011d}" for i in range(104)])
    x = np.ones((len(obs_names), len(var_names)), dtype=np.float64)
    x[0, 2] = np.inf
    counts = np.full(len(obs_names), 100.0)
    counts[-1] = 10.0
    fake = SimpleNamespace(
        X=x,
        var_names=pd.Index(var_names),
        obs_names=pd.Index(obs_names),
        obs=pd.DataFrame({"num_cells_filtered": counts}),
    )
    monkeypatch.setattr(runner, "load_replogle", lambda lineage, data_dir: fake)
    context = read_real_context("K562", tmp_path)
    assert context["n_input_rows"] == len(obs_names)
    assert context["n_input_columns"] == 104
    assert context["n_nonfinite_entries_removed"] == 1
    assert context["n_nonfinite_gene_columns_removed"] == 1
    assert context["n_nonfinite_rows_removed"] == 0
    assert context["n_control_rows_removed"] == 1
    assert context["n_unmapped_target_rows_removed"] == 1
    assert context["n_count_qc_rows_removed"] == 1
    assert context["n_rows_retained"] == n_valid
    assert context["n_targets"] == 1
    accounted = (
        context["n_nonfinite_rows_removed"]
        + context["n_control_rows_removed"]
        + context["n_unmapped_target_rows_removed"]
        + context["n_count_qc_rows_removed"]
        + context["n_rows_retained"]
    )
    assert accounted == context["n_input_rows"]


def test_actual_baseline_qc_categories_reconcile() -> None:
    metrics = _metrics_or_skip(BASE)
    for context in metrics["real_data_qc"].values():
        accounted = (
            context["n_nonfinite_rows_removed"]
            + context["n_control_rows_removed"]
            + context["n_unmapped_target_rows_removed"]
            + context["n_count_qc_rows_removed"]
            + context["n_rows_retained"]
        )
        assert accounted == context["n_input_rows"]


def test_confirmatory_gates_remain_blocked_without_reviewed_identity(tmp_path: Path) -> None:
    inputs = tmp_path / "input.txt"
    inputs.write_text("input\n", encoding="utf-8")
    model = tmp_path / "checkpoint.bin"
    model.write_bytes(b"checkpoint")
    code = tmp_path / "runner.py"
    code.write_text("print('x')\n", encoding="utf-8")
    args = SimpleNamespace(
        repo_root=tmp_path,
        input=[str(inputs)],
        evidence_tier="confirmatory_real_model",
        model_file=[str(model)],
        model_name="scgpt",
        model_source="official",
        code_file=str(code),
        seed=42,
        out=tmp_path / "manifest.json",
    )
    manifest = write_manifest(args)
    metrics = {
        **manifest,
        "evidence_tier": "confirmatory_real_model",
        "container_image_sha256": "a" * 64,
        "slurm_job_id": "12345",
        "gpu_hours_used": 1.0,
        "wall_seconds": 2.0,
        "full_multilineage_measured": True,
        "real_arc_vcc_cell_eval2_measured": True,
        "real_xatlas_line_transfer_measured": True,
        "observed_replogle_contexts": ["K562", "RPE1"],
        "measured_backbones": ["pca_hvg", "scgpt", "se600m"],
        "a1_naive_floor_clip_must_be_explicit_baseline": True,
        "upregulated_deg_residual_slope_gain_over_a1_min_relative": 1.0,
        "downregulated_silent_gene_false_deg_reduction_min_relative": 1.0,
        "mean_per_perturbation_fdp_max": 0.0,
        "pooled_fdp_max": 0.0,
        "abstention_rate_max": 0.0,
        "cell_eval2_jaccard_relative_gain_over_se_st_min": 1.0,
        "protocol_object_measured": True,
        "real_decoder_lora_dpo_measured": True,
        "real_backbones_measured": True,
        "fold_disjoint_evaluation": True,
        "base_checkpoint_sha256": "b" * 64,
        "aligned_checkpoint_sha256": "c" * 64,
        "backbone_manifest_sha256": "d" * 64,
        "solublempnn_lora_decoy_winrate_gain_min": 1.0,
        "clipped_hajek_ipw_ess_min": 10.0,
    }
    for project, gate in (
        ("wellsafe_cell", "gate_1_frozen_model_confirmation_v3_5"),
        ("cascade_crc", "gate_1b_real_solublempnn_v3_5"),
    ):
        report = evaluate_gate(project, gate, metrics, evidence_root=tmp_path)
        assert report["decision"] == "BLOCKED"
        assert any("reviewed_model_identity" in check["criterion"] for check in report["checks"])


def test_descriptive_metric_deletion_blocks_go() -> None:
    metrics = _metrics_or_skip(BASE)
    mutated = copy.deepcopy(metrics)
    mutated.pop("directions")
    report = evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", mutated)
    assert report["decision"] != "GO"
    assert any(check["criterion"].startswith("descriptive:") and not check["passed"] for check in report["checks"])


def test_actual_replogle_baseline_passes_only_descriptive_gate() -> None:
    metrics = _metrics_or_skip(BASE)
    report = evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", metrics)
    assert report["decision"] == "GO"
    assert metrics["task"] == "seen_target_cross_lineage_transfer"
    assert metrics["min_heldout_targets_per_direction"] >= 100
    assert metrics["min_fit_targets_per_direction"] >= 100
    assert metrics["all_directions_target_level_split"] is True
    assert metrics["all_directions_test_targets_disjoint_from_fit"] is True
    assert metrics["all_directions_target_test_truth_excluded_from_fit"] is True
    assert not metrics["neural_model_claimed"] and not metrics["cell_eval2_claimed"]


def test_target_level_setup_tampering_cannot_reuse_baseline_go() -> None:
    metrics = _metrics_or_skip(BASE)
    for field in (
        "all_directions_target_level_split",
        "all_directions_test_targets_disjoint_from_fit",
        "all_directions_target_test_truth_excluded_from_fit",
        "all_directions_source_target_ids_paired",
    ):
        mutated = copy.deepcopy(metrics)
        mutated[field] = False
        assert evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", mutated)["decision"] == "BLOCKED"


def test_cascade_zero_coverage_is_hold_not_go() -> None:
    metrics = _metrics_or_skip(CASCADE)
    report = evaluate_gate("cascade_crc", "gate_1a_v3_5_cpu_dual_track", metrics)
    assert report["decision"] == "HOLD"
    assert metrics["holdout_total_selected"] == 0
    assert metrics["holdout_risk_control_evaluable"] is False
    assert metrics["full_original_tables_rerun_claimed"] is False


def test_input_tampering_cannot_reuse_baseline_go() -> None:
    metrics = _metrics_or_skip(BASE)
    metrics["input_files"][0]["sha256"] = "0" * 64
    report = evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", metrics)
    assert report["decision"] == "BLOCKED"
    metrics = _metrics_or_skip(BASE)
    metrics["input_files"][0]["path"] = "__missing__.h5ad"
    assert evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", metrics)["decision"] == "BLOCKED"
    metrics = _metrics_or_skip(BASE)
    metrics["input_files"][0]["bytes"] = 0
    assert evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", metrics)["decision"] == "BLOCKED"


def test_numeric_nan_and_wrong_evidence_cannot_pass() -> None:
    metrics = _metrics_or_skip(BASE)
    metrics["min_heldout_targets_per_direction"] = float("nan")
    assert evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", metrics)["decision"] == "HOLD"
    metrics = _metrics_or_skip(BASE)
    metrics["evidence_tier"] = "semi_synthetic_smoke"
    assert evaluate_gate("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5", metrics)["decision"] == "BLOCKED"


def test_neural_evidence_requires_actual_inputs_and_model_hashes() -> None:
    missing = blocked_payload("wellsafe_cell", "gate_1_frozen_model_confirmation_v3_5", ["checkpoint"], "test")
    assert evaluate_gate("wellsafe_cell", "gate_1_frozen_model_confirmation_v3_5", missing)["decision"] == "BLOCKED"
    fake = {
        "evidence_tier": "confirmatory_real_model", "full_multilineage_measured": True,
        "real_arc_vcc_cell_eval2_measured": True, "real_xatlas_line_transfer_measured": True,
        "observed_replogle_contexts": ["K562", "RPE1"], "measured_backbones": ["pca_hvg", "scgpt", "se600m"],
        "a1_naive_floor_clip_must_be_explicit_baseline": True,
        "upregulated_deg_residual_slope_gain_over_a1_min_relative": 1,
        "downregulated_silent_gene_false_deg_reduction_min_relative": 1,
        "mean_per_perturbation_fdp_max": 0.0, "pooled_fdp_max": 0.0,
        "abstention_rate_max": 0.0, "cell_eval2_jaccard_relative_gain_over_se_st_min": 1,
        "gpu_hours_used": 1.0,
    }
    assert evaluate_gate("wellsafe_cell", "gate_1_frozen_model_confirmation_v3_5", fake)["decision"] == "BLOCKED"


def test_different_from_uses_actual_checkpoint_field() -> None:
    from scripts.evaluate_gate import _compare
    assert _compare("a" * 64, "different_from", "b" * 64)
    assert not _compare("a" * 64, "different_from", "a" * 64)


def test_embedding_contract_rejects_missing_or_inconsistent_metadata(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_frozen_embedding(tmp_path / "none.npz", "embedding", "scgpt", "official")
    metadata = {"model_name": "scgpt", "model_source": "official", "checkpoint_sha256": "a" * 64, "input_sha256": "b" * 64}
    path = tmp_path / "embedding.npz"
    np.savez(path, embedding=np.ones((2, 4)), rows=np.array(["a", "b"]), metadata_json=np.array(json.dumps(metadata)))
    assert load_frozen_embedding(path, "embedding", "scgpt", "official")["matrix"].shape == (2, 4)
    with pytest.raises(ValueError, match="Declared model"):
        load_frozen_embedding(path, "embedding", "se600m", "official")
    with pytest.raises(ValueError, match="does not match"):
        load_frozen_embedding(path, "embedding", "scgpt", "official", expected_checkpoint_sha256="c" * 64)


def test_model_manifest_requires_role_metadata_and_authenticated_size(tmp_path: Path) -> None:
    import hashlib

    model = tmp_path / "checkpoint.bin"
    model.write_bytes(b"checkpoint")
    record = {
        "path": model.as_posix(),
        "bytes": model.stat().st_size,
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "model_name": "scgpt",
        "model_source": "official",
    }
    digest = hashlib.sha256(
        f"{record['model_name']} {record['model_source']} {record['sha256']} {record['bytes']}".encode()
    ).hexdigest()
    assert _compare([record], "valid_model_manifest", digest, evidence_root=tmp_path)
    record["bytes"] = 1
    assert not _compare([record], "valid_model_manifest", digest, evidence_root=tmp_path)


def test_real_probability_trace_rejects_scores_and_bad_padding() -> None:
    lp = np.log(np.full((2, 3), 0.5))
    np.testing.assert_allclose(validate_log_probability_trace(lp, np.array([3, 3])), 3 * np.log(0.5))
    with pytest.raises(ValueError):
        validate_log_probability_trace(np.ones((2, 3)), np.array([3, 3]))
    with pytest.raises(ValueError):
        validate_log_probability_trace(lp, np.array([2, 3]))
    with pytest.raises(ValueError):
        validate_log_probability_trace(lp, np.array([2.5, 3.0]))


def test_provenance_rejects_missing_files_and_tier_without_model(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    path.write_bytes(b"public_test_data")
    result = manifest_for_inputs([path], "real_data_descriptive_baseline")
    assert result["input_files"][0]["sha256"]
    with pytest.raises(FileNotFoundError):
        manifest_for_inputs([tmp_path / "missing"], "real_data_descriptive_baseline")
    code = tmp_path / "runner.py"
    code.write_text("print('test')\n", encoding="utf-8")
    provenance = run_provenance(seed=42, code_files=[code])
    assert provenance["seed"] == 42
    assert len(provenance["code_sha256"]) == 64
    assert len(provenance["code_files"][0]["sha256"]) == 64
    assert all(c in "0123456789abcdef" for c in provenance["code_files"][0]["sha256"])
    with pytest.raises(FileNotFoundError):
        run_provenance(code_files=[tmp_path / "missing.py"])


def test_cli_honours_explicit_v34_gate_alias(tmp_path: Path) -> None:
    out = tmp_path / "legacy.json"
    completed = subprocess.run(
        [
            sys.executable, "-m", "scripts.evaluate_gate",
            "--project", "wellsafe_cell",
            "--gate", "gate_1",
            "--protocol-version", "3.4",
            "--metrics", "outputs/wellsafe_gate1_smoke_full_schema.json",
            "--out", str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["decision"] == "GO"


def test_real_artifacts_carry_run_provenance() -> None:
    for path in (BASE, CASCADE):
        if not path.is_file():
            pytest.skip(f"local real-data output is absent: {path}")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        assert metrics["code_sha256"] and len(metrics["code_sha256"]) == 64
        assert isinstance(metrics["seed"], int)
        assert metrics["slurm_job_id"] == "local"
        assert metrics["code_files"]


@pytest.mark.parametrize("module", [
    "projects.regulon_rank_cp.scripts.run_gate1_frozen_model_confirmation_v35",
    "projects.topo_expr_rc.scripts.run_gate1b_real_solublempnn_v35",
])
def test_missing_model_prerequisites_return_blocked(module: str, tmp_path: Path) -> None:
    out = tmp_path / "blocked.json"
    completed = subprocess.run([sys.executable, "-m", module, "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 2
    assert json.loads(out.read_text())["status"] == "BLOCKED"
