#!/usr/bin/env python3
"""Evaluate historical V3.2/V3.4 or active evidence-tier V3.5 protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

PROJECT_PROTOCOLS: dict[str, Path] = {
    "wellsafe_cell": ROOT / "projects" / "regulon_rank_cp" / "gate_protocol_v3.2.json",
    "cascade_crc": ROOT / "projects" / "topo_expr_rc" / "gate_protocol_v3.2.json",
}

PROJECT_PROTOCOLS_V34: dict[str, Path] = {
    "wellsafe_cell": ROOT / "projects" / "regulon_rank_cp" / "gate_protocol_v3.4.json",
    "cascade_crc": ROOT / "projects" / "topo_expr_rc" / "gate_protocol_v3.4.json",
}

PROJECT_PROTOCOLS_V35: dict[str, Path] = {
    "wellsafe_cell": ROOT / "projects" / "regulon_rank_cp" / "gate_protocol_v3.5.json",
    "cascade_crc": ROOT / "projects" / "topo_expr_rc" / "gate_protocol_v3.5.json",
}

MODEL_IDENTITY_PATH = ROOT / "configs" / "model_identity_v3_5.json"

# Optional evidence tiers must never replace a stricter confirmatory gate.  Keep
# frozen V3.4 evaluable for audit; V3.5 owns real-data and real-model clearance.
EVIDENCE_TIER_GATES = {
    ("wellsafe_cell", "gate_1_real_replogle_baseline_v3_5"),
    ("cascade_crc", "gate_1a_v3_5_cpu_dual_track"),
}

GATE_0_RULES: dict[str, dict[str, tuple[str, str, str]]] = {
    "wellsafe_cell": {
        "theorem_1a_r2_min": ("theorem_1a_r2", ">=", "Theorem 1A closed-form vs empirical variance R^2 >= 0.85"),
        "tahoe_disk_gb_max": ("tahoe_disk_gb", "<=", "Streamed Tahoe-100M local footprint <= 5.0 GB"),
        "unweighted_shift_fdp_violation_observed": (
            "unweighted_shift_fdp_violation_observed",
            "==",
            "Unweighted LTT / gCRC violation under distance shift reproduced",
        ),
    },
    "cascade_crc": {
        "garcia_clean_rows_exact": ("garcia_clean_rows", "==", "Garcia PDB-unseen clean subset == 570 rows"),
        "delta_cal_nonzero_p_max": ("delta_cal_p_value", "<=", "Cross-topology Delta_cal != 0 p-value <= 0.01"),
        "unlabeled_quantile_match_degrades": (
            "unlabeled_quantile_match_degrades",
            "==",
            "Unlabeled quantile matching degrades calibrated precision vs global-eq",
        ),
    },
}

GATE_0_DEFAULTS: dict[str, dict[str, Any]] = {
    "wellsafe_cell": {
        "theorem_1a_r2_min": 0.85,
        "tahoe_disk_gb_max": 5.0,
        "unweighted_shift_fdp_violation_observed": True,
    },
    "cascade_crc": {
        "garcia_clean_rows_exact": 570,
        "delta_cal_nonzero_p_max": 0.01,
        "unlabeled_quantile_match_degrades": True,
    },
}

GATE_V34_METRIC_MAP: dict[str, str] = {
    "tahoe_disk_gb_max": "tahoe_disk_gb",
    "tahoe_c_oracle_unit_interval_valid": "tahoe_c_oracle_unit_interval_valid",
    "tahoe_mosaic_drop_mae_max": "tahoe_mosaic_drop_mae",
    "real_cell_semisynthetic_theorem_1a_r2_min": "real_cell_semisynthetic_theorem_1a_r2",
    "unweighted_shift_fdp_violation_observed": "unweighted_shift_fdp_violation_observed",
    "per_perturbation_weighted_crc_far_fdp_max_at_alpha_0_10": "per_perturbation_weighted_crc_far_fdp_at_alpha_0_10",
}


def _nested(metrics: dict[str, Any], path: str) -> Any:
    current: Any = metrics
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _expand_paths(metrics: dict[str, Any], pattern: str) -> list[tuple[str, Any]]:
    """Expand a declared descriptive path, including '*' dict/list wildcards."""
    current: list[tuple[tuple[str, ...], Any]] = [((), metrics)]
    for part in pattern.split("."):
        expanded: list[tuple[tuple[str, ...], Any]] = []
        for key_parts, value in current:
            if part == "*":
                if isinstance(value, dict) and value:
                    expanded.extend(((*key_parts, str(key)), item) for key, item in value.items())
                elif isinstance(value, list) and value:
                    expanded.extend(((*key_parts, f"[{index}]"), item) for index, item in enumerate(value))
                else:
                    return []
            elif isinstance(value, dict) and part in value:
                expanded.append(((*key_parts, part), value[part]))
            else:
                return []
        current = expanded
    return [(".".join(parts), value) for parts, value in current]


def _descriptive_value_ok(path: str, value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (dict, list)):
        return bool(value)
    if isinstance(value, bool):
        return True
    if isinstance(value, str):
        if path.endswith("_sha256"):
            return re.fullmatch(r"[0-9a-f]{64}", value) is not None
        return bool(value)
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _load_model_identity(gate_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Load the committed reviewed-identity registry, never a metrics self-claim."""
    relative = gate_cfg.get("identity_registry")
    path = ROOT / relative if isinstance(relative, str) else MODEL_IDENTITY_PATH
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_path(item: dict[str, Any], evidence_root: Path) -> Path | None:
    raw = str(item.get("path", "")).replace("\\", "/")
    path = Path(raw)
    if not path.is_absolute():
        path = evidence_root / path
    try:
        resolved = path.resolve()
        resolved.relative_to(evidence_root.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def _manifest_digest(records: list[dict[str, Any]], kind: str) -> str:
    if kind == "valid_model_manifest":
        joined = "\n".join(
            f"{record['model_name']} {record['model_source']} {record['sha256']} {record['bytes']}"
            for record in records
        )
    else:
        joined = "\n".join(f"{record['sha256']} {record['bytes']}" for record in records)
    return hashlib.sha256(joined.encode()).hexdigest()


def _compare(actual: Any, op: str, threshold: Any, evidence_root: Path = ROOT) -> bool:
    if actual is None:
        return False
    if op == "==":
        # Keep JSON booleans distinct from 1/0; otherwise every bool criterion
        # in the protocols can be satisfied by an integer.
        if isinstance(actual, bool) or isinstance(threshold, bool):
            return isinstance(actual, bool) and isinstance(threshold, bool) and actual == threshold
        return actual == threshold
    if op == "!=":
        if isinstance(actual, bool) or isinstance(threshold, bool):
            return isinstance(actual, bool) and isinstance(threshold, bool) and actual != threshold
        return actual != threshold
    if op in (">=", "<=", ">", "<"):
        if isinstance(actual, bool) or isinstance(threshold, bool):
            return False
        try:
            value = float(actual)
            expected = float(threshold)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(value) or not math.isfinite(expected):
            return False
        if op == ">=":
            return value >= expected
        if op == "<=":
            return value <= expected
        return value > expected if op == ">" else value < expected
    if op == "contains_all":
        return isinstance(actual, list) and all(x in actual for x in threshold)
    if op == "sha256":
        return isinstance(actual, str) and re.fullmatch(r"[0-9a-f]{64}", actual) is not None
    if op == "different_from":
        return _compare(actual, "sha256", True) and _compare(threshold, "sha256", True) and actual != threshold
    if op in ("valid_input_manifest", "valid_model_manifest", "valid_code_manifest"):
        if not isinstance(actual, list) or not actual:
            return False
        if not _compare(threshold, "sha256", True):
            return False
        records = []
        seen_paths: set[str] = set()
        for item in actual:
            if not isinstance(item, dict) or not _compare(item.get("sha256"), "sha256", True):
                return False
            size = item.get("bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                return False
            if op == "valid_model_manifest":
                if not isinstance(item.get("model_name"), str) or not item["model_name"].strip():
                    return False
                if not isinstance(item.get("model_source"), str) or not item["model_source"].strip():
                    return False
            path = _manifest_path(item, evidence_root)
            if path is None or not path.is_file():
                return False
            normalized = str(path.resolve())
            if normalized in seen_paths:
                return False
            seen_paths.add(normalized)
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            if hasher.hexdigest() != item["sha256"] or path.stat().st_size != size:
                return False
            records.append(item)
        return _manifest_digest(records, op) == threshold
    raise ValueError(f"Unsupported operator: {op}")


def _specification(criterion: str, spec: Any) -> tuple[str, Any, str, Any]:
    if isinstance(spec, dict):
        if "path" not in spec or "op" not in spec or "value" not in spec:
            raise ValueError(f"Invalid criterion specification '{criterion}'.")
        return criterion, spec["path"], spec["op"], spec["value"]
    op = "==" if isinstance(spec, bool) else ("<=" if criterion.endswith("_max") or "_max_" in criterion else ">=")
    return criterion, GATE_V34_METRIC_MAP.get(criterion, criterion), op, spec


def evaluate_gate(project: str, gate: str, metrics: dict[str, Any], protocol_version: str = "3.2", evidence_root: Path = ROOT) -> dict[str, Any]:
    if project not in PROJECT_PROTOCOLS:
        raise ValueError(f"Unknown project '{project}'. Choose from: {sorted(PROJECT_PROTOCOLS)}")

    if protocol_version.startswith("3.5") and "_v3_5" not in gate:
        raise ValueError("V3.5 requires an explicit versioned gate.")
    if protocol_version.startswith("3.4") and "_v3_5" in gate:
        raise ValueError("Cannot evaluate a V3.5 gate under V3.4.")
    use_v34 = protocol_version.startswith("3.4") or gate.endswith("_v3_4")
    use_v35 = protocol_version.startswith("3.5") or "_v3_5" in gate
    if use_v34 and use_v35:
        raise ValueError("Conflicting protocol version and gate name.")
    proto_path = (PROJECT_PROTOCOLS_V35 if use_v35 else PROJECT_PROTOCOLS_V34 if use_v34 else PROJECT_PROTOCOLS)[project]
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    gate_aliases = {
        ("wellsafe_cell", "gate_1"): "gate_1",
        ("cascade_crc", "gate_1a"): "gate_1a_v3_4",
        ("cascade_crc", "gate_1b"): "gate_1b_v3_4_gpu_smoke",
    }
    gate_key = gate_aliases.get((project, gate), gate) if use_v34 else gate
    if (use_v34 or use_v35) and gate_key not in protocol["gates"]:
        raise ValueError(f"Unsupported gate '{gate}' for protocol_version='{protocol_version}'.")
    checks: list[dict[str, Any]] = []

    if not use_v34 and not use_v35 and gate == "gate_0":
        budget_cap = protocol["gates"]["gate_0"]["budget_gpu_hours"]
        rules = GATE_0_RULES[project]
        thresholds = GATE_0_DEFAULTS[project]
        for rule_name, (metric_key, op, desc) in rules.items():
            thr = thresholds[rule_name]
            val = metrics.get(metric_key)
            passed = _compare(val, op, thr)
            checks.append(
                {
                    "criterion": rule_name,
                    "metric_key": metric_key,
                    "actual": val,
                    "operator": op,
                    "threshold": thr,
                    "passed": passed,
                    "description": desc,
                }
            )
    elif not use_v34 and not use_v35 and gate == "gate_1":
        gate_cfg = protocol["gates"]["gate_1"]
        budget_cap = gate_cfg["budget_gpu_hours"]
        criteria = gate_cfg["anti_strawman_pass_criteria"]
        for key, thr in criteria.items():
            if isinstance(thr, bool):
                op = "=="
            elif key.endswith("_max") or "_max_" in key:
                op = "<="
            else:
                op = ">="
            val = metrics.get(key)
            passed = _compare(val, op, thr)
            checks.append(
                {
                    "criterion": key,
                    "metric_key": key,
                    "actual": val,
                    "operator": op,
                    "threshold": thr,
                    "passed": passed,
                    "description": f"Protocol V3.2 gate_1 criterion '{key}'",
                }
            )
    elif (use_v34 or use_v35) and gate_key in protocol["gates"]:
        gate_cfg = protocol["gates"][gate_key]
        budget_cap = gate_cfg["budget_gpu_hours"]
        criteria = list(gate_cfg.get("pass_criteria", gate_cfg.get("anti_strawman_pass_criteria", {})).items())
        criteria += [(f"precondition:{i}", x) for i, x in enumerate(gate_cfg.get("preconditions", []))]
        for key, spec in criteria:
            name, metric_key, op, thr = _specification(key, spec)
            raw_val = _nested(metrics, metric_key)
            threshold_display = thr
            if op == "different_from":
                reference = _nested(metrics, thr)
                threshold_display = reference
                passed = _compare(raw_val, op, reference, evidence_root)
            elif op in ("valid_input_manifest", "valid_model_manifest", "valid_code_manifest"):
                passed = _compare(_nested(metrics, thr), op, raw_val, evidence_root)
            else:
                passed = _compare(raw_val, op, thr, evidence_root)
            checks.append(
                {
                    "criterion": name,
                    "metric_key": metric_key,
                    "actual": raw_val,
                    "operator": op,
                    "threshold": threshold_display,
                    "passed": passed,
                    "description": f"Protocol {protocol['protocol_version']} {gate} criterion '{name}'",
                }
            )
        if use_v35:
            for pattern in gate_cfg.get("descriptive_metrics", []):
                expanded = _expand_paths(metrics, pattern)
                if not expanded:
                    checks.append({
                        "criterion": f"descriptive:{pattern}",
                        "metric_key": pattern,
                        "actual": None,
                        "operator": "present",
                        "threshold": True,
                        "passed": False,
                        "description": f"Declared descriptive metric '{pattern}' is absent.",
                    })
                    continue
                for resolved, value in expanded:
                    checks.append({
                        "criterion": f"descriptive:{resolved}",
                        "metric_key": resolved,
                        "actual": value if not isinstance(value, (dict, list)) else f"<{type(value).__name__}>",
                        "operator": "present",
                        "threshold": True,
                        "passed": _descriptive_value_ok(resolved, value),
                        "description": f"Declared descriptive metric '{pattern}' must be present and finite.",
                    })
    else:
        raise ValueError(f"Unsupported gate '{gate}' for protocol_version='{protocol_version}'.")

    if not checks:
        raise ValueError(f"No criteria evaluated for {project}/{gate}; refusing an empty GO.")
    blocked = use_v35 and any(not c["passed"] for c in checks if c["criterion"].startswith("precondition:"))
    if use_v35 and metrics.get("status") == "BLOCKED":
        blocked = True
    if use_v35 and gate_cfg["kind"] == "confirmatory_real_model_experiment" and metrics.get("evidence_tier") != "confirmatory_real_model":
        blocked = True
        checks.append({"criterion": "precondition:confirmatory_evidence_tier", "metric_key": "evidence_tier", "actual": metrics.get("evidence_tier"), "operator": "==", "threshold": "confirmatory_real_model", "passed": False, "description": "Confirmatory model gate cannot consume proxy or unmeasured evidence."})
    if use_v35 and gate_cfg["kind"] == "confirmatory_real_model_experiment":
        for name, field, op, threshold in (
            ("confirmatory_actual_compute", "gpu_hours_used", ">", 0.0),
            ("confirmatory_actual_wall_time", "wall_seconds", ">=", 1.0),
        ):
            passed = _compare(metrics.get(field), op, threshold)
            if not passed:
                blocked = True
                checks.append({
                    "criterion": f"precondition:{name}",
                    "metric_key": field,
                    "actual": metrics.get(field),
                    "operator": op,
                    "threshold": threshold,
                    "passed": False,
                    "description": "Confirmatory model evidence requires non-zero measured compute and wall time.",
                })
    if use_v35 and gate_cfg["kind"] == "confirmatory_real_model_experiment":
        identity = _load_model_identity(gate_cfg)
        entry = None
        if isinstance(identity, dict):
            entry = (identity.get("gates") or {}).get(f"{project}/{gate_key}")
        required_pins = entry.get("required_pins") if isinstance(entry, dict) else None
        pinned = (
            isinstance(entry, dict)
            and entry.get("status") == "PINNED"
            and isinstance(required_pins, list)
            and required_pins
        )
        if pinned:
            for field in required_pins:
                expected = entry.get(field)
                actual = metrics.get(field)
                passed = _compare(actual, "==", expected)
                if not passed:
                    blocked = True
                checks.append({
                    "criterion": f"precondition:reviewed_model_identity:{field}",
                    "metric_key": field,
                    "actual": actual,
                    "operator": "==",
                    "threshold": expected,
                    "passed": passed,
                    "description": "Confirmatory identity must match the committed, reviewed registry, not a metrics self-claim.",
                })
            models = entry.get("models") or {}
            model_records = metrics.get("model_files") if isinstance(metrics.get("model_files"), list) else []
            for model_name, expected_digest in models.items():
                matches = [
                    record for record in model_records
                    if isinstance(record, dict)
                    and record.get("model_name") == model_name
                    and record.get("sha256") == expected_digest
                ]
                passed = bool(matches)
                if not passed:
                    blocked = True
                checks.append({
                    "criterion": f"precondition:reviewed_model_file:{model_name}",
                    "metric_key": "model_files",
                    "actual": model_name,
                    "operator": "contains_sha256",
                    "threshold": expected_digest,
                    "passed": passed,
                    "description": "Every registered model checkpoint must appear with its reviewed SHA256 in model_files.",
                })
        if not pinned:
            blocked = True
            checks.append({
                "criterion": "precondition:reviewed_model_identity",
                "metric_key": "model_identity_registry",
                "actual": (entry or {}).get("status") if isinstance(entry, dict) else "absent",
                "operator": "==",
                "threshold": "PINNED",
                "passed": False,
                "description": "No reviewed checkpoint/SIF/input pin exists; confirmatory evidence is BLOCKED by design.",
            })
    gpu_hours_used = metrics.get("gpu_hours_used") if use_v35 else metrics.get("gpu_hours_used", 0.0)
    try:
        numeric_gpu_hours = float(gpu_hours_used)
    except (TypeError, ValueError, OverflowError):
        numeric_gpu_hours = float("nan")
    within_budget = (
        _compare(gpu_hours_used, ">=", 0.0)
        and math.isfinite(numeric_gpu_hours)
        and numeric_gpu_hours <= float(budget_cap)
    )
    all_passed = all(c["passed"] for c in checks)
    if blocked:
        decision = "BLOCKED"
    elif all_passed and within_budget:
        decision = "GO"
    elif not within_budget:
        decision = "PIVOT"
    elif (project, gate) in EVIDENCE_TIER_GATES:
        decision = "HOLD"
    elif sum(1 for c in checks if not c["passed"]) <= 1 and math.isfinite(numeric_gpu_hours) and numeric_gpu_hours <= float(budget_cap):
        decision = "FIX"
    else:
        decision = "PIVOT"

    return {
        "project": project,
        "gate": gate,
        "protocol_version": protocol["protocol_version"],
        "evidence_tier": metrics.get("evidence_tier", "not_measured" if use_v35 else "legacy"),
        "decision": decision,
        "gpu_hours_used": gpu_hours_used,
        "gpu_hours_budget": budget_cap,
        "within_budget": within_budget,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_count": len(checks),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate metrics against frozen V3.2/V3.4 or active V3.5 protocols.")
    parser.add_argument("--project", required=True, choices=sorted(PROJECT_PROTOCOLS.keys()))
    parser.add_argument("--gate", required=True, help="Exact gate key from the selected protocol.")
    parser.add_argument("--protocol-version", default=None, help="Explicit 3.2, 3.4 or 3.5; V3.4 legacy gate_1 must set 3.4.")
    parser.add_argument("--metrics", required=True, type=Path, help="Path to metrics JSON file.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for gate report JSON.")
    args = parser.parse_args()
    suffix_version = "3.5" if "_v3_5" in args.gate else "3.4" if "_v3_4" in args.gate else "3.2"
    # Historical V3.4 uses the unversioned gate_1 alias, so an explicit
    # --protocol-version must be honoured instead of forcing the suffix.
    version = args.protocol_version or suffix_version

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    try:
        report = evaluate_gate(args.project, args.gate, metrics, protocol_version=version)
    except ValueError as exc:
        parser.error(str(exc))

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")

    return 0 if report["decision"] == "GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
