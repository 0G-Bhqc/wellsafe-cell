#!/usr/bin/env python3
"""Platform-agnostic environment, manifest, and Google-ecosystem decoupling verifier (V3.2 & V3.4)."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CORE_PACKAGES = ["numpy", "scipy", "pandas", "yaml"]
OPTIONAL_DATA_PACKAGES = ["pytest", "datasets", "pyarrow", "anndata", "huggingface_hub", "torch"]

# Directories that must remain 100% free of hardcoded local/cloud-drive paths (V3.4 adds docs/)
CODE_SCAN_DIRS = ["scripts", "configs", "projects", "tests", "docs", "manuscripts"]
FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"/Users/[^/\s]+/Library/CloudStorage"),
    re.compile(r"GoogleDrive-"),
    re.compile(r"我的云端硬盘"),
    re.compile(r"google\.colab"),
    re.compile(r"/content/drive"),
]

REQUIRED_JSON_V32 = [
    ROOT / "data_manifests" / "public_wetlab_benchmarks_manifest_v3.2.json",
    ROOT / "projects" / "regulon_rank_cp" / "gate_protocol_v3.2.json",
    ROOT / "projects" / "topo_expr_rc" / "gate_protocol_v3.2.json",
]

OPTIONAL_JSON_V34 = [
    ROOT / "projects" / "regulon_rank_cp" / "gate_protocol_v3.4.json",
    ROOT / "projects" / "topo_expr_rc" / "gate_protocol_v3.4.json",
]

ACTIVE_JSON_V35 = [
    ROOT / "projects" / "regulon_rank_cp" / "gate_protocol_v3.5.json",
    ROOT / "projects" / "topo_expr_rc" / "gate_protocol_v3.5.json",
]


def check_packages() -> list[str]:
    errors: list[str] = []
    if sys.version_info < (3, 10):
        errors.append(f"Python >= 3.10 required, got {sys.version.split()[0]}")
    for pkg in REQUIRED_CORE_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "ok")
            print(f"[OK] core package {pkg}: {ver}")
        except ImportError as exc:
            errors.append(f"Missing required core package '{pkg}': {exc}")

    for pkg in OPTIONAL_DATA_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "ok")
            print(f"[OK] optional package {pkg}: {ver}")
        except ImportError:
            print(f"[INFO] optional package '{pkg}' not installed (needed only for full data streaming / GPU runs)")
    return errors


def check_json_configs() -> list[str]:
    errors: list[str] = []
    for path in REQUIRED_JSON_V32:
        if not path.exists():
            errors.append(f"Missing required JSON config: {path.relative_to(ROOT)}")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {path.relative_to(ROOT)}: {exc}")
            continue
        version = data.get("manifest_version") or data.get("protocol_version")
        if version != "3.2.0":
            errors.append(f"Expected version 3.2.0 in {path.relative_to(ROOT)}, got {version!r}")
        else:
            print(f"[OK] valid V3.2 config: {path.relative_to(ROOT)}")

    for path in OPTIONAL_JSON_V34:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {path.relative_to(ROOT)}: {exc}")
            continue
        version = data.get("protocol_version")
        if version != "3.4.0":
            errors.append(f"Expected version 3.4.0 in {path.relative_to(ROOT)}, got {version!r}")
        else:
            print(f"[OK] valid V3.4 config: {path.relative_to(ROOT)}")

    for path in ACTIVE_JSON_V35:
        if not path.is_file():
            errors.append(f"Missing active V3.5 config: {path.relative_to(ROOT)}")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("protocol_version") != "3.5.0":
                raise ValueError("Expected protocol_version 3.5.0")
            if not data.get("gates"):
                raise ValueError("Active protocol must declare at least one gate")
            print(f"[OK] active V3.5 config: {path.relative_to(ROOT)}")
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"Invalid active V3.5 config {path.relative_to(ROOT)}: {exc}")
    return errors


def check_decoupling() -> list[str]:
    errors: list[str] = []
    scanned = 0
    for rel_dir in CODE_SCAN_DIRS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        for file_path in base.rglob("*"):
            if not file_path.is_file() or file_path.resolve() == Path(__file__).resolve():
                continue
            if file_path.suffix not in {".py", ".yaml", ".yml", ".json", ".toml", ".sh", ".md", ".tex"}:
                continue
            scanned += 1
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_PATH_PATTERNS:
                if pat.search(text):
                    errors.append(
                        f"Vendor/Drive coupling pattern {pat.pattern!r} found in {file_path.relative_to(ROOT)}"
                    )
    print(f"[OK] scanned {scanned} code/config/doc files for Google-ecosystem decoupling")
    return errors


def check_runtime_env() -> None:
    data_dir = os.environ.get("AI4S_DATA_DIR", "./data")
    out_dir = os.environ.get("AI4S_OUT_DIR", "./outputs")
    profile = os.environ.get("AI4S_PROFILE", "local_cpu")
    print(f"[INFO] AI4S_PROFILE={profile} | AI4S_DATA_DIR={data_dir} | AI4S_OUT_DIR={out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AI4S_LifeSci_2027 environment and V3.2/V3.4 manifests.")
    parser.add_argument("--manifests-only", action="store_true", help="Only validate JSON manifests and protocols.")
    args = parser.parse_args()

    errors: list[str] = []
    errors.extend(check_json_configs())
    if not args.manifests_only:
        errors.extend(check_packages())
        errors.extend(check_decoupling())
        check_runtime_env()

    if errors:
        print("\n[FAIL] Environment checks failed:")
        for err in errors:
            print(f" - {err}")
        return 1

    print("\n[PASS] Environment, historical V3.2/V3.4 configs and active V3.5 configs passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
