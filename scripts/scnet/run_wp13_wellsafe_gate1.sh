#!/usr/bin/env bash
#SBATCH --job-name=wellsafe_wp13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/wellsafe_wp13_%j.out

set -euo pipefail

export AI4S_PROFILE="${AI4S_PROFILE:-slurm_hpc}"
export AI4S_DATA_DIR="${AI4S_DATA_DIR:-./data}"
export AI4S_CACHE_DIR="${AI4S_CACHE_DIR:-./.cache_local}"
export AI4S_OUT_DIR="${AI4S_OUT_DIR:-./outputs}"
export AI4S_SEED="${AI4S_SEED:-42}"
BACKBONE="${BACKBONE:-pca_hvg}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
mkdir -p logs "${AI4S_OUT_DIR}"

echo "[1/4] Environment & V3.2/V3.4 protocol decoupling check..."
"${PYTHON_BIN}" -m scripts.check_env

echo "[2/4] Re-verifying WellSafe-Cell V3.4 Gate 0 (must return GO 6/6)..."
"${PYTHON_BIN}" -m projects.regulon_rank_cp.scripts.run_gate0_v34 \
  --data-dir "${AI4S_DATA_DIR}" \
  --out "${AI4S_OUT_DIR}/wellsafe_gate0_v3_4.json"
"${PYTHON_BIN}" -m scripts.evaluate_gate \
  --project wellsafe_cell \
  --gate gate_0_v3_4 \
  --protocol-version 3.4 \
  --metrics "${AI4S_OUT_DIR}/wellsafe_gate0_v3_4.json" \
  --out "${AI4S_OUT_DIR}/wellsafe_gate0_v3_4_evaluation.json"

echo "[3/4] Executing WP1-3 7-row + cell-eval2 Jaccard pipeline (backbone=${BACKBONE}, cap <= 30 scalars)..."
"${PYTHON_BIN}" -m projects.regulon_rank_cp.scripts.run_gate1_full_embeddings \
  --data-dir "${AI4S_DATA_DIR}" \
  --cache-dir "${AI4S_CACHE_DIR}" \
  --backbone "${BACKBONE}" \
  --out "${AI4S_OUT_DIR}/wellsafe_gate1_v3_4.json"

echo "[4/4] Automated Gate 1 V3.4 verdict..."
"${PYTHON_BIN}" -m scripts.evaluate_gate \
  --project wellsafe_cell \
  --gate gate_1 \
  --protocol-version 3.4 \
  --metrics "${AI4S_OUT_DIR}/wellsafe_gate1_v3_4.json" \
  --out "${AI4S_OUT_DIR}/wellsafe_gate1_v3_4_evaluation.json"
