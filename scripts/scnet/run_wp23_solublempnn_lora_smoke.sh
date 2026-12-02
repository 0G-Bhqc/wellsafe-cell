#!/usr/bin/env bash
#SBATCH --job-name=cascade_wp23_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --time=05:00:00
#SBATCH --output=logs/cascade_wp23_smoke_%j.out

set -euo pipefail

export AI4S_PROFILE="${AI4S_PROFILE:-slurm_hpc}"
export AI4S_DATA_DIR="${AI4S_DATA_DIR:-./data}"
export AI4S_OUT_DIR="${AI4S_OUT_DIR:-./outputs}"
export AI4S_SEED="${AI4S_SEED:-42}"
export SOLUBLEMPNN_CKPT="${SOLUBLEMPNN_CKPT:-}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
mkdir -p logs "${AI4S_OUT_DIR}"

echo "[1/4] Environment & V3.4 protocol verification..."
"${PYTHON_BIN}" -m scripts.check_env

echo "[2/4] Verifying CPU dual-track Gate 1a V3.4 (must return GO 6/6)..."
"${PYTHON_BIN}" -m projects.topo_expr_rc.scripts.run_gate1_v34 \
  --data-dir "${AI4S_DATA_DIR}" \
  --coverage-sweep "${AI4S_OUT_DIR}/coverage_sweep.json" \
  --a4-json "${AI4S_OUT_DIR}/cascade_a4.json" \
  --out "${AI4S_OUT_DIR}/cascade_gate1a_v3_4.json"
"${PYTHON_BIN}" -m scripts.evaluate_gate \
  --project cascade_crc \
  --gate gate_1a_v3_4 \
  --protocol-version 3.4 \
  --metrics "${AI4S_OUT_DIR}/cascade_gate1a_v3_4.json" \
  --out "${AI4S_OUT_DIR}/cascade_gate1a_v3_4_evaluation.json"

echo "[3/4] Executing WP2-3 5-GPUh rank-8 LoRA/DPO stop-loss runner..."
"${PYTHON_BIN}" -m projects.topo_expr_rc.scripts.run_gate1b_lora_smoke \
  --data-dir "${AI4S_DATA_DIR}" \
  --max-gpu-hours 5.0 \
  --out "${AI4S_OUT_DIR}/cascade_gate1b_lora_smoke.json"

echo "[4/4] Evaluating 5-GPUh stop-loss criterion (winrate gain >= +0.08)..."
"${PYTHON_BIN}" -m scripts.evaluate_gate \
  --project cascade_crc \
  --gate gate_1b_v3_4_gpu_smoke \
  --protocol-version 3.4 \
  --metrics "${AI4S_OUT_DIR}/cascade_gate1b_lora_smoke.json" \
  --out "${AI4S_OUT_DIR}/cascade_gate1b_lora_smoke_evaluation.json" || {
    echo "[STOP-LOSS TRIGGERED] Win-rate gain < +0.08: freeze Cascade-CRC immediately as pure discriminative funnel calibration (0 further GPUh)."
    exit 0
  }
