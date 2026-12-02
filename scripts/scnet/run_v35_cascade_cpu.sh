#!/usr/bin/env bash
#SBATCH --job-name=ai4s_cascade_v35_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/cascade_v35_cpu_%j.out
# AI4S_IMAGE=/path/stats-cpu.sif sbatch scripts/scnet/run_v35_cascade_cpu.sh
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
: "${AI4S_IMAGE:?set immutable .sif path}"
[[ -f "${AI4S_IMAGE}" ]] || { printf '[BLOCKED] missing SIF: %s\n' "${AI4S_IMAGE}"; exit 2; }
export AI4S_PROFILE=slurm_hpc
export AI4S_DATA_DIR="${AI4S_DATA_DIR:-${REPO_ROOT}/data}"
export AI4S_CACHE_DIR="${AI4S_CACHE_DIR:-${SCRATCH:-${REPO_ROOT}/.cache_local}/ai4s_v35}"
export AI4S_OUT_DIR="${AI4S_OUT_DIR:-${AI4S_CACHE_DIR}/cascade_${SLURM_JOB_ID:-local}}"
export AI4S_SEED=42
export AI4S_IMAGE AI4S_IMAGE_SHA256
AI4S_IMAGE_SHA256=$(sha256sum "${AI4S_IMAGE}" | cut -d' ' -f1)
export AI4S_CONTAINER_IMAGE="${AI4S_IMAGE}"
export AI4S_CONTAINER_IMAGE_SHA256="${AI4S_IMAGE_SHA256}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
mkdir -p "${AI4S_CACHE_DIR}" "${AI4S_OUT_DIR}" logs
printf '[INFO] SIF SHA256=%s\n' "${AI4S_IMAGE_SHA256}"
BINDS="${REPO_ROOT}:/workspace:ro,${AI4S_CACHE_DIR}:${AI4S_CACHE_DIR}:rw"
case "${AI4S_DATA_DIR}" in
  "${REPO_ROOT}"/*) ;;
  *) BINDS="${BINDS},${AI4S_DATA_DIR}:${AI4S_DATA_DIR}:ro" ;;
esac
RUN=(apptainer exec --no-home --cleanenv \
  --env "AI4S_DATA_DIR=${AI4S_DATA_DIR}" \
  --env "AI4S_CACHE_DIR=${AI4S_CACHE_DIR}" \
  --env "AI4S_OUT_DIR=${AI4S_OUT_DIR}" \
  --env "AI4S_SEED=${AI4S_SEED}" \
  --env "AI4S_CONTAINER_IMAGE=${AI4S_CONTAINER_IMAGE}" \
  --env "AI4S_CONTAINER_IMAGE_SHA256=${AI4S_CONTAINER_IMAGE_SHA256}" \
  --env "SLURM_JOB_ID=${SLURM_JOB_ID:-local}" \
  --env "OMP_NUM_THREADS=${OMP_NUM_THREADS}" \
  --env "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS}" \
  --bind "${BINDS}" --pwd /workspace "${AI4S_IMAGE}" python)
"${RUN[@]}" -m scripts.check_env
"${RUN[@]}" -m projects.topo_expr_rc.scripts.run_gate1_v35_cpu --data-dir "${AI4S_DATA_DIR}" --a4-json /workspace/outputs/cascade_a4.json --coverage-sweep /workspace/outputs/coverage_sweep.json --out "${AI4S_OUT_DIR}/dual_track.json"
"${RUN[@]}" -m scripts.evaluate_gate --project cascade_crc --gate gate_1a_v3_5_cpu_dual_track --metrics "${AI4S_OUT_DIR}/dual_track.json" --out "${AI4S_OUT_DIR}/evaluation.json"
printf 'Descriptive dual-track result; HOLD means risk-control coverage is not evaluable. Not real SolubleMPNN evidence.\n'
