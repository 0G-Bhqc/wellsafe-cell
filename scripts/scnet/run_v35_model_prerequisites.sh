#!/usr/bin/env bash
#SBATCH --job-name=ai4s_v35_model_preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/v35_model_preflight_%j.out
# This is a preflight job, not GPU model inference. It must return BLOCKED
# until separately reviewed official model images and all real inputs exist.
set -euo pipefail
: "${AI4S_IMAGE:?set immutable stats-cpu .sif path}"
[[ -f "${AI4S_IMAGE}" ]] || { printf '[BLOCKED] missing SIF: %s\n' "${AI4S_IMAGE}"; exit 2; }
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export AI4S_IMAGE AI4S_IMAGE_SHA256
AI4S_IMAGE_SHA256=$(sha256sum "${AI4S_IMAGE}" | cut -d' ' -f1)
export AI4S_CONTAINER_IMAGE="${AI4S_IMAGE}"
export AI4S_CONTAINER_IMAGE_SHA256="${AI4S_IMAGE_SHA256}"
export AI4S_OUT_DIR="${AI4S_OUT_DIR:-${SCRATCH:-${REPO_ROOT}/.cache_local}/ai4s_v35/preflight_${SLURM_JOB_ID:-local}}"
mkdir -p "${AI4S_OUT_DIR}" logs
printf '[INFO] SIF SHA256=%s\n' "${AI4S_IMAGE_SHA256}"
RUN=(apptainer exec --no-home --cleanenv \
  --env "AI4S_OUT_DIR=${AI4S_OUT_DIR}" \
  --env "AI4S_CONTAINER_IMAGE=${AI4S_CONTAINER_IMAGE}" \
  --env "AI4S_CONTAINER_IMAGE_SHA256=${AI4S_CONTAINER_IMAGE_SHA256}" \
  --env "SLURM_JOB_ID=${SLURM_JOB_ID:-local}" \
  --bind "${REPO_ROOT}:/workspace:ro,${AI4S_OUT_DIR}:${AI4S_OUT_DIR}:rw" \
  --pwd /workspace "${AI4S_IMAGE}" python)
missing=0
for model in scgpt se600m solublempnn; do
  if [[ ! -f "containers/model-locks/${model}.source.json" || ! -f "containers/model-locks/${model}.lock" ]]; then
    printf '[BLOCKED] %s official source/checkpoint/adapter lock is absent\n' "${model}"
    missing=$((missing + 1))
  fi
done
set +e
"${RUN[@]}" -m projects.regulon_rank_cp.scripts.run_gate1_frozen_model_confirmation_v35 --out "${AI4S_OUT_DIR}/neural_blocked.json"
rc=$?
if [[ "$rc" -ne 2 ]]; then
  printf '[ERROR] model confirmation runner exited %d; expected 2 (BLOCKED) without real prerequisites\n' "$rc"
  exit "$rc"
fi
"${RUN[@]}" -m projects.topo_expr_rc.scripts.run_gate1b_real_solublempnn_v35 --out "${AI4S_OUT_DIR}/solublempnn_blocked.json"
rc=$?
if [[ "$rc" -ne 2 ]]; then
  printf '[ERROR] SolubleMPNN runner exited %d; expected 2 (BLOCKED) without real prerequisites\n' "$rc"
  exit "$rc"
fi
set -e
printf 'Preflight complete with %d missing model lock set(s). BLOCKED is intended until prerequisites are supplied.\n' "${missing}"
