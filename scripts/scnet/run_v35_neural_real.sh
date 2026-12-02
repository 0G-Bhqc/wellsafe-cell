#!/usr/bin/env bash
#SBATCH --job-name=ai4s_neural_v35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/neural_v35_%j.out
# GPU partition/GRES are supplied by the site's scheduler configuration.
set -euo pipefail
: "${AI4S_MODEL_IMAGE:?set a separately reviewed scgpt/se600m SIF path}"
: "${AI4S_DATA_DIR:?set real data root}"
[[ -f "${AI4S_MODEL_IMAGE}" ]] || { printf '[BLOCKED] missing model SIF: %s\n' "${AI4S_MODEL_IMAGE}"; exit 2; }
case "${AI4S_MODEL_NAME:-}" in scgpt|se600m) ;; *) printf '[BLOCKED] set AI4S_MODEL_NAME=scgpt or se600m\n'; exit 2 ;; esac
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
for path in "containers/model-locks/${AI4S_MODEL_NAME}.source.json" "containers/model-locks/${AI4S_MODEL_NAME}.lock" "${AI4S_SPLIT_MANIFEST:-__missing__}" "${AI4S_ARC_VCC_INPUT:-__missing__}" "${AI4S_CHECKPOINT:-__missing__}"; do
  test -f "${path}" || { printf '[BLOCKED] missing real prerequisite: %s\n' "${path}"; exit 2; }
done
export AI4S_CACHE_DIR="${AI4S_CACHE_DIR:-${SCRATCH:-${REPO_ROOT}/.cache_local}/ai4s_v35}"
export AI4S_OUT_DIR="${AI4S_CACHE_DIR}/${AI4S_MODEL_NAME}_${SLURM_JOB_ID:-local}"
export AI4S_IMAGE="${AI4S_MODEL_IMAGE}"
AI4S_IMAGE_SHA256=$(sha256sum "${AI4S_MODEL_IMAGE}" | cut -d' ' -f1)
export AI4S_IMAGE_SHA256 AI4S_CONTAINER_IMAGE AI4S_CONTAINER_IMAGE_SHA256
AI4S_CONTAINER_IMAGE="${AI4S_MODEL_IMAGE}"
AI4S_CONTAINER_IMAGE_SHA256="${AI4S_IMAGE_SHA256}"
mkdir -p "${AI4S_OUT_DIR}" logs
printf '[INFO] model SIF SHA256=%s\n' "${AI4S_IMAGE_SHA256}"
sha256sum "${AI4S_CHECKPOINT}"
printf '[BLOCKED] The audited model adapter is not installed; no inference was run.\n'
exit 2
