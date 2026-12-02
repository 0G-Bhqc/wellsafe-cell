#!/usr/bin/env bash
#SBATCH --job-name=ai4s_solublempnn_v35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/solublempnn_v35_%j.out
# GPU partition/GRES are supplied by the target site's sbatch policy.
# Submit only after building and reviewing containers/solublempnn.def.
set -euo pipefail
: "${AI4S_SOLUBLEMPNN_IMAGE:?set reviewed SolubleMPNN SIF path}"
: "${AI4S_DATA_DIR:?set real public table directory}"
: "${AI4S_BASE_CKPT:?set official base checkpoint path}"
: "${AI4S_BACKBONE_DIR:?set real PDB backbone directory}"
: "${AI4S_ALIGNED_CKPT:?set actually trained aligned checkpoint path}"
: "${AI4S_FOLD_MANIFEST:?set fold-disjoint training/test pair manifest}"
[[ -f "${AI4S_SOLUBLEMPNN_IMAGE}" ]] || { printf '[BLOCKED] missing SolubleMPNN SIF: %s\n' "${AI4S_SOLUBLEMPNN_IMAGE}"; exit 2; }
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
for file in "containers/model-locks/solublempnn.source.json" "containers/model-locks/solublempnn.lock" "${AI4S_BASE_CKPT}" "${AI4S_ALIGNED_CKPT}" "${AI4S_FOLD_MANIFEST}"; do
  test -f "${file}" || { printf '[BLOCKED] missing %s\n' "${file}"; exit 2; }
done
test -d "${AI4S_BACKBONE_DIR}" || { printf '[BLOCKED] missing backbone directory: %s\n' "${AI4S_BACKBONE_DIR}"; exit 2; }
export AI4S_CACHE_DIR="${AI4S_CACHE_DIR:-${SCRATCH:-${REPO_ROOT}/.cache_local}/ai4s_v35}"
export AI4S_OUT_DIR="${AI4S_CACHE_DIR}/solublempnn_${SLURM_JOB_ID:-local}"
export AI4S_IMAGE="${AI4S_SOLUBLEMPNN_IMAGE}"
AI4S_IMAGE_SHA256=$(sha256sum "${AI4S_SOLUBLEMPNN_IMAGE}" | cut -d' ' -f1)
export AI4S_IMAGE_SHA256 AI4S_CONTAINER_IMAGE AI4S_CONTAINER_IMAGE_SHA256
AI4S_CONTAINER_IMAGE="${AI4S_SOLUBLEMPNN_IMAGE}"
AI4S_CONTAINER_IMAGE_SHA256="${AI4S_IMAGE_SHA256}"
mkdir -p "${AI4S_OUT_DIR}" logs
printf '[INFO] SIF SHA256=%s\n' "${AI4S_IMAGE_SHA256}"
sha256sum "${AI4S_BASE_CKPT}" "${AI4S_ALIGNED_CKPT}"
# This container command must be provided by the audited official-model adapter.
# It is deliberately absent until the source review and golden test are complete.
printf '[BLOCKED] The audited model adapter is not installed; no inference was run.\n'
exit 2
