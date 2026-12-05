#!/usr/bin/env bash
#SBATCH --job-name=ai4s_neural_v35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/neural_v35_%j.out
# Audited official scGPT / SE-600M frozen embedding runner for SCNet Apptainer + Hygon DCU (--rocm).
set -euo pipefail
: "${AI4S_MODEL_IMAGE:?set a separately reviewed scgpt/se600m SIF path}"
: "${AI4S_DATA_DIR:?set real data root}"
[[ -f "${AI4S_MODEL_IMAGE}" ]] || { printf '[BLOCKED] missing model SIF: %s\n' "${AI4S_MODEL_IMAGE}"; exit 2; }
case "${AI4S_MODEL_NAME:-}" in scgpt|se600m) ;; *) printf '[BLOCKED] set AI4S_MODEL_NAME=scgpt or se600m\n'; exit 2 ;; esac
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
for path in \
  "${REPO_ROOT}/containers/model-locks/${AI4S_MODEL_NAME}.source.json" \
  "${REPO_ROOT}/containers/model-locks/${AI4S_MODEL_NAME}.lock" \
  "${AI4S_SPLIT_MANIFEST:-__missing__}" \
  "${AI4S_ARC_VCC_INPUT:-__missing__}" \
  "${AI4S_CHECKPOINT:-__missing__}"; do
  test -f "${path}" || { printf '[BLOCKED] missing real prerequisite: %s\n' "${path}"; exit 2; }
done

export AI4S_PROFILE="${AI4S_PROFILE:-slurm_hpc}"
export AI4S_SEED="${AI4S_SEED:-3501}"
export AI4S_CACHE_DIR="${AI4S_CACHE_DIR:-${SCRATCH:-${REPO_ROOT}/.cache_local}/ai4s_v35}"
export AI4S_OUT_DIR="${AI4S_OUT_DIR:-${AI4S_CACHE_DIR}/${AI4S_MODEL_NAME}_${SLURM_JOB_ID:-local}}"
export AI4S_IMAGE="${AI4S_MODEL_IMAGE}"
AI4S_IMAGE_SHA256=$(sha256sum "${AI4S_MODEL_IMAGE}" | cut -d' ' -f1)
export AI4S_IMAGE_SHA256 AI4S_CONTAINER_IMAGE AI4S_CONTAINER_IMAGE_SHA256
export AI4S_CONTAINER_IMAGE="${AI4S_MODEL_IMAGE}"
export AI4S_CONTAINER_IMAGE_SHA256="${AI4S_IMAGE_SHA256}"
export PYTHONUNBUFFERED=1

mkdir -p "${AI4S_OUT_DIR}" logs
printf '[INFO] model=%s SIF=%s SHA256=%s\n' "${AI4S_MODEL_NAME}" "${AI4S_MODEL_IMAGE}" "${AI4S_IMAGE_SHA256}"
sha256sum "${AI4S_CHECKPOINT}"

PYDEPS_ENV=""
BINDS="${REPO_ROOT}:${REPO_ROOT}:ro,${AI4S_CACHE_DIR}:${AI4S_CACHE_DIR}:rw,${AI4S_OUT_DIR}:${AI4S_OUT_DIR}:rw"
if [[ -n "${AI4S_EXTRA_PYDEPS:-}" ]]; then
  mkdir -p "${AI4S_EXTRA_PYDEPS}"
  BINDS="${BINDS},${AI4S_EXTRA_PYDEPS}:${AI4S_EXTRA_PYDEPS}:rw"
  PYDEPS_ENV="${AI4S_EXTRA_PYDEPS}:${PYDEPS_ENV}"
fi
if [[ -n "${AI4S_PYDEPS:-}" && -d "${AI4S_PYDEPS}" ]]; then
  BINDS="${BINDS},${AI4S_PYDEPS}:${AI4S_PYDEPS}:ro"
  PYDEPS_ENV="${PYDEPS_ENV}${AI4S_PYDEPS}:"
fi
if [[ -n "${AI4S_WHEEL_DIR:-}" && -d "${AI4S_WHEEL_DIR}" ]]; then
  BINDS="${BINDS},${AI4S_WHEEL_DIR}:${AI4S_WHEEL_DIR}:ro"
fi
if [[ -n "${AI4S_OFFICIAL_ROOT:-}" && -d "${AI4S_OFFICIAL_ROOT}" ]]; then
  BINDS="${BINDS},${AI4S_OFFICIAL_ROOT}:${AI4S_OFFICIAL_ROOT}:ro"
fi
if [[ -n "${AI4S_INPUTS_DIR:-}" && -d "${AI4S_INPUTS_DIR}" ]]; then
  BINDS="${BINDS},${AI4S_INPUTS_DIR}:${AI4S_INPUTS_DIR}:ro"
fi
H1_DIR=$(dirname "${AI4S_ARC_VCC_INPUT}")
BINDS="${BINDS},${H1_DIR}:${H1_DIR}:ro"

EXTRA_ENV_ARGS=()
if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then
  EXTRA_ENV_ARGS+=(--env "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES}")
fi
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  EXTRA_ENV_ARGS+=(--env "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}")
fi

apptainer exec --rocm --no-home --cleanenv \
  --env "AI4S_DATA_DIR=${AI4S_DATA_DIR}" \
  --env "AI4S_CACHE_DIR=${AI4S_CACHE_DIR}" \
  --env "AI4S_OUT_DIR=${AI4S_OUT_DIR}" \
  --env "AI4S_SEED=${AI4S_SEED}" \
  --env "AI4S_CONTAINER_IMAGE=${AI4S_CONTAINER_IMAGE}" \
  --env "AI4S_CONTAINER_IMAGE_SHA256=${AI4S_CONTAINER_IMAGE_SHA256}" \
  --env "AI4S_WHEEL_DIR=${AI4S_WHEEL_DIR:-}" \
  --env "AI4S_EXTRA_PYDEPS=${AI4S_EXTRA_PYDEPS:-}" \
  --env "SLURM_JOB_ID=${SLURM_JOB_ID:-local}" \
  --env "PYTHONUNBUFFERED=1" \
  --env "PYTHONPATH=${PYDEPS_ENV}${REPO_ROOT}" \
  "${EXTRA_ENV_ARGS[@]}" \
  --bind "${BINDS}" --pwd "${REPO_ROOT}" "${AI4S_MODEL_IMAGE}" \
  bash -c 'set -euo pipefail
export PATH="/usr/local/bin:/opt/mpi/bin:${PATH:-/usr/bin:/bin}"
[ -f /opt/dtk/env.sh ] && source /opt/dtk/env.sh || true
export LD_LIBRARY_PATH="/opt/dtk/lib:/opt/hyhal/lib:/opt/mpi/lib:/opt/hwloc/lib:/usr/local/lib:/usr/local/lib64:${LD_LIBRARY_PATH:-}"
if [ -n "${AI4S_WHEEL_DIR:-}" ] && [ -n "${AI4S_EXTRA_PYDEPS:-}" ] && [ ! -f "${AI4S_EXTRA_PYDEPS}/.wheels_ok" ]; then
  echo "[INFO] Installing offline cp310 wheels into ${AI4S_EXTRA_PYDEPS}..."
  python3 -m pip install --no-cache-dir --no-index --find-links "${AI4S_WHEEL_DIR}" --no-deps --target "${AI4S_EXTRA_PYDEPS}" \
    safetensors omegaconf antlr4-python3-runtime h5py anndata natsort array_api_compat exceptiongroup
  touch "${AI4S_EXTRA_PYDEPS}/.wheels_ok"
fi
python3 -c "import torch, safetensors, omegaconf, h5py, anndata; print(\"[INFO] torch:\", torch.__version__, \"cuda_avail:\", torch.cuda.is_available(), flush=True); assert torch.cuda.is_available()"
exec python3 -u -m projects.regulon_rank_cp.scripts.extract_wellsafe_v35_embeddings "$@"' _ \
    --model "${AI4S_MODEL_NAME}" \
    --official-root "${AI4S_OFFICIAL_ROOT:-${REPO_ROOT}/.cache_local/wellsafe_official}" \
    --inputs-dir "${AI4S_INPUTS_DIR:-${REPO_ROOT}/.cache_local/wellsafe_v35_inputs}" \
    --h1-h5ad "${AI4S_ARC_VCC_INPUT}" \
    --out-dir "${AI4S_OUT_DIR}" \
    --amp-dtype "${AI4S_AMP_DTYPE:-fp32}" \
    --batch-size "${AI4S_BATCH_SIZE:-32}" \
    --device "${AI4S_DEVICE:-cuda}"
