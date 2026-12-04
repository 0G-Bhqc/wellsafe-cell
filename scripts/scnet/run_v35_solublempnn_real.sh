#!/usr/bin/env bash
#SBATCH --job-name=ai4s_solublempnn_v35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --output=logs/solublempnn_v35_%j.out
# Audited real SolubleMPNN LoRA+DPO runner for SCNet Apptainer + Hygon DCU (--rocm).
set -euo pipefail
: "${AI4S_SOLUBLEMPNN_IMAGE:?set reviewed SolubleMPNN SIF path}"
: "${AI4S_DATA_DIR:?set real public table directory}"
: "${AI4S_BASE_CKPT:?set official base checkpoint path}"
: "${AI4S_BACKBONE_DIR:?set real PDB backbone directory}"
: "${AI4S_LIGANDMPNN_REPO:?set audited dauparas/LigandMPNN directory}"
: "${AI4S_OVERATH_CSV:?set Overath final_dataset.csv path}"

[[ -f "${AI4S_SOLUBLEMPNN_IMAGE}" ]] || { printf '[BLOCKED] missing SolubleMPNN SIF: %s\n' "${AI4S_SOLUBLEMPNN_IMAGE}"; exit 2; }
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
for file in "${REPO_ROOT}/containers/model-locks/solublempnn.source.json" "${REPO_ROOT}/containers/model-locks/solublempnn.lock" "${AI4S_BASE_CKPT}" "${AI4S_OVERATH_CSV}"; do
  test -f "${file}" || { printf '[BLOCKED] missing %s\n' "${file}"; exit 2; }
done
test -d "${AI4S_BACKBONE_DIR}" || { printf '[BLOCKED] missing backbone directory: %s\n' "${AI4S_BACKBONE_DIR}"; exit 2; }
test -f "${AI4S_LIGANDMPNN_REPO}/model_utils.py" || { printf '[BLOCKED] missing LigandMPNN repo: %s\n' "${AI4S_LIGANDMPNN_REPO}"; exit 2; }

export AI4S_PROFILE="${AI4S_PROFILE:-slurm_hpc}"
export AI4S_SEED="${AI4S_SEED:-42}"
export AI4S_CACHE_DIR="${AI4S_CACHE_DIR:-${REPO_ROOT}/.cache_local/ai4s_v35}"
export AI4S_OUT_DIR="${AI4S_OUT_DIR:-${AI4S_CACHE_DIR}/solublempnn_${SLURM_JOB_ID:-local}}"
export AI4S_IMAGE="${AI4S_SOLUBLEMPNN_IMAGE}"
AI4S_IMAGE_SHA256=$(sha256sum "${AI4S_SOLUBLEMPNN_IMAGE}" | cut -d' ' -f1)
export AI4S_IMAGE_SHA256
export AI4S_CONTAINER_IMAGE="${AI4S_SOLUBLEMPNN_IMAGE}"
export AI4S_CONTAINER_IMAGE_SHA256="${AI4S_IMAGE_SHA256}"
export PYTHONUNBUFFERED=1

mkdir -p "${AI4S_OUT_DIR}" logs
printf '[INFO] SIF=%s SHA256=%s\n' "${AI4S_SOLUBLEMPNN_IMAGE}" "${AI4S_IMAGE_SHA256}"
sha256sum "${AI4S_BASE_CKPT}"

PYDEPS_ENV=""
BINDS="${REPO_ROOT}:${REPO_ROOT}:ro,${AI4S_CACHE_DIR}:${AI4S_CACHE_DIR}:rw,${AI4S_OUT_DIR}:${AI4S_OUT_DIR}:rw"
if [[ -n "${AI4S_PYDEPS:-}" && -d "${AI4S_PYDEPS}" ]]; then
  BINDS="${BINDS},${AI4S_PYDEPS}:${AI4S_PYDEPS}:ro"
  PYDEPS_ENV="${AI4S_PYDEPS}:"
fi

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
  --env "SLURM_JOB_ID=${SLURM_JOB_ID:-local}" \
  --env "PYTHONUNBUFFERED=1" \
  --env "PYTHONPATH=${PYDEPS_ENV}${REPO_ROOT}" \
  "${EXTRA_ENV_ARGS[@]}" \
  --bind "${BINDS}" --pwd "${REPO_ROOT}" "${AI4S_SOLUBLEMPNN_IMAGE}" \
  bash -c 'set -euo pipefail
export PATH="/usr/local/bin:/opt/mpi/bin:${PATH:-/usr/bin:/bin}"
[ -f /opt/dtk/env.sh ] && source /opt/dtk/env.sh || true
export LD_LIBRARY_PATH="/opt/dtk/lib:/opt/hyhal/lib:/opt/mpi/lib:/opt/hwloc/lib:/usr/local/lib:/usr/local/lib64:${LD_LIBRARY_PATH:-}"
python3 -c "import torch; print(\"[INFO] torch:\", torch.__version__, \"cuda_avail:\", torch.cuda.is_available(), flush=True); assert torch.cuda.is_available()"
exec python3 -u -m projects.topo_expr_rc.scripts.run_gate1b_real_solublempnn_v35 "$@"' _ \
    --mode train_eval \
    --ligandmpnn-repo "${AI4S_LIGANDMPNN_REPO}" \
    --base-checkpoint "${AI4S_BASE_CKPT}" \
    --backbone-dir "${AI4S_BACKBONE_DIR}" \
    --overath-csv "${AI4S_OVERATH_CSV}" \
    --device "${AI4S_DEVICE:-cuda}" \
    --seed "${AI4S_SEED}" \
    --rank "${AI4S_LORA_RANK:-8}" \
    --alpha "${AI4S_LORA_ALPHA:-16.0}" \
    --beta-dpo "${AI4S_BETA_DPO:-0.25}" \
    --lr "${AI4S_LR:-5e-4}" \
    --steps-per-fold "${AI4S_STEPS_PER_FOLD:-400}" \
    --kl-reg "${AI4S_KL_REG:-1e-2}" \
    --max-hours "${AI4S_MAX_HOURS:-4.2}" \
    --out-dir "${AI4S_OUT_DIR}" \
    --out "${AI4S_OUT_DIR}/gate1b_metrics.json"
