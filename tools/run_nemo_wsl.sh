#!/usr/bin/env bash
# Run one Track M arm with tools/nemo_finetune.py inside WSL, in the environment tools/nemo_wsl_setup.sh built.
#
#   bash tools/run_nemo_wsl.sh <arm> [runner args...]                 # inside WSL
#   wsl -d Ubuntu-22.04 -- bash tools/run_nemo_wsl.sh r4              # from Windows, in the repo directory
#   bash tools/run_nemo_wsl.sh r4 --slice dev                          # decode a trained arm on the dev slice
#   bash tools/run_nemo_wsl.sh r4 --steps 50 --out-dir runs/nemo_smoke/r4   # smoke test, outside runs/ablation
#
# Overrides: NEMO_ENV, NEMO_CUDA_HOME, NEMO_CKPT, NEMO_PATH_MAP (default maps the D: drive to /mnt/d), and
# NEMO_MODEL_DIR (keep trained models there, not in runs/; each is ~0.5 GB). Machine-specific values can go in an
# untracked tools/nemo_local.env, which this script sources, e.g.:  NEMO_MODEL_DIR="/mnt/d/asr-models"
set -uo pipefail
ARM="${1:?usage: run_nemo_wsl.sh <arm> [runner args...]}"
shift
cd "$(dirname "$0")/.."
if [ -f tools/nemo_local.env ]; then . tools/nemo_local.env; fi
MODEL_ARGS=()
if [ -n "${NEMO_MODEL_DIR:-}" ]; then MODEL_ARGS=(--model-dir "$NEMO_MODEL_DIR"); fi
PATH_MAP="${NEMO_PATH_MAP:-}"
[ -n "$PATH_MAP" ] || PATH_MAP='D:\=/mnt/d/'
export TOKENIZERS_PARALLELISM=false
export CUDA_HOME="${NEMO_CUDA_HOME:-$HOME/cuda-home}"   # numba finds libnvvm/libdevice/libcudart here
export NUMBA_CUDA_USE_NVIDIA_BINDING=1   # numba 0.58's own driver binding segfaults on current drivers
exec "${NEMO_ENV:-$HOME/nemo-env}/bin/python" tools/nemo_finetune.py "runs/ablation/M/$ARM/job.json" \
    --nemo "${NEMO_CKPT:-$HOME/models/indicconformer_stt_te_hybrid_rnnt_large.nemo}" \
    --path-map "$PATH_MAP" "${MODEL_ARGS[@]}" "$@"
