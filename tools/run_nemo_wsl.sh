#!/usr/bin/env bash
# Run one Track M arm with tools/nemo_finetune.py inside WSL, in the environment tools/nemo_wsl_setup.sh built.
#
#   bash tools/run_nemo_wsl.sh <arm> [runner args...]                 # inside WSL
#   wsl -d Ubuntu-22.04 -- bash tools/run_nemo_wsl.sh r4              # from Windows, in the repo directory
#   bash tools/run_nemo_wsl.sh r4 --slice dev                          # decode a trained arm on the dev slice
#   bash tools/run_nemo_wsl.sh r4 --steps 50 --out-dir runs/nemo_smoke/r4   # smoke test, outside runs/ablation
#   NEMO_ROOT=runs/ablation_hi bash tools/run_nemo_wsl.sh r4           # the Hindi replication
#
# Overrides: NEMO_ROOT (the ablation's output root, default runs/ablation), NEMO_ENV, NEMO_CUDA_HOME, NEMO_PATH_MAP
# (default maps the D: drive to /mnt/d), NEMO_MODEL_DIR (keep trained models there, not in runs/; each is ~0.5 GB),
# and NEMO_CKPT. By default the checkpoint follows the job's language_id:
# ~/models/indicconformer_stt_<lang>_hybrid_rnnt_large.nemo.
# Machine-specific values can go in an untracked tools/nemo_local.env, which this script sources, for example
# NEMO_MODEL_DIR="/mnt/d/asr-models".
set -uo pipefail
ARM="${1:?usage: run_nemo_wsl.sh <arm> [runner args...]}"
shift
cd "$(dirname "$0")/.."
if [ -f tools/nemo_local.env ]; then . tools/nemo_local.env; fi
JOB="${NEMO_ROOT:-runs/ablation}/M/$ARM/job.json"
[ -f "$JOB" ] || { echo "no job file $JOB (run telugu-asr ablation nemo-plan with this config)" >&2; exit 2; }
LANG_ID="$(sed -n 's/.*"language_id": *"\([a-z]*\)".*/\1/p' "$JOB")"
CKPT="${NEMO_CKPT:-$HOME/models/indicconformer_stt_${LANG_ID:-te}_hybrid_rnnt_large.nemo}"
MODEL_ARGS=()
if [ -n "${NEMO_MODEL_DIR:-}" ]; then MODEL_ARGS=(--model-dir "$NEMO_MODEL_DIR"); fi
PATH_MAP="${NEMO_PATH_MAP:-}"
[ -n "$PATH_MAP" ] || PATH_MAP='D:\=/mnt/d/'
export TOKENIZERS_PARALLELISM=false
export CUDA_HOME="${NEMO_CUDA_HOME:-$HOME/cuda-home}"   # numba finds libnvvm/libdevice/libcudart here
export NUMBA_CUDA_USE_NVIDIA_BINDING=1   # numba 0.58's own driver binding segfaults on current drivers
exec "${NEMO_ENV:-$HOME/nemo-env}/bin/python" tools/nemo_finetune.py "$JOB" \
    --nemo "$CKPT" --path-map "$PATH_MAP" "${MODEL_ARGS[@]}" "$@"
