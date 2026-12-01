#!/usr/bin/env bash
# One-time setup of Track M's NeMo environment inside WSL2 / Linux. Run as your normal user:
#
#   bash tools/nemo_wsl_setup.sh
#
# Prerequisite, once, as root (from Windows: `wsl -d Ubuntu-22.04 -u root -- bash -c '...'`):
#   apt-get update && apt-get install -y build-essential python3-venv python3-dev python3-pip libsndfile1 ffmpeg sox libsox-dev
#
# Installs AI4Bharat's NeMo fork (branch nemo-v2, which is NeMo 1.23) with only its ASR extra into ~/nemo-env.
# The fork's own reinstall.sh installs every extra with torch/numpy/lightning unpinned, which pulls current packages
# against 2024 code; the pins below are the fork's era. Each one fixed a real failure:
#   pyarrow<18     datasets<2.20 uses pa.PyExtensionType, which later pyarrow removed (import of nemo.collections.asr fails)
#   numba==0.58.1  NeMo 1.23's RNNT loss kernels fail to compile on numba 0.6x ("Signature mismatch")
#   cuda-python    numba 0.58-0.60's own ctypes driver binding segfaults creating a context on driver 610.60;
#                  NVIDIA's binding works, selected with NUMBA_CUDA_USE_NVIDIA_BINDING=1 (run_nemo_wsl.sh sets it)
# Then it builds ~/cuda-home, the CUDA_HOME numba needs to compile those kernels, out of NVIDIA's pip wheels
# (no CUDA toolkit install).
set -euo pipefail
ENV="${NEMO_ENV:-$HOME/nemo-env}"
SRC="${NEMO_SRC:-$HOME/NeMo}"
REF="${NEMO_REF:-8dce88cf8}"   # nemo-v2 tip on 2026-12-01, the commit Track M ran on
CH="${NEMO_CUDA_HOME:-$HOME/cuda-home}"
CONS="$(mktemp)"
trap 'rm -f "$CONS"' EXIT
cat > "$CONS" <<'EOF'
torch==2.3.1
torchaudio==2.3.1
numpy<2
pytorch-lightning>=2.2.1,<2.3
transformers>=4.36,<4.41
lhotse>=1.20,<1.25
huggingface_hub==0.23.2
datasets<2.20
pyarrow<18
numba==0.58.1
cuda-python==12.1.0
setuptools>=65.5.1,<70
nvidia-cuda-nvcc-cu12==12.1.105
EOF

echo "== fork $REF -> $SRC"
[ -d "$SRC/.git" ] || git clone -q https://github.com/AI4Bharat/NeMo.git "$SRC"
git -C "$SRC" fetch -q origin nemo-v2
git -C "$SRC" checkout -q "$REF"

echo "== venv $ENV"
[ -d "$ENV" ] || python3 -m venv "$ENV"
PIP="$ENV/bin/pip"
"$PIP" install -q -U pip wheel "setuptools>=65.5.1,<70"
"$PIP" install -q torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
"$PIP" install -q -c "$CONS" Cython packaging "pyarrow<18" "numba==0.58.1" "cuda-python==12.1.0" \
    "nvidia-cuda-nvcc-cu12==12.1.105"
"$PIP" install -q -c "$CONS" -e "$SRC[asr]"

echo "== CUDA_HOME for numba: $CH"
# numba reads libnvvm + libdevice from CUDA_HOME/nvvm and the CUDA version from CUDA_HOME/lib64/libcudart.
# It only matches versioned names (libnvvm.so.<ver>); the toolkit ships libnvvm.so.4 -> libnvvm.so, the wheel does not.
SP="$("$ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[ -e "$SP/nvidia/cuda_nvcc/nvvm/lib64/libnvvm.so.4" ] || ln -s libnvvm.so "$SP/nvidia/cuda_nvcc/nvvm/lib64/libnvvm.so.4"
mkdir -p "$CH/lib64"
ln -sfn "$SP/nvidia/cuda_nvcc/nvvm" "$CH/nvvm"
ln -sf "$SP/nvidia/cuda_runtime/lib/libcudart.so.12" "$CH/lib64/libcudart.so.12"

echo "== verify"
CUDA_HOME="$CH" NUMBA_CUDA_USE_NVIDIA_BINDING=1 "$ENV/bin/python" - <<'EOF'
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
from numba import cuda

import nemo
import nemo.collections.asr  # noqa: F401

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("nemo", nemo.__version__)


@cuda.jit
def add1(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] += 1


x = cuda.to_device(np.zeros(32, dtype=np.float32))
add1[1, 32](x)
assert x.copy_to_host().tolist() == [1.0] * 32, "numba CUDA kernel failed"
print("numba CUDA kernels: ok")

# The kernels training actually needs: NeMo's numba RNNT loss, forward and backward.
from nemo.collections.asr.losses.rnnt import RNNTLoss

B, T, U, V = 2, 20, 5, 16
loss = RNNTLoss(num_classes=V, reduction="mean_batch", loss_name="warprnnt_numba")
acts = torch.randn(B, T, U + 1, V + 1, device="cuda", requires_grad=True)
val = loss(
    log_probs=acts,
    targets=torch.randint(0, V, (B, U), device="cuda"),
    input_lengths=torch.full((B,), T, device="cuda", dtype=torch.long),
    target_lengths=torch.full((B,), U, device="cuda", dtype=torch.long),
)
val.backward()
assert torch.isfinite(val) and float(acts.grad.abs().sum()) > 0, "RNNT loss failed"
print("NeMo RNNT loss (numba): ok")
EOF
"$PIP" check
echo "== done. Copy the checkpoint to ~/models/ and run: bash tools/run_nemo_wsl.sh zs"
