#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"

command -v nvcc >/dev/null 2>&1 || {
  echo "nvcc not found; install CUDA toolkit or add it to PATH" >&2
  exit 1
}
"$PYTHON" -c 'import pybind11' >/dev/null 2>&1 || {
  echo "pybind11 not found for $PYTHON; install it or set PYTHON=/path/to/python" >&2
  exit 1
}

PYBIND_INC="$("$PYTHON" -c 'import pybind11; print(pybind11.get_include())')"
PY_INC="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
EXT_SUFFIX="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"

STORAGE="$ROOT/mytorch/storage"
CUDA="$ROOT/mytorch/ops/cuda"
KERNELS="$CUDA/kernels"

mkdir -p "$STORAGE"

# ---------------------------------------------------------------------------
# 1) runtime .so → storage/：持有 stream / pool / sync_count 全局状态，
#    导出 C ABI `mt_current_stream()`。自包含 fill kernel，不依赖 kernels .so。
# ---------------------------------------------------------------------------
nvcc -O2 -std=c++17 --shared -Xcompiler -fPIC \
  -I"$PYBIND_INC" -I"$PY_INC" -I"$CUDA" \
  -Xlinker -soname -Xlinker "_cuda_runtime${EXT_SUFFIX}" \
  -o "$STORAGE/_cuda_runtime${EXT_SUFFIX}" \
  "$STORAGE/bindings_runtime.cu"

# ---------------------------------------------------------------------------
# 2) kernels .so → ops/cuda/：所有 launch_* 包装；链接 runtime .so，
#    通过 mt_current_stream() 拿到同一个 stream。rpath 用 $ORIGIN 指回 storage/。
# ---------------------------------------------------------------------------
nvcc -O2 -std=c++17 --shared -Xcompiler -fPIC \
  -I"$PYBIND_INC" -I"$PY_INC" -I"$CUDA" \
  -Xlinker -rpath -Xlinker '$ORIGIN/../../storage' \
  -o "$CUDA/_cuda_kernels${EXT_SUFFIX}" \
  "$KERNELS/elementwise.cu" \
  "$KERNELS/reduce.cu" \
  "$KERNELS/layernorm.cu" \
  "$KERNELS/softmax.cu" \
  "$KERNELS/dropout.cu" \
  "$KERNELS/gather.cu" \
  "$KERNELS/loss.cu" \
  "$KERNELS/optim.cu" \
  "$KERNELS/blas.cu" \
  -L/usr/lib/x86_64-linux-gnu -lcublas \
  "$STORAGE/_cuda_runtime${EXT_SUFFIX}" \
  "$CUDA/bindings_kernels.cpp"

echo "built: $STORAGE/_cuda_runtime${EXT_SUFFIX}"
echo "built: $CUDA/_cuda_kernels${EXT_SUFFIX}"
