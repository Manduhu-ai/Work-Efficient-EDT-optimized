#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if ! command -v nvcc >/dev/null && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi
if ! command -v nvcc >/dev/null; then
    echo "nvcc is unavailable. Put the CUDA toolkit bin directory on PATH." >&2
    exit 1
fi
arch=${ARCH:-sm_86}
threads=${THREADS:-256}
repeats=${REPEATS:-100}
percent=${PERCENT:-1}
log=$(mktemp ./edt-results-XXXXXXXX.txt)
echo "Log file $PWD/${log#./}"
{
    nvcc --version
    echo "Building for $arch"
    nvcc -O3 -std=c++17 -lineinfo -arch="$arch" main.cu -o edt
    ./edt --check --threads "$threads"
    ./edt --sweep --threads "$threads" --percent "$percent" --warmup 10 --repeats "$repeats" --breakdown
} 2>&1 | tee "$log"
