#!/bin/bash
# Build and run GEMM optimization benchmark
set -e

cd "$(dirname "$0")/.."

echo "=== Fetching CUTLASS (if missing) ==="
if [ ! -f third_party/cutlass/include/cutlass/cutlass.h ]; then
    mkdir -p third_party
    git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass || \
        echo "WARNING: CUTLASS clone failed -- V21 (CUTLASS) will be skipped."
else
    echo "CUTLASS already present, skipping."
fi

echo ""
echo "=== Building GEMM Benchmark ==="
mkdir -p build
cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=121
make -j$(nproc)
cd ..

echo ""
echo "=== Running GEMM Benchmark (4096x4096x4096) ==="
./build/gemm_benchmark 4096 4096 4096 2 5
