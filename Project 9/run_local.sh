#!/usr/bin/env bash
# run_local.sh - build for this machine's GPU and run every command the lab handout asks
# for (Labs 0-8 with all argument sweeps, Lab 9 in PyTorch), REPEAT times each.
#
#   results/raw/<name>.runK.txt   every individual run, untouched
#   results/<name>.txt            per-value median of the runs (see median_merge.py)
#
# Usage: ./run_local.sh                 ARCH auto-detected, REPEAT=3
#        REPEAT=1 ./run_local.sh lab05  only commands whose name starts with lab05
set -e
cd "$(dirname "$0")"
REPEAT=${REPEAT:-3}
ONLY=${1:-}
if [ -z "$ARCH" ]; then
    export ARCH=sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
fi
PY=${PY:-$HOME/ml-env/bin/python}
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
export TRITON_DEFAULT_FP_FUSION=1
echo "Building for $ARCH, $REPEAT run(s) per command"
make
mkdir -p results/raw
{ date; uname -r; nvidia-smi; nvcc --version; } > results/setup.txt

run() {  # run <name> <cmd...>
    local name=$1; shift
    [[ -n "$ONLY" && "$name" != "$ONLY"* ]] && return 0
    for k in $(seq 1 "$REPEAT"); do
        echo "===== [$name run $k/$REPEAT] $* ====="
        "$@" 2>&1 | grep -v -E "_POSIX_C_SOURCE|pyconfig.h|features.h|^\s+[0-9]+ \| #|\^~|^\s+from /|In file included|warn_once|^\s+\|" \
             > "results/raw/$name.run$k.txt"
        cat "results/raw/$name.run$k.txt"
    done
    python3 -I median_merge.py "results/$name.txt" "$* -- median of $REPEAT runs" results/raw/$name.run*.txt
}

run lab00 ./bin/lab00_device_query

run lab01 ./bin/lab01_vector_add
for t in 32 64 128 256 512 1024; do run lab01_bs$t ./bin/lab01_vector_add 26 $t; done
for k in 16 20 24 26 28;          do run lab01_n$k  ./bin/lab01_vector_add $k 256; done

run lab02_1024 ./bin/lab02_matmul
run lab02_2048 ./bin/lab02_matmul 2048
run lab02_4096 ./bin/lab02_matmul 4096

run lab03           ./bin/lab03_memory_access
run lab03_24_8192   ./bin/lab03_memory_access 24 8192

run lab04    ./bin/lab04_reduction
run lab04_26 ./bin/lab04_reduction 26

run lab05 ./bin/lab05_histogram

run lab06      ./bin/lab06_jacobi
run lab06_2048 ./bin/lab06_jacobi 2048 200 512 1e-3

run lab07      ./bin/lab07_streams
run lab07_w5   ./bin/lab07_streams 26 5
run lab07_w200 ./bin/lab07_streams 26 200

run lab08       ./bin/lab08_ml_dense_layer
run lab08_m256  ./bin/lab08_ml_dense_layer 256 4096 4096
run lab08_m8192 ./bin/lab08_ml_dense_layer 8192 4096 4096

run lab09a "$PY" ml/lab09_torch_custom_kernel.py
run lab09b "$PY" ml/lab09_torch_speed.py
echo "Outputs saved in results/ (medians) and results/raw/ (every run)"
