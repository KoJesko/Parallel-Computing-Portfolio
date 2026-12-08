#!/usr/bin/env bash
# run_local_textbook.sh - local version of run_textbook.sh: the six CUDA textbook programs
# plus Labs 2, 5 and 6 at the C* sizes, REPEAT times each, medians merged as in ../run_local.sh.
set -e
cd "$(dirname "$0")"
REPEAT=${REPEAT:-3}
ONLY=${1:-}
if [ -z "$ARCH" ]; then
    export ARCH=sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
fi
make
make -C .. bin/lab02_matmul bin/lab05_histogram bin/lab06_jacobi
mkdir -p results/raw

run() {  # run <name> <cmd...>
    local name=$1; shift
    [[ -n "$ONLY" && "$name" != "$ONLY"* ]] && return 0
    for k in $(seq 1 "$REPEAT"); do
        echo "===== [$name run $k/$REPEAT] $* ====="
        "$@" > "results/raw/$name.run$k.txt" 2>&1
        cat "results/raw/$name.run$k.txt"
    done
    python3 -I ../median_merge.py "results/$name.txt" "$* -- median of $REPEAT runs" results/raw/$name.run*.txt
}

for p in tb01_rank_sort tb02_bitonic_sort tb03_integration tb04_nbody tb05_monte_carlo tb06_spatial_filter; do
    run $p ./bin/$p
done
for n in 16 30 1024; do run lab02_matmul_$n ../bin/lab02_matmul $n; done
run lab05_histogram_12 ../bin/lab05_histogram 12
run lab06_jacobi_32    ../bin/lab06_jacobi 32 10 32
echo "Outputs saved in textbook/results/"
