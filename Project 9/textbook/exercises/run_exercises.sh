#!/usr/bin/env bash
# run_exercises.sh - build and run the CUDA textbook exercises, REPEAT times each, medians
# merged as in ../../run_local.sh. Exercises 3 and 5 are C* simulator runs: see ../cstar_exercises/.
set -e
cd "$(dirname "$0")"
REPEAT=${REPEAT:-3}
ONLY=${1:-}
[ -z "$ARCH" ] && export ARCH=sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
make
mkdir -p results/raw
run() {
    local name=$1; shift
    [[ -n "$ONLY" && "$name" != "$ONLY"* ]] && return 0
    for k in $(seq 1 "$REPEAT"); do
        echo "===== [$name run $k/$REPEAT] $* ====="
        "$@" > "results/raw/$name.run$k.txt" 2>&1
        cat "results/raw/$name.run$k.txt"
    done
    python3 -I ../../median_merge.py "results/$name.txt" "$* -- median of $REPEAT runs" results/raw/$name.run*.txt
}
run ex1_rank_sort_grouped      ./bin/ex1_rank_sort_grouped
run ex2_bitonic_sizes          ./bin/ex2_bitonic_sizes
run ex4_nbody_cpu_fairness     ./bin/ex4_nbody_cpu_fairness
run ex6_monte_carlo_seed_rank  ./bin/ex6_monte_carlo_seed_rank
run ex7_filter_pipeline        ./bin/ex7_filter_pipeline
run ex8_sieve                  ./bin/ex8_sieve
