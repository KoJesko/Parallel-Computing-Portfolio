#!/usr/bin/env bash
# Build and run the CUDA versions of the textbook programs, plus the small-size runs of
# Labs 2, 5 and 6 that match the C* programs. Outputs go to results/<program>.txt
set -e
cd "$(dirname "$0")"
make
mkdir -p results
for p in tb01_rank_sort tb02_bitonic_sort tb03_integration tb04_nbody tb05_monte_carlo tb06_spatial_filter; do
    echo "===== $p ====="
    ./bin/$p | tee results/$p.txt
done
# Matrix multiply, histogram and Jacobi at the C* sizes (the labs' own programs)
make -C .. bin/lab02_matmul bin/lab05_histogram bin/lab06_jacobi
for n in 16 30 1024; do
    echo "===== lab02_matmul $n =====";  ../bin/lab02_matmul $n | tee results/lab02_matmul_$n.txt
done
echo "===== lab05_histogram 2^12 =====";   ../bin/lab05_histogram 12 | tee results/lab05_histogram_12.txt
echo "===== lab06_jacobi 32 x 10 sweeps ====="; ../bin/lab06_jacobi 32 10 32 | tee results/lab06_jacobi_32.txt
echo "Outputs saved in results/"
