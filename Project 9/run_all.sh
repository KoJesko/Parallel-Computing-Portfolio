#!/usr/bin/env bash
# Build and run every lab, saving each program's output in results/<lab>.txt
set -e
cd "$(dirname "$0")"
make
mkdir -p results
for lab in lab00_device_query lab01_vector_add lab02_matmul lab03_memory_access \
           lab04_reduction lab05_histogram lab06_jacobi lab07_streams lab08_ml_dense_layer; do
    echo "===== $lab ====="
    ./bin/$lab | tee results/$lab.txt
done
echo "Outputs saved in results/"
