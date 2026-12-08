#!/usr/bin/env bash
# profile_local.sh - the profiler runs the handout asks for, on the local GPU.
#   Lab 2 Q2/Q4: Nsight Compute SpeedOfLight + MemoryWorkloadAnalysis for every mm_ kernel,
#                and register counts from ptxas (-Xptxas -v)
#   Lab 3 Q4   : shared-memory bank conflicts, transpose_shared without and with padding
#   Lab 7 Q3   : Nsight Systems timeline of the streams pipeline (+ CSV of every copy/kernel)
# The driver restricts GPU performance counters to root (RmProfilingAdminOnly=1, the same
# as on AWS), so ncu runs under sudo and the report files are handed back to the user.
set -e
cd "$(dirname "$0")"
mkdir -p results
NCU=$(command -v ncu); NSYS=$(command -v nsys)
ARCH=${ARCH:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}

echo "== Lab 2: ncu SpeedOfLight + MemoryWorkloadAnalysis (N = 1024)"
sudo "$NCU" --section SpeedOfLight --section MemoryWorkloadAnalysis \
     --kernel-id ::regex:mm_:1 ./bin/lab02_matmul 1024 > results/lab02_ncu.txt 2>&1
echo "== Lab 2: per-kernel DRAM / L2 / L1 traffic summary"
sudo "$NCU" --kernel-id ::regex:mm_:1 --csv --metrics \
dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active \
     ./bin/lab02_matmul 1024 > results/lab02_ncu_metrics.csv 2>&1

echo "== Lab 2: registers per thread (ptxas -v)"
nvcc -O3 -std=c++17 -arch="$ARCH" -Icommon -Xptxas -v lab02_matmul.cu -o /dev/null -lcublas 2>&1 \
     | grep -E "Compiling entry|registers" | sed 's/ptxas info    : //' > results/lab02_ptxas.txt

echo "== Lab 3: shared-memory bank conflicts in the transpose"
sudo "$NCU" --metrics \
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,gpu__time_duration.sum \
     -k regex:transpose_shared --launch-skip 20 -c 2 ./bin/lab03_memory_access 20 2048 > results/lab03_ncu.txt 2>&1

echo "== Lab 7: nsys timeline"
mkdir -p "$HOME/nsys-tmp"
rm -f results/lab07.nsys-rep results/lab07.sqlite
NSYS_TMPDIR=$HOME/nsys-tmp "$NSYS" profile --stats=true --force-overwrite=true -o results/lab07 \
     ./bin/lab07_streams > results/lab07_nsys.txt 2>&1
"$NSYS" export --type sqlite --force-overwrite=true -o results/lab07.sqlite results/lab07.nsys-rep > /dev/null

sudo chown -R "$(id -u):$(id -g)" results
echo "Profiler outputs in results/: lab02_ncu.txt lab02_ncu_metrics.csv lab02_ptxas.txt lab03_ncu.txt lab07_nsys.txt lab07.nsys-rep"
