# Textbook exercises (CS610_Textbook_Programs_on_CUDA.pdf, section 15). Build: make ARCH=sm_XX
NVCC    ?= nvcc
GPU_CC  := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
# ARCH is detected from nvidia-smi; override with make ARCH=sm_XX
ARCH    ?= sm_$(if $(GPU_CC),$(GPU_CC),75)
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -I../../common

PROGS = ex1_rank_sort_grouped ex2_bitonic_sizes ex4_nbody_cpu_fairness ex6_monte_carlo_seed_rank \
        ex7_filter_pipeline ex8_sieve

all: $(addprefix bin/,$(PROGS))

# Exercise 4 compares against an optimized, multithreaded CPU loop
bin/ex4_nbody_cpu_fairness: ex4_nbody_cpu_fairness.cu ../../common/cuda_utils.h | bin
	$(NVCC) $(NVFLAGS) -Xcompiler "-O3 -march=native -fopenmp" $< -o $@ -lgomp

bin/%: %.cu ../../common/cuda_utils.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@

bin:
	mkdir -p bin

clean:
	rm -rf bin results

.PHONY: all clean
