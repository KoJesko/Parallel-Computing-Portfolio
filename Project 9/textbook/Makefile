# CUDA versions of textbook programs (Lester, The Art of Parallel Programming).
# On the AWS g4dn VM (NVIDIA T4):  make        Other GPUs: make ARCH=sm_86 (etc.)
NVCC    ?= nvcc
GPU_CC  := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
# ARCH is detected from nvidia-smi; override with make ARCH=sm_XX
ARCH    ?= sm_$(if $(GPU_CC),$(GPU_CC),75)
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -I../common

PROGS = tb01_rank_sort tb02_bitonic_sort tb03_integration tb04_nbody tb05_monte_carlo tb06_spatial_filter

all: $(addprefix bin/,$(PROGS))

bin/%: %.cu ../common/cuda_utils.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@

bin:
	mkdir -p bin

clean:
	rm -rf bin results

.PHONY: all clean
