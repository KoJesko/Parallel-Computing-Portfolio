# Project 9 - CS610 GPU/CUDA labs, run locally on an RTX 5070 Ti instead of an AWS T4
#
#   make              build Labs 0-8 for this machine's GPU (ARCH detected; override ARCH=sm_XX)
#   make bench        run every command of the lab handout 3x, medians in results/ (~15 min)
#   make profile      Nsight Compute / Nsight Systems runs for Labs 2, 3 and 7 (uses sudo)
#   make textbook     the six CUDA textbook programs + Labs 2, 5, 6 at the C* sizes
#   make exercises    textbook Exercises 1, 2, 4, 6, 7, 8 (CUDA)
#   make cstar        the C* reference programs and Exercises 3, 5 (needs cstar.exe + Wine)
#   make plots        results/plot-*.png (needs matplotlib: PY=~/ml-env/bin/python)
#   make capture      render the result logs as PNG screen captures
#   make zip          build the submission zip
#   make clean
NVCC    ?= nvcc
GPU_CC  := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
ARCH    ?= sm_$(if $(GPU_CC),$(GPU_CC),75)
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Icommon
PY      ?= $(HOME)/ml-env/bin/python
export ARCH

LABS = lab00_device_query lab01_vector_add lab02_matmul lab03_memory_access \
       lab04_reduction lab05_histogram lab06_jacobi lab07_streams lab08_ml_dense_layer

# Labs that call cuBLAS
LIBS_lab02_matmul         = -lcublas
LIBS_lab08_ml_dense_layer = -lcublas

all: $(addprefix bin/,$(LABS))

bin/%: %.cu common/cuda_utils.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@ $(LIBS_$*)

bin:
	mkdir -p bin

bench: all
	PY=$(PY) ./run_local.sh

profile: all
	./profile_local.sh

textbook:
	./textbook/run_local_textbook.sh

exercises:
	./textbook/exercises/run_exercises.sh

cstar:
	./textbook/cstar_exercises/run_cstar_exercises.sh

plots:
	$(PY) make_plots.py

capture:
	./capture.sh

zip:
	./makezip.sh

clean:
	rm -rf bin textbook/bin textbook/exercises/bin textbook/cstar_exercises/work/LISTFILE.TXT

.PHONY: all bench profile textbook exercises cstar plots capture zip clean
