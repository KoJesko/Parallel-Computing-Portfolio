# Project 9: GPU Computing with CUDA, Run Locally

The CS610 GPU/CUDA labs (Labs 0–9), the course's textbook programs translated to CUDA, and textbook Exercises 1–8. The handout is written for an AWS g4dn.xlarge (Tesla T4). **Everything here was run locally instead**, on an RTX 5070 Ti desktop. The C\* parts run on Lester's simulator under Wine.

Every command in the handout was run **3 times** (the Lab 1 sweeps 5 times). The tables are per-value **medians**, and every individual run is kept in `results/raw/`. All results passed their correctness checks (`ok`, `PASSED`, `yes`, or a relative error at FP32 rounding level).

---

## 1. Contents

| Path | What it is |
|---|---|
| `lab00_device_query.cu` … `lab08_ml_dense_layer.cu`, `ml/` | The lab programs. Three of them carry the handout's extensions: **Lab 5 Q5** (`ext:` histogram kernels), **Lab 6 Q6** (red-black Gauss-Seidel / SOR, Part 3), **Lab 9a Q3** (fused bias + GELU). Lab 1 times 200 launches instead of 10, to average out desktop noise. |
| `common/cuda_utils.h` | Error-checking macros and timers shared by every program. |
| `run_local.sh` | Local replacement for `run_all.sh`. It detects `ARCH` from `nvidia-smi`, runs every command of the handout `REPEAT` times, and merges the runs with `median_merge.py`. |
| `median_merge.py` | Builds a per-number median of several runs of the same program, keeping the output format. |
| `profile_local.sh` | Nsight Compute (Lab 2 Q2/Q4, Lab 3 Q4) and Nsight Systems (Lab 7 Q3) runs. ncu needs `sudo` because the driver restricts GPU counters to root, the same as on AWS. |
| `make_plots.py` | Draws the plots the handout asks for (`results/plot-*.png`). |
| `textbook/tb01…tb06*.cu` | The six CUDA textbook programs. `run_local_textbook.sh` runs them, plus Labs 2, 5 and 6 at the C\* sizes. |
| `textbook/exercises/` | CUDA code for **Exercises 1, 2, 4, 6, 7, 8** (`run_exercises.sh`). |
| `textbook/cstar/`, `textbook/cstar_exercises/` | The textbook's C\* programs. `run_cstar_exercises.sh` runs all seven on the simulator, then **Exercises 3 and 5**, and fits the ring-model formula (`fit_ring_model.py`). |
| `results/`, `textbook/*/results/` | Median outputs (`*.txt`), raw runs (`raw/`), profiler reports, plots, and PNG screen captures (`results/captures/`). |
| `Makefile`, `capture.sh`, `makezip.sh` | `make`, `make bench`, `make profile`, `make textbook`, `make exercises`, `make cstar`, `make plots`, `make capture`, `make zip`. |
| `run_all.sh`, `textbook/run_textbook.sh` | The course's original AWS scripts, unchanged. |

```sh
make && make bench        # Labs 0-9 (~15 min); Lab 9 needs PyTorch in ~/ml-env (PY=... to change)
make profile              # ncu / nsys (asks for sudo)
make textbook exercises   # textbook programs and CUDA exercises
make cstar                # C* simulator runs: put cstar.exe in ../parallel/ (or set CSTAR=...)
make plots capture zip
```

---

## 2. Setup (Report item 1)

| | Handout (AWS g4dn.xlarge) | **This project (local)** |
|---|---|---|
| GPU | Tesla T4, Turing, sm_75 | **RTX 5070 Ti, Blackwell, sm_120** |
| SMs / resident threads | 40 / 40,960 | **70 / 107,520** |
| Peak FP32 | 8.1 TFLOP/s | **44.5 TFLOP/s** |
| DRAM bandwidth | 320 GB/s (GDDR6) | **896 GB/s** (GDDR7, 256-bit) |
| Machine balance | 25 flops/byte | **49.6 flops/byte** |
| L2 cache | 4 MB | **48 MB** |
| Host link | PCIe 3.0 x16 | **PCIe 5.0 x16** (57.6 GB/s pinned, measured) |
| CPU | 2 vCPUs (Xeon) | **Ryzen 7 9700X, 8 cores / 16 threads** |
| Software | CUDA 13.5, PyTorch 2.15 | **CUDA 13.5.1 (V13.5.79)**, driver 620.85.02, PyTorch 2.15.0+cu132, CachyOS (kernel 7.3.8) |

Changed arguments: none. Every handout command was run as written, with `ARCH=sm_120` (detected automatically). The only code changes are the three extensions, Lab 1's 200 timed repetitions, and a bit-exact `__fmul_rn` in the new red-black kernel. `results/setup.txt` has the full `nvidia-smi` / `nvcc --version` output.

**Two hardware facts explain most of the differences from the handout's "what to look for" notes.**
- The 48 MB L2 holds the whole working set of many lab problems. Lab 1 at n = 2²⁰, Lab 2 at N = 1024, Lab 6 and the 2048² transpose all run from L2, not DRAM, so they beat the DRAM roofline.
- The GPU is 5.5× faster than a T4 but the CPU is not, so GPU-vs-CPU speedups are larger here. PCIe 5.0 makes copies about 4× faster than on AWS, but they still dominate when the data starts on the host.

---

## 3. Lab 0: Meet your GPU ([capture](results/captures/capture-00-lab0.png))

1. **Resident threads:** 70 SMs × 1,536 = **107,520 threads** at once, which is 105× the 1,024 processors the C\* simulator can model.
2. **Peak numbers:** 44,477 GFLOP/s FP32, 896 GB/s, machine balance **49.6 flops/byte**. Any kernel doing fewer flops per DRAM byte is memory-bound.
3. **What limits occupancy:**
   - **`register_heavy_kernel`** (104 registers/thread) is limited by **registers**. 65,536 / 104 = 630 threads, which rounds down to 512 (16 warps), so every block size reaches only 33.3%. A 1,024-thread block would need 106,496 registers, more than the SM has, so it cannot launch.
   - **`shared_heavy_kernel`** (32 KB static shared memory per block) is limited by **shared memory**. 100 KB per SM fits only 3 blocks, so occupancy = 3 × block size / 1,536: 6% at 32 threads, 100% at 512.
4. **Why `light_kernel` is low at block size 32:** the limit of **24 blocks per SM** gives only 24 × 32 = 768 threads = 50%. Blocks of 64 or more reach 100%.

## 4. Lab 1: Vector addition ([capture](results/captures/capture-01-lab1.png))

![Lab 1 block size](results/plot-lab01-blocksize.png)

| Threads/block | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| Kernel (ms), n = 2²⁶ | 1.835 | **1.289** | 1.370 | 1.451 | 1.436 | 1.326 |
| GB/s (% of 896) | 439 (49%) | **625 (70%)** | 588 | 555 | 561 | 607 |
| Grid-stride, 560 blocks (GB/s) | 403 | 631 | 587 | 551 | 599 | 528 |

1. **Block size 32 is slow** because of Lab 0's 24-blocks-per-SM limit. Only 768 threads per SM are resident (50% occupancy), too few memory requests in flight to cover DRAM latency. From 64 threads up, all choices are within ±10%. The spread between them is mostly run-to-run variation in where the 805 MB of buffers land across the memory channels; clocks and throttling were checked and are not the cause.
2. **Arithmetic intensity:** 1 flop per 12 bytes = **0.083 flop/byte**, 600× below the machine balance, so the kernel is **memory-bound**. It reaches **566 GB/s = 63% of peak** in the default run and 70% at best.
3. **Amdahl at n = 2²⁶:**
   - Copy in 23.58 ms + kernel 1.42 + copy out 12.51 = 37.5 ms, of which **96.2% is copying**.
   - With an infinitely fast kernel the speedup over the 19.97 ms CPU loop would be at most 19.97 / 36.09 = **0.55×**. The measured speedup is 0.53×; kernel-only it is 13.6×.
4. **Sizes:**

   | n | 2¹⁶ | 2²⁰ | 2²⁴ | 2²⁶ | 2²⁸ |
   |---|---|---|---|---|---|
   | Kernel GB/s | 558 | **2006** | 520 | 517 | 543 |
   | Speedup, kernel only | 25× | 74× | 13× | 13× | 13× |
   | Speedup, with copies | 0.48× | 0.65× | 0.52× | 0.52× | 0.52× |

   ![Lab 1 sizes](results/plot-lab01-size.png)

   - **Including copies, the GPU is never worth launching** for a single vector add whose data starts on the host, at any size: each element crosses PCIe once and is used for one flop.
   - Kernel-only, small sizes lose because 2¹⁶ threads are 0.6 of one "wave" of 107,520 resident threads. At that size a 3–5 µs launch is longer than the 1 µs kernel, and the CPU needs only 40 µs.
   - At n = 2²⁰ the three 4 MB arrays stay in the 48 MB L2, so the "kernel bandwidth" (2006 GB/s) exceeds DRAM peak. A T4 with its 4 MB L2 cannot do that.
5. **Grid-stride with 8 × SMs = 560 blocks** is the textbook's **grouping** (section 2.1.2): fewer, longer-lived "processes", each looping over many elements, instead of one process per element. That saves block creation, just as grouping saves process-creation time in C\*. Its speed is the same as one thread per element (1.503 vs 1.423 ms at 256 threads, 631 vs 625 GB/s at 64), because the kernel is limited by DRAM, not by block scheduling.

## 5. Lab 2: Matrix multiplication ([capture](results/captures/capture-02-lab2.png))

**Q1.** GFLOP/s; in brackets, the speedup over the best CPU version (i-k-j) and over `naive` (coalesced):

| Version | N = 1024 | N = 2048 | N = 4096 |
|---|---|---|---|
| CPU i-j-k | 0.64 | 0.46 | — |
| CPU i-k-j | 48.5 (1×) | 49.4 (1×) | — |
| GPU naive, uncoalesced | 704 (14.5× / 0.23×) | 704 (14.3× / 0.27×) | 701 (— / 0.27×) |
| GPU naive, coalesced | 3,042 (63× / 1×) | 2,605 (53× / 1×) | 2,603 (— / 1×) |
| GPU tiled 16×16 | **4,135 (85× / 1.36×)** | **3,607 (73× / 1.38×)** | **3,352 (— / 1.29×)** |
| GPU tiled 32×32 | 3,791 (78× / 1.25×) | 3,033 (61× / 1.16×) | 3,154 (— / 1.21×) |
| GPU tiled 32×32, coarse ×4 | 3,789 (78× / 1.25×) | 3,264 (66× / 1.25×) | 3,113 (— / 1.20×) |
| cuBLAS SGEMM | 24,844 (512× / 8.2×) | 30,940 (627× / 11.9×) | 31,898 (— / 12.3×) |

The i-k-j loop order is **76× faster** than i-j-k on the same work, because its inner loop walks memory contiguously (textbook section 3.2).

**Q2. `mm_naive_bad` vs `mm_naive`.**
- In `mm_naive_bad`, consecutive threads of a warp take consecutive **rows**. Their 32 loads are N floats apart, so each lands in a different 32-byte sector.
- In `mm_naive`, consecutive threads take consecutive **columns**. B is read with unit stride, and A's element is the same for the whole warp (a broadcast).
- Nsight Compute (`results/lab02_ncu_metrics.csv`, N = 1024) confirms it:
  - `naive_bad`: **570 M sectors** for 67 M load requests (8.5 sectors per request), 18.3 GB of L1 traffic.
  - `naive`: 134 M sectors (2 per request), 4.3 GB.
- The 4.25× traffic ratio matches the 4.3× time ratio (3.05 vs 0.71 ms).
- DRAM throughput is only 1–5% for every kernel. The 4 MB matrices live in L2 (hit rate 87–97%), so the extra sectors cost L1/L2 bandwidth, not DRAM bandwidth.

**Q3. Roofline.**
- A T×T tile loads 8 bytes per thread per phase and does 2T flops with them: AI = T/4 flop/byte.
- **T = 16: 4 flop/B × 896 GB/s = 3,584 GFLOP/s. T = 32: 7,168 GFLOP/s.**
- `tiled16` reaches 4,135 GFLOP/s at N = 1024, which **beats its DRAM bound**. Its loads hit in L2 (96.8% hit rate, DRAM 4% busy), and L2 bandwidth is several times DRAM's. At N = 4096 (192 MB, no longer L2-resident) it falls to 3,352 = 94% of the bound.
- `tiled32` reaches only 44–53% of its bound. ncu shows the tiled kernels are limited on chip instead: "Mem Pipes Busy" is 95%, from shared-memory load instructions (two shared loads per FMA).

**Q4. Coarsening.**
- Each thread computes 4 outputs and keeps the shared value it loads in a register for all 4 FMAs. That cuts global load requests from 4.19 M to 1.31 M and shared loads per FMA from 2 to 1.25.
- The cost is **registers: 64 per thread vs 45** for `tiled32` (`results/lab02_ptxas.txt`). Active warps drop from 96% to **67%** (ncu `sm__warps_active`), leaving fewer warps to hide latency.
- Here the two effects roughly cancel: +8% over `tiled32` at N = 2048, about 0 at 1024 and 4096.

**Q5. Against cuBLAS:** the best kernel (`tiled16`) reaches **16.6% / 11.7% / 10.5%** of cuBLAS at N = 1024 / 2048 / 4096. Techniques cuBLAS uses that our kernels lack:
- **Register tiling.** Each thread computes an 8×8 or larger block of C as outer products held in registers, so most operands come from registers, not shared memory.
- **Software pipelining / double buffering** with asynchronous copies (`cp.async`, or TMA on Blackwell). The next tile loads while the current one is multiplied.
- 128-bit vectorized loads, and per-architecture autotuned tile shapes.

**Q6. Tiling as data partitioning.** Textbook section 9.3 gives each multicomputer processor a block of C and streams it the matching blocks of A and B as messages. A CUDA block does the same thing:
- Its C tile is the processor's partition, and shared memory is the processor's local memory.
- Each `__syncthreads()` phase is one "message" of an A tile and a B tile.
- Global memory plays the remote memory. The tile size trades traffic (communication) against local-memory capacity, exactly like the block size in 9.3 (and Cannon's algorithm in [Project 7](../Project%207/)).

## 6. Lab 3: Coalescing and bank conflicts ([capture](results/captures/capture-03-lab3.png))

![Lab 3 stride](results/plot-lab03-stride.png)

**Q1. Strided copy.**

| Stride (floats) | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Useful GB/s (64 MB) | 670 | 210 | 106 | 49 | 44 | 28 |

- A 32-byte sector holds 8 floats. With stride s ≤ 8, each sector delivers only 8/s useful floats, so useful bandwidth falls as 1/s down to 1/8.
- Reads and writes are both strided. A partly written sector must be read, merged and written back, so each touched sector costs about 3 transfers instead of 2.
- The model BW(1)/s × 2/3 predicts 223 / 112 / 56 GB/s against the measured 210 / 106 / 49.
- Past s = 8, every element costs its own sector, so the model predicts a flat floor. The further drop at s = 16 and 32 suggests DRAM fetches more than one sector per access (burst/row granularity), so neighbouring sectors are fetched and then wasted.
- A misaligned start costs almost nothing (offsets 0–32: 669–686 GB/s).

**Q2. Naive transpose** reads rows (coalesced) but **writes columns**. The 32 stores of a warp go to 32 different rows, each a 4-byte partial write to its own sector, which forces the read-modify-write above. It reaches 238 GB/s, 35% of the copy.

**Q3. Padding.**
- Shared memory has 32 banks, and bank = word address mod 32.
- With `tile[32][32]`, reading a column means thread `tx` reads word `tx·32 + c`. Every thread lands in **bank c**: a 32-way conflict, so the read is serialized into 32 wavefronts.
- With `tile[32][33]` the address is `tx·33 + c`, so the bank is (tx + c) mod 32: all different, conflict-free.
- This is the interleaved memory of textbook section 3.3 (Figure 3.3). Consecutive words sit in consecutive modules, so a stride equal to the number of modules hits one module every time. Padding makes the stride 33, which is coprime with 32.

**Q4. Nsight Compute** (`results/lab03_ncu.txt`, 2048²):

| Kernel | Load bank conflicts | Shared load wavefronts | Store conflicts | Duration |
|---|---|---|---|---|
| `transpose_shared<0>`, `[32][32]` | **4,089,905** | 4,220,977 | 0 | 37.3 µs |
| `transpose_shared<1>`, `[32][33]` | **111** | 131,183 | 0 | 23.2 µs |

The unpadded tile needs 32× as many wavefronts. At 2048² (16 MB, held in L2) shared memory is the bottleneck, so padding saves **38%** of the time.

**Q5.** The padded transpose reaches **92.5%** of the copy kernel (633 vs 685 GB/s at 4096²) and 90.7% at 8192². The copy is the right target because a transpose must read and write every element once, exactly the copy's minimum traffic. At 4096² and up the kernel is DRAM-bound, so removing the conflicts gains only 3–7%, as the handout predicts. The 32-way conflicts are mostly hidden behind DRAM latency.

## 7. Lab 4: Reduction ([capture](results/captures/capture-04-lab4.png))

| Version | 2²⁴: ms | GB/s | rel. error | 2²⁶: ms | GB/s | rel. error |
|---|---|---|---|---|---|---|
| atomic_all | 39.43 | 1.7 | 2.0e-5 | 149.90 | 1.8 | **5.0e-1** |
| tree_divergent | 0.172 | 389 | 3.5e-6 | 0.680 | 395 | 1.4e-5 |
| tree_sequential | 0.170 | 396 | 3.6e-6 | 0.666 | 403 | 1.4e-5 |
| warp_shuffle | 0.140 | 478 | 3.2e-6 | 0.551 | 487 | 1.4e-5 |
| grid_stride | 0.141 | 476 | **1.7e-7** | 0.555 | 484 | **1.7e-7** |

1. **Memory-bound versions:** every version except `atomic_all` (0.25 flop/byte). `atomic_all` is limited by serialized atomics: 280× slower than `grid_stride`.
   - `warp_shuffle` and `grid_stride` reach 54% of peak. With 2.8× the T4's bandwidth, Little's law needs 2.8× more bytes in flight than one 4-byte load per thread per iteration provides; `float4` loads or unrolling would raise it.
   - The tree versions stop at about 395 GB/s because of their extra `__syncthreads()` steps in shared memory.
2. **Divergence:**
   - `tree_divergent` keeps a thread active if `tid % (2s) == 0`. At every step the active threads are spread over all warps, so every warp issues the add with most of its lanes masked off.
   - `tree_sequential` uses `tid < s`, which packs the active threads into the first warps. Whole warps go idle and skip the step, with no divergence until s < 32.
   - The gain here is only 1–2%, because both versions spend most of their time loading data.
3. **Why the last five steps (offsets 16, 8, 4, 2, 1) need no `__syncthreads()`:** they stay inside one warp. `__shfl_down_sync` exchanges registers directly between the lanes named in its mask and synchronizes exactly those lanes, so no shared memory or block barrier is involved.
4. **Why `atomic_all` is least accurate:**
   - FP32 has a 24-bit significand. Near 8 million (2²³) the spacing between floats is **1.0**, yet every value added is in [0, 1).
   - Each addition therefore rounds by up to 0.5, millions of times in a row.
   - At 2²⁶ the running sum reaches 2²⁴ = 16,777,216, where the spacing is 2. From there, adding x < 1 changes nothing: the sum **stalls at 16.8 M instead of 33.5 M**, a relative error of exactly 0.5.
   - `grid_stride` adds small partial sums in a tree, so every addition is between numbers of similar size.
5. **Comparison with textbook 6.6.2:** the C\* tree aggregation had to build each combining step from spinlocks or stream channels, with explicit barriers. The GPU provides these in hardware: a block-wide **barrier** (`__syncthreads`), on-chip **shared memory**, register-to-register **warp shuffles**, and **hardware atomics** in L2 for the final per-block combine.

## 8. Lab 5: Histogram ([capture](results/captures/capture-05-lab5.png))

**Q1.** 2²⁶ pixels. CPU (1 core): 12.9 ms random, 12.3 ms flat.

| Kernel | Blocks | Random (ms) | Speedup | Flat (ms) | Speedup |
|---|---|---|---|---|---|
| global_atomic | 262,144 | 20.05 | 0.6× | 48.23 | 0.3× |
| privatized | 262,144 | 3.29 | 3.9× | 0.56 | 22× |
| priv_coarse | 560 | 0.330 | 40× | 0.326 | 38× |
| ext: warp_copies | 560 | 0.326 | 40× | 0.329 | 37× |
| ext: warp_agg | 560 | 0.768 | 17× | 0.387 | 32× |
| ext: vec4_loads | 560 | **0.142** | **91×** | **0.139** | **89×** |

**Q2. `global_atomic` on the flat image.** As in textbook section 5.3.2, the time is set by the number of updates to the **hottest** bin, because updates to one counter are serialized. In the flat image all 67 M atomics hit one L2 address: 48.2 ms, or 0.72 ns per atomic, which is the serialized throughput of one counter. The random image spreads them over 256 counters in different L2 slices, and is 2.4× faster.

**Q3. Global atomics in total** (the merge skips empty bins):

| Kernel | Random image | Flat image |
|---|---|---|
| global_atomic | 67,108,864 (one per pixel) | 67,108,864 |
| privatized (256 pixels/block) | 262,144 × 161.9 non-empty bins ≈ **42.4 M** | 262,144 |
| priv_coarse, ext kernels | 560 × 256 = **143,360** | 560 |

The privatized kernel on the random image still issues 42 M global atomics, which is why it gains only 6× there but 86× on the flat image.

**Q4. Why fewer blocks help:** every block merges its private histogram once. 560 blocks of about 120,000 pixels each issue 296× fewer merge atomics than 262,144 blocks of 256 pixels. The per-block cost of zeroing 256 shared counters is also spread over 470× more pixels.

**Q5. Extension.** Three new kernels, all checked against the CPU:
- `ext:warp_copies`: one sub-histogram per warp in shared memory, so only the 32 lanes of a warp can collide on a bin. The copies are summed before the merge.
- `ext:warp_agg`: `__match_any_sync` finds the lanes holding the same value, and the leader adds the group's count once. On the flat image that is one shared atomic per warp instead of 32.
- `ext:vec4_loads`: `priv_coarse` with `uchar4` loads (4 pixels per load instruction).

**Finding:** on this Blackwell GPU **the flat-image contention that the handout describes for the T4 does not appear**. `priv_coarse` is 0.326 ms flat vs 0.330 ms random, not 3× slower. Same-address shared atomics within a warp appear to be combined in hardware. As a result:
- `warp_copies` gains nothing.
- `warp_agg` is slower: its match/ballot overhead costs more than the contention it removes, and on random data it costs 2.3×.
- The real bottleneck is **load instructions**: one byte per thread per iteration. Loading `uchar4` cuts load instructions 4× and makes the kernel **2.3× faster on both images** (0.14 ms for 67 MB ≈ 470 GB/s). The fix is to the access pattern, not to contention.

## 9. Lab 6: Jacobi relaxation ([capture](results/captures/capture-06-lab6.png))

1. **Time per sweep:**

   | | 1024², 500 sweeps | 2048², 200 sweeps |
   |---|---|---|
   | CPU 1 core | 159.3 µs | 740.2 µs |
   | GPU global memory | 8.4 µs (**18.9×**) | 31.7 µs (23.4×) |
   | GPU shared tile | 8.5 µs (18.7×) | 31.9 µs (23.2×) |

   The maximum error against the CPU is **0.0** for both kernels. The shared tile is no faster, because L1 already captures the 4-neighbour reuse.
2. **Roofline:**
   - One sweep does 4 flops per point (3 adds, 1 multiply) and moves 8 bytes (read once, write once): **0.5 flop/byte**, deeply memory-bound.
   - From DRAM, a 1024² sweep needs 1026² × 8 B / 896 GB/s = **9.4 µs**.
   - Measured: **8.4 µs, faster than the DRAM bound**. The two ping-pong grids (8.4 MB) stay in the 48 MB L2 between sweeps. At 2048² (33.6 MB, still L2-sized), 31.7 µs vs the 37.5 µs DRAM bound.
3. **Barriers:** a kernel launch ends only when **all** its blocks have finished, and the next launch in the stream starts after that, so it is a true global barrier. `__syncthreads()` synchronizes only the threads of one block. Blocks cannot wait for each other, and 1 M threads cannot all be resident at once (the limit is 107,520), so a grid-wide barrier inside one kernel could deadlock.
4. **Testing every K sweeps** (256², shared kernel):

   | K | 1 | 10 | 100 |
   |---|---|---|---|
   | Sweeps | 16,588 | 16,590 | 16,600 |
   | µs/sweep | 9.52 | 3.27 | 1.70 |

   - Each test is a reduction kernel, a device-to-host copy and a host synchronization: about 6–8 µs of round trip, 2–4 times the cost of a sweep.
   - With K = 100 the launches pipeline back to back, and the only cost is up to K − 1 extra sweeps (12 here).
   - This is the trade-off of textbook section 6.6.4: aggregating the convergence test less often removes most of its synchronization cost, at the price of a few extra iterations.
5. **Why `atomicMax` on integer bit patterns:** there is no `atomicMax` for float. For **non-negative** IEEE floats, the bit pattern read as an integer increases with the value, so integer max = float max. The changes |Δ| are always ≥ 0, so this is correct. It would be wrong for negative floats (sign-magnitude reverses their order) and for NaN.
6. **Extension: red-black relaxation** (Part 3 of `lab06_jacobi.cu`).
   - **Implementation:**
     - Two half-sweep launches per sweep, red points then black, each updated in place from its four neighbours of the other colour. That is Gauss-Seidel with a parallel ordering (textbook chapter 6, Programming Project 1).
     - With over-relaxation ω = 2/(1 + sin(π/(N+1))) it becomes SOR.
     - The multiply is `__fmul_rn` (no FMA contraction), so the GPU result is **bit-identical** to a CPU red-black sweep (max error 0.0 after 50 sweeps).
     - Accuracy is measured against u\*, the result of 20,000 SOR sweeps, which is converged to FP32 rounding.
   - **Results:**

   | Method (stop when max change < 10⁻³) | 256²: sweeps | ms | max \|u − u\*\| | 512²: sweeps | ms | max \|u − u\*\| |
   |---|---|---|---|---|---|---|
   | Jacobi | 16,590 | 56.9 | 12.0 | 23,550 | 103.1 | 31.3 |
   | Red-black Gauss-Seidel | 12,260 | 60.2 | 6.5 | 20,650 | 133.9 | 20.3 |
   | **Red-black SOR** (ω = 1.976 / 1.988) | **440** | **2.1** | **0.012** | **850** | **5.7** | **0.014** |

   - **SOR converges 38× (256²) to 28× (512²) faster than Jacobi in sweeps, and 27× / 18× in time.** A red-black sweep costs about 40% more, because it is two launches.
   - SOR's sweep count grows like N (440 → 850 when N doubles), against N² for Jacobi and Gauss-Seidel.
   - The **max |u − u\*|** column shows something the handout does not ask about: Jacobi and Gauss-Seidel stop while they are still **12–31 units away** from the solution. Their per-sweep change is about (1 − ρ) × error, and their spectral radius ρ is within 10⁻⁴ of 1. "Change < tol" is a sound stopping test only for a fast method like SOR.

## 10. Lab 7: Pinned memory and streams ([capture](results/captures/capture-07-lab7.png))

1. **Copy bandwidth:** pageable `malloc` gives **23.5 GB/s**; pinned `cudaMallocHost` gives **57.6 GB/s (2.45×)**, 91% of PCIe 5.0 x16. The DMA engine can only read page-locked memory. A pageable copy is therefore staged chunk by chunk through a driver-owned pinned buffer: an extra CPU `memcpy` plus a synchronization per chunk.
2. **Serial vs pipelined** (ms; speedup with 8 streams):

   | work | Kernel alone | Serial | 2 streams | 4 streams | 8 streams | Speedup |
   |---|---|---|---|---|---|---|
   | 5 | 1.00 | 10.38 | 9.19 | 8.90 | 8.86 | 1.17× |
   | 40 | 6.06 | 15.22 | 11.28 | 9.05 | 8.88 | **1.72×** |
   | 200 | 32.09 | 42.10 | 37.91 | 36.02 | 34.49 | 1.22× |

   - Serial = T_in + T_kernel + T_out: copies take 9.2–10.0 ms (4.7 in + 4.5 out) at every work level.
   - The Nsight trace shows that **host→device and device→host copies do overlap** (6.0 ms of overlap with 8 streams). However, each copy slows from 0.58 to about 1.07 ms while the other runs, so together they add up to about one direction's 60 GB/s.
   - On this machine the two copy directions therefore form a single stage: **T_pipelined ≈ max(T_in + T_out, T_kernel) + one chunk's other stages.** This predicts 9.4 + 0.1 = 9.5, 9.2 + 0.8 = 10.0, and 32.1 + 1.2 = 33.3 ms, against the measured 8.9, 8.9 and 34.5 ms.
   - **Pipelining helps most when the stages are balanced** (work = 40: 6.1 ms of kernel against 9.2 ms of copies, 1.72×). The upper bound is 2× with two equal stages.
   - When one stage dominates (copies at work = 5, the kernel at work = 200), only the smaller one can be hidden.
3. **Nsight Systems timeline** (`make profile`: `results/lab07_nsys.txt`, plus `results/lab07.nsys-rep`, which is not in git). It is drawn here from the trace's SQLite export:

   ![Lab 7 timeline](results/plot-lab07-timeline.png)

   - In the serial run, copy-in, kernel and copy-out follow each other.
   - With 2, 4 and 8 streams, one stream's kernel runs while other streams copy in and out. The total shrinks from 15.1 ms to 10.9, 9.1 and 8.8 ms.
4. **Textbook section 9.2.5:** a multicomputer hides message latency by sending the next block while computing on the current one. Streams are exactly that:
   - `cudaMemcpyAsync` on the copy engines plays the non-blocking send/receive;
   - the kernel on the SMs is the computation;
   - chunking the array is the pipelining of section 4.3.

   The gain is bounded by the slower of communication and computation, as here.

## 11. Lab 8: Dense layer, fusion and Tensor Cores ([capture](results/captures/capture-08-lab8.png))

**Q1.** Y = ReLU(XW + b), K = N = 4096. Each cell is ms / GFLOP/s / relative error:

| Version | M = 256 | M = 4096 | M = 8192 |
|---|---|---|---|
| tiled GEMM + 2 kernels | 3.17 / 2,713 / 2.7e-6 | 40.68 / 3,379 / 3.6e-6 | 85.24 / 3,225 / 0 |
| tiled GEMM, fused epilogue | 3.14 / 2,733 / 2.7e-6 | 45.63 / 3,012 / 3.6e-6 | 81.70 / 3,364 / 0 |
| cuBLAS FP32 + fused bias/ReLU | 0.30 / 29,057 / 0 | 4.69 / 29,274 / 0 | 8.03 / 34,239 / 0 |
| WMMA Tensor Core FP16 | 0.42 / 20,645 / 2.6e-4 | 6.97 / 19,726 / 2.9e-4 | 13.93 / 19,734 / 2.7e-4 |
| cuBLAS FP16 Tensor Core | **0.12 / 69,142** / 2.6e-4 | **1.66 / 82,618** / 2.9e-4 | **3.78 / 72,659** / 2.7e-4 |
| cuBLAS FP16 + 2 kernels | 0.13 / 66,629 / 2.6e-4 | 1.87 / 73,471 / 2.9e-4 | 4.26 / 64,583 / 2.7e-4 |

**Q2. What fusion saves.**
- At M = 4096, Y is 67 MB. Each separate kernel reads and writes it once, 134 MB, which takes 0.15 ms at 896 GB/s.
- **cuBLAS FP16:** two kernels instead of one fused kernel adds one round trip. The model predicts 0.15 ms; measured **1.87 − 1.66 = 0.21 ms, +13%**. At M = 8192 it is 0.48 ms against 0.30 predicted (+13%), and at M = 256 0.01 ms.
- **Tiled GEMM:** fusing into the GEMM saves two round trips, 0.30 ms predicted. That is under 1% of a 41 ms kernel, smaller than the run-to-run variation of the slow GEMM. The measured difference flips sign between batch sizes (−4.95 ms at 4096, +3.5 ms at 8192), because the fused epilogue also changes the GEMM's code and register use.
- The saving is a fixed number of DRAM bytes, so it matters in proportion to how fast the GEMM is. **The faster the matrix multiply, the more fusion matters.**

**Q3. FP16 accuracy.** FP16 has an 11-bit significand, so rounding the inputs costs a relative error of about 2⁻¹¹ ≈ 4.9e-4 per operand. The products are **accumulated in FP32**, so the 4,096-term sums add no further FP16 rounding. The independent input-rounding errors partly cancel, which leaves 2.9e-4 against FP32's 3.6e-6.

**Q4. WMMA vs cuBLAS.**
- The WMMA kernel reaches 19.7 TFLOP/s, **24% of cuBLAS FP16**. It loads every 16×16 fragment straight from global memory, as the naive kernels of Lab 2 do: no warp shares a loaded tile with another, so the Tensor Cores wait on L1/L2.
- cuBLAS stages large block tiles (for example 128×128) in **shared memory**, loads them asynchronously and double-buffered (`cp.async`/TMA), and gives each warp several fragments so that every loaded value feeds several MMAs from registers.
- Changes to the WMMA kernel: shared-memory tiling shared by all warps of a block, a 2×2 or larger warp tile of fragments, double buffering, and a padded or swizzled shared layout to avoid bank conflicts.

**Q5. Batch size.**
- **cuBLAS FP32** is flat at about 29 TFLOP/s from M = 256 to 4096, then 34 TFLOP/s at 8192.
- **cuBLAS FP16** peaks at M = 4096 (82.6 TFLOP/s). It falls at M = 256, where a 256 × 4096 output covers only about 64 tiles of 128×128: less than one per SM, so the GPU is under-occupied. Its arithmetic intensity (≈ 230 flop/byte in FP16) also nears the much higher Tensor Core ridge point.
- Our tiled and WMMA kernels are limited by their own memory traffic, so batch size barely changes them.

## 12. Lab 9: PyTorch ([capture](results/captures/capture-09-lab9.png))

**Lab 9a** (x is 8192 × 4096 FP32 = 134 MB):

| Version | ms | GB/s (minimum traffic) |
|---|---|---|
| PyTorch eager `relu(x + b)` (2 kernels) | 1.018 | 264 |
| custom fused CUDA kernel | 0.519 | 517 |
| `torch.compile` | **0.413** | **649** (72% of peak) |
| *Extension:* eager `gelu(x + b)` | 0.877 | 306 |
| *Extension:* custom fused bias + GELU (erf form) | 0.506 | 531 |
| *Extension:* `torch.compile` `gelu(x + b)` | 0.484 | 554 |

1. **Why fusion nearly doubles the speed:**
   - Eager mode moves x in, a temporary out, the temporary back in and y out: 4 × 134 = 537 MB.
   - The fused kernel moves x in and y out: 268 MB. Both are memory-bound, so half the bytes takes about half the time (1.96×).
   - `torch.compile` beats our kernel with vectorized 128-bit accesses and a better launch shape.
2. **Why the current stream matters:** PyTorch may run the surrounding operations on a non-default stream, for example inside `torch.cuda.stream(s)`, under CUDA-graph capture, or in DDP's communication overlap. PyTorch's streams are created non-blocking. A kernel launched on the legacy default stream would therefore **not be ordered** after the operation that produced its input, nor before the one that consumes its output. That is a race: it could read x before it is written. It would also break CUDA-graph capture.
3. **GELU extension:** the custom kernel matches `F.gelu` **exactly** (max difference 0.0, the same `erff` formula). It is 1.73× faster than eager, and within 5% of `torch.compile`.

**Lab 9b:**
1. **Speedups over the CPU:**
   - Matmul 4096³: CPU (8 threads) 867 GFLOP/s; GPU FP32 **30,235 (35×)**; FP16 Tensor Cores **60,783 (70×)**.
   - PyTorch FP32 calls cuBLAS, so it matches cuBLAS in Lab 2 (31,898 at N = 4096) and Lab 8 (29,274). It is **7.3× faster than our best Lab 2 kernel**.
   - PyTorch's FP16 matmul reaches 74% of the Lab 8 cuBLAS FP16 GEMM, which is a differently configured GEMM call.
2. **x + y vs x @ y:**
   - `x + y` does 1 flop per 12 bytes: **480 GB/s but only 40 GFLOP/s**, memory-bound.
   - `x @ y` reuses each loaded value n times, about n/6 ≈ 680 flop/byte, far above the 49.6 ridge: **32.6 TFLOP/s**, compute-bound.
3. **Training throughput:**

   ![Lab 9b](results/plot-lab09b-training.png)

   | Batch | FP32 samples/s | AMP samples/s | AMP / FP32 |
   |---|---|---|---|
   | 16 | 8,213 | 6,459 | 0.79× |
   | 64 | 38,135 | 26,646 | 0.70× |
   | 256 | 80,307 | 83,869 | 1.04× |
   | 1024 | 135,480 | 196,020 | **1.45×** |

   - **Small batches:** a 16 × 4096 GEMM has too few output tiles to occupy 70 SMs (Tutorial 1, sections 2.6 and 6.4). Each step is dominated by fixed costs: kernel launches, the optimizer step, and the weight reads, which don't shrink with the batch.
   - **AMP adds fixed costs to every step:** casting the 34 M FP32 weights to FP16, and GradScaler's unscale and inf-check kernels, many extra small launches. That makes it *slower* at batch 16–64.
   - At batch 1024 the GEMMs dominate, and Tensor Cores make AMP **1.45× faster**.
   - The gain is smaller than on a T4 (FP16 Tensor Cores ≈ 8× FP32 there) because on this GeForce card FP16 matmul is only 2× FP32 (60.8 vs 30.2 TFLOP/s, section 1), so 2× is the ceiling.
4. **What makes PyTorch training fast.** Almost every technique from Labs 1–8 is inside a PyTorch training step:
   - The matrix multiplies are cuBLAS/cuDNN GEMMs with the shared-memory and register tiling of Lab 2, run in mixed precision on the Tensor Cores of Lab 8 with FP32 accumulation.
   - The elementwise operations between them are memory-bound (Labs 1 and 9a), so `torch.compile` fuses them as Lab 9a does by hand.
   - Loss and norm reductions use the warp-shuffle tree of Lab 4.
   - The DataLoader's `pin_memory=True` and `non_blocking=True` copies are Lab 7's pinned memory and stream overlap.
   - Large batches keep occupancy high (Lab 0).

   **Training on many GPUs** is data-parallel SPMD, as in textbook section 10.5:
   - Each GPU runs the same program on its share of the batch.
   - After the backward pass the gradients are combined with an **all-reduce**: `MPI_Allreduce` in the textbook, NCCL's ring or tree all-reduce over NVLink/InfiniBand in practice.
   - DDP splits the gradients into buckets and all-reduces each bucket while the backward pass is still computing the rest. That is Lab 7's overlap of communication with computation, at cluster scale.

---

## 13. Textbook programs on CUDA ([captures](results/captures/capture-11-textbook-a.png), [2](results/captures/capture-12-textbook-b.png), [3](results/captures/capture-13-textbook-csizes.png))

`make cstar` runs the seven C\* programs of `textbook/cstar/` on the simulator. The C\* speedups below come from those runs (`textbook/cstar_exercises/results/cstar_programs.txt`). Integration (1,895 units, 28.6×) and the ring N-body (62,123 units) **reproduce the tutorial's numbers exactly**. The GPU columns are kernel speedups over one Ryzen core; "with copies" includes the PCIe transfers.

| Program | C\* simulator (textbook size) | GPU at the textbook size | GPU at a GPU-sized problem |
|---|---|---|---|
| Rank sort (tb01) | n = 256: **192×** on 257 processors | n = 256: 3.2× (kernel), 0.5× with copies | n = 65,536: **398×** (tiled), 2.9 T compares/s. `thrust::sort` is 7× faster still |
| Matrix multiply (Lab 2) | n = 16: 155× on 273 processors | N = 16/30: **no better than one core** (3–25 vs 8–18 GFLOP/s) | N = 4096: 31.9 TFLOP/s (cuBLAS) |
| Bitonic sort (tb02) | (C\* at n = 64, 512) | n = 512: 2.0× (shared kernel) | n = 1 M: 80× (shared), 363× for `thrust::sort` |
| Histogram (Lab 5) | 60²: 36× on 61 processors | 4,096 pixels: **0.2–0.5×** | 67 M pixels: 91× |
| Integration (tb03) | 40 × 30 points: 28.6× | 1,200 points: **0.2×** | 2³⁰ points: **235×**, 365 G samples/s |
| Jacobi (Lab 6) | 32², 10 iterations: 24× on 33 processors | 32²: 0.1× | 2048²: 23× per sweep |
| N-body (tb04) | n = 100: 92× (Fig. 9.3), 24.5× on RING(25) | n = 100: 3× | n = 65,536: **1,824×** over the textbook CPU loop (79× over a fair 16-thread CPU, Exercise 4) |
| Monte Carlo (tb05) | 100 processes × 1,000 samples | 10⁵ samples: 5× | 10⁹ samples: 1,322×, error 1.0e-5 (statistical) |
| Spatial filter (tb06) | n = 64, 256 | n = 64: 2–5× | 1280²: 77× (3×3) / 149× (5×5). **2.8× with copies** |

**What this shows** (the tutorial's "key difference", measured):
- The C\* machine gets good speedups at the textbook's tiny sizes, because a process costs 10 time units and every `forall` index gets its own processor.
- The GPU needs tens of thousands of threads, and a launch costs microseconds. At the textbook sizes it is about as fast as one core, or slower. At sizes 10³–10⁶ times larger it is hundreds to thousands of times faster.
- Two more findings repeat in almost every row:
  - **Decentralized aggregation.** tb03's atomic-per-point kernel is 790× slower than the local-sum kernel at 2²⁴ points.
  - **PCIe as Amdahl's sequential part.** The filter's 77× kernel speedup becomes 2.8× once the image crosses PCIe.
- Compared with the T4 numbers in the tutorial, the ordering of every result is the same. The magnitudes are larger here: on the T4 the integration speedup peaks at 312× against a 2-vCPU Xeon core, here at 237× against a much faster Ryzen core, while the kernel itself is 2.9× faster (2.9 ms vs 8.5 ms at 2³⁰).

## 14. Textbook Exercises 1–8 ([captures](results/captures/capture-14-exercises-a.png), [2](results/captures/capture-15-exercises-b.png), [C\*](results/captures/capture-16-cstar.png))

**Exercise 1: rank sort with grouping** (`ex1_rank_sort_grouped.cu`, n = 65,536). Each thread ranks G elements against every key, reading each key from shared memory once for all G.

| G | 1 | 2 | **4** | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Blocks | 256 | 128 | **64** | 32 | 16 | 8 |
| µs | 1,774 | 1,446 | **1,283** | 2,215 | 5,083 | 8,708 |
| vs `rank_sort_tiled` (1,488 µs) | 0.87× | 1.05× | **1.20×** | 0.69× | 0.29× | 0.17× |

- **G = 4 wins** (20% faster than the tiled kernel). Each shared-memory load of a key now feeds 4 compares from registers, cutting shared traffic per compare 4×.
- From G = 8 on there are fewer blocks than the 70 SMs (32, 16, 8), so most of the GPU sits idle. This is the granularity trade-off of section 2.1: grouping cuts overhead until there are too few processes for the processors.

**Exercise 2: bitonic sort granularity** (`ex2_bitonic_sizes.cu`, n = 2⁶ … 2²⁴):

![Exercise 2](results/plot-ex2-bitonic.png)

| n | 2¹⁰ | 2¹¹ | 2¹² |
|---|---|---|---|
| Shared kernel (µs) | 8.7 | 12.3 | 17.1 |
| Shared kernel launches | 1 | **3** | **6** |
| Global kernel (µs) | 69.4 | 78.0 | 98.0 |
| `std::sort` (µs) | 25.0 | 52.4 | 112.6 |

- Past n = 1,024 the shared version needs more than one block. The merge steps whose partners lie more than a block apart must go back to global memory, one launch each. The launch count jumps from 1 to 3 to 6, yet time per element keeps **falling**, because more blocks occupy more SMs.
- Time per element bottoms out at about 0.55 ns (shared) and 1.0 ns (global) around n = 2¹⁹–2²², then rises at 2²⁴, where the 64 MB array no longer fits in L2.
- The shared kernel beats `std::sort` from n = 512, and the global one from n = 4,096. `thrust::sort` (a radix sort with O(n) work against bitonic's O(n log² n)) wins from n = 2¹⁵ and is 23× faster at 2²⁴.

**Exercise 3: integration on the C\* simulator** (`run_cstar_exercises.sh`; numpoints = 30):

| Version | numproc | Points | Parallel time | Speedup | Processors used | Mean busy |
|---|---|---|---|---|---|---|
| forall (Fig. 5.8) | 40 | 1,200 | 1,895 | 28.6 | 41 | 66% |
| | 100 | 3,000 | 2,615 | 51.7 | 101 | 49% |
| | 200 | 6,000 | 3,815 | 70.9 | **115** | 60% |
| | 400 | 12,000 | 6,215 | 87.0 | **115** | 74% |
| | 1000 | 30,000 | 13,415 | 100.8 | **115** | 87% |
| forall … grouping 2 | 1000 | 30,000 | **11,642** | **116.2** | 410 | 28% |
| forall … grouping 5 | 1000 | 30,000 | 11,672 | 115.9 | 201 | 56% |
| forall … grouping 10 | 1000 | 30,000 | 14,774 | 91.5 | 101 | 89% |
| forall … grouping 20 / 50 | 1000 | 30,000 | 27,684 / 67,854 | 48.8 / 19.9 | 51 / 21 | 95% |

- **UTILIZATION shows the limit:** from numproc = 200 on, never more than **115 processors** are busy at once. A process works for only about 1,350 time units, and the `forall` creates processes one at a time, so the first ones finish before the 116th starts.
- Beyond about 200 processes, parallel time grows linearly with numproc (about 12 units per extra process). More processes stop helping; they only let the problem grow.
- **Fix:** `forall i = 0 to numproc-1 grouping G` gives each process G iterations, so fewer processes are created. G = 2–5 is best: 11,642 instead of 13,415 units, **+15% speedup** (116× vs 101×).
- Too much grouping (G ≥ 10) brings back the opposite problem: 100 or fewer processes for 30,000 points, so each runs for too long.

**Exercise 4: CPU fairness in N-body** (`ex4_nbody_cpu_fairness.cu`; compiled `-O3 -march=native -fopenmp`):

| n | Original (ms) | rsqrt, no divisions | rsqrt + OpenMP (16 threads) | GPU tiled | GPU / original | **GPU / best CPU** |
|---|---|---|---|---|---|---|
| 4,096 | 42.7 | 12.1 (**3.5×**) | 1.42 (9.1×) | 0.086 | 499× | **17×** |
| 16,384 | 685 | 203 (3.4×) | 22.3 (9.1×) | 0.363 | 1,887× | **62×** |
| 65,536 | 10,946 | 3,110 (3.5×) | 381 (8.2×) | 4.56 | 2,404× | **79×** |

- One reciprocal square root and no divisions, with the self-interaction masked by a select instead of a branch, makes the loop branch-free. The compiler can then vectorize it (the 9700X has AVX-512): **3.5× faster** (27.6 GFLOP/s on one core).
- OpenMP: the AWS VM has a second core. Here, 16 threads on 8 cores give 9.1× more (236 GFLOP/s), a little more than the 8 cores alone, thanks to SMT.
- The fair GPU speedup is **17–79×, not 500–2,400×**. Results agree within 4e-5 relative error.

**Exercise 5: the ring in C\*** (`NBodyRing.c` on RING(p), n = 100, partitions of n/p bodies):

| p | 1 | 2 | 4 | 5 | **10** | 20 | 25 | **50** | 100 |
|---|---|---|---|---|---|---|---|---|---|
| Partition size | 100 | 50 | 25 | 20 | **10** | 5 | 4 | **2** | 1 |
| Parallel time | 1,439,144 | 721,047 | 362,103 | 290,356 | **147,111** | 76,071 | 62,123 | **35,299** | **24,935** |
| Efficiency | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.98 | 0.94 | 0.86 |

- The textbook's model **T(p) = S·n²/p + V·n + F·p** fits all nine runs to **within 0.1%**, with least-squares values **S = 143.6** (one force calculation), **V·n = 2,683** and **F = 78.7** (one ring step's message).
- RING(50) with partitions of 2 takes 35,299 units, and RING(10) with partitions of 10 takes 147,111.
- The model's optimum is p\* = √(S·n²/F) = **135**, above n = 100, so **on the simulator the best p is the largest possible, p = 100**: 24,935 units, 86× speedup.
- Efficiency stays at 98% or above up to p = 20 and drops to 0.979 at p = 25. At p = 100 there is 1 force calculation per message, and the F·p term is 32% of the time.

**Exercise 6: seeding by rank** (`ex6_monte_carlo_seed_rank.cu`):

| Threads × samples per thread | 0.64/√n | same_seed | **seed + rank** |
|---|---|---|---|
| 100 × 1,000 | 2.0e-3 | 3.8e-2 | 1.3e-3 |
| 10⁴ × 1,000 | 2.0e-4 | 3.8e-2 | 7.3e-4 |
| 1,048,576 × 1,000 | 2.0e-5 | 3.8e-2 | **1.8e-5** |
| 1,048,576 × **1** | 6.3e-4 | 0.86 | **2.0e-2 (32× too big)** |
| 1,048,576 × 2 | 4.4e-4 | 0.43 | 1.0e-2 (23×) |
| 1,048,576 × 10 | 2.0e-4 | 0.15 | 2.0e-3 (10×) |

- With long per-thread streams, seed + rank does reach the statistical 0.64/√n error (1.8e-5 at 10⁹ samples). `same_seed` is stuck at 3.8e-2, because every thread computes the same 1,000 numbers.
- **It is still not recommended.** For Park–Miller, thread r's k-th number is A^k·(seed + r) mod M, so neighbouring threads always differ by exactly A^k mod M.
  - At k = 1 that is 16807/M: the first numbers of all threads form an evenly spaced lattice, with correlation **1.0000** between neighbours. At k = 7 it is still 0.73.
  - With few samples per thread the estimate inherits that structure: an incomplete sweep of the lattice biases it **10–32× beyond** the statistical error.
- Use leapfrog or block-split streams of one generator (tb05), or a counter-based generator such as Philox.

**Exercise 7: filtering pipeline** (`ex7_filter_pipeline.cu`; the 3×3 filter applied P times on the GPU before one copy back):

| n | P | CPU (ms) | Copy in + copy out | P kernels | End to end | **Speedup** |
|---|---|---|---|---|---|---|
| 1280 | 1 | 0.82 | 0.70 | 0.16 | 0.85 | 1.0× |
| 1280 | 20 | 16.5 | 0.87 | 0.43 | 1.29 | **12.8×** |
| 4096 | 1 | 11.3 | 6.88 | 0.35 | 7.23 | 1.6× |
| 4096 | 20 | 208.6 | 7.33 | 7.47 | 14.80 | **14.1×** |
| 8192 | 1 | 61.5 | 32.4 | 1.39 | 33.83 | 1.8× |
| 8192 | 20 | 754.2 | 25.2 | 19.7 | 44.92 | **16.8×** |

- **Amdahl:** the copies are the part the GPU cannot speed up. At P = 1 they are 82–96% of the end-to-end time, which caps the speedup near 1–2×.
- With P = 20 the same copies are paid once for 20× the work. The sequential fraction drops to 50–67%, and the speedup rises to 13–17×.
- The ceiling with infinitely fast kernels is CPU / copies = 754 / 25.2 = 30× at 8192². The more work done per byte crossing PCIe, the closer the GPU gets to its 38× kernel-only speedup.

**Exercise 8: a tenth program, the sieve of Eratosthenes** (textbook Project 4.1; `ex8_sieve.cu`):

| n | π(n) | CPU 1 core (ms) | GPU global (ms) | GPU segmented (ms) | Segmented + copies | **Speedup** |
|---|---|---|---|---|---|---|
| 32,000 (textbook / [Project 3](../Project%203/)) | 3,432 | 0.023 | 0.014 | 0.014 | 0.024 | 1.0× |
| 32,000,000 (1,000×) | 1,973,815 | 33.8 | 1.92 | 0.158 | 0.321 | **105×** |
| 1,000,000,000 | 50,847,534 | 3,745 | 428 | 12.45 | 12.30 | **304×** |

The textbook's C\* sieve is a pipeline, a chain of dependent stages that is a poor fit for a GPU (tutorial section 13). The CUDA version uses the data-parallel form instead. Measured against the four properties of section 2:
1. **Massive data parallelism:** crossing out the multiples of the √n base primes is independent work (the base primes are found first on the CPU, which is trivial). At n = 32,000 there is too little work: 14 µs, mostly launch latency, 1.0×. At 32 M there is plenty: 105×.
2. **Regular control flow:** mostly. Each prime's inner loop has a different trip count, so warps that cross out small primes run longer. Giving each warp a prime and its lanes consecutive multiples keeps divergence inside a warp low.
3. **Regular memory access:** this decides the result.
   - The "global" version scatters byte writes p apart across a 1 GB array: uncoalesced, and DRAM-bound.
   - The **segmented** version gives each block a 32 KB segment in **shared memory** and crosses out every prime there, entirely on chip. It is **34× faster** (12.5 vs 428 ms at 10⁹).
4. **Few global synchronizations:** one kernel launch. Each block counts its survivors with a warp-shuffle reduction and one `atomicAdd`.

---

## 15. Connection to the textbook (Report item 4, all labs)

- **Lab 1 (§2.1, Amdahl):** a `forall` becomes one thread per element, and the grid-stride loop is grouping. PCIe copies are Amdahl's sequential fraction, 96% of end-to-end time, which caps the speedup at 0.55× however fast the kernel becomes.
- **Lab 2 (§3.2, §9.3):** i-k-j beats i-j-k 76× on locality alone. Shared-memory tiles are the block data partitioning of multicomputer matrix multiplication, with `__syncthreads` phases as the message steps.
- **Lab 3 (§3.3):** shared-memory banks are the interleaved memory modules of Figure 3.3, and padding to 33 makes the access stride coprime with the module count. The ncu conflict counts (4.09 M vs 111) are the module collisions, counted.
- **Lab 4 (§3.6, §6.6.2):** `atomic_all` is the memory hot spot, 280× slower. The fix is the tree aggregation of §6.6.2, with hardware barriers, shuffles and atomics replacing the C\* spinlocks and streams.
- **Lab 5 (§5.3):** global atomics on one bin are the textbook's contention on one lock. Privatization is the local-copy fix, and fewer, bigger blocks cut the merge cost 296×.
- **Lab 6 (§6.2, §6.6):** the kernel boundary is the barrier; testing convergence every 100 sweeps instead of every sweep is 5.6× faster (§6.6.4). Red-black SOR (Programming Project 1) needs 28–38× fewer sweeps than Jacobi.
- **Lab 7 (§4.3, §9.2.5):** streams pipeline communication with computation, as on a multicomputer. The 1.72× gain comes where the two stages are balanced.
- **Lab 8 / Lab 9 (§10.5):** mixed-precision Tensor Core GEMMs, fused memory-bound operations, and an all-reduce to combine gradients across GPUs, the SPMD + collective model of MPI.

---

## 16. Notes on running locally instead of on AWS

- **Profiler permissions:** the NVIDIA driver restricts performance counters to root (`RmProfilingAdminOnly=1`), as on AWS, so `profile_local.sh` runs `ncu` under `sudo` and hands the files back. `nsys` runs as the user with a private `NSYS_TMPDIR`. On this GPU, ncu reports `dram__bytes_read.sum` as `n/a`, so DRAM traffic is read from SpeedOfLight's "DRAM Throughput %".
- **Desktop noise:** unlike a headless VM, this GPU also drives the desktop. Lab 1 varied ±20% between processes at 10 launches. Clocks and throttling were ruled out with `nvidia-smi dmon`: the memory clock stays at 14,960 MHz and no throttle reason is active. The variance is between processes (buffer placement), so Lab 1 times 200 launches and its sweeps use 5 runs. All other numbers are medians of 3.
- **PyTorch extension:** Lab 9a builds with the system CUDA 13.5 for PyTorch's cu132 wheel (same major version, as the handout requires). `TRITON_DEFAULT_FP_FUSION=1` is set for `torch.compile`.
- **Not in git:** the `bin/` directories, `results/lab07.nsys-rep` and its SQLite export (`make profile` recreates them; the report can embed host details), and the C\* simulator itself (licensed for personal use only; put `cstar.exe` in `../parallel/`).
