// Textbook program 1: Rank Sort (Lester, Section 2.2, Figure 2.3) on the GPU.
//
// C*:   forall i = 1 to n do PutinPlace(i);      -- one process per element, O(n) each
// CUDA: one thread per element. Every thread reads the whole array, so the array is
//       read n times: the GPU version stages it through shared memory one tile at a
//       time, so each tile comes from DRAM once per block instead of once per thread.
//
// Usage: ./tb01_rank_sort [max_log2_n]     (default 18: sizes 256, 1000, 2^14 ... 2^18)
#include "cuda_utils.h"
#include <algorithm>
#include <vector>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

// rank(v_i) = #{ j : v_j < v_i } + #{ j < i : v_j == v_i }   (ties broken by position, like Fig. 2.3)

// Sequential version: the C* program run on one processor.
static void rank_sort_cpu(const int *values, int *final_, int n) {
    for (int i = 0; i < n; i++) {
        int testval = values[i], rank = 0;
        for (int j = 0; j < n; j++)
            if (values[j] < testval || (values[j] == testval && j < i)) rank++;
        final_[rank] = testval;
    }
}

// Direct translation of PutinPlace: each thread scans the array in global memory.
// All 32 threads of a warp read the same values[j] together, so each read is one
// broadcast transaction, served mostly from the L1/L2 caches.
__global__ void rank_sort_naive(const int *values, int *final_, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int testval = values[i], rank = 0;
    for (int j = 0; j < n; j++) {
        int v = values[j];
        rank += (v < testval) | ((v == testval) & (j < i));
    }
    final_[rank] = testval;
}

// Tiled version: the block copies TILE values into shared memory with one coalesced
// load, then every thread compares against the tile from on-chip memory.
template <int TILE>
__global__ void rank_sort_tiled(const int *values, int *final_, int n) {
    __shared__ int tile[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int testval = (i < n) ? values[i] : 0, rank = 0;
    for (int base = 0; base < n; base += TILE) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = (j < n) ? values[j] : 0;
        __syncthreads();                               // tile is loaded
        int m = min(TILE, n - base);
        #pragma unroll 8
        for (int t = 0; t < m; t++) {
            int v = tile[t];                           // same address for all threads: broadcast
            rank += (v < testval) | ((v == testval) & (base + t < i));
        }
        __syncthreads();                               // everyone is done with the tile
    }
    if (i < n) final_[rank] = testval;
}

int main(int argc, char **argv) {
    int max_log = arg_int(argc, argv, 1, 18);
    const int TILE = 256;
    std::vector<int> sizes = {256, 1000};
    for (int l = 14; l <= max_log; l += 2) sizes.push_back(1 << l);

    printf("Rank sort (O(n^2) comparisons). Times in microseconds; GPU kernel times are the mean of repeated launches.\n");
    printf("%8s %12s %12s %12s %14s %12s %14s %8s\n", "n", "CPU 1 core", "GPU naive", "GPU tiled",
           "tiled+copies", "thrust::sort", "Gcompares/s", "correct");

    for (int n : sizes) {
        std::vector<int> h(n), ref(n), out(n);
        srand(1);
        for (int i = 0; i < n; i++) h[i] = rand() % 1000000;
        size_t bytes = n * sizeof(int);

        double cpu_us = -1;
        if ((double)n * n <= 4.3e9) {                  // skip the CPU above 2^16: it would take minutes
            CpuTimer ct; ct.start();
            rank_sort_cpu(h.data(), ref.data(), n);
            cpu_us = ct.stop() * 1e3;
        } else {
            ref = h; std::sort(ref.begin(), ref.end());
        }

        int *d_in, *d_out;
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_out, bytes));
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));
        int block = TILE, grid = (n + block - 1) / block;
        int reps = n <= 1 << 14 ? 200 : (n <= 1 << 16 ? 20 : 3);
        GpuTimer gt;

        rank_sort_naive<<<grid, block>>>(d_in, d_out, n); CUDA_CHECK_KERNEL();
        gt.start();
        for (int r = 0; r < reps; r++) rank_sort_naive<<<grid, block>>>(d_in, d_out, n);
        double naive_us = gt.stop() * 1e3 / reps;

        rank_sort_tiled<TILE><<<grid, block>>>(d_in, d_out, n); CUDA_CHECK_KERNEL();
        gt.start();
        for (int r = 0; r < reps; r++) rank_sort_tiled<TILE><<<grid, block>>>(d_in, d_out, n);
        double tiled_us = gt.stop() * 1e3 / reps;

        // End to end, as a host program sees it: copy in, sort, copy out.
        gt.start();
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));
        rank_sort_tiled<TILE><<<grid, block>>>(d_in, d_out, n);
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        double e2e_us = gt.stop() * 1e3;
        bool ok = (out == ref);

        // A better algorithm: thrust::sort is a radix sort, O(n) work per key bit.
        CUDA_CHECK(cudaMemcpy(d_out, h.data(), bytes, cudaMemcpyHostToDevice));
        thrust::device_ptr<int> p(d_out);
        thrust::sort(p, p + n);
        CUDA_CHECK(cudaMemcpy(d_out, h.data(), bytes, cudaMemcpyHostToDevice));
        gt.start();
        thrust::sort(p, p + n);
        double thrust_us = gt.stop() * 1e3;

        char cpu_s[32];
        if (cpu_us < 0) snprintf(cpu_s, sizeof cpu_s, "skipped");
        else snprintf(cpu_s, sizeof cpu_s, "%.1f", cpu_us);
        printf("%8d %12s %12.1f %12.1f %14.1f %12.1f %14.1f %8s\n", n, cpu_s, naive_us, tiled_us, e2e_us,
               thrust_us, (double)n * n / tiled_us / 1e3, ok ? "yes" : "NO");
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }
    printf("\nThe C* simulator times the same algorithm at n = 256 and 1000 (1 time unit ~ 1 ns).\n");
    return 0;
}
