// Exercise 1: rank sort with grouping (textbook Section 2.1.2).
//
// rank_sort_tiled (tb01) gives each thread one element: for every value it loads from the
// shared tile it does one comparison, so it issues one shared-memory load per comparison.
// Here each thread ranks G elements. A value loaded from the tile is compared with all G of
// the thread's keys, which sit in registers: G comparisons per shared load, and the block
// covers G times as many elements, so the tile loads are amortized G times further.
// The cost: G times fewer threads (less parallelism to hide latency) and G registers of state.
//
// Usage: ./ex1_rank_sort_grouped [log2_n=16]
#include "cuda_utils.h"
#include <algorithm>
#include <vector>

#define TILE 256

// Original one-element-per-thread version (identical to tb01's rank_sort_tiled).
__global__ void rank_sort_tiled(const int *values, int *final_, int n) {
    __shared__ int tile[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int testval = (i < n) ? values[i] : 0, rank = 0;
    for (int base = 0; base < n; base += TILE) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = (j < n) ? values[j] : 0;
        __syncthreads();
        int m = min(TILE, n - base);
        #pragma unroll 8
        for (int t = 0; t < m; t++) {
            int v = tile[t];
            rank += (v < testval) | ((v == testval) & (base + t < i));
        }
        __syncthreads();
    }
    if (i < n) final_[rank] = testval;
}

// Grouped: thread k of block b ranks elements b*TILE*G + k + g*TILE, g = 0..G-1, so the G
// loads of each warp are still coalesced (consecutive threads, consecutive addresses).
template <int G>
__global__ void rank_sort_grouped(const int *values, int *final_, int n) {
    __shared__ int tile[TILE];
    int first = blockIdx.x * TILE * G + threadIdx.x;
    int key[G], idx[G], rank[G];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        idx[g] = first + g * TILE;
        key[g] = idx[g] < n ? values[idx[g]] : 0;
        rank[g] = 0;
    }
    for (int base = 0; base < n; base += TILE) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = (j < n) ? values[j] : 0;
        __syncthreads();
        int m = min(TILE, n - base);
        #pragma unroll 4
        for (int t = 0; t < m; t++) {
            int v = tile[t];                               // one shared load ...
            #pragma unroll
            for (int g = 0; g < G; g++)                    // ... G comparisons
                rank[g] += (v < key[g]) | ((v == key[g]) & (base + t < idx[g]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < G; g++)
        if (idx[g] < n) final_[rank[g]] = key[g];
}

template <int G>
static double time_grouped(const int *d_in, int *d_out, int n, int reps) {
    int grid = (n + TILE * G - 1) / (TILE * G);
    rank_sort_grouped<G><<<grid, TILE>>>(d_in, d_out, n);
    CUDA_CHECK_KERNEL();
    GpuTimer gt;
    gt.start();
    for (int r = 0; r < reps; r++) rank_sort_grouped<G><<<grid, TILE>>>(d_in, d_out, n);
    return gt.stop() * 1e3 / reps;
}

int main(int argc, char **argv) {
    int n = 1 << arg_int(argc, argv, 1, 16);
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    std::vector<int> h(n), ref(n), out(n);
    srand(1);
    for (int i = 0; i < n; i++) h[i] = rand() % 1000000;
    ref = h;
    std::sort(ref.begin(), ref.end());

    int *d_in, *d_out;
    size_t bytes = n * sizeof(int);
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));
    const int reps = 20;

    printf("Rank sort with grouping, n = %d (%d SMs). Kernel times in microseconds, mean of %d launches.\n",
           n, sms, reps);
    printf("%-22s %8s %8s %12s %14s %10s %8s\n", "version", "G", "blocks", "time (us)", "Gcompares/s",
           "vs tiled", "correct");

    auto check = [&]() {
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(d_out, 0, bytes));
        return out == ref;
    };

    int grid1 = (n + TILE - 1) / TILE;
    rank_sort_tiled<<<grid1, TILE>>>(d_in, d_out, n);
    CUDA_CHECK_KERNEL();
    GpuTimer gt;
    gt.start();
    for (int r = 0; r < reps; r++) rank_sort_tiled<<<grid1, TILE>>>(d_in, d_out, n);
    double tiled_us = gt.stop() * 1e3 / reps;
    bool ok = check();
    printf("%-22s %8d %8d %12.1f %14.1f %9.2fx %8s\n", "rank_sort_tiled (tb01)", 1, grid1, tiled_us,
           (double)n * n / tiled_us / 1e3, 1.0, ok ? "yes" : "NO");

    struct { int G; double (*f)(const int *, int *, int, int); } vs[] = {
        {1, time_grouped<1>}, {2, time_grouped<2>}, {4, time_grouped<4>},
        {8, time_grouped<8>}, {16, time_grouped<16>}, {32, time_grouped<32>},
    };
    for (auto &v : vs) {
        double us = v.f(d_in, d_out, n, reps);
        ok = check();
        int blocks = (n + TILE * v.G - 1) / (TILE * v.G);
        printf("%-22s %8d %8d %12.1f %14.1f %9.2fx %8s\n", "rank_sort_grouped", v.G, blocks, us,
               (double)n * n / us / 1e3, tiled_us / us, ok ? "yes" : "NO");
    }
    printf("\nblocks < %d means fewer blocks than SMs: some SMs sit idle.\n", sms);
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
