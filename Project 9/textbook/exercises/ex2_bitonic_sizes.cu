// Exercise 2: bitonic sort granularity. tb02_bitonic_sort.cu with every size from 2^6 to 2^24,
// so time per element can be plotted against n around 2^10 (= 1024, the shared version's block).
//
// Textbook program 2: Bitonic Merge Sort (Lester, Section 4.6) on the GPU.
//
// C*:   one process per item; in each of the d(d+1)/2 binary-split steps a process sends
//       its item to its partner through a stream and keeps the smaller or larger item.
// CUDA: one thread per item. The partner's item is simply read from memory, and the
//       ordering that the streams provided comes from a barrier between steps:
//       - global version: one kernel launch per step (a launch boundary is a grid-wide barrier);
//       - shared version: once the partner distance j is below the block size, all the
//         remaining steps of a merge run in one kernel with __syncthreads() as the barrier.
//
// Usage: ./tb02_bitonic_sort [max_log2_n]   (default 24: sizes 2^6, 2^9, 2^16, 2^20, 2^24)
#include "cuda_utils.h"
#include <algorithm>
#include <vector>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

// One binary-split step for the whole list: partner = i XOR j; the merge size k decides
// the direction (bit "i" of the textbook pseudocode is the bit k of the index here).
__global__ void bitonic_step(int *key, int j, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int partner = i ^ j;
    if (i >= n || partner <= i) return;               // the lower index of each pair does the work
    bool ascending = (i & k) == 0;
    int a = key[i], b = key[partner];
    if ((a > b) == ascending) { key[i] = b; key[partner] = a; }
}

// All steps with partner distance j < BLOCK, for every k up to kmax, in shared memory.
template <int BLOCK>
__global__ void bitonic_shared(int *key, int k_start, int k_end, int n) {
    __shared__ int s[BLOCK];
    int base = blockIdx.x * BLOCK, t = threadIdx.x;
    s[t] = key[base + t];
    __syncthreads();
    for (int k = k_start; k <= k_end; k <<= 1) {
        int jstart = (k > BLOCK) ? BLOCK / 2 : k / 2;   // larger distances were done by bitonic_step
        for (int j = jstart; j > 0; j >>= 1) {
            int partner = t ^ j;
            if (partner > t) {
                bool ascending = ((base + t) & k) == 0;
                int a = s[t], b = s[partner];
                if ((a > b) == ascending) { s[t] = b; s[partner] = a; }
            }
            __syncthreads();                           // the barrier between binary-split steps
        }
    }
    key[base + t] = s[t];
}

static int launches;

static void sort_global(int *d, int n) {
    int block = 256, grid = (n + block - 1) / block;
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k / 2; j > 0; j >>= 1) { bitonic_step<<<grid, block>>>(d, j, k, n); launches++; }
}

static void sort_shared(int *d, int n) {
    const int B = 1024;
    if (n <= B) {                                      // whole list fits in one block
        bitonic_shared<B><<<1, n>>>(d, 2, n, n);       // (template B >= n; only n threads used)
        launches++;
        return;
    }
    int grid = n / B;
    bitonic_shared<B><<<grid, B>>>(d, 2, B, n); launches++;          // all merges up to size B
    for (int k = 2 * B; k <= n; k <<= 1) {
        for (int j = k / 2; j >= B; j >>= 1) { bitonic_step<<<n / 256, 256>>>(d, j, k, n); launches++; }
        bitonic_shared<B><<<grid, B>>>(d, k, k, n); launches++;      // the j < B tail of merge k
    }
}

int main(int argc, char **argv) {
    int max_log = arg_int(argc, argv, 1, 24);
    std::vector<int> logs;
    for (int l = 6; l <= 23; l++) logs.push_back(l);              // Exercise 2: every size
    if (max_log >= 24) logs.push_back(24);

    printf("Bitonic merge sort. Times in microseconds (GPU: mean of repeated sorts of the same input).\n");
    printf("%9s %8s %12s %13s %9s %13s %9s %14s %8s\n", "n", "steps", "CPU std::sort", "GPU global",
           "launches", "GPU shared", "launches", "thrust::sort", "correct");
    for (int lg : logs) {
        int n = 1 << lg;
        std::vector<int> h(n), ref, out(n);
        srand(2);
        for (int i = 0; i < n; i++) h[i] = rand();
        ref = h;
        CpuTimer ct; ct.start();
        std::sort(ref.begin(), ref.end());
        double cpu_us = ct.stop() * 1e3;

        size_t bytes = n * sizeof(int);
        int *d_src, *d;
        CUDA_CHECK(cudaMalloc(&d_src, bytes));
        CUDA_CHECK(cudaMalloc(&d, bytes));
        CUDA_CHECK(cudaMemcpy(d_src, h.data(), bytes, cudaMemcpyHostToDevice));
        int reps = lg <= 16 ? 50 : 5;
        GpuTimer gt;
        bool ok = true;

        double t_global = 0, t_shared = 0, t_thrust = 0;
        int l_global = 0, l_shared = 0;
        for (int r = 0; r < reps; r++) {
            CUDA_CHECK(cudaMemcpy(d, d_src, bytes, cudaMemcpyDeviceToDevice));
            launches = 0; gt.start(); sort_global(d, n); t_global += gt.stop(); l_global = launches;
        }
        CUDA_CHECK(cudaMemcpy(out.data(), d, bytes, cudaMemcpyDeviceToHost));
        ok &= (out == ref);
        for (int r = 0; r < reps; r++) {
            CUDA_CHECK(cudaMemcpy(d, d_src, bytes, cudaMemcpyDeviceToDevice));
            launches = 0; gt.start(); sort_shared(d, n); t_shared += gt.stop(); l_shared = launches;
        }
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(out.data(), d, bytes, cudaMemcpyDeviceToHost));
        ok &= (out == ref);
        thrust::device_ptr<int> p(d);
        for (int r = 0; r < reps; r++) {
            CUDA_CHECK(cudaMemcpy(d, d_src, bytes, cudaMemcpyDeviceToDevice));
            gt.start(); thrust::sort(p, p + n); t_thrust += gt.stop();
        }
        printf("%9d %8d %12.1f %13.1f %9d %13.1f %9d %14.1f %8s\n", n, lg * (lg + 1) / 2, cpu_us,
               t_global * 1e3 / reps, l_global, t_shared * 1e3 / reps, l_shared, t_thrust * 1e3 / reps,
               ok ? "yes" : "NO");
        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d));
    }
    printf("\nThe C* simulator times the same algorithm at n = 64 and 512 (1 time unit ~ 1 ns).\n");
    return 0;
}
