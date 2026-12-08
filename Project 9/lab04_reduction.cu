// Lab 4: Parallel reduction (sum) -- aggregation, hot spots, divergence and warps.
//
// Textbook links: memory hot spots (3.6), atomic operations (5.1), parallel aggregation
// with a tournament tree (6.4, 6.6). Five versions of sum = x[0] + ... + x[n-1]:
//   1. atomic_all     : every thread atomicAdds into ONE global variable -- a hot spot
//   2. tree_divergent : shared-memory tree; active threads are scattered across warps
//   3. tree_sequential: shared-memory tree; active threads packed into the first warps
//   4. warp_shuffle   : last 32 values combined with register-to-register shuffles
//   5. grid_stride    : each thread first adds many elements in a register (coarsening)
// Versions 2-5 finish with ONE atomicAdd per block.
//
// Usage: ./lab04_reduction [log2(n)=24]
#include "cuda_utils.h"

#define BLOCK 256

__global__ void reduce_atomic_all(const float *x, float *sum, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(sum, x[i]);              // n atomics serialized on one address
}

__global__ void reduce_tree_divergent(const float *x, float *sum, int n) {
    __shared__ float s[BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0)              // threads 0,2,4,... then 0,4,8,...:
            s[tid] += s[tid + stride];            // every warp stays partly active
        __syncthreads();
    }
    if (tid == 0) atomicAdd(sum, s[0]);
}

__global__ void reduce_tree_sequential(const float *x, float *sum, int n) {
    __shared__ float s[BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];   // threads 0..stride-1: whole warps idle
        __syncthreads();
    }
    if (tid == 0) atomicAdd(sum, s[0]);
}

// Sum across the 32 lanes of a warp using shuffles: no shared memory, no __syncthreads.
__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;                                      // lane 0 holds the warp's total
}

// Block total: each warp reduces itself, warp leaders meet in shared memory, warp 0 finishes.
__device__ float block_sum(float v) {
    __shared__ float warp_totals[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) warp_totals[warp] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nwarps) ? warp_totals[lane] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    return v;                                      // valid in thread 0
}

__global__ void reduce_warp_shuffle(const float *x, float *sum, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = block_sum((i < n) ? x[i] : 0.0f);
    if (threadIdx.x == 0) atomicAdd(sum, v);
}

__global__ void reduce_grid_stride(const float *x, float *sum, int n) {
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        v += x[i];                                 // sequential work per thread, in a register
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAdd(sum, v);
}

int main(int argc, char **argv) {
    int log_n = arg_int(argc, argv, 1, 24);
    int n = 1 << log_n;
    size_t bytes = (size_t)n * sizeof(float);
    float *x = (float *)malloc(bytes);
    fill_random(x, n, 7, 0.0f, 1.0f);

    CpuTimer ct;
    ct.start();
    double ref = 0.0;
    for (int i = 0; i < n; i++) ref += x[i];
    double cpu_ms = ct.stop();

    float *dx, *dsum;
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dsum, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice));

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int blocks = (n + BLOCK - 1) / BLOCK;
    int gs_blocks = sms * 8;
    double peak = peak_bandwidth_gbs();

    printf("Sum of n = 2^%d floats. CPU (1 core): %.2f ms, sum = %.6e\n", log_n, cpu_ms, ref);
    printf("%-22s %8s %9s %8s %10s\n", "kernel", "blocks", "time(ms)", "GB/s", "rel.err");

    struct { const char *name; void (*k)(const float *, float *, int); int b; } ks[] = {
        {"atomic_all",      reduce_atomic_all,      blocks},
        {"tree_divergent",  reduce_tree_divergent,  blocks},
        {"tree_sequential", reduce_tree_sequential, blocks},
        {"warp_shuffle",    reduce_warp_shuffle,    blocks},
        {"grid_stride",     reduce_grid_stride,     gs_blocks},
    };
    GpuTimer t;
    for (auto &k : ks) {
        const int reps = 5;
        float total_ms = 0.0f, result = 0.0f;
        for (int r = 0; r <= reps; r++) {          // r = 0 is a warm-up run
            CUDA_CHECK(cudaMemset(dsum, 0, sizeof(float)));
            t.start();
            k.k<<<k.b, BLOCK>>>(dx, dsum, n);
            float ms = t.stop();
            CUDA_CHECK_KERNEL();
            if (r > 0) total_ms += ms;
        }
        CUDA_CHECK(cudaMemcpy(&result, dsum, sizeof(float), cudaMemcpyDeviceToHost));
        float ms = total_ms / reps;
        printf("%-22s %8d %9.3f %8.1f %10.1e\n", k.name, k.b, ms, bytes / ms / 1e6,
               fabs(result - ref) / ref);
    }
    printf("Peak DRAM bandwidth: %.0f GB/s -- a good reduction is limited only by reading x once.\n", peak);
    printf("Speedup of grid_stride over CPU is in the last row's time vs %.2f ms.\n", cpu_ms);

    cudaFree(dx); cudaFree(dsum); free(x);
    return 0;
}
