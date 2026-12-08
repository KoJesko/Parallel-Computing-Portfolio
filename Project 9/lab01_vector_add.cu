// Lab 1: From forall to a CUDA kernel -- vector addition, block size and Amdahl's law.
//
// C* (textbook ch. 2):   forall i = 1 to n do  c[i] = a[i] + b[i];
// CUDA:                  vadd<<<blocks, threads>>>(a, b, c, n);  one thread per i
//
// The program times every stage separately (host->device copy, kernel, device->host
// copy) so you can see which part of the end-to-end time is "sequential" overhead.
//
// Usage: ./lab01_vector_add [log2(n)=26] [threads_per_block=256]
#include "cuda_utils.h"

// One thread per element: the direct analogue of a forall with n processes.
__global__ void vadd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) c[i] = a[i] + b[i];                    // guard: last block may be partial
}

// Grid-stride loop: a fixed number of threads, each handling several elements.
// This is the textbook's process grouping (section 2.1.2): coarser granularity,
// fewer threads to create and schedule.
__global__ void vadd_grid_stride(const float *a, const float *b, float *c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        c[i] = a[i] + b[i];
}

int main(int argc, char **argv) {
    int log_n = arg_int(argc, argv, 1, 26);
    int threads = arg_int(argc, argv, 2, 256);
    int n = 1 << log_n;
    size_t bytes = (size_t)n * sizeof(float);

    float *a = (float *)malloc(bytes), *b = (float *)malloc(bytes);
    float *c = (float *)malloc(bytes), *ref = (float *)malloc(bytes);
    fill_random(a, n, 1);
    fill_random(b, n, 2);
    memset(c, 0, bytes);      // touch c now, so its page faults are not timed in the copy back

    // Sequential baseline on one CPU core.
    CpuTimer ct;
    ct.start();
    for (int i = 0; i < n; i++) ref[i] = a[i] + b[i];
    double cpu_ms = ct.stop();

    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    CUDA_CHECK(cudaMalloc(&dc, bytes));

    GpuTimer t;
    t.start();
    CUDA_CHECK(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice));
    float h2d_ms = t.stop();

    int blocks = (n + threads - 1) / threads;
    vadd<<<blocks, threads>>>(da, db, dc, n);          // warm-up: first launch pays setup costs
    CUDA_CHECK_KERNEL();

    const int reps = 200;             // 10 in the original; 200 averages out desktop/compositor noise
    t.start();
    for (int r = 0; r < reps; r++) vadd<<<blocks, threads>>>(da, db, dc, n);
    float kernel_ms = t.stop() / reps;
    CUDA_CHECK_KERNEL();

    t.start();
    CUDA_CHECK(cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost));
    float d2h_ms = t.stop();

    for (int i = 0; i < n; i++)
        if (c[i] != ref[i]) { printf("Mismatch at %d: %f vs %f\n", i, c[i], ref[i]); return 1; }

    // Grid-stride version with just enough blocks to fill the GPU a few times over.
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    int gs_blocks = sms * 8;
    CUDA_CHECK(cudaMemset(dc, 0, bytes));
    t.start();
    for (int r = 0; r < reps; r++) vadd_grid_stride<<<gs_blocks, threads>>>(da, db, dc, n);
    float gs_ms = t.stop() / reps;
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
        if (c[i] != ref[i]) { printf("Grid-stride mismatch at %d\n", i); return 1; }

    double moved = 3.0 * bytes;                         // read a, read b, write c
    double peak = peak_bandwidth_gbs(dev);
    double total_gpu = h2d_ms + kernel_ms + d2h_ms;

    printf("n = 2^%d = %d floats (%.0f MB per array), %d threads/block, %d blocks\n",
           log_n, n, bytes / 1e6, threads, blocks);
    printf("CPU (1 core)                : %8.2f ms\n", cpu_ms);
    printf("Host->device copy (a, b)    : %8.2f ms  (%.1f GB/s over PCIe)\n", h2d_ms, 2.0 * bytes / h2d_ms / 1e6);
    printf("Kernel, one thread/element  : %8.3f ms  (%.0f GB/s = %.0f%% of %.0f GB/s peak)\n",
           kernel_ms, moved / kernel_ms / 1e6, 100.0 * moved / kernel_ms / 1e6 / peak, peak);
    printf("Kernel, grid-stride (%4d b) : %8.3f ms  (%.0f GB/s)\n", gs_blocks, gs_ms, moved / gs_ms / 1e6);
    printf("Device->host copy (c)       : %8.2f ms\n", d2h_ms);
    printf("Speedup, kernel only        : %8.1fx\n", cpu_ms / kernel_ms);
    printf("Speedup, including copies   : %8.2fx   <- Amdahl: the copies are the 'sequential' part\n",
           cpu_ms / total_gpu);
    printf("Result check                : PASSED\n");

    cudaFree(da); cudaFree(db); cudaFree(dc);
    free(a); free(b); free(c); free(ref);
    return 0;
}
