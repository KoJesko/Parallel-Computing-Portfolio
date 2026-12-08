// Lab 7: Feeding the GPU -- pinned memory and overlapping copies with computation.
//
// Textbook links: pipeline parallelism (4.3) and overlapping communication with
// computation (9.2.5). The PCIe link between host and GPU is ~20x slower than the GPU's
// own memory, so for streaming workloads the copies dominate unless they overlap with
// kernels. Part A compares pageable and pinned (page-locked) host memory. Part B splits
// the work into chunks and pipelines copy-in / compute / copy-out across CUDA streams.
//
// Usage: ./lab07_streams [log2(n)=26] [work_per_element=40]
#include "cuda_utils.h"

// A deliberately compute-heavy element-wise kernel so that compute time is comparable
// to copy time; `work` controls the number of math operations per element.
__global__ void heavy(const float *in, float *out, int n, int work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        for (int k = 0; k < work; k++) x = sinf(x) * 0.5f + cosf(x) * 0.5f;
        out[i] = x;
    }
}

int main(int argc, char **argv) {
    int log_n = arg_int(argc, argv, 1, 26);
    int work = arg_int(argc, argv, 2, 40);
    int n = 1 << log_n;
    size_t bytes = (size_t)n * sizeof(float);
    GpuTimer t;

    float *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));

    // ---------------- Part A: pageable vs pinned ----------------
    float *pageable = (float *)malloc(bytes);
    float *pinnedIn, *pinnedOut;
    CUDA_CHECK(cudaMallocHost(&pinnedIn, bytes));      // page-locked: the GPU can DMA directly
    CUDA_CHECK(cudaMallocHost(&pinnedOut, bytes));
    fill_random(pageable, n, 5);
    memcpy(pinnedIn, pageable, bytes);

    CUDA_CHECK(cudaMemcpy(dIn, pageable, bytes, cudaMemcpyHostToDevice));   // warm-up
    t.start(); CUDA_CHECK(cudaMemcpy(dIn, pageable, bytes, cudaMemcpyHostToDevice)); float pg_ms = t.stop();
    t.start(); CUDA_CHECK(cudaMemcpy(dIn, pinnedIn, bytes, cudaMemcpyHostToDevice)); float pn_ms = t.stop();
    printf("Part A: host->device copy of %.0f MB\n", bytes / 1e6);
    printf("  pageable malloc()      : %7.2f ms  %6.2f GB/s\n", pg_ms, bytes / pg_ms / 1e6);
    printf("  pinned cudaMallocHost(): %7.2f ms  %6.2f GB/s\n", pn_ms, bytes / pn_ms / 1e6);

    // ---------------- Part B: serial vs pipelined ----------------
    const int threads = 256;
    heavy<<<(n + threads - 1) / threads, threads>>>(dIn, dOut, n, work);
    CUDA_CHECK_KERNEL();

    t.start();
    CUDA_CHECK(cudaMemcpy(dIn, pinnedIn, bytes, cudaMemcpyHostToDevice));
    heavy<<<(n + threads - 1) / threads, threads>>>(dIn, dOut, n, work);
    CUDA_CHECK(cudaMemcpy(pinnedOut, dOut, bytes, cudaMemcpyDeviceToHost));
    float serial_ms = t.stop();
    CUDA_CHECK_KERNEL();
    float *ref = (float *)malloc(bytes);
    memcpy(ref, pinnedOut, bytes);

    t.start();
    heavy<<<(n + threads - 1) / threads, threads>>>(dIn, dOut, n, work);
    float kernel_ms = t.stop();

    printf("\nPart B: copy in -> compute (%d sin/cos steps per element) -> copy out\n", work);
    printf("  kernel alone            : %7.2f ms\n", kernel_ms);
    printf("  serial (1 stream)       : %7.2f ms\n", serial_ms);

    for (int nstreams = 2; nstreams <= 8; nstreams *= 2) {
        int chunk = n / nstreams;                       // n is a power of two
        size_t cbytes = (size_t)chunk * sizeof(float);
        cudaStream_t s[8];
        for (int k = 0; k < nstreams; k++) CUDA_CHECK(cudaStreamCreate(&s[k]));
        memset(pinnedOut, 0, bytes);

        t.start();
        for (int k = 0; k < nstreams; k++) {
            size_t off = (size_t)k * chunk;
            // Within one stream these three steps run in order; different streams overlap,
            // so chunk k's kernel runs while chunk k+1 is being copied in.
            CUDA_CHECK(cudaMemcpyAsync(dIn + off, pinnedIn + off, cbytes, cudaMemcpyHostToDevice, s[k]));
            heavy<<<(chunk + threads - 1) / threads, threads, 0, s[k]>>>(dIn + off, dOut + off, chunk, work);
            CUDA_CHECK(cudaMemcpyAsync(pinnedOut + off, dOut + off, cbytes, cudaMemcpyDeviceToHost, s[k]));
        }
        float ms = t.stop();                            // event on stream 0 waits for all (legacy default stream)
        CUDA_CHECK_KERNEL();
        bool ok = memcmp(pinnedOut, ref, bytes) == 0;
        printf("  pipelined, %d streams    : %7.2f ms  (%.2fx vs serial) %s\n", nstreams, ms, serial_ms / ms, ok ? "ok" : "WRONG");
        for (int k = 0; k < nstreams; k++) CUDA_CHECK(cudaStreamDestroy(s[k]));
    }
    printf("\nTip: run 'nsys profile --stats=true ./bin/lab07_streams' and open the report to see the overlap.\n");

    cudaFreeHost(pinnedIn); cudaFreeHost(pinnedOut); free(pageable); free(ref);
    cudaFree(dIn); cudaFree(dOut);
    return 0;
}
