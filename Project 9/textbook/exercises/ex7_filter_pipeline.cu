// Exercise 7: a filtering pipeline. Apply the 3x3 averaging filter P times in a row on the
// GPU before copying the image back, and compare end to end with one CPU core doing the
// same P passes. With P = 1 the PCIe copies dominate (Amdahl's sequential part); with P = 20
// they are paid once for 20 passes of work.
//
// Usage: ./ex7_filter_pipeline [passes=20]
#include "cuda_utils.h"
#include <vector>

__constant__ int c_filter[9];

static void filter_cpu(const int *in, int *out, int n) {
    for (int i = 1; i < n - 1; i++)
        for (int j = 1; j < n - 1; j++) {
            int s = 0;
            for (int u = -1; u <= 1; u++)
                for (int v = -1; v <= 1; v++) s += in[(i + u) * n + (j + v)];
            out[i * n + j] = s / 9;
        }
}

// tb06's filter_shared with R = 1.
template <int BX, int BY>
__global__ void filter_shared(const int *in, int *out, int n) {
    __shared__ int tile[BY + 2][BX + 2];
    int x0 = blockIdx.x * BX - 1, y0 = blockIdx.y * BY - 1;
    for (int ty = threadIdx.y; ty < BY + 2; ty += BY)
        for (int tx = threadIdx.x; tx < BX + 2; tx += BX) {
            int gy = y0 + ty, gx = x0 + tx;
            tile[ty][tx] = (gy >= 0 && gy < n && gx >= 0 && gx < n) ? in[gy * n + gx] : 0;
        }
    __syncthreads();
    int j = blockIdx.x * BX + threadIdx.x, i = blockIdx.y * BY + threadIdx.y;
    if (i < 1 || j < 1 || i >= n - 1 || j >= n - 1) return;
    int s = 0;
    #pragma unroll
    for (int u = 0; u <= 2; u++)
        #pragma unroll
        for (int v = 0; v <= 2; v++) s += c_filter[u * 3 + v] * tile[threadIdx.y + u][threadIdx.x + v];
    out[i * n + j] = s / 9;
}

int main(int argc, char **argv) {
    int passes = arg_int(argc, argv, 1, 20);
    const int box[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    CUDA_CHECK(cudaMemcpyToSymbol(c_filter, box, sizeof(box)));
    const int BX = 32, BY = 8;
    printf("3x3 averaging filter applied P times; the image stays on the GPU between passes.\n");
    printf("Times in ms. End to end = copy in + P kernels + copy out.\n");
    printf("%6s %4s %12s %12s %12s %12s %12s %10s %8s\n", "n", "P", "CPU 1 core", "copy in", "P kernels",
           "copy out", "end to end", "speedup", "correct");
    for (int n : {1280, 4096, 8192}) {
        size_t npx = (size_t)n * n, bytes = npx * sizeof(int);
        std::vector<int> h(npx);
        srand(4);
        for (size_t p = 0; p < npx; p++) h[p] = rand() % 256;
        int *d_a, *d_b;
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        dim3 block(BX, BY), grid((n + BX - 1) / BX, (n + BY - 1) / BY);
        for (int P : {1, passes}) {
            // CPU: P passes, ping-pong between two buffers (the second starts at zero, as on the GPU)
            std::vector<int> a = h, b(npx, 0);
            CpuTimer ct; ct.start();
            for (int p = 0; p < P; p++) { filter_cpu(a.data(), b.data(), n); std::swap(a, b); }
            double cpu_ms = ct.stop();

            std::vector<int> out(npx);
            CUDA_CHECK(cudaMemset(d_b, 0, bytes));
            filter_shared<BX, BY><<<grid, block>>>(d_a, d_b, n);       // warm-up
            CUDA_CHECK_KERNEL();
            CUDA_CHECK(cudaMemset(d_b, 0, bytes));
            GpuTimer t;
            t.start();
            CUDA_CHECK(cudaMemcpy(d_a, h.data(), bytes, cudaMemcpyHostToDevice));
            float in_ms = t.stop();
            int *src = d_a, *dst = d_b;
            t.start();
            for (int p = 0; p < P; p++) {
                filter_shared<BX, BY><<<grid, block>>>(src, dst, n);
                std::swap(src, dst);
            }
            float k_ms = t.stop();
            t.start();
            CUDA_CHECK(cudaMemcpy(out.data(), src, bytes, cudaMemcpyDeviceToHost));
            float out_ms = t.stop();
            CUDA_CHECK_KERNEL();
            double e2e = in_ms + k_ms + out_ms;
            printf("%6d %4d %12.2f %12.2f %12.3f %12.2f %12.2f %9.1fx %8s\n", n, P, cpu_ms, in_ms, k_ms, out_ms,
                   e2e, cpu_ms / e2e, out == a ? "yes" : "NO");
        }
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
    }
    return 0;
}
