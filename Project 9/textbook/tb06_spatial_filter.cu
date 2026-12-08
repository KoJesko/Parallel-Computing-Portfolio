// Textbook program 6: Spatial filtering of an image (Lester, Section 10.4, Figures 10.3 and 10.4).
//
// C* + MPI (Fig. 10.4): process 0 sends each process a block of m rows plus one halo row
//       above and below; each process filters its rows; the rows are sent back and assembled.
// CUDA: one thread per output pixel, and the image never leaves GPU memory between steps.
//       global   -- filter weights and pixels read from global memory (the sequential loop as is)
//       constant -- filter weights in __constant__ memory: every thread of a warp reads the same
//                   weight at the same time, which the constant cache broadcasts
//       shared   -- each block copies its tile plus a halo of R pixels into shared memory, the
//                   on-chip version of "send each process its rows plus the boundary rows"
//
// Filters: the 3x3 averaging filter and the 5x5 pyramid filter of Figure 10.3.
// Usage: ./tb06_spatial_filter [max_n]   (default 8192: images 256, 1280, 4096, 8192 pixels square)
#include "cuda_utils.h"
#include <vector>

#define MAXR 2                                     // largest filter radius (5x5)
__constant__ int c_filter[(2 * MAXR + 1) * (2 * MAXR + 1)];

static void filter_cpu(const int *in, int *out, int n, const int *w, int r, int div) {
    int k = 2 * r + 1;
    for (int i = r; i < n - r; i++)
        for (int j = r; j < n - r; j++) {
            int s = 0;
            for (int u = -r; u <= r; u++)
                for (int v = -r; v <= r; v++) s += w[(u + r) * k + (v + r)] * in[(i + u) * n + (j + v)];
            out[i * n + j] = s / div;
        }
}

__global__ void filter_global(const int *in, int *out, int n, const int *w, int r, int div) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < r || j < r || i >= n - r || j >= n - r) return;
    int k = 2 * r + 1, s = 0;
    for (int u = -r; u <= r; u++)
        for (int v = -r; v <= r; v++) s += w[(u + r) * k + (v + r)] * in[(i + u) * n + (j + v)];
    out[i * n + j] = s / div;
}

template <int R>
__global__ void filter_constant(const int *in, int *out, int n, int div) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < R || j < R || i >= n - R || j >= n - R) return;
    int s = 0;
    #pragma unroll
    for (int u = -R; u <= R; u++)
        #pragma unroll
        for (int v = -R; v <= R; v++) s += c_filter[(u + R) * (2 * R + 1) + (v + R)] * in[(i + u) * n + (j + v)];
    out[i * n + j] = s / div;
}

// BX x BY output pixels per block; the block loads (BX+2R) x (BY+2R) input pixels.
template <int R, int BX, int BY>
__global__ void filter_shared(const int *in, int *out, int n, int div) {
    __shared__ int tile[BY + 2 * R][BX + 2 * R];
    int x0 = blockIdx.x * BX - R, y0 = blockIdx.y * BY - R;     // tile origin, including halo
    for (int ty = threadIdx.y; ty < BY + 2 * R; ty += BY)
        for (int tx = threadIdx.x; tx < BX + 2 * R; tx += BX) {
            int gy = y0 + ty, gx = x0 + tx;
            tile[ty][tx] = (gy >= 0 && gy < n && gx >= 0 && gx < n) ? in[gy * n + gx] : 0;
        }
    __syncthreads();
    int j = blockIdx.x * BX + threadIdx.x, i = blockIdx.y * BY + threadIdx.y;
    if (i < R || j < R || i >= n - R || j >= n - R) return;
    int s = 0;
    #pragma unroll
    for (int u = 0; u <= 2 * R; u++)
        #pragma unroll
        for (int v = 0; v <= 2 * R; v++) s += c_filter[u * (2 * R + 1) + v] * tile[threadIdx.y + u][threadIdx.x + v];
    out[i * n + j] = s / div;
}

template <int R>
static void run(const char *name, const int *w, int div, const std::vector<int> &sizes) {
    const int k = 2 * R + 1;
    CUDA_CHECK(cudaMemcpyToSymbol(c_filter, w, k * k * sizeof(int)));
    printf("\n%s filter (%dx%d, divisor %d). Times in microseconds.\n", name, k, k, div);
    printf("%6s %12s %10s %10s %10s %11s %14s %10s %8s\n", "n", "CPU 1 core", "global", "constant", "shared",
           "Mpixels/s", "shared+copies", "speedup", "correct");
    for (int n : sizes) {
        size_t npx = (size_t)n * n, bytes = npx * sizeof(int);
        std::vector<int> h(npx), ref(npx, 0), out(npx, 0);
        srand(4);
        for (size_t p = 0; p < npx; p++) h[p] = rand() % 256;
        CpuTimer ct; ct.start();
        filter_cpu(h.data(), ref.data(), n, w, R, div);
        double cpu_us = ct.stop() * 1e3;

        int *d_in, *d_out, *d_w;
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_out, bytes));
        CUDA_CHECK(cudaMalloc(&d_w, k * k * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, w, k * k * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0, bytes));
        const int BX = 32, BY = 8;
        dim3 block(BX, BY), grid((n + BX - 1) / BX, (n + BY - 1) / BY);
        int reps = n <= 1280 ? 200 : 20;
        GpuTimer gt;
        double t[3];
        for (int v = 0; v < 3; v++) {
            auto launch = [&]() {
                if (v == 0) filter_global<<<grid, block>>>(d_in, d_out, n, d_w, R, div);
                if (v == 1) filter_constant<R><<<grid, block>>>(d_in, d_out, n, div);
                if (v == 2) filter_shared<R, BX, BY><<<grid, block>>>(d_in, d_out, n, div);
            };
            launch(); CUDA_CHECK_KERNEL();
            gt.start();
            for (int r = 0; r < reps; r++) launch();
            t[v] = gt.stop() * 1e3 / reps;
        }
        gt.start();
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));
        filter_shared<R, BX, BY><<<grid, block>>>(d_in, d_out, n, div);
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        double e2e = gt.stop() * 1e3;
        bool ok = (out == ref);
        printf("%6d %12.1f %10.1f %10.1f %10.1f %11.0f %14.1f %9.0fx %8s\n", n, cpu_us, t[0], t[1], t[2],
               npx / t[2], e2e, cpu_us / t[2], ok ? "yes" : "NO");
        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_w));
    }
}

int main(int argc, char **argv) {
    int max_n = arg_int(argc, argv, 1, 8192);
    std::vector<int> sizes = {64, 256, 1280, 4096};
    if (max_n >= 8192) sizes.push_back(8192);
    const int box[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int pyramid[25] = {1, 2, 3, 2, 1, 2, 4, 6, 4, 2, 3, 6, 9, 6, 3, 2, 4, 6, 4, 2, 1, 2, 3, 2, 1};
    run<1>("3x3 averaging", box, 9, sizes);
    run<2>("5x5 pyramid (Figure 10.3)", pyramid, 81, sizes);
    printf("\nThe C* simulator runs the 3x3 filter at n = 64 and 256 (one process per row);\n"
           "Figure 10.4 uses n = 1280 on a 128-processor hypercube.\n");
    return 0;
}
