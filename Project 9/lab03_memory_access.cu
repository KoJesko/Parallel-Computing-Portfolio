// Lab 3: Memory access patterns -- coalescing and shared-memory bank conflicts.
//
// Part A: strided reads. A warp's 32 loads are combined ("coalesced") into as few 32-byte
//         DRAM sectors as possible. Stride 1 uses every byte fetched; stride 32 uses 1/8
//         of each sector, so useful bandwidth collapses.
// Part B: matrix transpose. The naive kernel reads rows (coalesced) but writes columns
//         (strided). Staging a tile in shared memory makes both sides coalesced. Shared
//         memory is split into 32 banks, like the interleaved memory modules of textbook
//         section 3.3: a [32][32] tile read by column puts all 32 threads in ONE bank;
//         padding the row to 33 spreads them over all 32 banks.
//
// Usage: ./lab03_memory_access [log2(n)=24] [transpose_dim=4096]
#include "cuda_utils.h"

__global__ void strided_copy(const float *in, float *out, int n, int stride) {
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * stride;
    if (i < n) out[i] = in[i];
}

__global__ void offset_copy(const float *in, float *out, int n, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + offset;   // misaligned start
    if (i < n) out[i] = in[i];
}

#define TILE 32
#define ROWS 8      // a 32 x 8 thread block moves a 32 x 32 tile, 4 elements per thread

// Plain copy with the same access shape as the transposes: the upper bound to aim for.
__global__ void copy2d(const float *in, float *out, int n) {
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) out[(y + j) * n + x] = in[(y + j) * n + x];
}

// Coalesced reads, strided writes: consecutive threads write addresses n floats apart.
__global__ void transpose_naive(const float *in, float *out, int n) {
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) out[x * n + (y + j)] = in[(y + j) * n + x];
}

// Both sides coalesced through a shared tile. PAD = 0 gives 32-way bank conflicts when
// the tile is read by column; PAD = 1 removes them.
template <int PAD>
__global__ void transpose_shared(const float *in, float *out, int n) {
    __shared__ float tile[TILE][TILE + PAD];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * n + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;      // swap the block's coordinates
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
}

int main(int argc, char **argv) {
    int log_n = arg_int(argc, argv, 1, 24);
    int dim = arg_int(argc, argv, 2, 4096);
    int n = 1 << log_n;
    double peak = peak_bandwidth_gbs();
    GpuTimer t;
    const int reps = 20;

    // ---------------- Part A ----------------
    float *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMemset(din, 0, (size_t)n * sizeof(float)));
    printf("Part A: strided copy over a %d MB array (peak %.0f GB/s)\n", (int)((size_t)n * 4 / 1000000), peak);
    printf("  stride  elements   time(ms)  useful GB/s   efficiency\n");
    for (int stride = 1; stride <= 32; stride *= 2) {
        int count = n / stride, threads = 256, blocks = (count + threads - 1) / threads;
        strided_copy<<<blocks, threads>>>(din, dout, n, stride); CUDA_CHECK_KERNEL();
        t.start();
        for (int r = 0; r < reps; r++) strided_copy<<<blocks, threads>>>(din, dout, n, stride);
        float ms = t.stop() / reps;
        double gbs = 2.0 * count * sizeof(float) / ms / 1e6;     // bytes actually wanted
        printf("  %6d %10d %10.3f %12.1f %11.1f%%\n", stride, count, ms, gbs, 100.0 * gbs / peak);
    }
    printf("\n  offset  time(ms)  GB/s     (misaligned starts cost far less than strides)\n");
    for (int offset = 0; offset <= 32; offset += 8) {
        int threads = 256, blocks = (n - offset + threads - 1) / threads;
        offset_copy<<<blocks, threads>>>(din, dout, n, offset); CUDA_CHECK_KERNEL();
        t.start();
        for (int r = 0; r < reps; r++) offset_copy<<<blocks, threads>>>(din, dout, n, offset);
        float ms = t.stop() / reps;
        printf("  %6d %9.3f %7.1f\n", offset, ms, 2.0 * (n - offset) * sizeof(float) / ms / 1e6);
    }
    cudaFree(din); cudaFree(dout);

    // ---------------- Part B ----------------
    size_t elems = (size_t)dim * dim, bytes = elems * sizeof(float);
    float *h = (float *)malloc(bytes), *ho = (float *)malloc(bytes);
    for (size_t i = 0; i < elems; i++) h[i] = (float)i;
    float *dA, *dB;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    dim3 block(TILE, ROWS), grid((dim + TILE - 1) / TILE, (dim + TILE - 1) / TILE);

    printf("\nPart B: %d x %d matrix transpose (%.0f MB)\n", dim, dim, bytes / 1e6);
    printf("  kernel                          time(ms)    GB/s   check\n");
    struct { const char *name; void (*k)(const float *, float *, int); bool is_transpose; } ks[] = {
        {"copy (upper bound)",            copy2d,              false},
        {"transpose naive",               transpose_naive,     true},
        {"transpose shared, conflicts",   transpose_shared<0>, true},
        {"transpose shared, padded",      transpose_shared<1>, true},
    };
    for (auto &k : ks) {
        CUDA_CHECK(cudaMemset(dB, 0, bytes));
        k.k<<<grid, block>>>(dA, dB, dim); CUDA_CHECK_KERNEL();
        t.start();
        for (int r = 0; r < reps; r++) k.k<<<grid, block>>>(dA, dB, dim);
        float ms = t.stop() / reps;
        CUDA_CHECK(cudaMemcpy(ho, dB, bytes, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int r = 0; r < dim && ok; r++)
            for (int c = 0; c < dim; c++) {
                float want = k.is_transpose ? h[(size_t)c * dim + r] : h[(size_t)r * dim + c];
                if (ho[(size_t)r * dim + c] != want) { ok = false; break; }
            }
        printf("  %-30s %9.3f %8.1f   %s\n", k.name, ms, 2.0 * bytes / ms / 1e6, ok ? "ok" : "WRONG");
    }
    cudaFree(dA); cudaFree(dB); free(h); free(ho);
    return 0;
}
