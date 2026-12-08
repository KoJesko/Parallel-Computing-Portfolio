// Lab 2: Matrix multiplication -- the memory hierarchy decides the speed.
//
// C* (textbook 2.4):  forall i ... forall j ... VectorProduct(i, j);
// CUDA: one thread per C[i][j], then progressively better use of the memory hierarchy:
//   1. naive_bad   : thread->element mapping that breaks coalescing
//   2. naive       : coalesced global-memory access, no reuse
//   3. tiled       : TILE x TILE tiles staged in shared memory (data reuse = locality)
//   4. tiled_coarse: each thread computes COARSE outputs, reusing its A tile from shared memory
//   5. cuBLAS      : NVIDIA's tuned library, the practical upper bound
//
// Usage: ./lab02_matmul [N=1024]      (CPU reference is skipped when N > 2048)
#include "cuda_utils.h"
#include <cublas_v2.h>

#define CUBLAS_CHECK(call)                                                       \
    do {                                                                         \
        cublasStatus_t s_ = (call);                                              \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                       \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

// Matrices are N x N, row-major: element (r, c) is at [r * n + c].

// threadIdx.x varies fastest inside a warp. Here it selects the ROW: with 16 x 16 blocks a
// warp holds threadIdx.x = 0..15 for two values of threadIdx.y, so it reads B[k][col] from just
// two addresses but A[row][k] from 16 different rows, n floats apart, and writes C down columns:
// many separate memory sectors per warp instead of one or two.
__global__ void mm_naive_bad(const float *A, const float *B, float *C, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

// threadIdx.x selects the COLUMN: a warp reads 32 consecutive B[k][col..col+31] (one
// coalesced transaction) and the same A[row][k] (a broadcast).
__global__ void mm_naive(const float *A, const float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

// Tiled: the block cooperatively copies a TILE x TILE piece of A and of B into shared
// memory, synchronizes (a barrier, textbook ch. 6), and then every element loaded from
// DRAM is used TILE times from on-chip memory instead of once.
template <int TILE>
__global__ void __launch_bounds__(TILE * TILE) mm_tiled(const float *A, const float *B, float *C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int ph = 0; ph < (n + TILE - 1) / TILE; ph++) {
        int a_col = ph * TILE + tx, b_row = ph * TILE + ty;
        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();                       // tile fully loaded before anyone reads it
        #pragma unroll
        for (int k = 0; k < TILE; k++) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();                       // everyone done before the tile is overwritten
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

// Thread coarsening: one block computes a TILE x (TILE*COARSE) piece of C. The A tile is
// loaded once and reused for COARSE different B tiles, and each thread keeps COARSE running
// sums in registers -- the fastest level of the hierarchy.
template <int TILE, int COARSE>
__global__ void __launch_bounds__(TILE * TILE) mm_tiled_coarse(const float *A, const float *B, float *C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col0 = blockIdx.x * TILE * COARSE + tx;
    float sum[COARSE];
    #pragma unroll
    for (int c = 0; c < COARSE; c++) sum[c] = 0.0f;

    for (int ph = 0; ph < (n + TILE - 1) / TILE; ph++) {
        int a_col = ph * TILE + tx, b_row = ph * TILE + ty;
        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        #pragma unroll
        for (int c = 0; c < COARSE; c++) {
            int col = col0 + c * TILE;
            Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < TILE; k++) sum[c] += As[ty][k] * Bs[k][tx];
            __syncthreads();
        }
    }
    #pragma unroll
    for (int c = 0; c < COARSE; c++) {
        int col = col0 + c * TILE;
        if (row < n && col < n) C[row * n + col] = sum[c];
    }
}

// CPU reference in i-k-j order: the inner loop walks B and C along rows, so the CPU
// cache is used well (textbook 3.2: locality). Compare with the i-j-k timing below.
static void cpu_matmul_ikj(const float *A, const float *B, float *C, int n) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0f;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i * n + k];
            for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
        }
}

static void cpu_matmul_ijk(const float *A, const float *B, float *C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) sum += A[i * n + k] * B[k * n + j];  // B walked down a column
            C[i * n + j] = sum;
        }
}

static void report(const char *name, float ms, int n, const float *dC, const float *ref, float *h) {
    double gflops = 2.0 * n * n * (double)n / (ms * 1e6);
    CUDA_CHECK(cudaMemcpy(h, dC, (size_t)n * n * sizeof(float), cudaMemcpyDeviceToHost));
    double err = rel_max_error(h, ref, (size_t)n * n);
    printf("%-26s %9.3f ms %9.1f GFLOP/s   rel.err %.1e %s\n", name, ms, gflops, err,
           err < 1e-4 ? "" : "  <-- CHECK");
}

int main(int argc, char **argv) {
    int n = arg_int(argc, argv, 1, 1024);
    size_t bytes = (size_t)n * n * sizeof(float);
    float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes);
    float *ref = (float *)malloc(bytes), *h = (float *)malloc(bytes);
    fill_random(A, (size_t)n * n, 11);
    fill_random(B, (size_t)n * n, 22);

    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMalloc(&dRef, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    // cuBLAS assumes column-major storage. A row-major C = A*B is the column-major
    // C^T = B^T * A^T, so pass B first and A second.
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    auto run_cublas = [&](float *out) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dB, n, dA, n, &beta, out, n));
    };

    printf("Matrix multiplication C = A x B, N = %d (%.1f GFLOP per product)\n\n", n, 2.0 * n * n * (double)n / 1e9);
    if (n <= 2048) {
        CpuTimer ct;
        ct.start(); cpu_matmul_ijk(A, B, h, n);  double ijk_ms = ct.stop();
        ct.start(); cpu_matmul_ikj(A, B, ref, n); double ikj_ms = ct.stop();
        printf("%-26s %9.1f ms %9.2f GFLOP/s\n", "CPU 1 core, i-j-k order", ijk_ms, 2.0 * n * n * (double)n / (ijk_ms * 1e6));
        printf("%-26s %9.1f ms %9.2f GFLOP/s   (same work, better locality)\n\n", "CPU 1 core, i-k-j order", ikj_ms, 2.0 * n * n * (double)n / (ikj_ms * 1e6));
    } else {
        printf("N > 2048: skipping the CPU, cuBLAS result used as the reference.\n\n");
        run_cublas(dRef);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(ref, dRef, bytes, cudaMemcpyDeviceToHost));
    }

    const int reps = 5;
    GpuTimer t;
    float ms;

    dim3 blk16(16, 16), grid16((n + 15) / 16, (n + 15) / 16);
    mm_naive_bad<<<grid16, blk16>>>(dA, dB, dC, n); CUDA_CHECK_KERNEL();
    t.start(); for (int r = 0; r < reps; r++) mm_naive_bad<<<grid16, blk16>>>(dA, dB, dC, n); ms = t.stop() / reps;
    report("GPU naive, uncoalesced", ms, n, dC, ref, h);

    mm_naive<<<grid16, blk16>>>(dA, dB, dC, n); CUDA_CHECK_KERNEL();
    t.start(); for (int r = 0; r < reps; r++) mm_naive<<<grid16, blk16>>>(dA, dB, dC, n); ms = t.stop() / reps;
    report("GPU naive, coalesced", ms, n, dC, ref, h);

    mm_tiled<16><<<grid16, blk16>>>(dA, dB, dC, n); CUDA_CHECK_KERNEL();
    t.start(); for (int r = 0; r < reps; r++) mm_tiled<16><<<grid16, blk16>>>(dA, dB, dC, n); ms = t.stop() / reps;
    report("GPU tiled 16x16 shared", ms, n, dC, ref, h);

    dim3 blk32(32, 32), grid32((n + 31) / 32, (n + 31) / 32);
    mm_tiled<32><<<grid32, blk32>>>(dA, dB, dC, n); CUDA_CHECK_KERNEL();
    t.start(); for (int r = 0; r < reps; r++) mm_tiled<32><<<grid32, blk32>>>(dA, dB, dC, n); ms = t.stop() / reps;
    report("GPU tiled 32x32 shared", ms, n, dC, ref, h);

    const int COARSE = 4;
    dim3 gridc((n + 32 * COARSE - 1) / (32 * COARSE), (n + 31) / 32);
    mm_tiled_coarse<32, COARSE><<<gridc, blk32>>>(dA, dB, dC, n); CUDA_CHECK_KERNEL();
    t.start(); for (int r = 0; r < reps; r++) mm_tiled_coarse<32, COARSE><<<gridc, blk32>>>(dA, dB, dC, n); ms = t.stop() / reps;
    report("GPU tiled 32x32, coarse x4", ms, n, dC, ref, h);

    run_cublas(dC); CUDA_CHECK_KERNEL();
    t.start(); for (int r = 0; r < reps; r++) run_cublas(dC); ms = t.stop() / reps;
    report("cuBLAS SGEMM", ms, n, dC, ref, h);

    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
    free(A); free(B); free(ref); free(h);
    return 0;
}
