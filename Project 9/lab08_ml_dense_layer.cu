// Lab 8: The core of deep learning -- a dense (fully connected) layer  Y = ReLU(X W + b).
//
//   X : M x K  activations (M = batch size, K = input features)
//   W : K x N  weights
//   b : N      bias
//   Y : M x N  output
//
// Almost all the time in training and inference is spent in products like X W, so the
// tricks from Labs 2-7 are exactly what ML frameworks rely on. Versions:
//   1. unfused     : tiled GEMM kernel, then a bias kernel, then a ReLU kernel
//                    (Y travels through DRAM three times)
//   2. fused       : the same tiled GEMM, with bias + ReLU applied in registers before the
//                    single store (an "epilogue"; frameworks call this kernel fusion)
//   3. cuBLAS FP32 : library SGEMM + one fused bias/ReLU kernel
//   4. WMMA FP16   : hand-written kernel using Tensor Cores via the WMMA API
//                    (FP16 inputs, FP32 accumulation = "mixed precision")
//   5. cuBLAS FP16 : cublasGemmEx on Tensor Cores + fused bias/ReLU
//   6. cuBLAS FP16 + 2 kernels: the same GEMM with separate bias and ReLU kernels, showing
//      that once the GEMM is fast, unfused element-wise kernels become a large share of the time
//
// Usage: ./lab08_ml_dense_layer [M=4096] [K=4096] [N=4096]   (multiples of 64)
#include "cuda_utils.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define CUBLAS_CHECK(call)                                                       \
    do {                                                                         \
        cublasStatus_t s_ = (call);                                              \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                       \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

#define TILE 32
#define COARSE 4

// Tiled + coarsened GEMM from Lab 2, generalized to M x K times K x N.
// If EPILOGUE, it adds the bias and applies ReLU before storing.
template <bool EPILOGUE>
__global__ void __launch_bounds__(TILE * TILE)
gemm_tiled(const float *X, const float *W, const float *bias, float *Y, int M, int K, int N) {
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col0 = blockIdx.x * TILE * COARSE + tx;
    float acc[COARSE];
    #pragma unroll
    for (int c = 0; c < COARSE; c++) acc[c] = 0.0f;

    for (int ph = 0; ph < (K + TILE - 1) / TILE; ph++) {
        int xc = ph * TILE + tx, wr = ph * TILE + ty;
        Xs[ty][tx] = (row < M && xc < K) ? X[(size_t)row * K + xc] : 0.0f;
        #pragma unroll
        for (int c = 0; c < COARSE; c++) {
            int col = col0 + c * TILE;
            Ws[ty][tx] = (wr < K && col < N) ? W[(size_t)wr * N + col] : 0.0f;
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < TILE; k++) acc[c] += Xs[ty][k] * Ws[k][tx];
            __syncthreads();
        }
    }
    #pragma unroll
    for (int c = 0; c < COARSE; c++) {
        int col = col0 + c * TILE;
        if (row < M && col < N) {
            float v = acc[c];
            if (EPILOGUE) v = fmaxf(v + bias[col], 0.0f);
            Y[(size_t)row * N + col] = v;
        }
    }
}

__global__ void add_bias(float *Y, const float *bias, int M, int N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)M * N) Y[i] += bias[i % N];
}

__global__ void relu(float *Y, int M, int N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)M * N) Y[i] = fmaxf(Y[i], 0.0f);
}

__global__ void bias_relu(float *Y, const float *bias, int M, int N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)M * N) Y[i] = fmaxf(Y[i] + bias[i % N], 0.0f);
}

__global__ void to_half(const float *in, half *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

// Tensor Core GEMM with WMMA: each WARP computes one 16 x 16 tile of Y with
// 16 x 16 x 16 matrix-multiply-accumulate instructions. Block = 4 x 4 warps = 64 x 64 tile.
// (A teaching kernel: it reads operands straight from global memory; cuBLAS also stages
//  them through shared memory, which is why it is much faster.)
__global__ void gemm_wmma(const half *X, const half *W, float *Y, int M, int K, int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int warp_m = (blockIdx.x * blockDim.x + threadIdx.x) / 32;   // tile row
    int warp_n = blockIdx.y * blockDim.y + threadIdx.y;          // tile column
    int r = warp_m * 16, c = warp_n * 16;
    if (r >= M || c >= N) return;                                // whole warp leaves together

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, X + (size_t)r * K + k, K);
        wmma::load_matrix_sync(b, W + (size_t)k * N + c, N);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(Y + (size_t)r * N + c, acc, N, wmma::mem_row_major);
#endif
}

int main(int argc, char **argv) {
    int M = arg_int(argc, argv, 1, 4096), K = arg_int(argc, argv, 2, 4096), N = arg_int(argc, argv, 3, 4096);
    if (M % 64 || K % 64 || N % 64) { printf("M, K, N must be multiples of 64\n"); return 1; }
    size_t nx = (size_t)M * K, nw = (size_t)K * N, ny = (size_t)M * N;
    double flops = 2.0 * M * N * (double)K;

    float *hX = (float *)malloc(nx * 4), *hW = (float *)malloc(nw * 4), *hb = (float *)malloc(N * 4);
    float *ref = (float *)malloc(ny * 4), *hY = (float *)malloc(ny * 4);
    fill_random(hX, nx, 1);
    fill_random(hW, nw, 2, -0.05f, 0.05f);
    fill_random(hb, N, 3, -0.1f, 0.1f);

    float *X, *W, *b, *Y;
    half *Xh, *Wh;
    CUDA_CHECK(cudaMalloc(&X, nx * 4)); CUDA_CHECK(cudaMalloc(&W, nw * 4));
    CUDA_CHECK(cudaMalloc(&b, N * 4));  CUDA_CHECK(cudaMalloc(&Y, ny * 4));
    CUDA_CHECK(cudaMalloc(&Xh, nx * 2)); CUDA_CHECK(cudaMalloc(&Wh, nw * 2));
    CUDA_CHECK(cudaMemcpy(X, hX, nx * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W, hW, nw * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b, hb, N * 4, cudaMemcpyHostToDevice));
    to_half<<<(unsigned)((nx + 255) / 256), 256>>>(X, Xh, nx);
    to_half<<<(unsigned)((nw + 255) / 256), 256>>>(W, Wh, nw);
    CUDA_CHECK_KERNEL();

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;

    dim3 blk(TILE, TILE), grd((N + TILE * COARSE - 1) / (TILE * COARSE), (M + TILE - 1) / TILE);
    unsigned ew_blocks = (unsigned)((ny + 255) / 256);
    dim3 wblk(128, 4), wgrd(M / 64, N / 64);

    // Row-major Y = X W is column-major Y^T = W^T X^T: pass W first (see Lab 2).
    auto run = [&](int v) {
        switch (v) {
        case 0:
            gemm_tiled<false><<<grd, blk>>>(X, W, b, Y, M, K, N);
            add_bias<<<ew_blocks, 256>>>(Y, b, M, N);
            relu<<<ew_blocks, 256>>>(Y, M, N);
            break;
        case 1:
            gemm_tiled<true><<<grd, blk>>>(X, W, b, Y, M, K, N);
            break;
        case 2:
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W, N, X, K, &zero, Y, N));
            bias_relu<<<ew_blocks, 256>>>(Y, b, M, N);
            break;
        case 3:
            gemm_wmma<<<wgrd, wblk>>>(Xh, Wh, Y, M, K, N);
            bias_relu<<<ew_blocks, 256>>>(Y, b, M, N);
            break;
        case 4:
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one,
                                      Wh, CUDA_R_16F, N, Xh, CUDA_R_16F, K, &zero,
                                      Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            bias_relu<<<ew_blocks, 256>>>(Y, b, M, N);
            break;
        case 5:
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one,
                                      Wh, CUDA_R_16F, N, Xh, CUDA_R_16F, K, &zero,
                                      Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            add_bias<<<ew_blocks, 256>>>(Y, b, M, N);
            relu<<<ew_blocks, 256>>>(Y, M, N);
            break;
        }
    };
    const char *names[] = {"tiled GEMM + 2 kernels", "tiled GEMM, fused epilogue", "cuBLAS FP32 + fused b/ReLU",
                           "WMMA Tensor Core FP16", "cuBLAS FP16 Tensor Core", "cuBLAS FP16 + 2 kernels"};

    // Reference: cuBLAS FP32 result, checked once against the CPU on a few rows.
    run(2);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemcpy(ref, Y, ny * 4, cudaMemcpyDeviceToHost));
    double cpu_err = 0.0;
    for (int r = 0; r < M; r += M / 8)
        for (int c = 0; c < N; c++) {
            double s = hb[c];
            for (int k = 0; k < K; k++) s += (double)hX[(size_t)r * K + k] * hW[(size_t)k * N + c];
            cpu_err = fmax(cpu_err, fabs(fmax(s, 0.0) - ref[(size_t)r * N + c]));
        }
    printf("Dense layer Y = ReLU(XW + b): M=%d (batch), K=%d, N=%d  -> %.1f GFLOP per forward pass\n",
           M, K, N, flops / 1e9);
    printf("cuBLAS FP32 vs CPU (8 sampled rows): max |err| = %.1e\n\n", cpu_err);
    printf("%-28s %9s %10s %11s\n", "version", "time(ms)", "GFLOP/s", "rel.err");

    GpuTimer t;
    for (int v = 0; v < 6; v++) {
        run(v);
        CUDA_CHECK_KERNEL();                       // warm-up and correctness run
        CUDA_CHECK(cudaMemcpy(hY, Y, ny * 4, cudaMemcpyDeviceToHost));
        double err = rel_max_error(hY, ref, ny);
        const int reps = 5;
        t.start();
        for (int r = 0; r < reps; r++) run(v);
        float ms = t.stop() / reps;
        CUDA_CHECK_KERNEL();
        printf("%-28s %9.2f %10.0f %11.1e\n", names[v], ms, flops / (ms * 1e6), err);
    }
    printf("\nFP16 rows trade a small error (~1e-4) for Tensor Core speed: the basis of mixed-precision training.\n");

    cublasDestroy(handle);
    cudaFree(X); cudaFree(W); cudaFree(b); cudaFree(Y); cudaFree(Xh); cudaFree(Wh);
    free(hX); free(hW); free(hb); free(ref); free(hY);
    return 0;
}
