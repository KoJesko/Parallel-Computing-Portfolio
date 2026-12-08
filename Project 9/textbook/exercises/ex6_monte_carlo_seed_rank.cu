// Exercise 6: seeding Park-Miller with seed + rank.
//
// tb05's mc_same_seed gives every thread the same seed. The obvious fix is seed + rank.
// (a) Does the error now shrink like 0.64/sqrt(samples)?
// (b) Why is it still not recommended? For a multiplicative generator Y(k) = A^k * Y(0) mod M,
//     thread r's k-th number is A^k (seed + r) mod M, so neighbouring threads differ by
//     exactly A^k mod M at step k. At k = 1 that is 16807 / M = 7.8e-6: the first samples of
//     all threads lie on one evenly spaced lattice, almost perfectly correlated between
//     neighbours. The program measures that correlation directly.
//
// Usage: ./ex6_monte_carlo_seed_rank
#include "cuda_utils.h"
#include <vector>

#define PM_A 16807ULL
#define PM_M 2147483647ULL

__host__ __device__ inline float f(float x) { return 4.0f / (1.0f + x * x); }
__host__ __device__ inline unsigned long long mod_m(unsigned long long x) {
    x = (x & PM_M) + (x >> 31);
    x = (x & PM_M) + (x >> 31);
    return x >= PM_M ? x - PM_M : x;
}

__device__ void block_sum_to(double *total, float v) {          // as in tb05
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    __shared__ float ws[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < (blockDim.x + 31) / 32) ? ws[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) atomicAdd(total, (double)v);
    }
}

__global__ void mc_same_seed(double *total, int p, int numiter, unsigned long long seed) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    if (rank < p) {
        unsigned long long y = seed;
        for (int j = 0; j < numiter; j++) { y = mod_m(PM_A * y); sum += f(y / (float)PM_M); }
    }
    block_sum_to(total, sum);
}

// The exercise's change: seed + rank.
__global__ void mc_seed_rank(double *total, int p, int numiter, unsigned long long seed) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    if (rank < p) {
        unsigned long long y = seed + rank;
        for (int j = 0; j < numiter; j++) { y = mod_m(PM_A * y); sum += f(y / (float)PM_M); }
    }
    block_sum_to(total, sum);
}

int main() {
    const double PI = 3.14159265358979323846;
    const unsigned long long seed = 42;
    double *d_total;
    CUDA_CHECK(cudaMalloc(&d_total, sizeof(double)));

    printf("(a) Error of the estimate, |estimate - pi|, against the statistical 0.64/sqrt(samples)\n");
    printf("%9s %8s %10s %12s %12s %12s\n", "threads", "per thr", "samples", "0.64/sqrt(n)", "same_seed", "seed+rank");
    struct { int p, numiter; } cfgs[] = {{100, 1000}, {10000, 1000}, {262144, 400}, {1048576, 1000},
                                         {1048576, 1}, {1048576, 2}, {1048576, 10}};
    for (auto c : cfgs) {
        double n = (double)c.p * c.numiter, est[2];
        int grid = (c.p + 255) / 256;
        for (int v = 0; v < 2; v++) {
            CUDA_CHECK(cudaMemset(d_total, 0, sizeof(double)));
            if (v == 0) mc_same_seed<<<grid, 256>>>(d_total, c.p, c.numiter, seed);
            else        mc_seed_rank<<<grid, 256>>>(d_total, c.p, c.numiter, seed);
            CUDA_CHECK_KERNEL();
            double total;
            CUDA_CHECK(cudaMemcpy(&total, d_total, sizeof(double), cudaMemcpyDeviceToHost));
            est[v] = total / n;
        }
        printf("%9d %8d %10.0e %12.1e %12.1e %12.1e\n", c.p, c.numiter, n, 0.64 / sqrt(n),
               fabs(est[0] - PI), fabs(est[1] - PI));
    }

    // (b) Correlation between the k-th numbers of neighbouring threads r and r+1, over
    // 1,000,000 thread pairs, next to the spacing A^k mod M that the algebra predicts.
    printf("\n(b) Correlation of the k-th random number of thread r with that of thread r+1 (seed + rank)\n");
    printf("%3s %14s %14s %12s\n", "k", "A^k mod M", "(A^k mod M)/M", "correlation");
    const int P = 1000000, KMAX = 8;
    for (int k = 1; k <= KMAX; k++) {
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        unsigned long long ak = 1;
        for (int t = 0; t < k; t++) ak = mod_m(ak * PM_A);
        for (int r = 0; r < P; r++) {
            double x = (double)mod_m(ak * (seed + r)) / PM_M;       // thread r, step k
            double y = (double)mod_m(ak * (seed + r + 1)) / PM_M;   // thread r+1, step k
            sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        }
        double cov = sxy / P - (sx / P) * (sy / P);
        double corr = cov / sqrt((sxx / P - (sx / P) * (sx / P)) * (syy / P - (sy / P) * (sy / P)));
        printf("%3d %14llu %14.6f %12.4f\n", k, ak, (double)ak / PM_M, corr);
    }
    printf("\nIndependent streams would show correlation ~0 at every k.\n");
    CUDA_CHECK(cudaFree(d_total));
    return 0;
}
