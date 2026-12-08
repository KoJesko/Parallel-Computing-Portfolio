// Textbook program 5: Monte Carlo integration (Lester, Section 10.3, Figure 10.2).
//
// C* + MPI: p processes each average numiter random samples of f, then MPI_Send their
//       averages to process 0. Section 10.3.2 gives each process its own part of ONE
//       Park-Miller sequence by "leapfrogging": process i uses Y(i), Y(i+p), Y(i+2p), ...
//       with Y(k+p) = alpha * Y(k) mod M and alpha = A^p mod M.
// CUDA: one thread plays the role of one MPI process. Three generators are compared:
//       same_seed  -- every thread starts from the same seed (a classic bug: all threads draw
//                     the same numbers, so more threads add no information);
//       leapfrog   -- the textbook's method, exactly; the samples are the same numbers the
//                     sequential program uses, just handed out round-robin;
//       philox     -- cuRAND's counter-based generator, the usual GPU choice: thread i takes
//                     subsequence i, so no jump constants are needed.
//       MPI_Send/MPI_Recv to process 0 becomes a block reduction plus one atomicAdd per block.
//
// f(x) = 4 / (1 + x^2) on [0, 1]; the exact integral is pi.
// Usage: ./tb05_monte_carlo [max_log10_samples]   (default 9)
#include "cuda_utils.h"
#include <curand_kernel.h>
#include <vector>

#define PM_A 16807ULL
#define PM_M 2147483647ULL           // 2^31 - 1

__host__ __device__ inline float f(float x) { return 4.0f / (1.0f + x * x); }

// x mod (2^31 - 1) for x < 2^62, without a 64-bit division: 2^31 = 1 (mod M).
__host__ __device__ inline unsigned long long mod_m(unsigned long long x) {
    x = (x & PM_M) + (x >> 31);
    x = (x & PM_M) + (x >> 31);
    return x >= PM_M ? x - PM_M : x;
}

__host__ __device__ inline unsigned long long pow_mod(unsigned long long a, unsigned long long e) {
    unsigned long long r = 1;
    while (e) { if (e & 1) r = mod_m(r * a); a = mod_m(a * a); e >>= 1; }
    return r;
}

// Adds the block's sum into *total with one atomic: the "MPI_Send to process 0" step.
__device__ void block_sum_to(double *total, float v) {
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
        unsigned long long y = seed;                    // BUG: the same start in every thread
        for (int j = 0; j < numiter; j++) { y = mod_m(PM_A * y); sum += f(y / (float)PM_M); }
    }
    block_sum_to(total, sum);
}

__global__ void mc_leapfrog(double *total, int p, int numiter, unsigned long long seed,
                            unsigned long long alpha) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    if (rank < p) {
        unsigned long long y = mod_m(pow_mod(PM_A, rank + 1) * seed);   // Y(rank+1)
        for (int j = 0; j < numiter; j++) {
            sum += f(y / (float)PM_M);
            y = mod_m(alpha * y);                        // jump p places: Y(k+p)
        }
    }
    block_sum_to(total, sum);
}

__global__ void mc_philox(double *total, int p, int numiter, unsigned long long seed) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    if (rank < p) {
        curandStatePhilox4_32_10_t st;
        curand_init(seed, rank, 0, &st);                 // subsequence "rank" of one stream
        for (int j = 0; j < numiter; j += 4) {
            float4 r = curand_uniform4(&st);             // four numbers per call
            sum += f(r.x) + f(r.y) + f(r.z) + f(r.w);
        }
    }
    block_sum_to(total, sum);
}

int main(int argc, char **argv) {
    int max_log10 = arg_int(argc, argv, 1, 9);
    const double PI = 3.14159265358979323846;
    const unsigned long long seed = 42;
    struct Cfg { int p; int numiter; };
    std::vector<Cfg> cfgs = {{100, 1000}, {10000, 1000}, {262144, 400}};   // 1e5, 1e7, ~1e8 samples
    if (max_log10 >= 9) cfgs.push_back({1048576, 1000});                  // ~1e9 samples

    double *d_total;
    CUDA_CHECK(cudaMalloc(&d_total, sizeof(double)));
    GpuTimer gt;
    printf("Monte Carlo integration of 4/(1+x^2) on [0,1]. Times in microseconds; errors are |estimate - pi|.\n");
    printf("%9s %8s %12s %11s %10s | %11s %10s | %11s %10s | %10s %10s\n", "threads", "samples", "CPU 1 core",
           "same_seed", "error", "leapfrog", "error", "philox", "error", "CPU error", "speedup");
    for (Cfg c : cfgs) {
        long long n = (long long)c.p * c.numiter;

        // Sequential Park-Miller over the same n numbers that the leapfrog threads share.
        CpuTimer ct; ct.start();
        unsigned long long y = seed;
        double cpu_sum = 0.0;
        for (long long k = 0; k < n; k++) { y = mod_m(PM_A * y); cpu_sum += f(y / (float)PM_M); }
        double cpu_us = ct.stop() * 1e3, cpu_est = cpu_sum / n;

        int block = 256, grid = (c.p + block - 1) / block;
        unsigned long long alpha = pow_mod(PM_A, c.p);   // computed once, like the book's table
        double est[3], us[3];
        for (int v = 0; v < 3; v++) {
            int reps = n < 100000000 ? 10 : 2;
            double total = 0;
            gt.start();
            for (int r = 0; r < reps; r++) {
                CUDA_CHECK(cudaMemsetAsync(d_total, 0, sizeof(double)));
                if (v == 0) mc_same_seed<<<grid, block>>>(d_total, c.p, c.numiter, seed);
                if (v == 1) mc_leapfrog<<<grid, block>>>(d_total, c.p, c.numiter, seed, alpha);
                if (v == 2) mc_philox<<<grid, block>>>(d_total, c.p, c.numiter, seed);
            }
            us[v] = gt.stop() * 1e3 / reps;
            CUDA_CHECK_KERNEL();
            CUDA_CHECK(cudaMemcpy(&total, d_total, sizeof(double), cudaMemcpyDeviceToHost));
            est[v] = total / n;
        }
        printf("%9d %8.0e %12.1f %11.1f %10.1e | %11.1f %10.1e | %11.1f %10.1e | %10.1e %9.0fx\n", c.p, (double)n,
               cpu_us, us[0], fabs(est[0] - PI), us[1], fabs(est[1] - PI), us[2], fabs(est[2] - PI),
               fabs(cpu_est - PI), cpu_us / us[2]);
        if (fabs(est[1] - cpu_est) > 1e-5)
            printf("          note: leapfrog and sequential estimates differ by %.1e\n", fabs(est[1] - cpu_est));
    }
    CUDA_CHECK(cudaFree(d_total));
    printf("\nExpected statistical error ~ 0.64/sqrt(samples). The leapfrog GPU estimate matches the sequential\n"
           "one because the threads use exactly the same random numbers. C*: 100 MPI processes x 1000 samples.\n");
    return 0;
}
