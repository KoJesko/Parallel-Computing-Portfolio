// Textbook program 3: Parallel Numerical Integration (Lester, Section 5.4, Figure 5.8).
//
// C*:   numproc processes; each sums numpoints samples of f into a private "localsum",
//       then adds it into "globalsum" inside a spinlock: one atomic update per process.
// CUDA: the same idea at three levels of the memory hierarchy:
//       localsum in a register (per thread) -> block sum in shared memory / warp shuffles
//       -> one atomicAdd per block into globalsum in global memory.
//       A "no localsum" kernel does one atomicAdd per sample: the contention the book warns about.
//
// f(t) = 4 / (1 + t^2) on [0, 1]; the exact integral is pi.
// Usage: ./tb03_integration [max_log2_points]   (default 30)
#include "cuda_utils.h"
#include <vector>

__host__ __device__ inline float f(float t) { return 4.0f / (1.0f + t * t); }

// Sequential trapezoid rule on one CPU core, accumulating in double.
static double integrate_cpu(long long npts, double a, double b) {
    double w = (b - a) / npts, sum = 0.0;
    for (long long i = 1; i < npts; i++) sum += f((float)(a + i * w));
    return w * (sum + 0.5 * (f((float)a) + f((float)b)));
}

// Every sample goes straight into one global variable: all threads contend for it.
__global__ void integrate_atomic_each(double *globalsum, long long npts, float a, float w) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= 1 && i < npts) atomicAdd(globalsum, (double)f(a + i * w));
}

// The textbook's structure: thread "myindex" sums numpoints consecutive samples in a
// register (localsum), and the block combines its threads' localsums before a single
// atomic update. Warp shuffles add 32 registers without touching memory.
__global__ void integrate_localsum(double *globalsum, long long npts, int numpoints, float a, float w) {
    long long myindex = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long first = myindex * numpoints;
    float localsum = 0.0f;
    for (int j = 0; j < numpoints; j++) {
        long long i = first + j;
        if (i >= 1 && i < npts) localsum += f(a + i * w);
    }
    for (int off = 16; off > 0; off >>= 1)               // sum within the warp (registers)
        localsum += __shfl_down_sync(0xffffffff, localsum, off);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) warp_sums[warp] = localsum;
    __syncthreads();
    if (warp == 0) {                                     // first warp sums the warp totals
        float s = (lane < blockDim.x / 32) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) atomicAdd(globalsum, (double)s);  // the one "Lock; globalsum += ...; Unlock"
    }
}

int main(int argc, char **argv) {
    int max_log = arg_int(argc, argv, 1, 30);
    const double PI = 3.14159265358979323846;
    const float a = 0.0f, b = 1.0f;
    std::vector<long long> sizes = {1200, 30000, 1 << 20, 1 << 24};
    if (max_log >= 27) sizes.push_back(1LL << 27);
    if (max_log >= 30) sizes.push_back(1LL << 30);

    double *d_sum;
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(double)));
    GpuTimer gt;
    printf("Trapezoid integration of 4/(1+t^2) on [0,1]. Times in microseconds.\n");
    printf("%12s %12s %14s %14s %16s %12s %12s %10s\n", "points", "CPU 1 core", "GPU atomic/pt",
           "GPU localsum", "Gsamples/s", "CPU error", "GPU error", "speedup");
    for (long long npts : sizes) {
        float w = (b - a) / npts;
        double ends = 0.5 * (f(a) + f(b)) * w;

        CpuTimer ct; ct.start();
        double cpu = integrate_cpu(npts, a, b);
        double cpu_us = ct.stop() * 1e3;

        int block = 256;
        int reps = npts <= (1 << 24) ? 20 : 3;
        double atomic_us = -1;
        if (npts <= (1LL << 24)) {                        // the contended version is too slow beyond this
            long long grid = (npts + block - 1) / block;
            gt.start();
            for (int r = 0; r < reps; r++) {
                CUDA_CHECK(cudaMemsetAsync(d_sum, 0, sizeof(double)));
                integrate_atomic_each<<<grid, block>>>(d_sum, npts, a, w);
            }
            atomic_us = gt.stop() * 1e3 / reps;
            CUDA_CHECK_KERNEL();
        }

        // numpoints per thread: 30 as in Figure 5.8 for small runs, 64 for large ones.
        int numpoints = npts < (1 << 20) ? 30 : 64;
        long long threads = (npts + numpoints - 1) / numpoints;
        long long grid = (threads + block - 1) / block;
        gt.start();
        for (int r = 0; r < reps; r++) {
            CUDA_CHECK(cudaMemsetAsync(d_sum, 0, sizeof(double)));
            integrate_localsum<<<grid, block>>>(d_sum, npts, numpoints, a, w);
        }
        double local_us = gt.stop() * 1e3 / reps;
        CUDA_CHECK_KERNEL();
        double gsum;
        CUDA_CHECK(cudaMemcpy(&gsum, d_sum, sizeof(double), cudaMemcpyDeviceToHost));
        double gpu = gsum * w + ends;

        char at[32];
        if (atomic_us < 0) snprintf(at, sizeof at, "skipped"); else snprintf(at, sizeof at, "%.1f", atomic_us);
        printf("%12lld %12.1f %14s %14.1f %16.1f %12.1e %12.1e %9.1fx\n", npts, cpu_us, at, local_us,
               npts / local_us / 1e3, fabs(cpu - PI), fabs(gpu - PI), cpu_us / local_us);
    }
    CUDA_CHECK(cudaFree(d_sum));
    printf("\nC* (Figure 5.8): 40 processes x 30 points = 1200 points; 1000 x 30 = 30000 points.\n");
    printf("Samples are float (about 7 digits), so neither error can fall far below 1e-7.\n");
    return 0;
}
