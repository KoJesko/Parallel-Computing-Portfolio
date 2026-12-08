// Exercise 8: a tenth program -- the sieve of Eratosthenes (textbook Project 4.1).
//
// Count the primes <= n. The C* versions (Chapter 4) pass numbers through a pipeline of
// processes, each holding some primes: a long chain of dependent stages, which is exactly
// what a GPU is bad at. The data-parallel form is better suited:
//   1. the base primes <= sqrt(n) are found first (tiny: sqrt(1e9) = 31,623);
//   2. every multiple of every base prime is crossed out -- independent work.
// Versions:
//   CPU 1 core     : the classic sequential sieve, one byte per number
//   GPU global     : grid of (threads x base primes); thread t of prime p crosses out
//                    p*p + p*t, p*p + p*(t + T), ... in global memory. Writes to the same
//                    byte from different threads all store 0, so the races are harmless.
//   GPU segmented  : each block owns a SEG-number segment held in shared memory, crosses out
//                    every base prime's multiples there (on-chip, no DRAM traffic), then counts
//                    its survivors with a block reduction and one atomicAdd -- the data
//                    partitioning of chapter 9 inside one chip.
//
// Usage: ./ex8_sieve
#include "cuda_utils.h"
#include <vector>

#define SEG 32768                                   // numbers per segment = bytes of shared memory

static std::vector<int> base_primes(long long n) {  // primes <= sqrt(n), sequentially
    int r = (int)sqrt((double)n) + 1;
    std::vector<char> c(r + 1, 1);
    std::vector<int> p;
    for (int i = 2; i <= r; i++)
        if (c[i]) { if ((long long)i * i <= n) p.push_back(i); for (long long j = (long long)i * i; j <= r; j += i) c[j] = 0; }
    return p;
}

static long long sieve_cpu(long long n, std::vector<unsigned char> &is) {
    is.assign(n + 1, 1);
    is[0] = is[1] = 0;
    for (long long i = 2; i * i <= n; i++)
        if (is[i]) for (long long j = i * i; j <= n; j += i) is[j] = 0;
    long long count = 0;
    for (long long i = 0; i <= n; i++) count += is[i];
    return count;
}

__global__ void cross_out_global(unsigned char *is, long long n, const int *primes) {
    long long p = primes[blockIdx.y];
    long long stride = (long long)gridDim.x * blockDim.x * p;
    for (long long j = p * p + p * (blockIdx.x * (long long)blockDim.x + threadIdx.x); j <= n; j += stride)
        is[j] = 0;
}

__global__ void count_global(const unsigned char *is, long long n, unsigned long long *count) {
    unsigned int c = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i <= n; i += (long long)gridDim.x * blockDim.x)
        c += is[i];
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffff, c, o);
    if (threadIdx.x % 32 == 0) atomicAdd(count, (unsigned long long)c);
}

__global__ void sieve_segmented(long long n, const int *primes, int nprimes, unsigned long long *count,
                                unsigned char *is_out) {
    __shared__ unsigned char seg[SEG];
    __shared__ unsigned int wsum[32];
    long long lo = (long long)blockIdx.x * SEG;              // this block's numbers: lo .. lo+SEG-1
    for (int k = threadIdx.x; k < SEG; k += blockDim.x) seg[k] = (lo + k >= 2 && lo + k <= n);
    __syncthreads();
    // Each warp takes base primes round-robin; the lanes of a warp share the multiples of one
    // prime, so consecutive lanes write p bytes apart within the on-chip segment.
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nwarps = blockDim.x / 32;
    for (int q = warp; q < nprimes; q += nwarps) {
        long long p = primes[q];
        long long first = p * p;
        if (first < lo) first = ((lo + p - 1) / p) * p;      // first multiple of p in the segment
        for (long long j = first + lane * p; j < lo + SEG; j += 32 * p) seg[j - lo] = 0;
    }
    __syncthreads();
    unsigned int c = 0;
    for (int k = threadIdx.x; k < SEG; k += blockDim.x) {
        c += seg[k];
        if (is_out && lo + k <= n) is_out[lo + k] = seg[k];
    }
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffff, c, o);
    if (lane == 0) wsum[warp] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long s = 0;
        for (int w = 0; w < nwarps; w++) s += wsum[w];
        atomicAdd(count, s);
    }
}

int main() {
    printf("Sieve of Eratosthenes: count the primes <= n. Times in ms (GPU: kernels only, mean of repeats;\n"
           "the base primes <= sqrt(n) are found on the CPU and copied in, which is included in +copies).\n");
    printf("%12s %8s %12s %12s %12s %14s %10s %10s %10s\n", "n", "bprimes", "pi(n)", "CPU 1 core", "GPU global",
           "GPU segmented", "+copies", "speedup", "correct");
    unsigned long long *d_count;
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(unsigned long long)));
    for (long long n : {32000LL, 32000000LL, 1000000000LL}) {
        std::vector<unsigned char> ref;
        CpuTimer ct; ct.start();
        long long cpu_count = sieve_cpu(n, ref);
        double cpu_ms = ct.stop();

        std::vector<int> bp = base_primes(n);
        int np = (int)bp.size();
        int *d_p; unsigned char *d_is;
        CUDA_CHECK(cudaMalloc(&d_p, np * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_is, n + 1));
        CUDA_CHECK(cudaMemcpy(d_p, bp.data(), np * sizeof(int), cudaMemcpyHostToDevice));
        int reps = n <= 32000000 ? 20 : 3;
        GpuTimer gt;
        unsigned long long g_count = 0, s_count = 0;

        // GPU global: initialise, cross out, count
        int xblocks = (int)std::min<long long>(64, (n / 2 + 255) / 256 + 1);
        dim3 xgrid(xblocks, np);
        double t_glob = 0;
        for (int r = 0; r <= reps; r++) {
            gt.start();
            CUDA_CHECK(cudaMemsetAsync(d_is, 1, n + 1));
            CUDA_CHECK(cudaMemsetAsync(d_is, 0, 2));
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(unsigned long long)));
            cross_out_global<<<xgrid, 256>>>(d_is, n, d_p);
            count_global<<<560, 256>>>(d_is, n, d_count);
            float ms = gt.stop();
            if (r > 0) t_glob += ms;                     // first run is a warm-up
        }
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(&g_count, d_count, sizeof(g_count), cudaMemcpyDeviceToHost));
        std::vector<unsigned char> got(n + 1);
        CUDA_CHECK(cudaMemcpy(got.data(), d_is, n + 1, cudaMemcpyDeviceToHost));
        bool ok = (got == ref) && (long long)g_count == cpu_count;

        // GPU segmented (count only, like a real prime counter; one extra run writes the flags to check them)
        int segs = (int)((n + SEG) / SEG);
        double t_seg = 0;
        for (int r = 0; r <= reps; r++) {
            gt.start();
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(unsigned long long)));
            sieve_segmented<<<segs, 256>>>(n, d_p, np, d_count, nullptr);
            float ms = gt.stop();
            if (r > 0) t_seg += ms;
        }
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(&s_count, d_count, sizeof(s_count), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(unsigned long long)));
        sieve_segmented<<<segs, 256>>>(n, d_p, np, d_count, d_is);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(got.data(), d_is, n + 1, cudaMemcpyDeviceToHost));
        ok = ok && (got == ref) && (long long)s_count == cpu_count;

        // End to end for the segmented counter: base primes on the CPU, copy them in, sieve, copy the count out
        gt.start();
        std::vector<int> bp2 = base_primes(n);
        CUDA_CHECK(cudaMemcpy(d_p, bp2.data(), np * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(unsigned long long)));
        sieve_segmented<<<segs, 256>>>(n, d_p, np, d_count, nullptr);
        CUDA_CHECK(cudaMemcpy(&s_count, d_count, sizeof(s_count), cudaMemcpyDeviceToHost));
        double e2e = gt.stop();

        t_glob /= reps; t_seg /= reps;
        printf("%12lld %8d %12lld %12.3f %12.3f %14.3f %10.3f %9.1fx %10s\n", n, np, cpu_count, cpu_ms, t_glob,
               t_seg, e2e, cpu_ms / e2e, ok ? "yes" : "NO");
        CUDA_CHECK(cudaFree(d_p));
        CUDA_CHECK(cudaFree(d_is));
    }
    CUDA_CHECK(cudaFree(d_count));
    printf("\nspeedup = CPU 1 core / (GPU segmented + copies). n = 32,000 is the size of the C* pipeline\n"
           "sieve (portfolio Project 3); 32,000,000 is 1,000 times larger.\n");
    return 0;
}
