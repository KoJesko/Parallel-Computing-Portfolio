// Lab 5: Histogram of a visual image -- contention for shared data (textbook 5.3).
//
// 256-bin histogram of an 8-bit grayscale "image". Two images:
//   random : pixel values spread over all 256 bins (little contention)
//   flat   : every pixel the same value (worst case: one hot bin, like a memory hot spot)
// Three kernels:
//   global_atomic : every pixel does atomicAdd on the global histogram
//   privatized    : each block builds a private histogram in shared memory, then merges
//                   it into the global one with at most 256 atomics per block
//   priv_coarse   : privatized + each thread handles many pixels (grid-stride loop)
// Extension (question 5), all coarsened like priv_coarse:
//   ext:warp_copies : one private histogram per warp (8 copies per block)
//   ext:warp_agg    : warp-level aggregation with __match_any_sync, one atomic per group
//   ext:vec4_loads  : 4 pixels per load (uchar4), to test the load path rather than contention
//
// Usage: ./lab05_histogram [log2(pixels)=26]
#include "cuda_utils.h"

#define BINS 256

__global__ void hist_global_atomic(const unsigned char *img, unsigned int *hist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&hist[img[i]], 1u);
}

__global__ void hist_privatized(const unsigned char *img, unsigned int *hist, int n) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&local[img[i]], 1u);      // shared-memory atomic: on-chip, fast
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

__global__ void hist_priv_coarse(const unsigned char *img, unsigned int *hist, int n) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&local[img[i]], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

// ---------------- Extension (question 5): removing the one-hot-bin contention ----------------

// Fix 1: several private copies per block -- one sub-histogram per warp. Threads of
// different warps never touch the same counter, so on the flat image only the 32 lanes of
// one warp contend for a counter instead of all 256 threads of the block.
__global__ void hist_warp_copies(const unsigned char *img, unsigned int *hist, int n) {
    extern __shared__ unsigned int sub[];                  // (blockDim/32) x BINS counters
    int nwarps = blockDim.x / 32, warp = threadIdx.x / 32;
    for (int b = threadIdx.x; b < nwarps * BINS; b += blockDim.x) sub[b] = 0;
    __syncthreads();
    unsigned int *mine = sub + warp * BINS;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&mine[img[i]], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) {  // merge the warp copies
        unsigned int s = 0;
        for (int w = 0; w < nwarps; w++) s += sub[w * BINS + b];
        if (s) atomicAdd(&hist[b], s);
    }
}

// Fix 2: warp-level aggregation. __match_any_sync groups the lanes holding the same bin;
// only the lowest lane of each group does one atomicAdd of the group's size. On the flat
// image a warp issues 1 shared atomic instead of 32.
__global__ void hist_warp_agg(const unsigned char *img, unsigned int *hist, int n) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();
    int lane = threadIdx.x % 32;
    // Loop bound is uniform per warp so that every lane reaches __match_any_sync together.
    int stride = blockDim.x * gridDim.x;
    for (int base = blockIdx.x * blockDim.x; base < n; base += stride) {
        int i = base + threadIdx.x;
        unsigned int active = __ballot_sync(0xffffffff, i < n);
        if (i < n) {
            int bin = img[i];
            unsigned int peers = __match_any_sync(active, bin);
            int leader = __ffs(peers) - 1;
            if (lane == leader) atomicAdd(&local[bin], (unsigned int)__popc(peers));
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

// Not a contention fix: the coarse kernel loads one byte per thread per iteration, so it
// cannot use the full width of a memory transaction. Reading 4 pixels per load (uchar4)
// tests whether the load path, not the atomics, is what limits priv_coarse on this GPU.
__global__ void hist_vec4(const unsigned char *img, unsigned int *hist, int n) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();
    const uchar4 *img4 = (const uchar4 *)img;
    int n4 = n / 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
        uchar4 p = img4[i];
        atomicAdd(&local[p.x], 1u); atomicAdd(&local[p.y], 1u);
        atomicAdd(&local[p.z], 1u); atomicAdd(&local[p.w], 1u);
    }
    for (int i = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&local[img[i]], 1u);                     // tail when n is not a multiple of 4
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

int main(int argc, char **argv) {
    int log_n = arg_int(argc, argv, 1, 26);
    int n = 1 << log_n;
    unsigned char *img = (unsigned char *)malloc(n);
    unsigned int ref[BINS], got[BINS];

    unsigned char *dimg;
    unsigned int *dhist;
    CUDA_CHECK(cudaMalloc(&dimg, n));
    CUDA_CHECK(cudaMalloc(&dhist, BINS * sizeof(unsigned int)));
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int threads = 256;
    int blocks = (n + threads - 1) / threads;

    struct { const char *name; void (*k)(const unsigned char *, unsigned int *, int); int b; size_t smem; } ks[] = {
        {"global_atomic", hist_global_atomic, blocks,  0},
        {"privatized",    hist_privatized,    blocks,  0},
        {"priv_coarse",   hist_priv_coarse,   sms * 8, 0},
        // extension (question 5)
        {"ext:warp_copies", hist_warp_copies, sms * 8, (threads / 32) * BINS * sizeof(unsigned int)},
        {"ext:warp_agg",    hist_warp_agg,    sms * 8, 0},
        {"ext:vec4_loads",  hist_vec4,        sms * 8, 0},
    };

    for (int image = 0; image < 2; image++) {
        srand(3);
        for (int i = 0; i < n; i++) img[i] = image == 0 ? (unsigned char)(rand() & 0xFF) : 128;
        CpuTimer ct;
        ct.start();
        for (int b = 0; b < BINS; b++) ref[b] = 0;
        for (int i = 0; i < n; i++) ref[img[i]]++;
        double cpu_ms = ct.stop();
        CUDA_CHECK(cudaMemcpy(dimg, img, n, cudaMemcpyHostToDevice));

        printf("\n%s image, %d pixels. CPU (1 core): %.2f ms\n",
               image == 0 ? "RANDOM" : "FLAT (all pixels = 128)", n, cpu_ms);
        printf("  %-16s %8s %9s %9s %7s\n", "kernel", "blocks", "time(ms)", "speedup", "check");
        GpuTimer t;
        for (auto &k : ks) {
            const int reps = 5;
            float total = 0.0f;
            for (int r = 0; r <= reps; r++) {
                CUDA_CHECK(cudaMemset(dhist, 0, BINS * sizeof(unsigned int)));
                t.start();
                k.k<<<k.b, threads, k.smem>>>(dimg, dhist, n);
                float ms = t.stop();
                CUDA_CHECK_KERNEL();
                if (r > 0) total += ms;
            }
            CUDA_CHECK(cudaMemcpy(got, dhist, sizeof(got), cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int b = 0; b < BINS; b++) ok = ok && got[b] == ref[b];
            float ms = total / reps;
            printf("  %-16s %8d %9.3f %8.1fx %7s\n", k.name, k.b, ms, cpu_ms / ms, ok ? "ok" : "WRONG");
        }
    }
    cudaFree(dimg); cudaFree(dhist); free(img);
    return 0;
}
