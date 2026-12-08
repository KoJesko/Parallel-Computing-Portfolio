// Textbook program 4: N-Body forces (Lester, Section 9.2, Figures 9.3 and 9.4).
//
// C*, multiprocessor (Fig. 9.3): one process per body reads every other body from shared memory.
// C*, RING multicomputer (Fig. 9.4): bodies are split into partitions; each processor keeps
//       its own partition and passes a "circulating partition" around the ring, so after p
//       steps it has seen every body while holding only two partitions at a time.
// CUDA: the naive kernel is Fig. 9.3 (each thread reads all bodies from global memory).
//       The tiled kernel is Fig. 9.4 turned inside the chip: a block loads one tile of bodies
//       into shared memory (the circulating partition), every thread uses it, then the next
//       tile comes in. Each body is read from DRAM once per block instead of once per thread.
//
// Usage: ./tb04_nbody [max_n]   (default 65536: sizes 100, 4096, 16384, 65536)
#include "cuda_utils.h"
#include <vector>

#define G 1.0f
#define FLOPS_PER_PAIR 20.0      // the usual convention for one gravitational interaction

struct Body { float m, x, y; };

// Forces on bodies 0..rows-1 (rows < n lets large runs check and time a sample of rows).
static void forces_cpu(const Body *b, float2 *f, int n, int rows) {
    for (int i = 0; i < rows; i++) {
        float fx = 0, fy = 0;
        for (int j = 0; j < n; j++) {
            float xd = b[j].x - b[i].x, yd = b[j].y - b[i].y;
            float d2 = xd * xd + yd * yd;
            if (d2 > 0.0f) {                              // j != i
                float d = sqrtf(d2);
                float pull = G * b[i].m * b[j].m / d2;
                fx += pull * xd / d;
                fy += pull * yd / d;
            }
        }
        f[i] = make_float2(fx, fy);
    }
}

// Figure 9.3: FindForce(me) for one body per thread. Body is 12 bytes, so the loads are
// three separate 4-byte reads; float4 {m, x, y, pad} makes each body one 16-byte load.
__global__ void forces_naive(const float4 *b, float2 *f, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 me = b[i];
    float fx = 0, fy = 0;
    for (int j = 0; j < n; j++) {
        float4 o = b[j];                                  // all threads of a warp: same j (broadcast)
        float xd = o.y - me.y, yd = o.z - me.z;
        float d2 = xd * xd + yd * yd;
        if (d2 > 0.0f) {
            float inv = rsqrtf(d2);                       // 1/d in one instruction
            float pull = G * me.x * o.x * inv * inv * inv; // m1 m2 / d^2, times 1/d for the components
            fx += pull * xd;
            fy += pull * yd;
        }
    }
    f[i] = make_float2(fx, fy);
}

// Figure 9.4 on the GPU: the shared-memory tile is the circulating partition.
template <int TILE>
__global__ void forces_tiled(const float4 *b, float2 *f, int n) {
    __shared__ float4 circ[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 me = (i < n) ? b[i] : make_float4(0, 0, 0, 0);
    float fx = 0, fy = 0;
    for (int base = 0; base < n; base += TILE) {      // p "ring steps"
        int j = base + threadIdx.x;
        circ[threadIdx.x] = (j < n) ? b[j] : make_float4(0, 0, 0, 0);   // receive next partition
        __syncthreads();
        #pragma unroll 8
        for (int t = 0; t < TILE; t++) {
            float4 o = circ[t];
            float xd = o.y - me.y, yd = o.z - me.z;
            float d2 = xd * xd + yd * yd;
            float inv = d2 > 0.0f ? rsqrtf(d2) : 0.0f;  // self and padding contribute nothing
            float pull = G * me.x * o.x * inv * inv * inv;
            fx += pull * xd;
            fy += pull * yd;
        }
        __syncthreads();                               // done with this partition
    }
    if (i < n) f[i] = make_float2(fx, fy);
}

int main(int argc, char **argv) {
    int max_n = arg_int(argc, argv, 1, 65536);
    const int TILE = 256;
    std::vector<int> sizes = {100, 4096, 16384};
    if (max_n >= 65536) sizes.push_back(65536);

    printf("N-body force computation (n^2 pairs). Times in microseconds.\n");
    printf("%7s %12s %12s %12s %12s %12s %10s %10s\n", "n", "CPU 1 core", "GPU naive", "GPU tiled",
           "tiled GFLOP/s", "+copies", "speedup", "rel error");
    for (int n : sizes) {
        std::vector<Body> hb(n);
        std::vector<float4> h4(n);
        std::vector<float2> ref(n), out(n);
        srand(3);
        for (int i = 0; i < n; i++) {
            hb[i] = {1.0f + rand() % 10, (rand() % 100000) / 100.0f, (rand() % 100000) / 100.0f};
            h4[i] = make_float4(hb[i].m, hb[i].x, hb[i].y, 0.0f);
        }
        // Above 16384 bodies the CPU computes a sample of rows and its time is scaled up.
        int rows = n <= 16384 ? n : (int)((1LL << 28) / n);
        CpuTimer ct; ct.start();
        forces_cpu(hb.data(), ref.data(), n, rows);
        double cpu_us = ct.stop() * 1e3 * n / rows;

        float4 *d_b; float2 *d_f;
        CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_f, n * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_b, h4.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        int block = TILE, grid = (n + block - 1) / block;
        int reps = n <= 4096 ? 100 : 10;
        GpuTimer gt;

        forces_naive<<<grid, block>>>(d_b, d_f, n); CUDA_CHECK_KERNEL();
        gt.start();
        for (int r = 0; r < reps; r++) forces_naive<<<grid, block>>>(d_b, d_f, n);
        double naive_us = gt.stop() * 1e3 / reps;

        forces_tiled<TILE><<<grid, block>>>(d_b, d_f, n); CUDA_CHECK_KERNEL();
        gt.start();
        for (int r = 0; r < reps; r++) forces_tiled<TILE><<<grid, block>>>(d_b, d_f, n);
        double tiled_us = gt.stop() * 1e3 / reps;

        gt.start();
        CUDA_CHECK(cudaMemcpy(d_b, h4.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        forces_tiled<TILE><<<grid, block>>>(d_b, d_f, n);
        CUDA_CHECK(cudaMemcpy(out.data(), d_f, n * sizeof(float2), cudaMemcpyDeviceToHost));
        double e2e_us = gt.stop() * 1e3;

        // Error relative to the largest force component (forces nearly cancel for many bodies).
        double err = 0, big = 1e-30;
        for (int i = 0; i < rows; i++) {
            err = fmax(err, fmax(fabs(out[i].x - ref[i].x), fabs(out[i].y - ref[i].y)));
            big = fmax(big, fmax(fabs(ref[i].x), fabs(ref[i].y)));
        }
        printf("%7d %11.1f%s %12.1f %12.1f %12.1f %12.1f %9.0fx %10.1e\n", n, cpu_us, rows < n ? "*" : " ",
               naive_us, tiled_us,
               FLOPS_PER_PAIR * n * (double)n / tiled_us / 1e3, e2e_us, cpu_us / tiled_us, err / big);
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_f));
    }
    printf("* CPU time estimated from the first rows of the force matrix, scaled to n rows.\n");
    printf("\nThe C* simulator runs n = 100 as Figure 9.3 (100 processes) and Figure 9.4 (RING(25), partitions of 4).\n");
    return 0;
}
