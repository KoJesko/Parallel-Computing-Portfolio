// Exercise 4: CPU fairness in N-body.
//
// tb04's forces_cpu does a sqrtf and three divisions per pair, while the GPU kernel does one
// rsqrtf and only multiplications. Here the CPU gets the same treatment:
//   cpu_original : tb04's loop (sqrt, 3 divisions, a branch)
//   cpu_rsqrt    : one reciprocal square root per pair, no divisions in the loop, no branch
//                  (self-interaction masked with a select), so the compiler can vectorize
//   cpu_rsqrt_omp: the same loop on every core with #pragma omp parallel for
// and the GPU speedup is recomputed against the best CPU version.
//
// Build: nvcc -O3 -arch=sm_XX -Xcompiler "-O3 -march=native -fopenmp" ... -lgomp
// Usage: ./ex4_nbody_cpu_fairness
#include "cuda_utils.h"
#include <omp.h>
#include <vector>

#define G 1.0f
#define FLOPS_PER_PAIR 20.0

struct Body { float m, x, y; };

// tb04's version, unchanged.
static void cpu_original(const Body *b, float2 *f, int n, int rows) {
    for (int i = 0; i < rows; i++) {
        float fx = 0, fy = 0;
        for (int j = 0; j < n; j++) {
            float xd = b[j].x - b[i].x, yd = b[j].y - b[i].y;
            float d2 = xd * xd + yd * yd;
            if (d2 > 0.0f) {
                float d = sqrtf(d2);
                float pull = G * b[i].m * b[j].m / d2;
                fx += pull * xd / d;
                fy += pull * yd / d;
            }
        }
        f[i] = make_float2(fx, fy);
    }
}

// One reciprocal square root per pair; the per-body constant G*m_i is applied once at the end.
static inline void row_rsqrt(const Body *__restrict b, float2 *f, int n, int i) {
    float xi = b[i].x, yi = b[i].y, fx = 0, fy = 0;
    for (int j = 0; j < n; j++) {
        float xd = b[j].x - xi, yd = b[j].y - yi;
        float d2 = xd * xd + yd * yd;
        float inv = 1.0f / sqrtf(d2 > 0.0f ? d2 : 1.0f);   // a reciprocal square root
        inv = d2 > 0.0f ? inv : 0.0f;                       // self: contributes nothing
        float s = b[j].m * inv * inv * inv;
        fx += s * xd;
        fy += s * yd;
    }
    f[i] = make_float2(G * b[i].m * fx, G * b[i].m * fy);
}

static void cpu_rsqrt(const Body *b, float2 *f, int n, int rows) {
    for (int i = 0; i < rows; i++) row_rsqrt(b, f, n, i);
}

static void cpu_rsqrt_omp(const Body *b, float2 *f, int n, int rows) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++) row_rsqrt(b, f, n, i);
}

template <int TILE>
__global__ void forces_tiled(const float4 *b, float2 *f, int n) {   // as in tb04
    __shared__ float4 circ[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 me = (i < n) ? b[i] : make_float4(0, 0, 0, 0);
    float fx = 0, fy = 0;
    for (int base = 0; base < n; base += TILE) {
        int j = base + threadIdx.x;
        circ[threadIdx.x] = (j < n) ? b[j] : make_float4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll 8
        for (int t = 0; t < TILE; t++) {
            float4 o = circ[t];
            float xd = o.y - me.y, yd = o.z - me.z;
            float d2 = xd * xd + yd * yd;
            float inv = d2 > 0.0f ? rsqrtf(d2) : 0.0f;
            float pull = G * me.x * o.x * inv * inv * inv;
            fx += pull * xd;
            fy += pull * yd;
        }
        __syncthreads();
    }
    if (i < n) f[i] = make_float2(fx, fy);
}

static double rel_err(const float2 *a, const float2 *ref, int rows) {
    double err = 0, big = 1e-30;
    for (int i = 0; i < rows; i++) {
        err = fmax(err, fmax(fabs(a[i].x - ref[i].x), fabs(a[i].y - ref[i].y)));
        big = fmax(big, fmax(fabs(ref[i].x), fabs(ref[i].y)));
    }
    return err / big;
}

int main() {
    const int TILE = 256;
    int threads = omp_get_max_threads();
    printf("N-body forces, CPU fairness. %d OpenMP threads. Times in ms (rows sampled above 16384 and scaled).\n",
           threads);
    printf("%7s %12s %12s %12s %10s %10s %12s %12s %12s\n", "n", "original", "rsqrt", "rsqrt+omp",
           "rsqrt gain", "omp gain", "GPU tiled", "GPU/orig", "GPU/omp");
    for (int n : {4096, 16384, 65536}) {
        std::vector<Body> hb(n);
        std::vector<float4> h4(n);
        std::vector<float2> ref(n), a(n), c(n), out(n);
        srand(3);
        for (int i = 0; i < n; i++) {
            hb[i] = {1.0f + rand() % 10, (rand() % 100000) / 100.0f, (rand() % 100000) / 100.0f};
            h4[i] = make_float4(hb[i].m, hb[i].x, hb[i].y, 0.0f);
        }
        int rows = n <= 16384 ? n : (int)((1LL << 28) / n);
        double scale = (double)n / rows;
        CpuTimer ct;
        ct.start(); cpu_original(hb.data(), ref.data(), n, rows);  double t_orig = ct.stop() * scale;
        ct.start(); cpu_rsqrt(hb.data(), a.data(), n, rows);       double t_rs = ct.stop() * scale;
        cpu_rsqrt_omp(hb.data(), c.data(), n, rows);               // warm up the thread pool
        ct.start(); cpu_rsqrt_omp(hb.data(), c.data(), n, rows);   double t_omp = ct.stop() * scale;

        float4 *d_b; float2 *d_f;
        CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_f, n * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_b, h4.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        int grid = (n + TILE - 1) / TILE;
        forces_tiled<TILE><<<grid, TILE>>>(d_b, d_f, n);
        CUDA_CHECK_KERNEL();
        GpuTimer gt;
        const int reps = 10;
        gt.start();
        for (int r = 0; r < reps; r++) forces_tiled<TILE><<<grid, TILE>>>(d_b, d_f, n);
        double t_gpu = gt.stop() / reps;
        CUDA_CHECK(cudaMemcpy(out.data(), d_f, n * sizeof(float2), cudaMemcpyDeviceToHost));

        printf("%7d %12.2f %12.2f %12.2f %9.1fx %9.1fx %12.3f %11.0fx %11.0fx\n", n, t_orig, t_rs, t_omp,
               t_orig / t_rs, t_rs / t_omp, t_gpu, t_orig / t_gpu, t_omp / t_gpu);
        printf("%7s rel. error vs original: rsqrt %.1e, omp %.1e, GPU %.1e   (CPU rsqrt: %.1f GFLOP/s, omp: %.1f GFLOP/s)\n",
               "", rel_err(a.data(), ref.data(), rows), rel_err(c.data(), ref.data(), rows),
               rel_err(out.data(), ref.data(), rows),
               FLOPS_PER_PAIR * n * (double)n / t_rs / 1e6, FLOPS_PER_PAIR * n * (double)n / t_omp / 1e6);
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_f));
    }
    return 0;
}
