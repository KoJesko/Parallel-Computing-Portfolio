// Lab 6: Jacobi relaxation with a convergence test (textbook 6.2 and 6.6).
//
// Solve Laplace's equation on a (W x W) grid: every interior point becomes the average of
// its four neighbours, repeated until the largest change is below a tolerance.
//
// C* version: forall processes, a barrier after each sweep, and an aggregation (max) for
// the convergence test. CUDA version:
//   * one thread per grid point;
//   * the barrier between sweeps is the kernel boundary itself (all blocks of one launch
//     finish before the next launch starts);
//   * the convergence test is a block-level max reduction plus one atomicMax per block;
//   * the shared-memory version loads each block's tile plus a one-point halo once, so
//     every neighbour read after that is on-chip (locality, as in data partitioning, ch. 9);
//   * reading the max back to the CPU every sweep forces a host-device round trip, so the
//     test is done only every K sweeps (textbook 6.6.4, improving performance).
//
// Extension (Part 3): red-black Gauss-Seidel and red-black SOR, run to the same convergence
// test as Jacobi, with the distance of each answer from the fully converged solution.
//
// Usage: ./lab06_jacobi [N=1024] [sweeps=500] [conv_N=256] [tol=1e-3]
#include "cuda_utils.h"

#define BX 32
#define BY 8

// Max over the whole block (2-D block, BX*BY threads); result valid in thread (0,0).
__device__ float block_max(float v) {
    __shared__ float warp_max[32];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int lane = tid % 32, warp = tid / 32;
    for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    int nwarps = (blockDim.x * blockDim.y + 31) / 32;
    v = (tid < nwarps) ? warp_max[lane] : 0.0f;
    if (warp == 0)
        for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}

// For non-negative floats, the IEEE bit patterns sort in the same order as the values,
// so an integer atomicMax on the bits is a float atomicMax.
__device__ void atomic_max_nonneg(float *addr, float v) {
    atomicMax((int *)addr, __float_as_int(v));
}

template <bool CHECK>
__global__ void jacobi_global(const float *in, float *out, int w, float *maxdiff) {
    int j = blockIdx.x * BX + threadIdx.x + 1;   // interior columns 1..w-2
    int i = blockIdx.y * BY + threadIdx.y + 1;   // interior rows    1..w-2
    float diff = 0.0f;
    if (i < w - 1 && j < w - 1) {
        float v = 0.25f * (in[(i - 1) * w + j] + in[(i + 1) * w + j] + in[i * w + j - 1] + in[i * w + j + 1]);
        out[i * w + j] = v;
        if (CHECK) diff = fabsf(v - in[i * w + j]);
    }
    if (CHECK) {
        diff = block_max(diff);
        if (threadIdx.x == 0 && threadIdx.y == 0) atomic_max_nonneg(maxdiff, diff);
    }
}

template <bool CHECK>
__global__ void jacobi_shared(const float *in, float *out, int w, float *maxdiff) {
    __shared__ float s[BY + 2][BX + 2];
    int tx = threadIdx.x, ty = threadIdx.y;
    int j = blockIdx.x * BX + tx + 1;
    int i = blockIdx.y * BY + ty + 1;
    // Centre point, then the halo: edge threads of the block fetch one extra point each.
    if (i < w && j < w)                      s[ty + 1][tx + 1] = in[i * w + j];
    if (tx == 0 && i < w)                    s[ty + 1][0]      = in[i * w + j - 1];
    if (tx == BX - 1 && i < w && j + 1 < w)  s[ty + 1][BX + 1] = in[i * w + j + 1];
    if (ty == 0 && j < w)                    s[0][tx + 1]      = in[(i - 1) * w + j];
    if (ty == BY - 1 && j < w && i + 1 < w)  s[BY + 1][tx + 1] = in[(i + 1) * w + j];
    __syncthreads();

    float diff = 0.0f;
    if (i < w - 1 && j < w - 1) {
        float v = 0.25f * (s[ty][tx + 1] + s[ty + 2][tx + 1] + s[ty + 1][tx] + s[ty + 1][tx + 2]);
        out[i * w + j] = v;
        if (CHECK) diff = fabsf(v - s[ty + 1][tx + 1]);
    }
    if (CHECK) {
        diff = block_max(diff);
        if (tx == 0 && ty == 0) atomic_max_nonneg(maxdiff, diff);
    }
}

// ---------------- Extension (question 6): red-black relaxation ----------------
// Colour point (i,j) red if (i+j) is even, black if odd. Every neighbour of a red point is
// black, so all red points can be updated at once, in place, from the current black values,
// then all black points from the new red values (textbook ch. 6, Programming Project 1).
// Each half-sweep is one launch, so the kernel boundary is again the barrier. omega = 1 is
// red-black Gauss-Seidel; 1 < omega < 2 is successive over-relaxation (SOR).
// One thread per point of the given colour: thread (jj, row) handles column
// j = j0 + 2*jj, where j0 is the first interior column of that colour in row i.
template <bool CHECK>
__global__ void redblack_half(float *g, int w, int color, float omega, float *maxdiff) {
    int i = blockIdx.y * BY + threadIdx.y + 1;
    int j = 1 + ((i + 1 + color) & 1) + 2 * (blockIdx.x * BX + threadIdx.x);
    float diff = 0.0f;
    if (i < w - 1 && j < w - 1) {
        float old = g[i * w + j];
        float gs = 0.25f * (g[(i - 1) * w + j] + g[(i + 1) * w + j] + g[i * w + j - 1] + g[i * w + j + 1]);
        float v = old + __fmul_rn(omega, gs - old);   // no FMA contraction: matches the CPU bit for bit
        g[i * w + j] = v;
        if (CHECK) diff = fabsf(v - old);
    }
    if (CHECK) {
        diff = block_max(diff);
        if (threadIdx.x == 0 && threadIdx.y == 0) atomic_max_nonneg(maxdiff, diff);
    }
}

static void cpu_redblack_sweep(float *g, int w, float omega) {
    for (int color = 0; color < 2; color++)
        for (int i = 1; i < w - 1; i++)
            for (int j = 1 + ((i + 1 + color) & 1); j < w - 1; j += 2) {
                float old = g[i * w + j];
                float gs = 0.25f * (g[(i - 1) * w + j] + g[(i + 1) * w + j] + g[i * w + j - 1] + g[i * w + j + 1]);
                g[i * w + j] = old + omega * (gs - old);
            }
}

// Boundary: top edge held at 100 degrees, the other edges and the interior start at 0.
static void init_grid(float *g, int w) {
    for (int i = 0; i < w * w; i++) g[i] = 0.0f;
    for (int j = 0; j < w; j++) g[j] = 100.0f;
}

static void cpu_sweep(const float *in, float *out, int w) {
    for (int i = 1; i < w - 1; i++)
        for (int j = 1; j < w - 1; j++)
            out[i * w + j] = 0.25f * (in[(i - 1) * w + j] + in[(i + 1) * w + j] + in[i * w + j - 1] + in[i * w + j + 1]);
}

int main(int argc, char **argv) {
    int n = arg_int(argc, argv, 1, 1024);          // interior points per side
    int sweeps = arg_int(argc, argv, 2, 500);
    int conv_n = arg_int(argc, argv, 3, 256);
    float tol = argc > 4 ? (float)atof(argv[4]) : 1e-3f;

    // ---------- Part 1: fixed number of sweeps, CPU vs GPU, global vs shared ----------
    int w = n + 2;
    size_t bytes = (size_t)w * w * sizeof(float);
    float *a = (float *)malloc(bytes), *b = (float *)malloc(bytes), *h = (float *)malloc(bytes);
    init_grid(a, w);
    init_grid(b, w);

    CpuTimer ct;
    ct.start();
    for (int s = 0; s < sweeps; s++) { cpu_sweep(a, b, w); float *tmp = a; a = b; b = tmp; }
    double cpu_ms = ct.stop();                      // result now in a

    float *d0, *d1, *dmax;
    CUDA_CHECK(cudaMalloc(&d0, bytes));
    CUDA_CHECK(cudaMalloc(&d1, bytes));
    CUDA_CHECK(cudaMalloc(&dmax, sizeof(float)));
    dim3 block(BX, BY), grid((n + BX - 1) / BX, (n + BY - 1) / BY);

    printf("Part 1: %d x %d interior points, %d sweeps (no convergence test)\n", n, n, sweeps);
    printf("  %-18s %10s %12s %9s %10s\n", "version", "total ms", "us/sweep", "speedup", "max |err|");
    printf("  %-18s %10.1f %12.1f %9s %10s\n", "CPU 1 core", cpu_ms, 1000.0 * cpu_ms / sweeps, "1.0x", "-");

    for (int version = 0; version < 2; version++) {
        init_grid(h, w);
        CUDA_CHECK(cudaMemcpy(d0, h, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d1, h, bytes, cudaMemcpyHostToDevice));
        float *in = d0, *out = d1;
        GpuTimer t;
        t.start();
        for (int s = 0; s < sweeps; s++) {
            if (version == 0) jacobi_global<false><<<grid, block>>>(in, out, w, dmax);
            else              jacobi_shared<false><<<grid, block>>>(in, out, w, dmax);
            float *tmp = in; in = out; out = tmp;      // swap: no copying, just pointers
        }
        float ms = t.stop();
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(h, in, bytes, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (size_t k = 0; k < (size_t)w * w; k++) err = fmax(err, fabs((double)h[k] - a[k]));
        printf("  %-18s %10.1f %12.1f %8.1fx %10.1e\n", version == 0 ? "GPU global memory" : "GPU shared tile",
               ms, 1000.0 * ms / sweeps, cpu_ms / ms, err);
    }
    cudaFree(d0); cudaFree(d1);
    free(a); free(b);

    // ---------- Part 2: run to convergence, testing every K sweeps ----------
    int cw = conv_n + 2;
    size_t cbytes = (size_t)cw * cw * sizeof(float);
    float *hc = (float *)malloc(cbytes);
    CUDA_CHECK(cudaMalloc(&d0, cbytes));
    CUDA_CHECK(cudaMalloc(&d1, cbytes));
    dim3 cgrid((conv_n + BX - 1) / BX, (conv_n + BY - 1) / BY);
    const int max_sweeps = 200000;

    printf("\nPart 2: %d x %d to convergence (max change < %g), shared-tile kernel\n", conv_n, conv_n, tol);
    printf("  %-10s %8s %10s %12s %12s\n", "test every", "sweeps", "total ms", "us/sweep", "final max");
    int ks[] = {1, 10, 100};
    for (int K : ks) {
        init_grid(hc, cw);
        CUDA_CHECK(cudaMemcpy(d0, hc, cbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d1, hc, cbytes, cudaMemcpyHostToDevice));
        float *in = d0, *out = d1, maxdiff = 1e30f;
        int s = 0;
        GpuTimer t;
        t.start();
        while (s < max_sweeps) {
            s++;
            if (s % K == 0) {
                CUDA_CHECK(cudaMemsetAsync(dmax, 0, sizeof(float)));
                jacobi_shared<true><<<cgrid, block>>>(in, out, cw, dmax);
                CUDA_CHECK(cudaMemcpy(&maxdiff, dmax, sizeof(float), cudaMemcpyDeviceToHost));  // waits for the GPU
            } else {
                jacobi_shared<false><<<cgrid, block>>>(in, out, cw, dmax);
            }
            float *tmp = in; in = out; out = tmp;
            if (s % K == 0 && maxdiff < tol) break;
        }
        float ms = t.stop();
        CUDA_CHECK_KERNEL();
        printf("  %-10d %8d %10.1f %12.2f %12.2e\n", K, s, ms, 1000.0 * ms / s, maxdiff);
    }

    // ---------- Part 3 (extension, question 6): red-black relaxation vs Jacobi ----------
    const int K = 10;
    dim3 rbgrid(((conv_n + 1) / 2 + BX - 1) / BX, (conv_n + BY - 1) / BY);
    float omega_opt = 2.0f / (1.0f + sinf((float)M_PI / (conv_n + 1)));   // optimal SOR factor

    // Red-black to convergence, in place on d0, testing every K sweeps. Returns the sweeps.
    auto run_redblack = [&](float omega, float tolerance, float &ms, int cap) {
        init_grid(hc, cw);
        CUDA_CHECK(cudaMemcpy(d0, hc, cbytes, cudaMemcpyHostToDevice));
        float maxdiff = 1e30f;
        int s = 0;
        GpuTimer t;
        t.start();
        while (s < cap) {
            s++;
            if (s % K == 0) {
                CUDA_CHECK(cudaMemsetAsync(dmax, 0, sizeof(float)));
                redblack_half<true><<<rbgrid, block>>>(d0, cw, 0, omega, dmax);
                redblack_half<true><<<rbgrid, block>>>(d0, cw, 1, omega, dmax);
                CUDA_CHECK(cudaMemcpy(&maxdiff, dmax, sizeof(float), cudaMemcpyDeviceToHost));
                if (maxdiff < tolerance) break;
            } else {
                redblack_half<false><<<rbgrid, block>>>(d0, cw, 0, omega, dmax);
                redblack_half<false><<<rbgrid, block>>>(d0, cw, 1, omega, dmax);
            }
        }
        ms = t.stop();
        CUDA_CHECK_KERNEL();
        return s;
    };
    auto max_abs_diff = [&](const float *x, const float *y) {
        double e = 0.0;
        for (size_t k = 0; k < (size_t)cw * cw; k++) e = fmax(e, fabs((double)x[k] - y[k]));
        return e;
    };

    printf("\nPart 3 (extension): red-black relaxation, %d x %d, test every %d sweeps\n", conv_n, conv_n, K);
    // (a) correctness: 50 red-black SOR sweeps on the GPU against the same sweeps on the CPU
    {
        float *cref = (float *)malloc(cbytes);
        init_grid(cref, cw);
        for (int s = 0; s < 50; s++) cpu_redblack_sweep(cref, cw, omega_opt);
        init_grid(hc, cw);
        CUDA_CHECK(cudaMemcpy(d0, hc, cbytes, cudaMemcpyHostToDevice));
        for (int s = 0; s < 50; s++) {
            redblack_half<false><<<rbgrid, block>>>(d0, cw, 0, omega_opt, dmax);
            redblack_half<false><<<rbgrid, block>>>(d0, cw, 1, omega_opt, dmax);
        }
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(hc, d0, cbytes, cudaMemcpyDeviceToHost));
        printf("  check: 50 GPU red-black SOR sweeps vs CPU, max |err| = %.1e\n", max_abs_diff(hc, cref));
        free(cref);
    }
    // (b) the converged answer u*: 20,000 red-black SOR sweeps. SOR shrinks the error by about
    // (omega - 1) per sweep, so this is converged to FP32 rounding. (A test such as "change
    // < 1e-6" never succeeds: near 100 the spacing of FP32 numbers is already 7.6e-6.)
    float *ustar = (float *)malloc(cbytes), *jac = (float *)malloc(cbytes), ms;
    int ref_sweeps = run_redblack(omega_opt, 0.0f, ms, 20000);
    CUDA_CHECK(cudaMemcpy(ustar, d0, cbytes, cudaMemcpyDeviceToHost));
    printf("  reference u*: %d red-black SOR sweeps (converged to FP32 rounding)\n", ref_sweeps);
    printf("  %-26s %8s %10s %10s %12s\n", "method (change < tol)", "sweeps", "total ms", "us/sweep", "max|u - u*|");

    // (c) Jacobi (shared tile) with the same test, for comparison
    {
        init_grid(hc, cw);
        CUDA_CHECK(cudaMemcpy(d0, hc, cbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d1, hc, cbytes, cudaMemcpyHostToDevice));
        float *in = d0, *out = d1, maxdiff = 1e30f;
        int s = 0;
        GpuTimer t;
        t.start();
        while (s < max_sweeps) {
            s++;
            if (s % K == 0) {
                CUDA_CHECK(cudaMemsetAsync(dmax, 0, sizeof(float)));
                jacobi_shared<true><<<cgrid, block>>>(in, out, cw, dmax);
                CUDA_CHECK(cudaMemcpy(&maxdiff, dmax, sizeof(float), cudaMemcpyDeviceToHost));
            } else {
                jacobi_shared<false><<<cgrid, block>>>(in, out, cw, dmax);
            }
            float *tmp = in; in = out; out = tmp;
            if (s % K == 0 && maxdiff < tol) break;
        }
        ms = t.stop();
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(jac, in, cbytes, cudaMemcpyDeviceToHost));
        printf("  %-26s %8d %10.1f %10.2f %12.3f\n", "Jacobi", s, ms, 1000.0 * ms / s, max_abs_diff(jac, ustar));
    }
    // (d) red-black Gauss-Seidel (omega = 1) and red-black SOR (optimal omega)
    float omegas[] = {1.0f, omega_opt};
    for (float om : omegas) {
        int s = run_redblack(om, tol, ms, max_sweeps);
        CUDA_CHECK(cudaMemcpy(hc, d0, cbytes, cudaMemcpyDeviceToHost));
        char name[64];
        if (om == 1.0f) snprintf(name, sizeof(name), "red-black Gauss-Seidel");
        else            snprintf(name, sizeof(name), "red-black SOR, w = %.4f", om);
        printf("  %-26s %8d %10.1f %10.2f %12.3f\n", name, s, ms, 1000.0 * ms / s, max_abs_diff(hc, ustar));
    }
    free(ustar); free(jac);

    cudaFree(d0); cudaFree(d1); cudaFree(dmax); free(hc); free(h);
    return 0;
}
