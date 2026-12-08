// Lab 0: What machine am I programming?
// Prints the GPU's organization (SMs, warps, registers, memory hierarchy) and the peak
// compute and memory rates that every later lab is measured against. Then shows how
// block size and per-thread register/shared-memory use decide occupancy.
//
// Build: nvcc -O3 -arch=sm_75 -Icommon lab00_device_query.cu -o bin/lab00_device_query
#include "cuda_utils.h"

// FP32 cores ("CUDA cores") per SM for common compute capabilities.
static int fp32_cores_per_sm(int major, int minor) {
    if (major == 7) return 64;                     // Volta 7.0, Turing 7.5
    if (major == 8) return minor == 0 ? 64 : 128;  // A100 8.0; A10G/RTX 8.6, L4 8.9
    if (major >= 9) return 128;                    // Hopper, Blackwell
    return 128;                                    // Pascal 6.1 and others: approximate
}

// Three toy kernels with different resource needs, to compare their occupancy.
__global__ void light_kernel(float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = x[i] * 2.0f;
}

__global__ void shared_heavy_kernel(float *x) {
    __shared__ float buf[8192];                    // 32 KB of shared memory per block
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    buf[threadIdx.x] = x[i];
    __syncthreads();
    x[i] = buf[(threadIdx.x + 1) % blockDim.x];
}

__global__ void register_heavy_kernel(float *x) {
    // 96 values kept live at once force the compiler to use ~100 registers per thread.
    float r[96];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 96; k++) r[k] = x[i + k * 4096];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 96; k++) s += r[k] * r[95 - k];
    x[i] = s;
}

template <typename K>
static void report_occupancy(const char *name, K kernel, int max_threads_per_sm) {
    cudaFuncAttributes fa;
    CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel));
    printf("  %-22s regs/thread=%3d  static smem/block=%6zu B\n", name, fa.numRegs, fa.sharedSizeBytes);
    for (int bs = 32; bs <= 1024; bs *= 2) {
        int blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, bs, 0));
        int active = blocks_per_sm * bs;
        if (blocks_per_sm == 0) {
            printf("      block=%4d  cannot launch: needs more registers or shared memory than one SM has\n", bs);
            continue;
        }
        printf("      block=%4d  blocks/SM=%2d  threads/SM=%4d  occupancy=%5.1f%%\n",
               bs, blocks_per_sm, active, 100.0 * active / max_threads_per_sm);
    }
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { printf("No CUDA device found.\n"); return 1; }

    int dev = 0;
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    int clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
    int cores = fp32_cores_per_sm(p.major, p.minor);

    int driver = 0, runtime = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));

    printf("=== Device %d: %s ===\n", dev, p.name);
    printf("Compute capability        : %d.%d  (compile with -arch=sm_%d%d)\n", p.major, p.minor, p.major, p.minor);
    printf("CUDA driver / runtime      : %d.%d / %d.%d\n", driver / 1000, (driver % 100) / 10, runtime / 1000, (runtime % 100) / 10);

    printf("\n--- Processors (the 'many processors' of the GPU) ---\n");
    printf("Streaming multiprocessors  : %d\n", p.multiProcessorCount);
    printf("FP32 cores per SM (approx) : %d  -> %d cores total\n", cores, cores * p.multiProcessorCount);
    printf("Warp size                  : %d threads (scheduled together, SIMT)\n", p.warpSize);
    printf("Max threads per block      : %d\n", p.maxThreadsPerBlock);
    printf("Max threads per SM         : %d  (= %d warps resident at once)\n", p.maxThreadsPerMultiProcessor, p.maxThreadsPerMultiProcessor / p.warpSize);
    printf("Max blocks per SM          : %d\n", p.maxBlocksPerMultiProcessor);
    printf("Max resident threads (GPU) : %d\n", p.maxThreadsPerMultiProcessor * p.multiProcessorCount);
    printf("Core clock                 : %.0f MHz\n", clock_khz / 1e3);

    printf("\n--- Memory hierarchy (fastest to slowest) ---\n");
    printf("Registers per SM           : %d x 32-bit (%d KB)\n", p.regsPerMultiprocessor, p.regsPerMultiprocessor * 4 / 1024);
    printf("Max registers per thread   : 255\n");
    printf("Shared memory per SM       : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
    printf("Shared memory per block    : %zu KB default, %zu KB opt-in max\n", p.sharedMemPerBlock / 1024, p.sharedMemPerBlockOptin / 1024);
    printf("L2 cache                   : %d KB (shared by all SMs)\n", p.l2CacheSize / 1024);
    printf("Constant memory            : %zu KB\n", p.totalConstMem / 1024);
    int bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    printf("Global memory (DRAM)       : %.1f GB, %d-bit bus\n", p.totalGlobalMem / 1e9, bus_bits);

    double peak_gflops = 2.0 * cores * p.multiProcessorCount * clock_khz / 1e6;  // FMA = 2 flops
    double peak_bw = peak_bandwidth_gbs(dev);
    printf("\n--- Peak rates (the roofline) ---\n");
    printf("Peak FP32                  : %.0f GFLOP/s\n", peak_gflops);
    printf("Peak DRAM bandwidth        : %.0f GB/s\n", peak_bw);
    printf("Machine balance            : %.1f flops per byte\n", peak_gflops / peak_bw);
    printf("  -> a kernel doing fewer flops per byte of DRAM traffic than this is memory-bound.\n");

    printf("\n--- Host <-> device and concurrency ---\n");
    printf("Copy engines               : %d (copies can overlap kernels)\n", p.asyncEngineCount);
    printf("Concurrent kernels         : %s\n", p.concurrentKernels ? "yes" : "no");
    printf("Unified addressing         : %s\n", p.unifiedAddressing ? "yes" : "no");
    printf("Managed (unified) memory   : %s\n", p.managedMemory ? "yes" : "no");

    printf("\n--- Occupancy: resident threads per SM / max threads per SM ---\n");
    report_occupancy("light_kernel", light_kernel, p.maxThreadsPerMultiProcessor);
    report_occupancy("shared_heavy_kernel", shared_heavy_kernel, p.maxThreadsPerMultiProcessor);
    report_occupancy("register_heavy_kernel", register_heavy_kernel, p.maxThreadsPerMultiProcessor);
    return 0;
}
