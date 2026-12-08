// cuda_utils.h -- shared helpers for the CS610 CUDA labs
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>

// Wrap every CUDA runtime call: report the error name, message and source line, then stop.
#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s (%s) at %s:%d\n",                      \
                    cudaGetErrorName(err_), cudaGetErrorString(err_),             \
                    __FILE__, __LINE__);                                          \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

// A kernel launch returns nothing, so check the launch itself and then wait for the
// kernel to finish so that errors inside the kernel are reported here too.
#define CUDA_CHECK_KERNEL()                                                       \
    do {                                                                          \
        CUDA_CHECK(cudaGetLastError());                                           \
        CUDA_CHECK(cudaDeviceSynchronize());                                      \
    } while (0)

// Times GPU work with CUDA events: they are recorded in the GPU's own stream, so the
// measurement covers exactly the work queued between start() and stop().
struct GpuTimer {
    cudaEvent_t start_, stop_;
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&start_)); CUDA_CHECK(cudaEventCreate(&stop_)); }
    ~GpuTimer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start_, s)); }
    float stop(cudaStream_t s = 0) {           // returns milliseconds
        CUDA_CHECK(cudaEventRecord(stop_, s));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// Wall-clock timer for host (CPU) code.
struct CpuTimer {
    std::chrono::high_resolution_clock::time_point t0;
    void start() { t0 = std::chrono::high_resolution_clock::now(); }
    double stop() {                            // returns milliseconds
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

inline int arg_int(int argc, char **argv, int idx, int def) {
    return argc > idx ? atoi(argv[idx]) : def;
}

// Uniform random floats in [lo, hi), reproducible for a given seed.
inline void fill_random(float *a, size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
    srand(seed);
    for (size_t i = 0; i < n; i++)
        a[i] = lo + (hi - lo) * (float)rand() / ((float)RAND_MAX + 1.0f);
}

// Largest |a-b| relative to the largest |ref|: a scale-free error measure for results
// whose sums were added in a different order on the CPU and the GPU.
inline double rel_max_error(const float *got, const float *ref, size_t n) {
    double max_err = 0.0, max_ref = 1e-30;
    for (size_t i = 0; i < n; i++) {
        max_err = fmax(max_err, fabs((double)got[i] - (double)ref[i]));
        max_ref = fmax(max_ref, fabs((double)ref[i]));
    }
    return max_err / max_ref;
}

// Peak DRAM bandwidth (GB/s) from the device's memory clock and bus width.
inline double peak_bandwidth_gbs(int dev = 0) {
    int mem_clock_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    return 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;   // x2: double data rate
}
