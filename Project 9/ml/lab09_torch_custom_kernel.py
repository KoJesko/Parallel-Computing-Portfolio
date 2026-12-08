"""Lab 9a: Your own CUDA C kernel inside PyTorch.

PyTorch runs `torch.relu(x + b)` as two separate GPU kernels: one writes x + b to a
temporary tensor in DRAM, the next reads it back. Here we compile a fused CUDA C kernel at
run time (torch.utils.cpp_extension.load_inline), call it like any PyTorch function, and
compare it with eager PyTorch and with torch.compile, which generates fused kernels itself.
Extension (question 3): the same comparison for a fused bias + GELU kernel.

Run on the GPU VM:  python lab09_torch_custom_kernel.py
(first run compiles the extension, which takes about a minute)
"""
import time

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>

// One pass over memory: read x and b, write y. Grid-stride loop as in Lab 1.
__global__ void bias_relu_kernel(const float* __restrict__ x, const float* __restrict__ b,
                                 float* __restrict__ y, long long n, long long cols) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)blockDim.x * gridDim.x) {
        float v = x[i] + b[i % cols];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}

// Extension (question 3): fused bias + GELU, exact (erf) form as in torch.nn.functional.gelu:
// gelu(v) = 0.5 v (1 + erf(v / sqrt(2))). Same single pass over memory as bias_relu.
__global__ void bias_gelu_kernel(const float* __restrict__ x, const float* __restrict__ b,
                                 float* __restrict__ y, long long n, long long cols) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)blockDim.x * gridDim.x) {
        float v = x[i] + b[i % cols];
        y[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    }
}

torch::Tensor bias_relu(torch::Tensor x, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda() && b.is_cuda(), "x and b must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == x.size(-1), "b must match the last dimension of x");
    x = x.contiguous();
    b = b.contiguous();
    auto y = torch::empty_like(x);
    long long n = x.numel(), cols = x.size(-1);
    int threads = 256;
    int blocks = (int)std::min<long long>((n + threads - 1) / threads, 4096);
    // Launch on PyTorch's current stream so we are ordered with its other GPU work.
    bias_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), n, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda() && b.is_cuda(), "x and b must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == x.size(-1), "b must match the last dimension of x");
    x = x.contiguous();
    b = b.contiguous();
    auto y = torch::empty_like(x);
    long long n = x.numel(), cols = x.size(-1);
    int threads = 256;
    int blocks = (int)std::min<long long>((n + threads - 1) / threads, 4096);
    bias_gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), n, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""
CPP_SRC = ("torch::Tensor bias_relu(torch::Tensor x, torch::Tensor b);\n"
           "torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b);")


def bench(fn, *args, reps=50):
    """Average GPU time of fn(*args) in milliseconds, measured with CUDA events."""
    for _ in range(5):
        fn(*args)  # warm-up (and compilation for torch.compile)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn(*args)
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / reps


def main():
    assert torch.cuda.is_available(), "This lab needs a CUDA GPU"
    print("GPU:", torch.cuda.get_device_name(0))
    t0 = time.time()
    ext = load_inline(name="cs610_bias_relu", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["bias_relu", "bias_gelu"], extra_cuda_cflags=["-O3"], verbose=False)
    print(f"Extension compiled/loaded in {time.time() - t0:.1f} s\n")

    rows, cols = 8192, 4096  # e.g. a batch of 8192 vectors of 4096 features
    x = torch.randn(rows, cols, device="cuda")
    b = torch.randn(cols, device="cuda")

    eager = lambda x, b: torch.relu(x + b)
    expected = eager(x, b)
    assert torch.equal(ext.bias_relu(x, b), expected), "custom kernel gives a different answer"

    results = [("PyTorch eager (2 kernels)", bench(eager, x, b)),
               ("custom fused CUDA C kernel", bench(ext.bias_relu, x, b))]
    try:
        compiled = torch.compile(eager)
        assert torch.allclose(compiled(x, b), expected)
        results.append(("torch.compile (generated)", bench(compiled, x, b)))
    except Exception as e:  # torch.compile needs Triton; skip quietly if unavailable
        print("torch.compile skipped:", type(e).__name__, e)

    mb = x.numel() * 4 / 1e6
    print(f"x is {rows} x {cols} float32 = {mb:.0f} MB")
    print(f"{'version':30s} {'ms':>8s} {'GB/s (min. traffic)':>20s}")
    for name, ms in results:
        # minimum traffic: read x once and write y once
        print(f"{name:30s} {ms:8.3f} {2 * mb / ms:20.0f}")
    print("\nThe fused versions move half as many bytes, so for a memory-bound operation"
          " they approach 2x faster.")

    # ---- Extension (question 3): fused bias + GELU ----
    gelu_eager = lambda x, b: torch.nn.functional.gelu(x + b)
    expected = gelu_eager(x, b)
    got = ext.bias_gelu(x, b)
    err = (got - expected).abs().max().item()
    assert torch.allclose(got, expected, rtol=1e-6, atol=1e-6), f"bias_gelu differs by {err}"
    results = [("PyTorch eager gelu(x + b)", bench(gelu_eager, x, b)),
               ("custom fused bias+GELU kernel", bench(ext.bias_gelu, x, b))]
    try:
        compiled = torch.compile(gelu_eager)
        assert torch.allclose(compiled(x, b), expected, rtol=1e-6, atol=1e-6)
        results.append(("torch.compile gelu(x + b)", bench(compiled, x, b)))
    except Exception as e:
        print("torch.compile skipped:", type(e).__name__, e)
    print(f"\nExtension: bias + GELU (exact erf form), max |custom - PyTorch| = {err:.1e}")
    print(f"{'version':30s} {'ms':>8s} {'GB/s (min. traffic)':>20s}")
    for name, ms in results:
        print(f"{name:30s} {ms:8.3f} {2 * mb / ms:20.0f}")


if __name__ == "__main__":
    main()
