"""Lab 9b: Where machine-learning speed comes from.

Three measurements that connect the CUDA labs to model training:
  1. Matrix multiply: CPU vs GPU FP32 vs GPU FP16 (Tensor Cores) -- Labs 2 and 8.
  2. Arithmetic intensity: element-wise ops are memory-bound, matmul is compute-bound.
  3. Training throughput of a small MLP vs batch size and precision: bigger batches give
     the GPU more parallel work (occupancy), and automatic mixed precision (AMP) uses
     Tensor Cores and halves memory traffic.

Run on the GPU VM:  python lab09_torch_speed.py
"""
import time

import torch
import torch.nn as nn


def gpu_ms(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / reps


def matmul_section(n=4096):
    print(f"1. Matrix multiply {n} x {n} ({2 * n**3 / 1e9:.0f} GFLOP)")
    a_cpu, b_cpu = torch.randn(n, n), torch.randn(n, n)
    t0 = time.perf_counter()
    a_cpu @ b_cpu
    cpu_ms = (time.perf_counter() - t0) * 1000
    print(f"   CPU ({torch.get_num_threads()} threads, FP32): {cpu_ms:9.1f} ms  "
          f"{2 * n**3 / cpu_ms / 1e6:8.0f} GFLOP/s")
    a, b = a_cpu.cuda(), b_cpu.cuda()
    for name, dtype in [("GPU FP32", torch.float32), ("GPU FP16 (Tensor Cores)", torch.float16)]:
        x, y = a.to(dtype), b.to(dtype)
        ms = gpu_ms(lambda: x @ y)
        print(f"   {name:28s}: {ms:9.2f} ms  {2 * n**3 / ms / 1e6:8.0f} GFLOP/s  "
              f"({cpu_ms / ms:.0f}x the CPU)")


def intensity_section(n=4096):
    print("\n2. Arithmetic intensity (flops per byte of DRAM traffic)")
    x = torch.randn(n, n, device="cuda")
    y = torch.randn(n, n, device="cuda")
    ms_add = gpu_ms(lambda: x + y)
    ms_mm = gpu_ms(lambda: x @ y)
    bytes_add = 3 * n * n * 4
    print(f"   x + y : {n * n / ms_add / 1e6:8.0f} GFLOP/s, {bytes_add / ms_add / 1e6:6.0f} GB/s  "
          f"-> 1 flop per 12 bytes: memory-bound")
    print(f"   x @ y : {2 * n**3 / ms_mm / 1e6:8.0f} GFLOP/s                -> ~n/6 flops per byte: compute-bound")


def training_section():
    print("\n3. Training throughput of an MLP (4096 -> 4096 -> 4096 -> 10)")
    model = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(),
                          nn.Linear(4096, 10)).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")
    print(f"   {'batch':>6s} {'FP32 samples/s':>16s} {'AMP samples/s':>15s}")
    for batch in [16, 64, 256, 1024]:
        x = torch.randn(batch, 4096, device="cuda")
        y = torch.randint(0, 10, (batch,), device="cuda")

        def step_fp32():
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x), y).backward()
            opt.step()

        def step_amp():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        fp32 = batch / gpu_ms(step_fp32, reps=10) * 1000
        amp = batch / gpu_ms(step_amp, reps=10) * 1000
        print(f"   {batch:6d} {fp32:16.0f} {amp:15.0f}")
    print("   Small batches cannot fill the GPU's thousands of threads; AMP uses Tensor Cores.")


def main():
    assert torch.cuda.is_available(), "This lab needs a CUDA GPU"
    print("GPU:", torch.cuda.get_device_name(0), "| PyTorch", torch.__version__, "\n")
    matmul_section()
    intensity_section()
    training_section()


if __name__ == "__main__":
    main()
