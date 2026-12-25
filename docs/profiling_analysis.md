# GPU Performance Analysis

## 1. Overview

This module provides GPU profiling workloads and analyzes the performance of GEMM, Softmax, and RMSNorm using existing benchmark results.

The profiling workloads are designed for NVIDIA Nsight Compute.

## 2. Profiling Workloads

| Operator | Version | Shape | Validation |
|---|---|---|---|
| GEMM | V01 | 2048 x 2048 x 2048 | Passed |
| GEMM | V03 | 2048 x 2048 x 2048 | Passed |
| Softmax | V01 | 1024 x 4096 | Passed |
| Softmax | V03 | 1024 x 4096 | Passed |
| RMSNorm | V01 | 4096 x 1024 | Passed |
| RMSNorm | V02 | 4096 x 1024 | Passed |

All six workloads executed successfully on an NVIDIA GeForce RTX 4090 with CUDA 12.8 and PyTorch 2.6.0a0.

Workload validation confirms successful execution and expected output shapes.

## 3. Benchmark Comparison

The following results are taken from previously completed benchmarks.

| Operator | GPU | Baseline (ms) | Optimized (ms) | Speedup |
|---|---|---:|---:|---:|
| GEMM | RTX 4090 | 3.159245 | 0.738458 | 4.28x |
| Softmax | RTX 5090 | 0.831389 | 0.012355 | 67.29x |
| RMSNorm | RTX 4090 | 0.013107 | 0.012232 | 1.07x |

Each speedup is calculated against its corresponding CUDA V01 implementation on the same GPU.

### GEMM

Register tiling improves data reuse and reduces shared memory accesses by accumulating multiple output elements in registers.

CUDA V03 achieves 23.265 TFLOPS and a 4.28x speedup over V01 for the selected workload.

### Softmax

Parallel reduction eliminates the serial row-wise reduction bottleneck of V01. Warp-level reduction further reduces shared memory usage and synchronization overhead.

CUDA V03 achieves a 67.29x speedup over V01 for the selected workload.

### RMSNorm

Vectorized memory access and warp-level reduction reduce memory instruction and synchronization overhead.

CUDA V02 achieves an effective bandwidth of 2743.503 GB/s and a 1.07x speedup over V01 for the selected workload.

## 4. Profiling Methodology

The profiling script performs warmup iterations before capturing a single kernel execution.

Example:

```bash
mkdir -p results/profiling

ncu \
    --profile-from-start off \
    --section SpeedOfLight \
    --section LaunchStats \
    --section Occupancy \
    --section MemoryWorkloadAnalysis \
    --export results/profiling/gemm_v01 \
    python3 -m profiling.profile_kernels \
    --operator gemm \
    --version v01
```

The intended metrics include compute throughput, memory throughput, achieved occupancy, register usage, shared memory usage, and cache hit rates.

## 5. Limitations

Hardware performance counter collection is pending due to GPU access restrictions (ERR_NVGPUCTRPERM) in the rented environment.

Performance explanations are based on implementation characteristics and measured benchmark results rather than hardware counter measurements.

Effective bandwidth represents logical memory traffic, not measured DRAM throughput.

## 6. References

- [GEMM Optimization](gemm_optimization.md)
- [Softmax Optimization](softmax_optimization.md)
- [RMSNorm Optimization](rmsnorm_optimization.md)
- [Profiling Results](../results/profiling/)
- [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute)