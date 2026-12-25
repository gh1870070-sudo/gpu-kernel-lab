# RMSNorm Optimization

## Overview

This module explores RMSNorm optimization on NVIDIA GPUs through parallel reduction, vectorized memory access, warp-level communication, and kernel fusion.

## Input Requirements

- Two-dimensional input tensor X and one-dimensional weight tensor W
- Contiguous FP32 tensors on the same CUDA device
- Positive input dimensions and matching weight size
- Finite positive epsilon (default: 1e-6)
- Finite inputs with FP32-representable square and reduction results
- Forward execution only

## Implementation Roadmap

| Version | Backend | Optimization | Status |
|---|---|---|---|
| Reference | PyTorch | Reference implementation | Implemented |
| V01 | CUDA | Shared memory reduction | Validated |
| V02 | CUDA | Vectorized warp reduction | Validated |
| Triton | Triton | Fused RMSNorm | Validated |

## Mathematical Formulation

For each input row, RMSNorm computes the inverse root mean square and applies a shared weight vector.

$$
r_i = \frac{1}{\sqrt{\frac{1}{N}\sum_{j=0}^{N-1}x_{ij}^2+\epsilon}}
$$

$$
y_{ij} = x_{ij}r_iw_j
$$

Unlike LayerNorm, RMSNorm does not subtract the input mean.

## V01 — Block Reduction

Each CUDA thread block processes one input row using 128 threads. Threads compute partial sums of squared values, perform a tree reduction in shared memory, and normalize the input using `rsqrtf`.

### Optimization

- One thread block per input row
- Coalesced memory access
- Shared memory reduction
- Fused normalization and weight multiplication

## V02 — Vectorized Warp Reduction

V02 improves V01 through vectorized memory access and two-stage reduction. Each warp computes a partial sum using warp shuffle operations, and the first warp performs the final reduction.

### Optimization

- `float4` vectorized loading and storing
- 16-byte address alignment checks
- Scalar fallback for unaligned addresses
- Scalar processing of remaining elements
- Warp-level reduction with `__shfl_down_sync`
- Reduced shared memory usage and synchronization

### Comparison with V01

| Feature | V01 | V02 |
|---|---|---|
| Threads per block | 128 | 128 |
| Memory access | Scalar | Vectorized with scalar fallback |
| Reduction | Shared memory | Warp shuffle and shared memory |
| Declared shared memory | 512 bytes | 20 bytes |
| Block synchronization | 8 | 2 |

## Triton — Fused RMSNorm

Each Triton program processes one input row and performs masked loading, squared-sum reduction, inverse RMS calculation, weight multiplication, and output storage within a single kernel.

### Optimization

- Row-wise kernel fusion
- Parallel reduction using `tl.sum`
- Inverse square root using `tl.rsqrt`
- Power-of-two block sizing
- Boundary masking
- Input value reuse

The implementation uses four warps per program without automatic tuning. The single-program implementation limits the row width to 16384 columns.

## Testing Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 |
| Architecture | Ada Lovelace |
| PyTorch | 2.6.0a0+ecf3bae40a.nv25.01 |
| PyTorch CUDA | 12.8 |
| Triton | 3.1.0 |
| Python | 3.12.3 |
| Data Type | FP32 |
| Epsilon | 1e-6 |

## Correctness Validation

All three custom implementations are compared against a CPU FP64 PyTorch reference.

| Test Category | Passed |
|---|---:|
| Multiple input shapes | 24 |
| Zero-valued inputs | 3 |
| Custom epsilon values | 3 |
| CPU input and weight rejection | 6 |
| Invalid tensor parameters | 33 |
| Invalid epsilon values | 12 |
| Total | 81 |

All 81 tests passed in 21.75 seconds. The tested shapes include single-element inputs, regular and irregular dimensions, and row widths up to 4097.

Dedicated tests for deliberately offset contiguous inputs and weights were not included in this validation.

## Benchmark Methodology

PyTorch native RMSNorm is used as the performance reference. Execution latency is measured using CUDA events.

- Warmup: 10
- Iterations: 20
- Repeats: 5
- Statistic: Median latency across repeats
- Metrics: Latency, effective bandwidth, and speedup over CUDA V01

Effective bandwidth counts one logical input read, one weight vector read, and one output write.

$$
\text{Effective Bandwidth (GB/s)} =
\frac{4(2MN+N)}{t_{\mathrm{ms}}\times10^6}
$$

The reported bandwidth represents logical throughput rather than measured physical DRAM bandwidth.

## Benchmark Results

### Execution Latency (ms)

| Shape | PyTorch | V01 | V02 | Triton |
|---|---:|---:|---:|---:|
| 128 × 128 | 0.043003 | 0.010701 | 0.010653 | 0.058880 |
| 1024 × 768 | 0.076334 | 0.007117 | 0.007117 | 0.053810 |
| 1024 × 1024 | 0.068813 | 0.007165 | 0.007120 | 0.031178 |
| 4096 × 1024 | 0.042138 | 0.013107 | 0.012232 | 0.030920 |
| 1024 × 4096 | 0.043520 | 0.015514 | 0.014746 | 0.030973 |
| 513 × 769 | 0.042755 | 0.007117 | 0.007117 | 0.030618 |
| 1 × 4096 | 0.041830 | 0.007218 | 0.007117 | 0.030771 |

### Effective Bandwidth (GB/s)

| Shape | PyTorch | V01 | V02 | Triton |
|---|---:|---:|---:|---:|
| 128 × 128 | 3.060 | 12.297 | 12.352 | 2.235 |
| 1024 × 768 | 82.460 | 884.460 | 884.460 | 116.978 |
| 1024 × 1024 | 121.964 | 1171.380 | 1178.751 | 269.190 |
| 4096 × 1024 | 796.403 | 2560.313 | 2743.503 | 1085.334 |
| 1024 × 4096 | 771.388 | 2163.960 | 2276.667 | 1083.881 |
| 513 × 769 | 73.887 | 443.887 | 443.887 | 103.178 |
| 1 × 4096 | 1.175 | 6.810 | 6.906 | 1.597 |

## Performance Analysis

- CUDA V01 provides a strong baseline through block-wide parallel reduction.
- CUDA V02 matched or improved upon V01 across all seven configurations, achieving a maximum speedup of 1.07x and a peak effective bandwidth of 2743.503 GB/s.
- CUDA V02 achieved up to 10.73x speedup over the measured PyTorch baseline.
- Triton achieved a peak effective bandwidth of 1085.334 GB/s but remained slower than the CUDA implementations across all tested shapes.
- The identical V01 and V02 latency for the 513 × 769 input is consistent with the limited applicability of vectorized memory access to unaligned rows.

The performance improvements are specific to the tested hardware, software environment, and workloads. Additional profiling is required to identify the dominant performance bottlenecks.

## Conclusion

All three RMSNorm implementations passed the existing correctness tests. Vectorized memory access and warp-level reduction reduced the source-level synchronization and shared memory requirements, with modest measured latency improvements over the block reduction baseline.

## Results

- [Correctness Tests](../results/rmsnorm_tests.txt)
- [Benchmark Results](../results/rmsnorm_benchmark.txt)