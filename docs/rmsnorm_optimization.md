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
| V01 | CUDA | Shared memory reduction | Implemented |
| V02 | CUDA | Vectorized warp reduction | Implemented |
| Triton | Triton | Fused RMSNorm | Planned |

## Mathematical Formulation

For each input row, RMSNorm computes the inverse root mean square and applies a shared weight vector.

$$
r_i = \frac{1}{\sqrt{\frac{1}{N}\sum_{j=0}^{N-1}x_{ij}^2+\epsilon}}
$$

$$
y_{ij} = x_{ij}r_iw_j
$$

Unlike LayerNorm, RMSNorm does not subtract the input mean.

## 5V01 — Block Reduction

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

## Correctness Validation

All implementations are compared against a CPU FP64 PyTorch reference.

The test suite covers:

- Regular and irregular input shapes
- Zero-valued and single-element inputs
- Custom epsilon values
- Invalid input parameters
- Unaligned contiguous tensors

GPU validation is pending.

## Benchmark Methodology

PyTorch native RMSNorm is used as the performance reference. Execution latency is measured using CUDA events.

- Warmup: 10
- Iterations: 20
- Repeats: 5
- Metrics: Latency, effective bandwidth, and speedup over CUDA V01

Effective bandwidth counts one logical input read, one weight vector read, and one output write.

$$
\text{Effective Bandwidth (GB/s)} =
\frac{4(2MN+N)}{t_{\mathrm{ms}}\times10^6}
$$

## Benchmark Results

Pending GPU validation.