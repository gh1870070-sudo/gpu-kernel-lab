# Softmax Optimization

## Overview

This section explores the implementation and optimization of row-wise softmax on NVIDIA GPUs.

The operator takes a contiguous two-dimensional FP32 matrix and normalizes each row independently.

## Implementation Roadmap

| Version | Implementation | Status |
|---|---|---|
| V01 | Naive CUDA | Validated |
| V02 | Block reduction | Validated |
| V03 | Warp reduction | Validated |
| Triton | Fused softmax | Validated |

## V01: Naive Softmax

Each CUDA thread processes one complete row.

The implementation consists of three steps:

1. Find the maximum value in the row.
2. Compute the sum of exponentials.
3. Normalize each element and write the output.

The row maximum is subtracted before computing the exponentials to improve numerical stability.

### Kernel Configuration

- Threads per block: 128
- Thread mapping: one thread per row
- Input and output precision: FP32
- Reduction precision: FP32
- No shared memory
- No inter-thread synchronization

### Limitations

- Serial reduction within each thread.
- Limited parallelism for matrices with few rows.
- Repeated global memory accesses.
- Repeated exponential computation.

These limitations motivate subsequent block-level and warp-level reduction implementations.


## V02: Block Reduction Softmax

Each CUDA thread block processes one complete row.

Threads cooperatively compute the row maximum and the sum of exponentials using shared memory and tree-based parallel reduction.

Consecutive threads access consecutive elements within the same row, improving memory coalescing compared with the naive implementation.

### Kernel Configuration

- Threads per block: 128
- Thread mapping: one block per row
- Shared memory: 512 bytes per block
- FP32 input, reduction, and output
- Numerically stable softmax
- Strided access for rows longer than the block size

### Optimization

Compared with V01, this implementation:

- Increases parallelism within each row.
- Replaces serial reduction with parallel reduction.
- Improves global memory access coalescing.
- Reuses shared memory for maximum and sum reductions.

### Limitations

- Multiple block-level synchronization operations.
- Shared memory communication overhead.
- Repeated input accesses and exponential computation.

These limitations motivate further optimization using warp shuffle instructions.


## V03: Warp Reduction Softmax

This implementation uses hierarchical reduction to reduce shared memory communication and block-level synchronization.

Each CUDA block processes one input row. Threads first compute local results, followed by warp-level reduction using shuffle instructions.

The first lane of each warp writes its partial result to shared memory. The first warp then combines all partial results.

### Kernel Configuration

- Threads per block: 128
- Warps per block: 4
- One block per row
- Shared memory declarations: 24 bytes per block
- Warp-level reduction using __shfl_down_sync
- FP32 input, reduction, and output
- Numerically stable softmax

### Optimization

Compared with V02, this implementation:

- Uses register-level data exchange within warps.
- Reduces shared memory communication.
- Reduces the number of block synchronization
  points from 17 to 4.
- Preserves coalesced global memory access.

### Limitations

- Repeated reads of input elements.
- Repeated exponential computation.
- Limited GPU utilization for matrices
  with very few rows.

## Triton — Fused Softmax

Each Triton program processes one input row.

The implementation performs masked loading, maximum reduction, exponentiation, sum reduction, normalization, and output storage within a single kernel.

### Optimization

- Kernel fusion
- Parallel maximum and sum reductions
- Reuse of intermediate values
- Boundary masking
- Power-of-two block sizing

The implementation uses four warps per program without automatic tuning.

## Performance

### GPU Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| GPU Architecture | Blackwell |
| Compute Capability | 12.0 |
| PyTorch | 2.14.0+cu132 |
| PyTorch CUDA | 13.2 |
| Triton | 3.8.0 |
| Python | 3.14.10 |
| Data Type | FP32 |

### Correctness Validation

All four implementations were evaluated against a PyTorch reference.

| Test Category | Passed |
|---|---:|
| Multiple input shapes | 32 |
| Numerical stability | 4 |
| Uniform inputs | 4 |
| CPU input rejection | 4 |
| Invalid input handling | 24 |
| Total | 68 |

All 68 tests passed.

The tests covered single-element inputs, non-power-of-two dimensions, large-magnitude values, uniform inputs, and invalid parameters.

The largest tested row width was 4097.

Ten Triton compiler deprecation warnings were reported during testing. They did not prevent successful execution.

Detailed test results:

`results/softmax_tests.txt`

### Benchmark Results

#### Execution Latency

Unit: milliseconds.

| Shape | PyTorch | V01 | V02 | V03 | Triton |
|---|---:|---:|---:|---:|---:|
| 128 × 128 | 0.006869 | 0.026709 | 0.006008 | 0.005979 | 0.023291 |
| 1024 × 256 | 0.006842 | 0.053467 | 0.005938 | 0.005845 | 0.022859 |
| 1024 × 1024 | 0.006739 | 0.209091 | 0.006288 | 0.005768 | 0.023490 |
| 4096 × 1024 | 0.007467 | 0.210080 | 0.009336 | 0.008902 | 0.022995 |
| 1024 × 4096 | 0.013182 | 0.831389 | 0.012458 | 0.012355 | 0.023283 |
| 513 × 769 | 0.006773 | 0.180117 | 0.006077 | 0.006032 | 0.023056 |
| 1 × 4096 | 0.006786 | 0.279104 | 0.006131 | 0.006043 | 0.023070 |

#### Effective Bandwidth

Unit: GB/s.

| Shape | PyTorch | V01 | V02 | V03 | Triton |
|---|---:|---:|---:|---:|---:|
| 128 × 128 | 19.082 | 4.907 | 21.816 | 21.921 | 5.628 |
| 1024 × 256 | 306.529 | 39.223 | 353.199 | 358.806 | 91.742 |
| 1024 × 1024 | 1244.748 | 40.119 | 1334.066 | 1454.336 | 357.120 |
| 4096 × 1024 | 4493.576 | 159.722 | 3594.091 | 3769.145 | 1459.193 |
| 1024 × 4096 | 2545.396 | 40.359 | 2693.491 | 2715.815 | 1441.143 |
| 513 × 769 | 465.978 | 17.522 | 519.348 | 523.206 | 136.883 |
| 1 × 4096 | 4.829 | 0.117 | 5.344 | 5.422 | 1.420 |

Effective bandwidth is a logical throughput metric rather than a direct measurement of physical DRAM traffic.

#### Speedup over CUDA V01

| Shape | PyTorch | V02 | V03 | Triton |
|---|---:|---:|---:|---:|
| 128 × 128 | 3.89x | 4.45x | 4.47x | 1.15x |
| 1024 × 256 | 7.82x | 9.00x | 9.15x | 2.34x |
| 1024 × 1024 | 31.03x | 33.25x | 36.25x | 8.90x |
| 4096 × 1024 | 28.13x | 22.50x | 23.60x | 9.14x |
| 1024 × 4096 | 63.07x | 66.74x | 67.29x | 35.71x |
| 513 × 769 | 26.59x | 29.64x | 29.86x | 7.81x |
| 1 × 4096 | 41.13x | 45.52x | 46.18x | 12.10x |

### Conclusion

All four Softmax implementations successfully passed correctness validation.

The experiments demonstrate that:

- Parallel reduction provides substantial
  acceleration over sequential row processing.
- Warp-level reduction can further improve
  optimized CUDA implementations.
- Triton simplifies the implementation of
  fused reduction-based operators.
- Kernel fusion alone does not guarantee
  higher performance than optimized CUDA.
- Performance depends on input shape,
  launch configuration, and execution overhead.

The final Softmax module contains three CUDA implementations and one Triton implementation, with reproducible GPU validation and benchmark results.

### Raw results

- [Correctness tests](../results/softmax_tests.txt)
- [Performance benchmark](../results/softmax_benchmark.txt)