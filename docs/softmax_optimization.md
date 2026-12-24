# Softmax Optimization

## Overview

This section explores the implementation and
optimization of row-wise softmax on NVIDIA GPUs.

The operator takes a contiguous two-dimensional
FP32 matrix and normalizes each row independently.

## Implementation Roadmap

| Version | Implementation | Status |
|---|---|---|
| V01 | Naive CUDA | Implemented |
| V02 | Block reduction | Planned |
| V03 | Warp reduction | Planned |
| Triton | Fused softmax | Planned |

## V01: Naive Softmax

Each CUDA thread processes one complete row.

The implementation consists of three steps:

1. Find the maximum value in the row.
2. Compute the sum of exponentials.
3. Normalize each element and write the output.

The row maximum is subtracted before computing
the exponentials to improve numerical stability.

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

These limitations motivate subsequent block-level
and warp-level reduction implementations.

## Evaluation Methodology

Correctness is evaluated against PyTorch softmax.

Performance is measured using CUDA events and
reported as average latency per invocation
and effective bandwidth.

Effective bandwidth is calculated from one input
read and one output write, rather than measured
physical memory traffic.

GPU validation and performance benchmarking
are pending.