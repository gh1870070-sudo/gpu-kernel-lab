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
| V02 | Block reduction | Implemented |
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


## V02: Block Reduction Softmax

Each CUDA thread block processes one complete row.

Threads cooperatively compute the row maximum
and the sum of exponentials using shared memory
and tree-based parallel reduction.

Consecutive threads access consecutive elements
within the same row, improving memory coalescing
compared with the naive implementation.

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

These limitations motivate further optimization
using warp shuffle instructions.

GPU validation and benchmarking are pending.