# GEMM Optimization

## V01 - Naive GEMM

Each CUDA thread computes one element of the output
matrix by iterating over the K dimension.

- Block size: 16 x 16
- FP32 computation
- Direct global memory access

This implementation serves as the performance baseline.

## V02 - Shared Memory Tiling

Each thread block computes a 16 x 16 output tile.
Threads cooperatively load tiles of A and B into shared
memory and reuse them during computation.

- Tile size: 16 x 16
- Cooperative data loading
- Block-level synchronization
- Zero padding for incomplete tiles

The main goal is to reduce redundant global memory
accesses through data reuse.

## Performance

Pending GPU benchmarking.