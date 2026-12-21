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


## V03 - Register Tiling

Each thread block computes a 64 x 64 output tile.
Each thread computes a 4 x 4 register tile using
outer-product accumulation.

- Block tile: 64 x 64
- K tile: 16
- Thread tile: 4 x 4
- Cooperative shared memory loading
- Register-level data reuse
- Loop unrolling

This implementation improves data reuse between
shared memory and registers while increasing
instruction-level parallelism.

The main trade-off is increased register usage.
Performance depends on register pressure, occupancy,
and matrix dimensions.


## V04 - Warp Tiling

Each thread block computes a 32 x 32 output tile
using four warps.

Each warp computes a 16 x 16 output tile, and each
thread computes eight output elements.

- Block tile: 32 x 32
- Warp tile: 16 x 16
- K tile: 16
- Threads per block: 128
- Eight output elements per thread
- FP32 computation and accumulation

This implementation uses explicit warp and lane
mapping to organize computation and reuse data
in registers.

## Performance

Pending GPU benchmarking.