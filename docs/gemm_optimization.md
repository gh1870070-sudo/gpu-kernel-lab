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


## Triton GEMM

This implementation uses Triton to express matrix
multiplication at the block level.

- Block tile: 32 x 32
- K tile: 32
- Warps per program: 4
- FP32 inputs, accumulation, and output
- Masked memory access for incomplete tiles
- IEEE FP32 dot-product precision

Unlike the CUDA implementations, thread mapping
and low-level synchronization are managed by
the Triton compiler.

The goal is to compare CUDA and Triton in terms
of implementation complexity and performance
under the same numerical precision.

GPU validation and benchmarking are pending.


## TileLang GEMM

This implementation expresses matrix multiplication
using TileLang's tile-level programming model.

- Block tile: 32 x 32
- K tile: 32
- Threads per block: 128
- Explicit shared memory allocation
- Register fragment accumulation
- FP32 multiply-accumulate operations

TileLang manages thread mapping, tiled data
movement, and necessary synchronization.

This implementation uses explicit FP32 arithmetic
instead of mixed-precision tensor core operations
to maintain a comparable numerical precision
across CUDA, Triton, and TileLang.

GPU validation and benchmarking are pending.


## Performance

### Experimental Setup

- GPU: NVIDIA GeForce RTX 4090
- CUDA: 12.8
- PyTorch: 2.6.0a0+ecf3bae40a.nv25.01
- Precision: FP32
- Warmup: 10
- Iterations: 20
- Repeats: 5
- Correctness: 64 tests passed

### GEMM Throughput

All results are measured in TFLOPS.

| Matrix Shape (M, N, K) | PyTorch | V01 | V02 | V03 | V04 |
|---|---:|---:|---:|---:|---:|
| 128, 128, 128 | 0.400 | 0.341 | 0.337 | 0.337 | 0.341 |
| 512, 512, 512 | 13.273 | 4.002 | 5.813 | 6.739 | 8.470 |
| 1024, 1024, 1024 | 48.045 | 4.961 | 6.445 | 18.876 | 15.733 |
| 2048, 2048, 2048 | 55.034 | 5.383 | 7.059 | 22.186 | 16.431 |
| 513, 1027, 769 | 18.999 | 4.232 | 5.693 | 9.505 | 11.723 |
| 1, 4096, 4096 | 1.772 | 0.249 | 0.318 | 0.133 | 0.195 |
| 32, 4096, 4096 | 34.599 | 4.428 | 6.021 | 3.891 | 5.777 |

### Observations

- Shared memory tiling improves performance over
  the naive implementation for most matrix shapes.
- Register tiling achieves a maximum throughput
  of 22.186 TFLOPS and a 4.12x speedup over V01.
- Warp tiling performs better for some medium-sized
  and irregular matrices.
- Large block tiles are inefficient for matrices
  with a small M dimension due to unused output
  rows and redundant computation.
- No single implementation is optimal for every
  matrix shape.

The complete benchmark output is available in
[results/gemm_benchmark.txt](../results/gemm_benchmark.txt).


## Cross-backend GEMM Evaluation

### Experimental Setup

- GPU: NVIDIA GeForce RTX 4090
- CUDA: 12.8
- PyTorch: 2.6.0a0+ecf3bae40a.nv25.01
- Triton: 3.1.0
- TileLang: 0.1.16
- Precision: FP32
- Warmup: 10
- Iterations: 20
- Repeats: 5

### Implementation Comparison

The GEMM implementations are evaluated under
the same matrix shapes and benchmark settings.

- CUDA V01: Naive GEMM
- CUDA V02: Shared memory tiling
- CUDA V03: Register tiling
- CUDA V04: Warp tiling
- Triton: Block-level FP32 GEMM
- TileLang: Tile-level FP32 GEMM

PyTorch is used as the reference implementation.

### GEMM Throughput

All results are reported in TFLOPS.

| Shape (M, N, K) | PyTorch | V01 | V02 | V03 | V04 | Triton | TileLang |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128, 128, 128 | 0.371 | 0.546 | 0.458 | 0.313 | 0.312 | 0.099 | 0.104 |
| 512, 512, 512 | 14.321 | 3.987 | 5.800 | 6.704 | 8.389 | 8.018 | 4.154 |
| 1024, 1024, 1024 | 46.449 | 4.977 | 6.447 | 18.894 | 15.762 | 29.310 | 20.232 |
| 2048, 2048, 2048 | 54.711 | 5.438 | 7.096 | 23.265 | 16.500 | 28.199 | 22.386 |
| 513, 1027, 769 | 19.324 | 4.349 | 5.532 | 8.658 | 11.052 | 15.546 | 9.101 |
| 1, 4096, 4096 | 1.643 | 0.230 | 0.294 | 0.123 | 0.179 | 0.668 | 0.446 |
| 32, 4096, 4096 | 32.564 | 4.049 | 5.525 | 3.585 | 5.338 | 21.098 | 11.862 |

### Observations

- Triton achieves a maximum throughput of
  29.310 TFLOPS and a 5.89x speedup over V01.

- TileLang achieves a maximum throughput of
  22.386 TFLOPS and a 4.12x speedup over V01.

- Triton is the fastest custom implementation
  for five of the seven tested matrix shapes.

- TileLang achieves performance comparable
  to CUDA register tiling on large matrices.

- For small matrices, the benefits of block-level
  computation may be limited by execution and
  dispatch overheads.

- PyTorch remains faster than the custom
  implementations for most tested shapes.

- No single implementation is optimal for
  every matrix shape.

These results reflect the current fixed tile
configurations without autotuning.

### Raw Results

- [Correctness tests](../results/gemm_cross_backend_tests.txt)
- [Performance benchmark](../results/gemm_cross_backend_benchmark.txt)
