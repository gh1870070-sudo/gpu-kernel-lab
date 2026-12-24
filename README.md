# GPU Kernel Lab

A GPU kernel optimization lab focused on CUDA, Triton, and TileLang, featuring systematic performance optimization, correctness validation, and reproducible benchmarks for modern AI workloads.

## Overview

GPU Kernel Lab is an experimental project exploring the design, implementation, and optimization of high-performance GPU kernels.

The project aims to bridge low-level CUDA programming and high-level GPU programming abstractions by implementing and comparing representative operators across multiple backends.

The primary focus is GEMM optimization, including memory access patterns, hierarchical tiling, data reuse, Tensor Core acceleration, and shape-aware performance tuning.

## Project Goals

* Develop GPU kernels from baseline implementations to optimized versions.
* Explore GPU memory hierarchy, parallel execution, and hardware-specific optimization techniques.
* Compare CUDA, Triton, and TileLang implementations.
* Establish reproducible correctness tests and performance benchmarks.
* Analyze GPU kernel performance using profiling tools and hardware metrics.
* Investigate representative LLM inference workloads.

## Planned Kernels

| Kernel                  | CUDA     | Triton  | TileLang |
| ----------------------- | -------- | ------- | -------- |
| Reduction               | Planned  | —       | —        |
| Softmax                 | Planned  | Planned | Optional |
| GEMM                    | Planned  | Planned | Planned  |
| RMSNorm                 | Planned  | Planned | Planned  |
| Fused GEMM + Activation | Optional | Planned | Planned  |

## GEMM Optimization Roadmap

- [x] V01: Naive GEMM
- [x] V02: Shared memory tiling
- [x] V03: Register tiling
- [x] V04: Warp tiling
- [x] Triton GEMM
- [x] TileLang GEMM
- [x] Cross-backend benchmarking

### GEMM Performance

Measured on an NVIDIA GeForce RTX 4090 using
FP32 GEMM across seven matrix shapes.

| Backend | Peak TFLOPS | Max Speedup vs V01 |
|---|---:|---:|
| CUDA | 23.265 | 4.28x |
| Triton | 29.310 | 5.89x |
| TileLang | 22.386 | 4.12x |

Peak throughput and maximum speedup are reported
over the tested matrix shapes.

Detailed results:

- [GEMM Optimization](docs/gemm_optimization.md)
- [Cross-backend Benchmark](results/gemm_cross_backend_benchmark.txt)

## Softmax Optimization

- [x] V01: Naive CUDA implementation
- [ ] V02: Block reduction
- [ ] V03: Warp reduction
- [ ] Triton fused softmax
- [ ] GPU correctness validation
- [ ] Performance benchmarking

The Softmax implementation uses numerically stable
row-wise normalization with FP32 inputs and outputs.

See [Softmax Optimization](docs/softmax_optimization.md)
for implementation details.

## Quick Start

Requirements:

- NVIDIA GPU
- CUDA Toolkit with NVCC
- CUDA-enabled PyTorch
- Ninja
- Pytest
- Compatible Triton and TileLang installations
  for cross-backend GEMM evaluation

Run GEMM correctness tests:

```bash
python3 -m pytest tests/test_gemm.py -v
```

Run GEMM benchmarks:

```bash
python3 -m benchmarks.benchmark_gemm
```

Run Softmax correctness tests:

```bash
python3 -m pytest tests/test_softmax.py -v
```

Run Softmax benchmarks:

```bash
python3 -m benchmarks.benchmark_softmax
```

## Repository Organization

* `kernels/`: GPU kernel implementations.
* `bindings/`: Python and C++ integration.
* `benchmarks/`: Benchmark utilities and workload definitions.
* `tests/`: Correctness validation.
* `profiling/`: Performance profiling scripts and analysis.
* `results/`: Reproducible benchmark results.
* `docs/`: Technical notes and optimization reports.

## Project Status

GEMM development and cross-backend benchmarking are complete.

Softmax optimization is currently in progress.

## References

* [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
* [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/)
* [Triton](https://github.com/triton-lang/triton)
* [TileLang](https://github.com/tile-ai/tilelang)
* [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)

## License

This project is licensed under the MIT License. Third-party code remains subject to its respective licenses.

