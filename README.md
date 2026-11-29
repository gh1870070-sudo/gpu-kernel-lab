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

* [ ] Naive GEMM
* [ ] Coalesced Memory Access
* [ ] Shared Memory Tiling
* [ ] Register Tiling
* [ ] Vectorized Memory Access
* [ ] Tensor Core GEMM
* [ ] Software Pipelining
* [ ] Shape-aware Kernel Tuning

Advanced optimizations will depend on the target GPU architecture.

## Repository Organization

* `kernels/`: GPU kernel implementations.
* `bindings/`: Python and C++ integration.
* `benchmarks/`: Benchmark utilities and workload definitions.
* `tests/`: Correctness validation.
* `profiling/`: Performance profiling scripts and analysis.
* `results/`: Reproducible benchmark results.
* `docs/`: Technical notes and optimization reports.

## Performance Methodology

Performance experiments will report the hardware and software environment, input shapes, numerical precision, benchmark configuration, and relevant hardware metrics.

PyTorch and cuBLAS will serve as reference implementations where appropriate.

Benchmark results will be published after implementation and correctness validation.

## Project Status

**Early development — repository initialization.**

The project is currently under active development. Installation instructions, supported hardware, and benchmark results will be added as the implementations become available.

## References

* [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
* [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/)
* [Triton](https://github.com/triton-lang/triton)
* [TileLang](https://github.com/tile-ai/tilelang)
* [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)

## License

This project is licensed under the MIT License. Third-party code remains subject to its respective licenses.

