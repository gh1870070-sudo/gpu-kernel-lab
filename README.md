# GPU Kernel Lab

A GPU kernel optimization lab focused on CUDA, Triton, and TileLang, featuring systematic optimization, correctness validation, and reproducible benchmarks for representative AI operators.

## Overview

GPU Kernel Lab explores the implementation and optimization of GEMM, Softmax, and RMSNorm across multiple GPU programming backends.

The project focuses on memory access optimization, hierarchical tiling, parallel reduction, warp-level communication, vectorized memory access, and kernel fusion.

## Project Goals

- Develop GPU kernels from baseline implementations to optimized versions.
- Explore GPU memory hierarchy and parallel execution.
- Compare CUDA, Triton, and TileLang implementations.
- Establish reproducible correctness tests and performance benchmarks.
- Investigate GPU performance through profiling and hardware metrics.

## Implementations

| Operator | CUDA | Triton | TileLang |
|---|---|---|---|
| GEMM | V01-V04 | Implemented | Implemented |
| Softmax | V01-V03 | Implemented | Not implemented |
| RMSNorm | V01-V02 | Implemented | Not implemented |

## GEMM Optimization

- [x] V01: Naive GEMM
- [x] V02: Shared memory tiling
- [x] V03: Register tiling
- [x] V04: Warp tiling
- [x] Triton GEMM
- [x] TileLang GEMM
- [x] Cross-backend benchmarking

### GEMM Performance

Measured on an NVIDIA GeForce RTX 4090 using FP32 GEMM across seven matrix shapes.

| Backend | Peak TFLOPS | Max Speedup vs V01 |
|---|---:|---:|
| CUDA | 23.265 | 4.28x |
| Triton | 29.310 | 5.89x |
| TileLang | 22.386 | 4.12x |

Peak throughput and maximum speedup are reported over the tested matrix shapes.

Detailed results:

- [GEMM Optimization](docs/gemm_optimization.md)
- [Cross-backend Benchmark](results/gemm_cross_backend_benchmark.txt)

## Softmax Optimization

- [x] V01: Naive CUDA implementation
- [x] V02: Block reduction
- [x] V03: Warp reduction
- [x] Triton fused Softmax
- [x] GPU correctness validation
- [x] Cross-backend benchmarking

The Softmax implementations use maximum subtraction for numerically stable row-wise FP32 normalization.

### Softmax Performance

Measured on an NVIDIA GeForce RTX 5090 using FP32 inputs.

- Correctness tests: 68 passed
- Benchmark configurations: 7
- Benchmark measurements: 35

| Backend | Peak Effective Bandwidth (GB/s) | Max Speedup vs V01 |
|---|---:|---:|
| CUDA V02 | 3594.091 | 66.74x |
| CUDA V03 | 3769.145 | 67.29x |
| Triton | 1459.193 | 35.71x |

Representative speedups relative to CUDA V01:

| Shape | PyTorch | CUDA V02 | CUDA V03 | Triton |
|---|---:|---:|---:|---:|
| 1024 × 1024 | 31.03x | 33.25x | 36.25x | 8.90x |
| 4096 × 1024 | 28.13x | 22.50x | 23.60x | 9.14x |
| 1024 × 4096 | 63.07x | 66.74x | 67.29x | 35.71x |
| 513 × 769 | 26.59x | 29.64x | 29.86x | 7.81x |

CUDA V03 achieved the lowest measured latency among the custom implementations across all seven benchmark configurations.

Detailed results:

- [Softmax Optimization](docs/softmax_optimization.md)
- [Benchmark Results](results/softmax_benchmark.txt)
- [Correctness Tests](results/softmax_tests.txt)

## RMSNorm Optimization

- [x] V01: CUDA block reduction
- [x] V02: CUDA vectorized warp reduction
- [x] Triton fused RMSNorm
- [x] GPU correctness validation
- [x] Cross-backend benchmarking

The RMSNorm implementations perform row-wise FP32 normalization with a shared weight vector and explore parallel reduction, vectorized memory access, and kernel fusion.

### RMSNorm Performance

Measured on an NVIDIA GeForce RTX 4090 using FP32 inputs.

- Correctness tests: 81 passed
- Benchmark configurations: 7
- Benchmark measurements: 28

| Backend | Peak Effective Bandwidth (GB/s) | Max Speedup vs V01 |
|---|---:|---:|
| CUDA V01 | 2560.313 | 1.00x |
| CUDA V02 | 2743.503 | 1.07x |
| Triton | 1085.334 | 0.50x |

Representative speedups relative to CUDA V01:

| Shape | PyTorch | CUDA V02 | Triton |
|---|---:|---:|---:|
| 1024 × 768 | 0.09x | 1.00x | 0.13x |
| 1024 × 1024 | 0.10x | 1.01x | 0.23x |
| 4096 × 1024 | 0.31x | 1.07x | 0.42x |
| 1024 × 4096 | 0.36x | 1.05x | 0.50x |

CUDA V02 matched or improved upon V01 across all tested shapes and achieved up to 10.73x speedup over the measured PyTorch baseline.

Detailed results:

- [RMSNorm Optimization](docs/rmsnorm_optimization.md)
- [Benchmark Results](results/rmsnorm_benchmark.txt)
- [Correctness Tests](results/rmsnorm_tests.txt)
- [Testing Environment](results/rmsnorm_env.txt)

## GPU Profiling

Profiling workloads are provided for representative CUDA implementations using NVIDIA Nsight Compute.

| Operator | Selected Versions | Workload Validation |
|---|---|---|
| GEMM | V01, V03 | Passed |
| Softmax | V01, V03 | Passed |
| RMSNorm | V01, V02 | Passed |

All six workloads executed successfully with expected output shapes on an NVIDIA GeForce RTX 4090.

Performance analysis is based on existing benchmark results and kernel implementation characteristics. Hardware performance counter collection is pending due to access restrictions in the rented GPU environment.

Detailed results:

- [GPU Performance Analysis](docs/profiling_analysis.md)
- [Workload Validation](results/profiling/workload_validation.txt)
- [Profiling Environment](results/profiling/environment.txt)

## Performance Methodology

Benchmarks measure latency using CUDA events with warmup iterations and repeated measurements. GEMM performance is reported in TFLOPS, while Softmax and RMSNorm use effective bandwidth in GB/s.

Effective bandwidth is a logical throughput metric rather than a direct measurement of physical DRAM traffic. Results depend on hardware, software versions, input shapes, caching, and benchmark methodology.

## Quick Start

Requirements:

- NVIDIA GPU
- CUDA Toolkit with NVCC
- CUDA-enabled PyTorch
- Ninja
- Pytest
- Compatible Triton installation
- TileLang for cross-backend GEMM evaluation
- NVIDIA Nsight Compute for hardware profiling (optional)

Run correctness tests:

```bash
python3 -m pytest tests/test_gemm.py -v
python3 -m pytest tests/test_softmax.py -v
python3 -m pytest tests/test_rmsnorm.py -v
```

Run performance benchmarks:

```bash
python3 -m benchmarks.benchmark_gemm
python3 -m benchmarks.benchmark_softmax
python3 -m benchmarks.benchmark_rmsnorm
```

Run a profiling workload:

```bash
python3 -m profiling.profile_kernels \
    --operator gemm \
    --version v03
```

Hardware profiling instructions are available in [GPU Performance Analysis](docs/profiling_analysis.md).

## Repository Organization

- `kernels/`: CUDA, Triton, and TileLang implementations.
- `bindings/`: C++ extension bindings.
- `gpu_kernel_lab/`: Public Python APIs.
- `benchmarks/`: Benchmark utilities and workload definitions.
- `tests/`: Correctness validation.
- `profiling/`: GPU profiling workloads.
- `results/`: GPU validation, benchmark, and profiling workload results.
- `docs/`: Technical notes and optimization reports.

## Project Status

- [x] GEMM implementation and GPU validation
- [x] Softmax implementation and GPU validation
- [x] RMSNorm implementation and GPU validation
- [x] Cross-backend performance benchmarking
- [x] Profiling workload development and GPU validation
- [x] Benchmark-based performance analysis
- [ ] Hardware performance counter collection and analysis

## References

- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/)
- [Triton](https://github.com/triton-lang/triton)
- [TileLang](https://github.com/tile-ai/tilelang)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)

## License

This project is licensed under the MIT License. Third-party code remains subject to its respective licenses.