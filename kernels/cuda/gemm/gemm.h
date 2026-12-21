#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace gkl {

void launch_gemm_naive(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
);

void launch_gemm_tiled(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
);

void launch_gemm_register_tiled(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
);

void launch_gemm_warp_tiled(
    const float* A;
    const float* B;
    float* C;
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
);

} // namespace gkl