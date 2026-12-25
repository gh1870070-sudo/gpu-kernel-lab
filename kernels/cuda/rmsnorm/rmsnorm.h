#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace gkl {

void launch_rmsnorm_block_reduction(
    const float* X,
    const float* W,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    float eps,
    cudaStream_t stream
);

void launch_rmsnorm_vectorized(
    const float* X,
    const float* W,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    float eps,
    cudaStream_t stream
);

} // namespace gkl