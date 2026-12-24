#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace gkl {

void launch_softmax_naive(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    cudaStream_t stream
);

void launch_softmax_block_reduction(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    cudaStream_t stream
);

void launch_softmax_warp_reduction(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    cudaStream_t stream
);

} // namespace gkl