#include "rmsnorm.h"

#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 128;

__global__ void rmsnorm_block_reduction_kernel(
    const float* X,
    const float* W,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    float eps
) {
    const std::int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= M) {
        return;
    }

    const float* x_row = X + row * N;
    float* y_row = Y + row * N;

    __shared__ float reduction[BLOCK_SIZE];

    // 1. Compute the local sum of squares.
    float sum_sq = 0.0f;

    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        const float value = x_row[col];
        sum_sq += value * value;
    }

    reduction[tid] = sum_sq;

    __syncthreads();

    // 2. Block-wide reduction.
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }

        __syncthreads();
    }

    // 3. Compute the inverse RMS.
    const float mean_sq = reduction[0] / static_cast<float>(N);

    const float inv_rms = rsqrtf(mean_sq + eps);

    // 4. Normalize and apply the weight.
    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        y_row[col] = x_row[col] * inv_rms * W[col];
    }
}


namespace gkl {

void launch_rmsnorm_block_reduction(
    const float* X,
    const float* W,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_block_reduction_kernel
        <<<static_cast<unsigned int>(M), BLOCK_SIZE, 0, stream>>>(X, W, Y, M, N, eps);
}

}  // namespace gkl