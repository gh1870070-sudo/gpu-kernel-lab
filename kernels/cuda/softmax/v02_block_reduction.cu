#include "softmax.h"

#include <math.h>
#include <math_constants.h>

namespace gkl {

constexpr int BLOCK_SIZE = 128;

__global__ void softmax_block_reduction_kernel(
    const float* X,
    float* Y,
    std::int64_t N
) {
    const std::int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    const float* x_row = X + row * N;
    float* y_row = Y + row * N;

    __shared__ float reduction[BLOCK_SIZE];

    // Step 1: Compute the local maximum.
    float local_max = -CUDART_INF_F;

    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        local_max = fmaxf(local_max, x_row[col]);
    }

    reduction[tid] = local_max;

    __syncthreads();

    // Block-level maximum reduction.
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
        }

        __syncthreads();
    }

    const float row_max = reduction[0];

    // Ensure all threads read the maximum before reusing shared memory.
    __syncthreads();

    // Step 2: Compute the local exponential sum.
    float local_sum = 0.0f;

    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        local_sum += expf(x_row[col] - row_max);
    }

    reduction[tid] = local_sum;

    __syncthreads();

    // Block-level sum reduction.
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }

        __syncthreads();
    }

    const float row_sum = reduction[0];

    // Step 3: Normalize and write the output.
    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        y_row[col] = expf(x_row[col] - row_max) / row_sum;
    }
}

void launch_softmax_block_reduction(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    cudaStream_t stream
) {
    const dim3 block(BLOCK_SIZE);
    const dim3 grid(static_cast<unsigned int>(M));

    softmax_block_reduction_kernel<<<grid, block, 0, stream>>>(X, Y, N);
}

} // namespace gkl