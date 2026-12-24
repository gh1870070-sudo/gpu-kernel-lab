#include "softmax.h"

#include <math.h>
#include <math_constants.h>

namespace gkl {

constexpr int BLOCK_SIZE = 128;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

constexpr unsigned int FULL_MASK = 0xffffffffu;


__device__ __forceinline__
float warp_reduce_max(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_down_sync(FULL_MASK, value, offset));
    }

    return value;
}


__device__ __forceinline__
float warp_reduce_sum(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(FULL_MASK, value, offset);
    }

    return value;
}


__global__ void softmax_warp_reduction_kernel(
    const float* X,
    float* Y,
    std::int64_t N
) {
    const std::int64_t row = blockIdx.x;

    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;

    const float* x_row = X + row * N;
    float* y_row = Y + row * N;

    __shared__ float warp_results[NUM_WARPS];
    __shared__ float shared_max;
    __shared__ float shared_sum;

    // Step 1: Compute the local maximum.
    float local_max = -CUDART_INF_F;

    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        local_max = fmaxf(local_max, x_row[col]);
    }

    // Intra-warp maximum reduction.
    local_max = warp_reduce_max(local_max);

    if (lane == 0) {
        warp_results[warp_id] = local_max;
    }

    __syncthreads();

    // Inter-warp maximum reduction.
    if (warp_id == 0) {
        float value = lane < NUM_WARPS ? warp_results[lane] : -CUDART_INF_F;

        value = warp_reduce_max(value);

        if (lane == 0) {
            shared_max = value;
        }
    }

    __syncthreads();

    const float row_max = shared_max;

    // Step 2: Compute the local exponential sum.
    float local_sum = 0.0f;

    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        local_sum += expf(x_row[col] - row_max);
    }

    // Intra-warp sum reduction.
    local_sum = warp_reduce_sum(local_sum);

    if (lane == 0) {
        warp_results[warp_id] = local_sum;
    }

    __syncthreads();

    // Inter-warp sum reduction.
    if (warp_id == 0) {
        float value = lane < NUM_WARPS ? warp_results[lane] : 0.0f;

        value = warp_reduce_sum(value);

        if (lane == 0) {
            shared_sum = value;
        }
    }

    __syncthreads();

    const float row_sum = shared_sum;

    // Step 3: Normalize and write the output.
    for (std::int64_t col = tid; col < N; col += BLOCK_SIZE) {
        y_row[col] = expf(x_row[col] - row_max) / row_sum;
    }
}


void launch_softmax_warp_reduction(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    cudaStream_t stream
) {
    const dim3 block(BLOCK_SIZE);

    const dim3 grid(static_cast<unsigned int>(M));

    softmax_warp_reduction_kernel<<<grid, block, 0, stream>>>(X, Y, N);
}

} // namespace gkl