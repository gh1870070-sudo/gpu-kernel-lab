#include "rmsnorm.h"

#include <cuda_runtime.h>
#include <cstdint>

constexpr int BLOCK_SIZE = 128;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
constexpr int VEC_SIZE = 4;

__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }

    return value;
}


__device__ __forceinline__ bool is_aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0;
}


__global__ void rmsnorm_vectorized_kernel(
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

    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    const float* x_row = X + row * N;
    float* y_row = Y + row * N;

    __shared__ float warp_results[NUM_WARPS];
    __shared__ float shared_inv_rms;

    const bool vectorized = is_aligned(x_row) && is_aligned(W) && is_aligned(y_row);

    const std::int64_t vec_count = vectorized ? N / VEC_SIZE : 0;

    const std::int64_t scalar_start = vec_count * VEC_SIZE;

    // 1. Compute local sum of squares.
    float sum_sq = 0.0f;

    if (vectorized) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);

        for (std::int64_t index = tid; index < vec_count; index += BLOCK_SIZE) {
            const float4 value = x4[index];

            sum_sq += value.x * value.x;
            sum_sq += value.y * value.y;
            sum_sq += value.z * value.z;
            sum_sq += value.w * value.w;
        }
    }

    // 2. Scalar fallback or remaining elements.
    for (std::int64_t col = scalar_start + tid; col < N; col += BLOCK_SIZE) {
        const float value = x_row[col];

        sum_sq += value * value;
    }

    // 3. Warp-level reduction.
    sum_sq = warp_reduce_sum(sum_sq);

    if (lane_id == 0) {
        warp_results[warp_id] = sum_sq;
    }

    __syncthreads();

    // 4. Block-level reduction.
    if (warp_id == 0) {
        float block_sum = lane_id < NUM_WARPS ? warp_results[lane_id] : 0.0f;

        block_sum = warp_reduce_sum(block_sum);

        if (lane_id == 0) {
            const float mean_sq = block_sum / static_cast<float>(N);

            shared_inv_rms = rsqrtf(mean_sq + eps);
        }
    }

    __syncthreads();

    const float inv_rms = shared_inv_rms;

    // 5. Vectorized normalization.
    if (vectorized) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);

        const float4* w4 = reinterpret_cast<const float4*>(W);

        float4* y4 = reinterpret_cast<float4*>(y_row);

        for (std::int64_t index = tid; index < vec_count; index += BLOCK_SIZE) {
            const float4 x = x4[index];
            const float4 w = w4[index];

            float4 y;

            y.x = x.x * inv_rms * w.x;
            y.y = x.y * inv_rms * w.y;
            y.z = x.z * inv_rms * w.z;
            y.w = x.w * inv_rms * w.w;

            y4[index] = y;
        }
    }

    // 6. Scalar normalization or remaining elements.
    for (std::int64_t col = scalar_start + tid; col < N; col += BLOCK_SIZE) {
        y_row[col] = x_row[col] * inv_rms * W[col];
    }
}


namespace gkl {

void launch_rmsnorm_vectorized(
    const float* X,
    const float* W,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_vectorized_kernel<<<static_cast<unsigned int>(M), BLOCK_SIZE, 0, stream>>>(X, W, Y, M, N, eps);
}

}  // namespace gkl