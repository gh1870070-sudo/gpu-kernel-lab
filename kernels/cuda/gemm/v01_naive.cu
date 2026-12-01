#include <cuda_runtime.h>
#include <stdexcept>
#include "gemm.h"

namespace gkl {

constexpr int BLOCK_X = 16;
constexpr int BLOCK_Y = 16;

__global__ void gemm_naive_kernel(
    const float *A,
    const float *B,
    float *C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K
) {
    // Map each thread to one output element.
    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    // Compute the dot product along the K dimension.
    for (std::int64_t k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

void launch_gemm_naive(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) {
        throw std::invalid_argument(
            "GEMM dimensions must be positive"
        );
    }

    const auto grid_x = (N + BLOCK_X - 1) / BLOCK_X;
    const auto grid_y = (M + BLOCK_Y - 1) / BLOCK_Y;

    const dim3 block(BLOCK_X, BLOCK_Y);

    const dim3 grid(
        static_cast<unsigned int>(grid_x),
        static_cast<unsigned int>(grid_y)
    );

    gemm_naive_kernel<<<grid, block, 0, stream>>>(
        A, B, C, M, N, K
    );
}

} // namespace gkl