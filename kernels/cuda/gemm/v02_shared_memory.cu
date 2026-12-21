
#include "gemm.h"
#include <cuda_runtime.h>

namespace gkl {

constexpr int TILE_SIZE = 16;

__global__ void gemm_tiled_kernel(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * TILE_SIZE + ty;

    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x) * TILE_SIZE + tx;

    float sum = 0.0f;

    for (std::int64_t tile = 0; tile < K; tile += TILE_SIZE) {
        const auto a_col = tile + tx;
        const auto b_row = tile + ty;

        // Load tiles from global memory.
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;

        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        // Compute using shared memory.
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

void launch_gemm_tiled(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
) {
    const dim3 block(TILE_SIZE, TILE_SIZE);

    const dim3 grid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );

    gemm_tiled_kernel<<<grid, block, 0, stream>>>(
        A, B, C, M, N, K
    );
}

} // namespace gkl