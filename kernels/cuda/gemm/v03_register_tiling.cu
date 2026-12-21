
#include "gemm.h"
#include <cuda_runtime.h>

namespace gkl {

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;

constexpr int TM = 4;
constexpr int TN = 4;

constexpr int THREAD_X = BN / TN;
constexpr int THREAD_Y = BM / TM;
constexpr int THREADS = THREAD_X * THREAD_Y;

__global__ void gemm_register_tiled_kernel(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K
) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * THREAD_X + tx;

    const std::int64_t block_row = static_cast<std::int64_t>(blockIdx.y) * BM;

    const std::int64_t block_col = static_cast<std::int64_t>(blockIdx.x) * BN;

    float acc[TM][TN] = {};
    float regA[TM];
    float regB[TN];

    for (std::int64_t tile = 0; tile < K; tile += BK) {

        // Cooperatively load A into shared memory.
        for (int idx = tid; idx < BM * BK; idx += THREADS) {
            const int r = idx / BK;
            const int c = idx % BK;

            const auto row = block_row + r;
            const auto col = tile + c;

            As[r][c] = (row < M && col < K) ? A[row * K + col] : 0.0f;
        }

        // Cooperatively load B into shared memory.
        for (int idx = tid; idx < BK * BN; idx += THREADS) {
            const int r = idx / BN;
            const int c = idx % BN;

            const auto row = tile + r;
            const auto col = block_col + c;

            Bs[r][c] = (row < K && col < N) ? B[row * N + col] : 0.0f;
        }

        __syncthreads();

        // Register tiling and outer product.
        #pragma unroll
        for (int k = 0; k < BK; ++k) {

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                regA[i] = As[ty + i * THREAD_Y][k];
            }

            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                regB[j] = Bs[k][tx + j * THREAD_X];
            }

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += regA[i] * regB[j];
                }
            }
        }

        __syncthreads();
    }

    // Write the thread tile back to global memory.
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const auto row = block_row + ty + i * THREAD_Y;
            const auto col = block_col + tx + j * THREAD_X;

            if (row < M && col < N) {
                C[row * N + col] = acc[i][j];
            }
        }
    }
}

void launch_gemm_register_tiled(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
) {
    const dim3 block(THREAD_X, THREAD_Y);

    const dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    gemm_register_tiled_kernel<<<grid, block, 0, stream>>>(
        A, B, C, M, N, K
    );
}

} // namespace gkl