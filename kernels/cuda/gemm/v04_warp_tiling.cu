#include "gemm.h"
#include <cuda_runtime.h>

namespace gkl {

constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 16;

constexpr int THREADS = 128;

__global__ void gemm_warp_tiled_kernel(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K
) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.x;

    // Warp and lane mapping.
    const int warpId = tid / 32;
    const int laneId = tid % 32;

    const int warpRow = warpId / 2;
    const int warpCol = warpId % 2;

    const int laneRow = laneId / 16;
    const int laneCol = laneId % 16;

    const std::int64_t blockRow = static_cast<std::int64_t>(blockIdx.y) * BM;

    const std::int64_t blockCol = static_cast<std::int64_t>(blockIdx.x) * BN;

    const int localRow = warpRow * 16 + laneRow;
    const int localCol = warpCol * 16 + laneCol;

    // Each thread computes eight output elements.
    float acc[8] = {0.0f};

    for (std::int64_t kt = 0; kt < K; kt += BK) {

        // Cooperative loading of A.
        for (int i = tid; i < BM * BK; i += THREADS) {
            const int r = i / BK;
            const int c = i % BK;

            const auto row = blockRow + r;
            const auto col = kt + c;

            As[r][c] = (row < M && col < K)
                ? A[row * K + col]
                : 0.0f;
        }

        // Cooperative loading of B.
        for (int i = tid; i < BK * BN; i += THREADS) {
            const int r = i / BN;
            const int c = i % BN;

            const auto row = kt + r;
            const auto col = blockCol + c;

            Bs[r][c] = (row < K && col < N)
                ? B[row * N + col]
                : 0.0f;
        }

        __syncthreads();

        // Compute the warp tile.
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float b = Bs[k][localCol];

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a = As[localRow + i * 2][k];

                acc[i] = fmaf(a, b, acc[i]);
            }
        }

        __syncthreads();
    }

    // Write the results back to global memory.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto row = blockRow + localRow + i * 2;
        const auto col = blockCol + localCol;

        if (row < M && col < N) {
            C[row * N + col] = acc[i];
        }
    }
}

void launch_gemm_warp_tiled(
    const float* A,
    const float* B,
    float* C,
    std::int64_t M,
    std::int64_t N,
    std::int64_t K,
    cudaStream_t stream
) {
    const dim3 block(THREADS);

    const dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    gemm_warp_tiled_kernel<<<grid, block, 0, stream>>>(
        A, B, C, M, N, K
    );
}

} // namespace gkl