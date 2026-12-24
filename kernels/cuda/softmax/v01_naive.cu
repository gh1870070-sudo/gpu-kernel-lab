#include "softmax.h"

#include <math.h>

namespace gkl {

constexpr int BLOCK_SIZE = 128;

__global__ void softmax_naive_kernel(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N
) {
    // One thread processes one row.
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (row >= M) {
        return;
    }

    const float* x_row = X + row * N;
    float* y_row = Y + row * N;

    // Find the maximum value.
    float max_val = x_row[0];

    for (std::int64_t col = 1; col < N; ++col) {
        max_val = fmaxf(max_val, x_row[col]);
    }

    // Compute the sum of exponentials.
    float sum = 0.0f;

    for (std::int64_t col = 0; col < N; ++col) {
        sum += expf(x_row[col] - max_val);
    }

    // Normalize and write the output.
    for (std::int64_t col = 0; col < N; ++col) {
        y_row[col] = expf(x_row[col] - max_val) / sum;
    }
}

void launch_softmax_naive(
    const float* X,
    float* Y,
    std::int64_t M,
    std::int64_t N,
    cudaStream_t stream
) {
    const dim3 block(BLOCK_SIZE);

    const dim3 grid(static_cast<unsigned int>((M + BLOCK_SIZE - 1) / BLOCK_SIZE));

    softmax_naive_kernel<<<grid, block, 0, stream>>>(X, Y, M, N);
}

} // namespace gkl