#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <limits>

#include "rmsnorm.h"

namespace gkl {

using RMSNormLauncher = decltype(&launch_rmsnorm_block_reduction);

torch::Tensor run_rmsnorm(
    const torch::Tensor& X,
    const torch::Tensor& W,
    float eps,
    RMSNormLauncher launcher
) {
    TORCH_CHECK(
        X.is_cuda() && W.is_cuda(),
        "Inputs must be CUDA tensors"
    );

    TORCH_CHECK(
        X.device() == W.device(),
        "Inputs must be on the same device"
    );

    TORCH_CHECK(
        X.scalar_type() == at::kFloat &&
        W.scalar_type() == at::kFloat,
        "RMSNorm only supports float32 tensors"
    );

    TORCH_CHECK(
        X.dim() == 2,
        "Input X must be a 2-dimensional tensor"
    );

    TORCH_CHECK(
        W.dim() == 1,
        "Weight W must be a 1-dimensional tensor"
    );

    TORCH_CHECK(
        X.is_contiguous() && W.is_contiguous(),
        "Inputs must be contiguous"
    );

    TORCH_CHECK(
        !X.requires_grad() && !W.requires_grad(),
        "Autograd is not supported"
    );

    const auto M = X.size(0);
    const auto N = X.size(1);

    TORCH_CHECK(
        M > 0 && N > 0,
        "RMSNorm dimensions must be positive"
    );

    TORCH_CHECK(
        W.size(0) == N,
        "Weight size must match the number of columns"
    );

    TORCH_CHECK(
        std::isfinite(eps) && eps > 0.0f,
        "Epsilon must be finite and positive"
    );

    TORCH_CHECK(
        M <= std::numeric_limits<int>::max(),
        "Number of rows exceeds the grid limit"
    );

    const c10::cuda::CUDAGuard device_guard(X.device());

    auto Y = torch::empty_like(X);

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(X.get_device()).stream();

    launcher(
        X.data_ptr<float>(),
        W.data_ptr<float>(),
        Y.data_ptr<float>(),
        M, N, eps,
        stream
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}

} // namespace gkl

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "rmsnorm_block_reduction",
        [](const torch::Tensor& X,
           const torch::Tensor& W,
           float eps) {
            return gkl::run_rmsnorm(
                X, W, eps, gkl::launch_rmsnorm_block_reduction
            );
        }
    );

    m.def(
        "rmsnorm_vectorized",
        [](const torch::Tensor& X,
           const torch::Tensor& W,
           float eps) {
            return gkl::run_rmsnorm(
                X, W, eps, gkl::launch_rmsnorm_vectorized
            );
        }
    );
}