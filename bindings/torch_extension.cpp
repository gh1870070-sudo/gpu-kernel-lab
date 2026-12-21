#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "gemm.h"

namespace gkl {

using GemmLauncher = decltype(&launch_gemm_naive);

torch::Tensor run_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    GemmLauncher launcher
) {
    TORCH_CHECK(
        A.is_cuda() && B.is_cuda(),
        "Inputs must be CUDA tensors"
    );

    TORCH_CHECK(
        A.device() == B.device(),
        "Inputs must be on the same CUDA device"
    );

    TORCH_CHECK(
        A.scalar_type() == at::kFloat &&
        B.scalar_type() == at::kFloat,
        "GEMM only supports float32 tensors"
    );

    TORCH_CHECK(
        A.dim() == 2 && B.dim() == 2,
        "Inputs must be 2-dimensional tensors"
    );

    TORCH_CHECK(
        A.size(1) == B.size(0),
        "Incompatible matrix dimensions"
    );

    TORCH_CHECK(
        A.is_contiguous() && B.is_contiguous(),
        "Inputs must be contiguous"
    );

    TORCH_CHECK(
        !A.requires_grad() && !B.requires_grad(),
        "Autograd is not supported"
    );

    const auto M = A.size(0);
    const auto K = A.size(1);
    const auto N = B.size(1);

    TORCH_CHECK(
        M > 0 && N > 0 && K > 0,
        "GEMM dimensions must be positive"
    );

    const c10::cuda::CUDAGuard device_guard(A.device());

    auto C = torch::empty({M, N}, A.options());

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(A.get_device()).stream();

    launcher(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K,
        stream
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return C;
}

} // namespace gkl

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "gemm_naive",
        [](const torch::Tensor& A, const torch::Tensor& B) {
            return gkl::run_gemm(
                A, B, gkl::launch_gemm_naive
            );
        }
    );

    m.def(
        "gemm_tiled",
        [](const torch::Tensor& A, const torch::Tensor& B) {
            return gkl::run_gemm(
                A, B, gkl::launch_gemm_tiled
            );
        }
    );

    m.def(
        "gemm_register_tiled",
        [](const torch::Tensor& A, const torch::Tensor& B) {
            return gkl::run_gemm(
                A, B, gkl::launch_gemm_register_tiled
            );
        }
    );

    m.def(
        "gemm_warp_tiled",
        [](const torch::Tensor& A, const torch::Tensor& B) {
            return gkl::run_gemm(
                A, B, gkl::launch_gemm_warp_tiled
            );
        }
    );
}