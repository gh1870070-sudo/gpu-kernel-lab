#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "gemm.h"

namespace gkl {

torch::Tensor gemm_naive(
    const torch::Tensor& A,
    const torch::Tensor& B
) {
    // Validate device placement.
    TORCH_CHECK(
        A.is_cuda() && B.is_cuda(),
        "Inputs must be CUDA tensors"
    );

    TORCH_CHECK(
        A.device() == B.device(),
        "Inputs must be on the same CUDA device"
    );

    // Validate data types.
    TORCH_CHECK(
        A.scalar_type() == at::kFloat &&
        B.scalar_type() == at::kFloat,
        "Naive GEMM only supports float32 tensors"
    );

    // Validate matrix dimensions.
    TORCH_CHECK(
        A.dim() == 2 && B.dim() == 2,
        "Inputs must be 2-dimensional tensors"
    );

    TORCH_CHECK(
        A.size(1) == B.size(0),
        "Incompatible matrix dimensions"
    );

    // Validate memory layout.
    TORCH_CHECK(
        A.is_contiguous() && B.is_contiguous(),
        "Inputs must be contiguous"
    );

    // This implementation is forward-only.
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

    // Switch to the device on which the inputs reside.
    const c10::cuda::CUDAGuard device_guard(A.device());

    // Allocate the output tensor using PyTorch.
    auto C = torch::empty({M, N}, A.options());

    // Use PyTorch's current CUDA stream.
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A.get_device()).stream();

    // Launch the custom CUDA kernel.
    launch_gemm_naive(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        N,
        K,
        stream
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return C;
}

} // namespace gkl

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "gemm_naive",
        &gkl::gemm_naive,
        "Naive FP32 CUDA GEMM (forward only)"
    );
}