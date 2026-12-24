#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "softmax.h"

namespace gkl {

torch::Tensor softmax_naive(
    const torch::Tensor& X
) {
    TORCH_CHECK(
        X.is_cuda(),
        "Input must be a CUDA tensor"
    );

    TORCH_CHECK(
        X.scalar_type() == at::kFloat,
        "Softmax only supports float32 tensors"
    );

    TORCH_CHECK(
        X.dim() == 2,
        "Input must be a 2-dimensional tensor"
    );

    TORCH_CHECK(
        X.is_contiguous(),
        "Input must be contiguous"
    );

    TORCH_CHECK(
        !X.requires_grad(),
        "Autograd is not supported"
    );

    const auto M = X.size(0);
    const auto N = X.size(1);

    TORCH_CHECK(
        M > 0 && N > 0,
        "Softmax dimensions must be positive"
    );

    const c10::cuda::CUDAGuard device_guard(
        X.device()
    );

    auto Y = torch::empty_like(X);

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();

    launch_softmax_naive(
        X.data_ptr<float>(),
        Y.data_ptr<float>(),
        M,
        N,
        stream
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}

} // namespace gkl

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "softmax_naive",
        &gkl::softmax_naive
    );
}