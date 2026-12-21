from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GEMM_SOURCE_DIR = (
    PROJECT_ROOT / "kernels" / "cuda" / "gemm"
)


@lru_cache(maxsize=1)
def _load_extension():
    """Build and load the CUDA extension on demand."""

    from torch.utils.cpp_extension import load

    return load(
        name="gpu_kernel_lab_cuda",
        sources=[
            str(PROJECT_ROOT / "bindings" / "torch_extension.cpp"),
            str(GEMM_SOURCE_DIR / "v01_naive.cu"),
        ],
        extra_include_paths=[str(GEMM_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def gemm_naive(A, B):
    """Compute C = A @ B using a naive CUDA GEMM kernel.

    Args:
        A: Contiguous CUDA float32 tensor of shape (M, K).
        B: Contiguous CUDA float32 tensor of shape (K, N).

    Returns:
        CUDA float32 tensor of shape (M, N).

    Notes:
        This implementation supports forward execution only.
        All matrix dimensions must be positive.
    """

    if not A.is_cuda or not B.is_cuda:
        raise ValueError("Inputs must be CUDA tensors")

    extension = _load_extension()

    return extension.gemm_naive(A, B)