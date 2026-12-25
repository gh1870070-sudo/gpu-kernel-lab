from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RMSNORM_SOURCE_DIR = (
    PROJECT_ROOT / "kernels" / "cuda" / "rmsnorm"
)


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    return load(
        name="gpu_kernel_lab_rmsnorm_cuda",
        sources=[
            str(PROJECT_ROOT / "bindings" / "rmsnorm_extension.cpp"),
            str(RMSNORM_SOURCE_DIR / "v01_block_reduction.cu"),
            str(RMSNORM_SOURCE_DIR / "v02_vectorized.cu"),
        ],
        extra_include_paths=[str(RMSNORM_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def _run_rmsnorm(X, W, eps, name):
    if not X.is_cuda or not W.is_cuda:
        raise ValueError("Inputs must be CUDA tensors")

    extension = _load_extension()

    return getattr(extension, name)(X, W, eps)


def rmsnorm_block_reduction(X, W, eps=1e-6):
    return _run_rmsnorm(X, W, eps, "rmsnorm_block_reduction")

def rmsnorm_vectorized(X, W, eps=1e-6):
    return _run_rmsnorm(X, W, eps, "rmsnorm_vectorized")

def rmsnorm_triton(X, W, eps=1e-6):
    if not X.is_cuda or not W.is_cuda:
        raise ValueError("Inputs must be CUDA tensors")

    from kernels.triton.rmsnorm import launch_rmsnorm_triton

    return launch_rmsnorm_triton(X, W, eps)