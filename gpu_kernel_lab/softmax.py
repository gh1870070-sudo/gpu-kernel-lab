from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOFTMAX_SOURCE_DIR = (
    PROJECT_ROOT / "kernels" / "cuda" / "softmax"
)


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    return load(
        name="gpu_kernel_lab_softmax_cuda",
        sources=[
            str(PROJECT_ROOT / "bindings" / "softmax_extension.cpp"),
            str(SOFTMAX_SOURCE_DIR / "v01_naive.cu"),
            str(SOFTMAX_SOURCE_DIR / "v02_block_reduction.cu"),
            str(SOFTMAX_SOURCE_DIR / "v03_warp_reduction.cu"),
        ],
        extra_include_paths=[str(SOFTMAX_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def _run_softmax(X, name):
    if not X.is_cuda:
        raise ValueError("Input must be a CUDA tensor")

    return getattr(_load_extension(), name)(X)

def softmax_naive(X):
    return _run_softmax(X, "softmax_naive")

def softmax_block_reduction(X):
    return _run_softmax(X, "softmax_block_reduction")

def softmax_warp_reduction(X):
    return _run_softmax(X, "softmax_warp_reduction")

def softmax_triton(X):
    if not X.is_cuda:
        raise ValueError("Input must be a CUDA tensor")

    from kernels.triton.softmax import launch_softmax_triton

    return launch_softmax_triton(X)