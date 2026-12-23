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
            str(GEMM_SOURCE_DIR / "v02_shared_memory.cu"),
            str(GEMM_SOURCE_DIR / "v03_register_tiling.cu"),
            str(GEMM_SOURCE_DIR / "v04_warp_tiling.cu"),
        ],
        extra_include_paths=[str(GEMM_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def _run_gemm(A, B, name):
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("Inputs must be CUDA tensors")

    return getattr(_load_extension(), name)(A, B)

def gemm_naive(A, B):
    return _run_gemm(A, B, "gemm_naive")

def gemm_tiled(A, B):
    return _run_gemm(A, B, "gemm_tiled")

def gemm_register_tiled(A, B):
    return _run_gemm(A, B, "gemm_register_tiled")

def gemm_warp_tiled(A, B):
    return _run_gemm(A, B, "gemm_warp_tiled")

def gemm_triton(A, B):
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("Input must be CUDA tensors")

    from kernels.triton.gemm import launch_gemm_triton

    return launch_gemm_triton(A, B)

def gemm_tilelang(A, B):
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("Inputs must be CUDA tensors")

    from kernels.tilelang.gemm import launch_gemm_tilelang

    return launch_gemm_tilelang(A, B)