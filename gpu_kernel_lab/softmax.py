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
            str(
                PROJECT_ROOT
                / "bindings"
                / "softmax_extension.cpp"
            ),
            str(SOFTMAX_SOURCE_DIR / "v01_naive.cu"),
        ],
        extra_include_paths=[str(SOFTMAX_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def softmax_naive(X):
    if not X.is_cuda:
        raise ValueError("Input must be a CUDA tensor")

    return _load_extension().softmax_naive(X)