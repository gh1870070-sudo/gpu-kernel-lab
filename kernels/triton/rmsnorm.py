import math
from ctypes import c_float
import torch
import triton
import triton.language as tl

MAX_COLS = 16384

@triton.jit
def _rmsnorm_kernel(
    X,
    W,
    Y,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    offsets = row * N + cols

    # Load the input row.
    x = tl.load(X + offsets, mask=mask, other=0.0)

    # Compute the inverse RMS.
    sum_sq = tl.sum(x * x, axis=0)

    mean_sq = sum_sq / N

    inv_rms = tl.rsqrt(mean_sq + eps)

    # Load the weight vector.
    w = tl.load(W + cols, mask=mask, other=0.0)

    # Normalize and apply the weight.
    y = x * inv_rms * w

    # Store valid output elements.
    tl.store(Y + offsets, y, mask=mask)


def launch_rmsnorm_triton(
    X: torch.Tensor,
    W: torch.Tensor,
    eps: float,
) -> torch.Tensor:

    if not X.is_cuda or not W.is_cuda:
        raise ValueError(
            "Inputs must be CUDA tensors"
        )

    if X.device != W.device:
        raise RuntimeError(
            "Inputs must be on the same device"
        )

    if X.dtype != torch.float32 or W.dtype != torch.float32:
        raise RuntimeError(
            "RMSNorm only supports float32 tensors"
        )

    if X.ndim != 2:
        raise RuntimeError(
            "Input X must be a 2-dimensional tensor"
        )

    if W.ndim != 1:
        raise RuntimeError(
            "Weight W must be a 1-dimensional tensor"
        )

    if not X.is_contiguous() or not W.is_contiguous():
        raise RuntimeError(
            "Inputs must be contiguous"
        )

    if X.requires_grad or W.requires_grad:
        raise RuntimeError(
            "Autograd is not supported"
        )

    M, N = X.shape

    if M <= 0 or N <= 0:
        raise RuntimeError(
            "RMSNorm dimensions must be positive"
        )

    if W.numel() != N:
        raise RuntimeError(
            "Weight size must match the number of columns"
        )

    eps = c_float(float(eps)).value

    if not math.isfinite(eps) or eps <= 0:
        raise RuntimeError(
            "Epsilon must be finite and positive"
        )

    if N > MAX_COLS:
        raise RuntimeError(
            f"Triton RMSNorm supports at most {MAX_COLS} columns"
        )

    block_size = max(128, triton.next_power_of_2(N))

    with torch.cuda.device(X.device):
        Y = torch.empty_like(X)

        _rmsnorm_kernel[(M,)](
            X,
            W,
            Y,
            N,
            eps,
            block_size,
            num_warps=4,
        )

    return Y