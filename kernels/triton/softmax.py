import torch
import triton
import triton.language as tl

MAX_COLS = 16384

@triton.jit
def _softmax_kernel(
    X,
    Y,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One Triton program processes one row.
    row = tl.program_id(0).to(tl.int64)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    offsets = row * N + cols

    # Load the input row.
    x = tl.load(X + offsets, mask=mask, other=-float("inf"))

    # Numerically stable softmax.
    row_max = tl.max(x, axis=0)

    numerator = tl.exp(x - row_max)
    denominator = tl.sum(numerator, axis=0)

    y = numerator / denominator

    # Store valid output elements.
    tl.store(Y + offsets, y, mask=mask)


def launch_softmax_triton(X: torch.Tensor) -> torch.Tensor:
    if not X.is_cuda:
        raise ValueError("Input must be a CUDA tensor")

    if X.dtype != torch.float32:
        raise RuntimeError("Softmax only supports float32 tensors")

    if X.ndim != 2:
        raise RuntimeError("Input must be a 2-dimensional tensor")

    if not X.is_contiguous():
        raise RuntimeError("Input must be contiguous")

    if X.requires_grad:
        raise RuntimeError("Autograd is not supported")

    M, N = X.shape

    if M <= 0 or N <= 0:
        raise RuntimeError("Softmax dimensions must be positive")

    if N > MAX_COLS:
        raise RuntimeError(
            f"Triton Softmax supports at most {MAX_COLS} columns"
        )

    block_size = max(128, triton.next_power_of_2(N))

    with torch.cuda.device(X.device):
        Y = torch.empty_like(X)

        _softmax_kernel[(M,)](
            X,
            Y,
            N,
            block_size,
            num_warps=4,
        )

    return Y