import torch
import triton
import triton.language as tl


@triton.jit
def gemm_kernel(
    A, B, C,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # Tile along the K dimension.
    for tile in range(tl.cdiv(K, BK)):
        ks = tile * BK + offs_k

        a_ptrs = A + rows[:, None] * K + ks[None, :]
        b_ptrs = B + ks[:, None] * N + cols[None, :]

        a = tl.load(
            a_ptrs,
            mask=(rows[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )

        b = tl.load(
            b_ptrs,
            mask=(ks[:, None] < K) & (cols[None, :] < N),
            other=0.0,
        )

        acc = tl.dot(a, b, acc, input_precision="ieee")

    # Write the output tile.
    c_ptrs = C + rows[:, None] * N + cols[None, :]

    tl.store(
        c_ptrs,
        acc,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )

def launch_gemm_triton(A, B):
    if A.device != B.device:
        raise RuntimeError("Inputs must be on the same CUDA device")

    if A.dtype != torch.float32 or B.dtype != torch.float32:
        raise RuntimeError("GEMM only supports float32 tensors")

    if A.ndim != 2 or B.ndim != 2:
        raise RuntimeError("Inputs must be 2-dimensional tensors")

    if A.shape[1] != B.shape[0]:
        raise RuntimeError("Incompatible matrix dimensions")

    if not A.is_contiguous() or not B.is_contiguous():
        raise RuntimeError("Inputs must be contiguous")

    if A.requires_grad or B.requires_grad:
        raise RuntimeError("Autograd is not supported")

    M, K = A.shape
    N = B.shape[1]

    if M <= 0 or N <= 0 or K <= 0:
        raise RuntimeError("GEMM dimensions must be positive")

    BM = 32
    BN = 32
    BK = 32

    grid = (
        triton.cdiv(M, BM),
        triton.cdiv(N, BN),
    )

    with torch.cuda.device(A.device):
        C = torch.empty(
            (M, N),
            device=A.device,
            dtype=torch.float32,
        )

        gemm_kernel[grid](
            A, B, C,
            M, N, K,
            BM, BN, BK,
            num_warps=4,
        )

    return C