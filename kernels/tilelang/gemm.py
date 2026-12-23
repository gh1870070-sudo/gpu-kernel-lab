import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build_gemm(M, N, K, BM=32, BN=32, BK=32):

    @T.prim_func
    def gemm_kernel(
        A: T.Tensor((M, K), "float32"),
        B: T.Tensor((K, N), "float32"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(N, BN),
            T.ceildiv(M, BM),
            threads=128,
        ) as (bx, by):

            A_shared = T.alloc_shared((BM, BK), "float32")
            B_shared = T.alloc_shared((BK, BN), "float32")

            C_local = T.alloc_fragment((BM, BN), "float32")

            T.clear(C_local)

            for kt in T.serial(T.ceildiv(K, BK)):

                # Global memory to shared memory.
                T.copy(
                    A[by * BM, kt * BK],
                    A_shared,
                )

                T.copy(
                    B[kt * BK, bx * BN],
                    B_shared,
                )

                # FP32 multiply-accumulate.
                for i, j in T.Parallel(BM, BN):
                    for k in T.serial(BK):
                        C_local[i, j] += (
                            A_shared[i, k] * B_shared[k, j]
                        )

            # Register fragment to global memory.
            T.copy(
                C_local,
                C[by * BM, bx * BN],
            )

    return gemm_kernel


def launch_gemm_tilelang(A, B):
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

    with torch.cuda.device(A.device):
        kernel = build_gemm(M, N, K)
        C = kernel(A, B)

    return C