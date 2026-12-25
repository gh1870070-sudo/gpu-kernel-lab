import torch
import torch.nn.functional as F
import triton

from gpu_kernel_lab import rmsnorm_block_reduction, rmsnorm_vectorized, rmsnorm_triton
from .utils import benchmark


SHAPES = [
    (128, 128),
    (1024, 768),
    (1024, 1024),
    (4096, 1024),
    (1024, 4096),
    (513, 769),
    (1, 4096),
]

EPS = 1e-6


@torch.no_grad()
def main():
    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Triton:", triton.__version__)
    print("Epsilon:", EPS)
    print("Warmup=10, iters=20, repeats=5")

    ops = {
        "PyTorch": lambda X, W: F.rms_norm(
            X, (X.shape[-1],), weight=W, eps=EPS
        ),
        "V01": lambda X, W: rmsnorm_block_reduction(
            X, W, EPS
        ),
        "V02": lambda X, W: rmsnorm_vectorized(
            X, W, EPS
        ),
        "Triton": lambda X, W: rmsnorm_triton(
            X, W, EPS
        ),
    }

    for M, N in SHAPES:
        X = torch.randn(
            M, N, device="cuda", dtype=torch.float32
        )

        W = torch.randn(
            N, device="cuda", dtype=torch.float32
        )

        print(f"\nM={M}, N={N}")

        print(
            f"{'Kernel':<12} {'ms':>12} "
            f"{'GB/s':>12} {'vs V01':>12}"
        )

        times = {
            name: benchmark(lambda op=op: op(X, W))
            for name, op in ops.items()
        }

        for name, ms in times.items():
            bandwidth = (2 * M * N + N) * 4 / (ms * 1e6)
            speedup = times["V01"] / ms

            print(
                f"{name:<12} "
                f"{ms:12.6f} "
                f"{bandwidth:12.3f} "
                f"{speedup:11.2f}x"
            )


if __name__ == "__main__":
    main()