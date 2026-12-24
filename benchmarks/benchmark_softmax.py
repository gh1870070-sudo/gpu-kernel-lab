import torch
import triton

from gpu_kernel_lab import softmax_naive, softmax_block_reduction, softmax_warp_reduction, softmax_triton
from .utils import benchmark


SHAPES = [
    (128, 128),
    (1024, 256),
    (1024, 1024),
    (4096, 1024),
    (1024, 4096),
    (513, 769),
    (1, 4096),
]


@torch.no_grad()
def main():
    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Triton:", triton.__version__)
    print("Warmup=10, iters=20, repeats=5")

    ops = {
        "PyTorch": lambda X: torch.softmax(X, dim=1),
        "V01": softmax_naive,
        "V02": softmax_block_reduction,
        "V03": softmax_warp_reduction,
        "Triton": softmax_triton,
    }

    for M, N in SHAPES:
        X = torch.randn(
            M,
            N,
            device="cuda",
            dtype=torch.float32,
        )

        print(f"\nM={M}, N={N}")

        print(
            f"{'Kernel':<12} {'ms':>12} "
            f"{'GB/s':>12} {'vs V01':>12}"
        )

        times = {
            name: benchmark(
                lambda op=op: op(X)
            )
            for name, op in ops.items()
        }

        for name, ms in times.items():
            bytes_moved = (
                2 * M * N * X.element_size()
            )

            bandwidth = bytes_moved / (ms * 1e6)
            speedup = times["V01"] / ms

            print(
                f"{name:<12} "
                f"{ms:12.6f} "
                f"{bandwidth:12.3f} "
                f"{speedup:11.2f}x"
            )


if __name__ == "__main__":
    main()