import torch
import triton
import tilelang

from gpu_kernel_lab import gemm_naive, gemm_tiled, gemm_register_tiled, gemm_warp_tiled, gemm_triton, gemm_tilelang
from .utils import benchmark


SHAPES = [
    (128, 128, 128),
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (513, 1027, 769),
    (1, 4096, 4096),
    (32, 4096, 4096),
]


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Triton:", triton.__version__)
    print("TileLang:", tilelang.__version__)
    print("Warmup=10, iters=20, repeats=5")

    ops = {
        "PyTorch": torch.mm,
        "V01": gemm_naive,
        "V02": gemm_tiled,
        "V03": gemm_register_tiled,
        "V04": gemm_warp_tiled,
        "Triton": gemm_triton,
        "TileLang": gemm_tilelang,
    }

    for M, N, K in SHAPES:
        A = torch.randn(
            M, K, device="cuda", dtype=torch.float32
        )

        B = torch.randn(
            K, N, device="cuda", dtype=torch.float32
        )

        print(f"\nM={M}, N={N}, K={K}")

        print(
            f"{'Kernel':<12} {'ms':>12} "
            f"{'TFLOPS':>12} {'vs V01':>12}"
        )

        times = {
            name: benchmark(lambda: op(A, B))
            for name, op in ops.items()
        }

        for name, ms in times.items():
            tflops = 2 * M * N * K / (ms * 1e9)
            speedup = times["V01"] / ms

            print(
                f"{name:<12} "
                f"{ms:12.6f} "
                f"{tflops:12.3f} "
                f"{speedup:11.2f}x"
            )


if __name__ == "__main__":
    main()