import argparse

import torch

from gpu_kernel_lab import (
    gemm_naive,
    gemm_register_tiled,
    softmax_naive,
    softmax_warp_reduction,
    rmsnorm_block_reduction,
    rmsnorm_vectorized,
)


def build_workload(operator, version):
    if operator == "gemm":
        M, N, K = 2048, 2048, 2048

        A = torch.randn(
            M, K, device="cuda", dtype=torch.float32
        )

        B = torch.randn(
            K, N, device="cuda", dtype=torch.float32
        )

        ops = {
            "v01": gemm_naive,
            "v03": gemm_register_tiled,
        }

        return lambda: ops[version](A, B)

    if operator == "softmax":
        M, N = 1024, 4096

        X = torch.randn(
            M, N, device="cuda", dtype=torch.float32
        )

        ops = {
            "v01": softmax_naive,
            "v03": softmax_warp_reduction,
        }

        return lambda: ops[version](X)

    if operator == "rmsnorm":
        M, N = 4096, 1024

        X = torch.randn(
            M, N, device="cuda", dtype=torch.float32
        )

        W = torch.randn(
            N, device="cuda", dtype=torch.float32
        )

        ops = {
            "v01": rmsnorm_block_reduction,
            "v02": rmsnorm_vectorized,
        }

        return lambda: ops[version](X, W, 1e-6)

    raise ValueError(
        f"Unsupported operator: {operator}"
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--operator",
        choices=["gemm", "softmax", "rmsnorm"],
        required=True,
    )

    parser.add_argument(
        "--version",
        choices=["v01", "v02", "v03"],
        required=True,
    )

    args = parser.parse_args()

    valid_versions = {
        "gemm": ["v01", "v03"],
        "softmax": ["v01", "v03"],
        "rmsnorm": ["v01", "v02"],
    }

    if args.version not in valid_versions[args.operator]:
        parser.error(
            f"Unsupported version for {args.operator}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Operator:", args.operator)
    print("Version:", args.version)

    workload = build_workload(
        args.operator,
        args.version,
    )

    # Warmup and CUDA extension compilation.
    for _ in range(10):
        workload()

    torch.cuda.synchronize()

    # Profile only the target kernel.
    runtime = torch.cuda.cudart()

    torch.cuda.check_error(
        runtime.cudaProfilerStart()
    )

    try:
        output = workload()

        torch.cuda.synchronize()

    finally:
        torch.cuda.check_error(
            runtime.cudaProfilerStop()
        )

    print("Output shape:", tuple(output.shape))


if __name__ == "__main__":
    main()