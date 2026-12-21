from statistics import median
import torch


def benchmark(fn, warmup=10, iters=20, repeats=5):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    samples = []

    for _ in range(repeats):
        start.record()

        for _ in range(iters):
            fn()

        end.record()
        end.synchronize()

        samples.append(
            start.elapsed_time(end) / iters
        )

    return median(samples)