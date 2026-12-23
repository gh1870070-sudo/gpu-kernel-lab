import pytest

torch = pytest.importorskip("torch")

from gpu_kernel_lab import gemm_naive, gemm_tiled, gemm_register_tiled, gemm_warp_tiled, gemm_triton, gemm_tilelang

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)

@pytest.fixture(
    params=[gemm_naive, gemm_tiled, gemm_register_tiled, gemm_warp_tiled, gemm_triton, gemm_tilelang],
    ids=["v01", "v02", "v03", "v04", "triton", "tilelang"],
)
def gemm(request):
    return request.param

@requires_cuda
@pytest.mark.parametrize(
    "M, N, K",
    [
        (1, 1, 1),
        (2, 3, 4),
        (16, 16, 16),
        (32, 64, 16),
        (17, 19, 23),
        (65, 97, 129),
        (128, 128, 128),
        (256, 256, 256),
    ],
)
def test_gemm_naive_correctness(gemm, M, N, K):
    generator = torch.Generator().manual_seed(42)

    A_cpu = torch.randn(
        M, K,
        generator=generator,
        dtype=torch.float32,
    )

    B_cpu = torch.randn(
        K, N,
        generator=generator,
        dtype=torch.float32,
    )

    A = A_cpu.cuda()
    B = B_cpu.cuda()

    # Higher-precision reference computation.
    expected = (
        A_cpu.double() @ B_cpu.double()
    ).float()

    actual = gemm_naive(A, B)

    assert actual.shape == (M, N)
    assert actual.dtype == torch.float32
    assert actual.device == A.device

    torch.testing.assert_close(
        actual.cpu(),
        expected,
        rtol=1e-4,
        atol=1e-4,
    )


@requires_cuda
def test_gemm_naive_known_values(gemm):
    A = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        device="cuda",
    )

    B = torch.tensor(
        [[5.0, 6.0], [7.0, 8.0]],
        device="cuda",
    )

    expected = torch.tensor(
        [[19.0, 22.0], [43.0, 50.0]],
        device="cuda",
    )

    actual = gemm_naive(A, B)

    torch.testing.assert_close(actual, expected)


@requires_cuda
def test_gemm_naive_zero_values(gemm):
    A = torch.zeros(
        (32, 64),
        device="cuda",
        dtype=torch.float32,
    )

    B = torch.randn(
        (64, 32),
        device="cuda",
        dtype=torch.float32,
    )

    actual = gemm_naive(A, B)
    expected = torch.zeros_like(actual)

    torch.testing.assert_close(actual, expected)


def test_gemm_naive_rejects_cpu_inputs(gemm):
    A = torch.randn(4, 4)
    B = torch.randn(4, 4)

    with pytest.raises(ValueError, match="CUDA tensors"):
        gemm(A, B)


@requires_cuda
@pytest.mark.parametrize(
    "case, error_message",
    [
        ("dtype", "float32"),
        ("shape", "Incompatible matrix dimensions"),
        ("layout", "contiguous"),
        ("autograd", "Autograd"),
        ("empty", "positive"),
    ],
)
def test_gemm_naive_invalid_inputs(gemm, case, error_message):
    A = torch.ones(
        (5, 7),
        device="cuda",
        dtype=torch.float32,
    )

    B = torch.ones(
        (7, 3),
        device="cuda",
        dtype=torch.float32,
    )

    if case == "dtype":
        A = A.half()

    elif case == "shape":
        B = torch.ones((8, 3), device="cuda")

    elif case == "layout":
        A = torch.ones((7, 5), device="cuda").t()

    elif case == "autograd":
        A.requires_grad_(True)

    elif case == "empty":
        A = torch.empty((0, 7), device="cuda")

    with pytest.raises(RuntimeError, match=error_message):
        gemm(A, B)