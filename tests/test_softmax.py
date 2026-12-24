import pytest

torch = pytest.importorskip("torch")

from gpu_kernel_lab import softmax_naive, softmax_block_reduction, softmax_warp_reduction, softmax_triton


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)


@pytest.fixture(
    params=[softmax_naive, softmax_block_reduction, softmax_warp_reduction, softmax_triton],
    ids=["v01", "v02", "v03", "triton"],
)
def softmax(request):
    return request.param


@requires_cuda
@pytest.mark.parametrize(
    "M, N",
    [
        (1, 1),
        (1, 33),
        (7, 17),
        (31, 128),
        (129, 769),
        (257, 1024),
        (513, 4096),
        (32, 4097),
    ],
)
def test_softmax_correctness(softmax, M, N):
    generator = torch.Generator().manual_seed(42)

    X_cpu = torch.randn(
        M,
        N,
        generator=generator,
        dtype=torch.float32,
    )

    X = X_cpu.cuda()

    expected = torch.softmax(
        X_cpu.double(), dim=1
    ).float()

    actual = softmax(X)

    assert actual.shape == X.shape
    assert actual.dtype == torch.float32
    assert actual.device == X.device

    torch.testing.assert_close(
        actual.cpu(),
        expected,
        rtol=1e-4,
        atol=1e-6,
    )

    torch.testing.assert_close(
        actual.sum(dim=1),
        torch.ones(
            M, device=X.device, dtype=X.dtype
        ),
        rtol=1e-5,
        atol=1e-6,
    )


@requires_cuda
def test_softmax_numerical_stability(softmax):
    X = torch.tensor(
        [
            [1000.0, 1001.0, 1002.0],
            [-1000.0, -1001.0, -1002.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )

    expected = torch.softmax(X, dim=1)
    actual = softmax(X)

    assert torch.isfinite(actual).all()

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-4,
        atol=1e-6,
    )


@requires_cuda
def test_softmax_uniform_values(softmax):
    X = torch.zeros(
        (8, 32),
        device="cuda",
        dtype=torch.float32,
    )

    expected = torch.full_like(X, 1.0 / 32)

    actual = softmax(X)

    torch.testing.assert_close(actual, expected)


def test_softmax_rejects_cpu_input(softmax):
    X = torch.randn(4, 4)

    with pytest.raises(
        ValueError,
        match="CUDA tensor",
    ):
        softmax(X)


@requires_cuda
@pytest.mark.parametrize(
    "case, error_message",
    [
        ("dtype", "float32"),
        ("rank", "2-dimensional"),
        ("layout", "contiguous"),
        ("autograd", "Autograd"),
        ("empty_rows", "positive"),
        ("empty_cols", "positive"),
    ],
)
def test_softmax_invalid_inputs(
    softmax, case, error_message
):
    X = torch.randn(
        4,
        7,
        device="cuda",
        dtype=torch.float32,
    )

    if case == "dtype":
        X = X.half()

    elif case == "rank":
        X = X.flatten()

    elif case == "layout":
        X = X.t()

    elif case == "autograd":
        X.requires_grad_(True)

    elif case == "empty_rows":
        X = torch.empty(
            (0, 7), device="cuda"
        )

    elif case == "empty_cols":
        X = torch.empty(
            (4, 0), device="cuda"
        )

    with pytest.raises(
        RuntimeError,
        match=error_message,
    ):
        softmax(X)