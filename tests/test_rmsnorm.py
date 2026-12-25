import pytest

torch = pytest.importorskip("torch")

from gpu_kernel_lab import rmsnorm_block_reduction, rmsnorm_vectorized, rmsnorm_triton


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)


@pytest.fixture(
    params=[rmsnorm_block_reduction, rmsnorm_vectorized, rmsnorm_triton],
    ids=["v01", "v02", "triton"],
)
def rmsnorm(request):
    return request.param


def rmsnorm_reference(X, W, eps=1e-6):
    X = X.double()
    W = W.double()

    mean_sq = X.square().mean(
        dim=1,
        keepdim=True,
    )

    inv_rms = torch.rsqrt(mean_sq + eps)

    return (X * inv_rms * W).float()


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
def test_rmsnorm_correctness(rmsnorm, M, N):
    generator = torch.Generator().manual_seed(42)

    X_cpu = torch.randn(
        M,
        N,
        generator=generator,
        dtype=torch.float32,
    )

    W_cpu = torch.randn(
        N,
        generator=generator,
        dtype=torch.float32,
    )

    X = X_cpu.cuda()
    W = W_cpu.cuda()

    expected = rmsnorm_reference(X_cpu, W_cpu)

    actual = rmsnorm(X, W)

    assert actual.shape == X.shape
    assert actual.dtype == X.dtype
    assert actual.device == X.device

    torch.testing.assert_close(
        actual.cpu(),
        expected,
        rtol=1e-4,
        atol=1e-6,
    )


@requires_cuda
def test_rmsnorm_zero_input(rmsnorm):
    X = torch.zeros(
        8,
        32,
        device="cuda",
        dtype=torch.float32,
    )

    W = torch.randn(
        32,
        device="cuda",
        dtype=torch.float32,
    )

    Y = rmsnorm(X, W)

    assert torch.isfinite(Y).all().item()

    torch.testing.assert_close(
        Y,
        torch.zeros_like(X),
    )


@requires_cuda
def test_rmsnorm_custom_epsilon(rmsnorm):
    X = torch.full(
        (8, 32),
        1e-3,
        device="cuda",
        dtype=torch.float32,
    )

    W = torch.ones(
        32,
        device="cuda",
        dtype=torch.float32,
    )

    eps = 1e-3

    expected = rmsnorm_reference(
        X.cpu(),
        W.cpu(),
        eps,
    )

    actual = rmsnorm(X, W, eps)

    torch.testing.assert_close(
        actual.cpu(),
        expected,
        rtol=1e-4,
        atol=1e-6,
    )


def test_rmsnorm_rejects_cpu_input(rmsnorm):
    X = torch.randn(8, 32)
    W = torch.ones(32)

    with pytest.raises(
        ValueError,
        match="CUDA tensor",
    ):
        rmsnorm(X, W)


@requires_cuda
def test_rmsnorm_rejects_cpu_weight(rmsnorm):
    X = torch.randn(
        8,
        32,
        device="cuda",
    )

    W = torch.ones(32)

    with pytest.raises(
        ValueError,
        match="CUDA tensor",
    ):
        rmsnorm(X, W)


@requires_cuda
@pytest.mark.parametrize(
    "case, message",
    [
        ("x_dtype", "float32"),
        ("w_dtype", "float32"),
        ("x_rank", "2-dimensional"),
        ("w_rank", "1-dimensional"),
        ("weight_size", "Weight size"),
        ("x_layout", "contiguous"),
        ("w_layout", "contiguous"),
        ("x_grad", "Autograd"),
        ("w_grad", "Autograd"),
        ("empty_rows", "positive"),
        ("empty_cols", "positive"),
    ],
)
def test_rmsnorm_invalid_inputs(
    rmsnorm,
    case,
    message,
):
    X = torch.randn(
        8,
        32,
        device="cuda",
        dtype=torch.float32,
    )

    W = torch.ones(
        32,
        device="cuda",
        dtype=torch.float32,
    )

    if case == "x_dtype":
        X = X.half()

    elif case == "w_dtype":
        W = W.half()

    elif case == "x_rank":
        X = X.flatten()

    elif case == "w_rank":
        W = W.unsqueeze(0)

    elif case == "weight_size":
        W = torch.ones(31, device="cuda")

    elif case == "x_layout":
        X = torch.randn(
            32,
            8,
            device="cuda",
        ).transpose(0, 1)

    elif case == "w_layout":
        W = torch.ones(
            64,
            device="cuda",
        )[::2]

    elif case == "x_grad":
        X.requires_grad_(True)

    elif case == "w_grad":
        W.requires_grad_(True)

    elif case == "empty_rows":
        X = torch.empty(
            0,
            32,
            device="cuda",
        )

    elif case == "empty_cols":
        X = torch.empty(
            8,
            0,
            device="cuda",
        )

        W = torch.empty(
            0,
            device="cuda",
        )

    with pytest.raises(
        RuntimeError,
        match=message,
    ):
        rmsnorm(X, W)


@requires_cuda
@pytest.mark.parametrize(
    "eps",
    [
        0.0,
        -1e-6,
        float("nan"),
        float("inf"),
    ],
)
def test_rmsnorm_invalid_epsilon(rmsnorm, eps):
    X = torch.randn(
        8,
        32,
        device="cuda",
    )

    W = torch.ones(
        32,
        device="cuda",
    )

    with pytest.raises(
        RuntimeError,
        match="Epsilon",
    ):
        rmsnorm(X, W, eps)