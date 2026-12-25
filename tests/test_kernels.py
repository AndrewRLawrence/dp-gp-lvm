"""Tests of the ARD RBF kernel and its psi statistics."""

from __future__ import annotations

import numpy as np
import oracles
import pytest
import torch
from helpers import t

from dp_gp_lvm import ARDRBFKernel

N, M, Q, B = 9, 4, 3, 2


@pytest.fixture
def setup(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "gamma": np.exp(0.5 * rng.standard_normal((B, Q))),
        "alpha": np.exp(0.5 * rng.standard_normal((B, 1))),
        "x": rng.standard_normal((N, Q)),
        "x_u": rng.standard_normal((M, Q)),
        "mean": rng.standard_normal((N, Q)),
        "var": np.exp(0.5 * rng.standard_normal((N, Q))),
    }


def kernel_of(s: dict[str, np.ndarray]) -> ARDRBFKernel:
    return ARDRBFKernel(t(s["gamma"]), t(s["alpha"]))


@pytest.mark.parametrize("scale", [0.5, 2.0])
@pytest.mark.parametrize(("b", "n", "m", "q"), [(1, 7, 5, 3), (3, 7, 5, 3), (4, 6, 3, 8)])
def test_psi_statistics_match_oracles(rng: np.random.Generator, b: int, n: int, m: int, q: int, scale: float) -> None:
    gamma, alpha, *latents = (value.detach() for value in random_inputs(rng, b, n, m, q, scale))
    kernel = ARDRBFKernel(gamma, alpha)
    p0, p1, p2 = kernel.psi_0(*latents), kernel.psi_1(*latents), kernel.psi_2(*latents)
    assert (p0.shape, p1.shape, p2.shape) == ((b, 1), (b, n, m), (b, m, m))
    assert p1.is_contiguous()
    x_u, mean, var = (value.numpy() for value in latents)
    for i in range(b):
        gamma_i, alpha_i = gamma[i].numpy(), float(alpha[i, 0])
        np.testing.assert_allclose(float(p0[i, 0]), oracles.psi_0(n, alpha_i))
        np.testing.assert_allclose(p1[i].numpy(), oracles.psi_1(mean, var, x_u, gamma_i, alpha_i), rtol=1e-12)
        expected = oracles.psi_2(mean, var, x_u, gamma_i, alpha_i)
        np.testing.assert_allclose(p2[i].numpy(), expected, rtol=1e-12, atol=1e-15)


def test_psi_statistics_match_monte_carlo(setup: dict[str, np.ndarray]) -> None:
    """The psi statistics are expectations under q(X). Check them with samples from q(X)."""
    kernel = kernel_of(setup)
    x_u, mean, var = t(setup["x_u"]), t(setup["mean"]), t(setup["var"])
    generator = torch.Generator().manual_seed(7)
    num_draws = 20_000
    draws = mean + torch.sqrt(var) * torch.randn((num_draws, N, Q), generator=generator, dtype=torch.float64)
    k_fu = torch.stack([kernel.covariance_matrix(x, x_u) for x in draws])  # (S, B, N, M)
    torch.testing.assert_close(kernel.psi_1(x_u, mean, var), k_fu.mean(dim=0), rtol=0.0, atol=0.02)
    psi_2_mc = (k_fu.transpose(-2, -1) @ k_fu).mean(dim=0)
    torch.testing.assert_close(kernel.psi_2(x_u, mean, var), psi_2_mc, rtol=0.0, atol=0.05)


def test_psi_statistics_reduce_to_the_kernel_at_zero_variance(setup: dict[str, np.ndarray]) -> None:
    kernel = kernel_of(setup)
    x_u, mean = t(setup["x_u"]), t(setup["mean"])
    var = torch.full_like(mean, 1e-12)
    k_fu = kernel.covariance_matrix(mean, x_u)
    torch.testing.assert_close(kernel.psi_1(x_u, mean, var), k_fu)
    torch.testing.assert_close(kernel.psi_2(x_u, mean, var), k_fu.transpose(-2, -1) @ k_fu)


def test_psi_statistics_do_not_change_with_a_common_offset(setup: dict[str, np.ndarray]) -> None:
    """The points can be far from zero. The error is then not larger than the rounding of the points themselves."""
    kernel, offset = kernel_of(setup), 1e6
    x_u, mean, var = t(setup["x_u"]), t(setup["mean"]), t(setup["var"])
    for statistic in (kernel.psi_1, kernel.psi_2, kernel.psi_2_covariance):
        moved = statistic(x_u + offset, mean + offset, var)
        torch.testing.assert_close(moved, statistic(x_u, mean, var), rtol=0.0, atol=1e-14 * offset)


def random_inputs(
    rng: np.random.Generator, b: int, n: int, m: int, q: int, scale: float = 0.5
) -> tuple[torch.Tensor, ...]:
    """Return (gamma, alpha, x_u, mean, var) with float64 gradients."""
    values = (
        np.exp(scale * rng.standard_normal((b, q))),
        np.exp(0.5 * rng.standard_normal((b, 1))),
        1.5 * rng.standard_normal((m, q)),
        1.5 * rng.standard_normal((n, q)),
        np.exp(0.5 * rng.standard_normal((n, q))),
    )
    return tuple(t(v).requires_grad_(True) for v in values)


def psi_statistics(gamma: torch.Tensor, alpha: torch.Tensor, *latents: torch.Tensor) -> tuple[torch.Tensor, ...]:
    kernel = ARDRBFKernel(gamma, alpha)
    return kernel.psi_1(*latents), kernel.psi_2(*latents)


@pytest.mark.parametrize("b", [1, 3])
def test_psi_statistics_pass_gradcheck(rng: np.random.Generator, b: int) -> None:
    inputs = random_inputs(rng, b, 4, 3, 2)
    assert torch.autograd.gradcheck(psi_statistics, inputs)
    assert torch.autograd.gradgradcheck(psi_statistics, inputs)


def test_psi_statistics_do_not_save_the_legacy_intermediate_tensors(rng: np.random.Generator) -> None:
    """Autograd must not keep a (B, N, M, Q) tensor for Psi-1 or a (B, N, M, M, Q) tensor for Psi-2.

    With these sizes, the largest tensor that each statistic needs is (N, B, M) or (N, B, M * (M + 1) / 2).
    """
    b, n, m, q = 3, 5, 4, 2
    gamma, alpha, *latents = random_inputs(rng, b, n, m, q)
    kernel = ARDRBFKernel(gamma, alpha)
    for statistic, largest in ((kernel.psi_1, n * b * m), (kernel.psi_2, n * b * m * (m + 1) // 2)):
        sizes: list[int] = []

        def pack(tensor: torch.Tensor, sizes: list[int] = sizes) -> torch.Tensor:
            sizes.append(tensor.numel())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            statistic(*latents)
        assert sizes
        assert max(sizes) <= largest


@pytest.mark.parametrize("rows", [0, 1, 3, 7])
def test_psi_2_with_some_points_at_a_time_is_the_same_statistic(
    rows: int, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``rows=0``, one point has more elements than the limit."""
    b, n, m, q = 3, 7, 5, 4
    inputs = random_inputs(rng, b, n, m, q)
    expected = psi_statistics(*inputs)[1]
    monkeypatch.setattr("dp_gp_lvm.kernels._rbf.PSI_2_ELEMENTS", rows * b * m * (m + 1) // 2)
    actual = psi_statistics(*inputs)[1]
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-15)
    assert torch.equal(actual, actual.transpose(1, 2))
    for ours, reference in zip(
        torch.autograd.grad(actual[:, 0].sum(), inputs), torch.autograd.grad(expected[:, 0].sum(), inputs), strict=True
    ):
        torch.testing.assert_close(ours, reference, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_psi_2_covariance_of_a_far_point_has_finite_gradients(dtype: torch.dtype) -> None:
    """``e^δ`` is very large for a far point. The Cholesky factors of the bound multiply the gradient by up to 1e8."""
    ones = torch.ones((1, 1), dtype=dtype)
    inputs = [(value * ones).requires_grad_() for value in (1.0, 100.0, 0.7)]
    gamma, mean, variance = inputs
    covariance = ARDRBFKernel(gamma, ones).psi_2_covariance(0.0 * ones, mean, variance)
    for value in (covariance, *torch.autograd.grad(1e8 * covariance.sum(), inputs)):
        torch.testing.assert_close(value, torch.zeros_like(value))


def test_hyperparameters_build_and_select(setup: dict[str, np.ndarray]) -> None:
    kernel = kernel_of(setup)
    assert ARDRBFKernel.hyperparameter_shapes(Q) == {"ard_weights": (Q,), "signal_variance": (1,)}
    values = kernel.hyperparameters
    assert list(values) == ["ard_weights", "signal_variance"]
    rebuilt = ARDRBFKernel.build(values)
    torch.testing.assert_close(rebuilt.covariance_matrix(t(setup["x"])), kernel.covariance_matrix(t(setup["x"])))
    last = kernel.select(slice(1, None))
    assert last.batch_size == B - 1
    torch.testing.assert_close(last.covariance_matrix(t(setup["x"])), kernel.covariance_matrix(t(setup["x"]))[1:])
