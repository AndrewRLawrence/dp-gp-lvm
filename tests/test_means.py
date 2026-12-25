"""Tests of the mean functions: the covariance of the weights, and the expectations under q(X)."""

from __future__ import annotations

import numpy as np
import oracles
import pytest
import torch
from helpers import t

from dp_gp_lvm import ARDRBFKernel, ConstantMean, LinearMean
from dp_gp_lvm._numerics import positive
from dp_gp_lvm.means import MeanFunction, PsiMeanFunction, raw_mean_parameters, weight_moments

N, M, Q, B = 4, 3, 2, 2

FAMILIES: list[type[PsiMeanFunction]] = [ConstantMean, LinearMean]


def positive_values(rng: np.random.Generator, *shape: int) -> torch.Tensor:
    return t(np.exp(0.4 * rng.standard_normal(shape)))


def random_mean(family: type[MeanFunction], rng: np.random.Generator, batch: int = B) -> MeanFunction:
    """Return a batch of mean functions with random weight variances."""
    return family.build({k: positive_values(rng, batch, *s) for k, s in family.hyperparameter_shapes(Q).items()})


def oracle_basis(family: type[MeanFunction], x: np.ndarray) -> np.ndarray:
    return oracles.linear_basis(x)[:, : 1 + Q * (family is LinearMean)]


@pytest.fixture
def x(rng: np.random.Generator) -> torch.Tensor:
    return t(rng.standard_normal((N, Q)))


@pytest.fixture
def kernel(rng: np.random.Generator) -> ARDRBFKernel:
    return ARDRBFKernel(positive_values(rng, B, Q), positive_values(rng, B, 1))


@pytest.mark.parametrize("family", FAMILIES)
class TestMeanFunctions:
    def test_covariance_matches_the_dense_formula(
        self, family: type[PsiMeanFunction], x: torch.Tensor, rng: np.random.Generator
    ) -> None:
        """The covariance of ``h(x)ᵀ w`` is ``H diag(v) Hᵀ`` (Rasmussen and Williams 2006, eq. 2.40)."""
        mean = random_mean(family, rng)
        x1 = t(rng.standard_normal((M, Q)))
        h, h1 = oracle_basis(family, x.numpy()), oracle_basis(family, x1.numpy())
        square, cross = mean.covariance_matrix(x), mean.covariance_matrix(x, x1)
        assert (mean.batch_size, mean.num_weights) == (B, h.shape[1])
        for b in range(B):
            v = np.diag(mean.weight_variances[b].numpy())
            np.testing.assert_allclose(square[b].numpy(), h @ v @ h.T, rtol=1e-12)
            np.testing.assert_allclose(cross[b].numpy(), h @ v @ h1.T, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(mean.covariance_diag(x)[b].numpy(), np.diag(h @ v @ h.T), rtol=1e-12)
        scaled = mean.scaled_basis(x)
        torch.testing.assert_close(scaled.transpose(1, 2) @ scaled, square)

    def test_expectations_match_the_quadrature(
        self, family: type[PsiMeanFunction], x: torch.Tensor, kernel: ARDRBFKernel, rng: np.random.Generator
    ) -> None:
        mean = random_mean(family, rng)
        assert isinstance(mean, PsiMeanFunction)
        var, x_u = positive_values(rng, N, Q), t(rng.standard_normal((M, Q)))
        psi_1, covariance = kernel.psi_1(x_u, x, var), mean.kernel_covariance(kernel, x_u, x, var)
        assert covariance.shape == (B, M, mean.num_weights)
        for b in range(B):
            basis, product, kernel_product = oracles.mean_statistics(
                lambda z: oracle_basis(family, z),
                x.numpy(),
                var.numpy(),
                x_u.numpy(),
                kernel.ard_weights[b].numpy(),
                float(kernel.signal_variance[b, 0]),
            )
            np.testing.assert_allclose(mean.expected_basis(x, var).numpy(), basis, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(mean.basis_covariance(x, var).numpy(), product - basis.T @ basis, atol=1e-10)
            np.testing.assert_allclose(covariance[b].numpy(), kernel_product - psi_1[b].numpy().T @ basis, atol=1e-8)

    def test_covariance_with_the_kernel_is_accurate_for_small_latent_variances(
        self, family: type[PsiMeanFunction], x: torch.Tensor, kernel: ARDRBFKernel, rng: np.random.Generator
    ) -> None:
        """For a small variance ``s``, ``Cov[k(z, x), x]`` is ``s`` times the derivative of the kernel at the mean."""
        mean = random_mean(family, rng)
        assert isinstance(mean, PsiMeanFunction)
        x_u, var = t(rng.standard_normal((M, Q))), torch.full((N, Q), 1e-12, dtype=torch.float64)
        slope = kernel.ard_weights[:, None, None] * (x_u.unsqueeze(1) - x)  # (B, M, N, Q)
        expected = 1e-12 * (kernel.covariance_matrix(x_u, x).unsqueeze(-1) * slope).sum(dim=2)
        covariance = mean.kernel_covariance(kernel, x_u, x, var)
        assert torch.equal(covariance[..., 0], torch.zeros((B, M), dtype=torch.float64))
        torch.testing.assert_close(covariance[..., 1:], expected[..., : covariance.shape[-1] - 1], rtol=1e-9, atol=0.0)

    def test_select(self, family: type[PsiMeanFunction], rng: np.random.Generator) -> None:
        mean = random_mean(family, rng)
        selected = mean.select(slice(1, None))
        assert isinstance(selected, family)
        torch.testing.assert_close(selected.weight_variances, mean.weight_variances[1:])

    def test_raw_parameters_start_at_the_inverse_number_of_dimensions(self, family: type[PsiMeanFunction]) -> None:
        raw = raw_mean_parameters(family, Q, 3, torch.float64, None)
        assert {name: tuple(value.shape) for name, value in raw.items()} == {
            name: (3, *shape) for name, shape in family.hyperparameter_shapes(Q).items()
        }
        for value in raw.values():
            torch.testing.assert_close(positive(value), torch.full_like(value, 1.0 / Q))


def test_a_zero_mean_has_no_hyperparameters() -> None:
    assert len(raw_mean_parameters(None, Q, 3, torch.float64, None)) == 0


def test_ard_weights_show_the_input_dimensions_that_a_mean_function_uses(
    x: torch.Tensor, rng: np.random.Generator
) -> None:
    """A slope variance of zero removes the dimension. A constant mean function uses no dimension."""
    linear = LinearMean(positive_values(rng, B, 1), torch.tensor([[0.5, 0.0], [0.2, 0.0]], dtype=torch.float64))
    moved = x.clone()
    moved[:, 1] = t(rng.standard_normal(N))
    torch.testing.assert_close(linear.covariance_matrix(moved), linear.covariance_matrix(x))
    torch.testing.assert_close(linear.ard_weights, linear.slope_variance)
    constant = ConstantMean(positive_values(rng, B, 1))
    assert torch.equal(constant.ard_weights, torch.zeros((B, 1), dtype=torch.float64))
    torch.testing.assert_close(constant.covariance_matrix(x), constant.covariance_matrix(moved))


def test_weight_moments_undo_the_scale_of_the_basis(rng: np.random.Generator) -> None:
    """The weights are the last whitened variables times the prior standard deviations."""
    mean = LinearMean(positive_values(rng, 1, 1), positive_values(rng, 1, Q))
    u_mean, u_variance = t(rng.standard_normal((5, M + 1 + Q))), positive_values(rng, 1, M + 1 + Q)
    weights, variances = weight_moments(mean, u_mean, u_variance)
    prior = torch.cat([mean.offset_variance, mean.slope_variance], dim=1)
    torch.testing.assert_close(weights, u_mean[:, M:] * prior.sqrt())
    torch.testing.assert_close(variances, (u_variance[:, M:] * prior).expand(5, -1))
