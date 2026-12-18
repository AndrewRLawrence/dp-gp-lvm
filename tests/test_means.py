"""Tests of the mean functions: the covariance of the weights, and the expectations under q(X)."""

from __future__ import annotations

import numpy as np
import oracles
import pytest
import torch
from torch.distributions import LogNormal

from dp_gp_lvm import ARDRBFKernel, ConstantMean, LinearMean
from dp_gp_lvm.means import MeanFunction, PsiMeanFunction, positive_mean_parameters, raw_mean_parameters, weight_moments

N, M, Q, B = 4, 3, 2, 2

FAMILIES: list[type[PsiMeanFunction]] = [ConstantMean, LinearMean]


def t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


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
        products = mean.expected_kernel_product(kernel, x_u, x, var)
        assert products.shape == (B, M, mean.num_weights)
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
            np.testing.assert_allclose(mean.expected_basis_product(x, var).numpy(), product, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(products[b].numpy(), kernel_product, rtol=1e-7, atol=1e-9)

    def test_select_and_prior(self, family: type[PsiMeanFunction], rng: np.random.Generator) -> None:
        mean = random_mean(family, rng)
        selected = mean.select(slice(1, None))
        assert isinstance(selected, family)
        torch.testing.assert_close(selected.weight_variances, mean.weight_variances[1:])
        expected = LogNormal(t(np.array(0.0)), t(np.array(1.0))).log_prob(mean.weight_variances).sum()
        torch.testing.assert_close(mean.prior_log_likelihood, expected)

    def test_raw_parameters_start_at_the_inverse_number_of_dimensions(self, family: type[PsiMeanFunction]) -> None:
        raw = raw_mean_parameters(family, Q, 3, torch.float64, None)
        values = positive_mean_parameters(raw)
        assert {name: tuple(v.shape) for name, v in values.items()} == {
            name: (3, *shape) for name, shape in family.hyperparameter_shapes(Q).items()
        }
        for value in values.values():
            torch.testing.assert_close(value, torch.full_like(value, 1.0 / Q))


def test_a_zero_mean_has_no_hyperparameters() -> None:
    assert positive_mean_parameters(None) == {}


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


def test_kernel_input_product_passes_gradcheck(x: torch.Tensor, rng: np.random.Generator) -> None:
    def statistic(
        gamma: torch.Tensor, alpha: torch.Tensor, x_u: torch.Tensor, mean: torch.Tensor, var: torch.Tensor
    ) -> torch.Tensor:
        return ARDRBFKernel(gamma, alpha).psi_1_times_input(x_u, mean, var)

    values = (positive_values(rng, B, Q), positive_values(rng, B, 1), t(rng.standard_normal((M, Q))), x)
    inputs = tuple(v.requires_grad_(True) for v in (*values, positive_values(rng, N, Q)))
    assert torch.autograd.gradcheck(statistic, inputs)


def test_weight_moments_undo_the_scale_of_the_basis(rng: np.random.Generator) -> None:
    """The weights are the last whitened variables times the prior standard deviations."""
    mean = LinearMean(positive_values(rng, 1, 1), positive_values(rng, 1, Q))
    u_mean, u_variance = t(rng.standard_normal((5, M + 1 + Q))), positive_values(rng, 1, M + 1 + Q)
    weights, variances = weight_moments(mean, u_mean, u_variance)
    prior = torch.cat([mean.offset_variance, mean.slope_variance], dim=1)
    torch.testing.assert_close(weights, u_mean[:, M:] * prior.sqrt())
    torch.testing.assert_close(variances, (u_variance[:, M:] * prior).expand(5, -1))
