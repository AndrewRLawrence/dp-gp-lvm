"""Tests of the models with a mean function: the exact GP as an oracle, the weights, special cases, and gradients."""

from __future__ import annotations

from typing import Any

import numpy as np
import oracles
import pytest
import torch
from helpers import QuadraticMean, copy_, copy_mean, matching_dp_gp_lvm, randomise
from synthetic import smooth_data

from dp_gp_lvm import DPGPLVM, MRD, BayesianGPLVM, ConstantMean, LinearMean, PsiMeanFunction
from dp_gp_lvm.distributions import log_normal_log_pdf

N, N_TEST, D, D_OBS, M, Q, T = 12, 5, 4, 3, 5, 2, 3

#: The raw value of a very small q(X) variance. The latent points are then known points.
KNOWN = -40.0

with_each_mean = pytest.mark.parametrize("mean_function", [ConstantMean, LinearMean], ids=["constant", "linear"])


def t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


@pytest.fixture
def y(rng: np.random.Generator) -> np.ndarray:
    return smooth_data(rng, N, D)


def known_latents_model(y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]) -> DPGPLVM:
    """A DP-GP-LVM with ``X_u = X`` and no variance in q(X). Its bound is the exact GP evidence."""
    model = DPGPLVM(y, Q, N, T, mean_function=mean_function, seed=0)
    randomise(model, rng)
    copy_(model.x_mean, 2.0 * t(rng.standard_normal((N, Q))))
    copy_(model.x_u, model.x_mean)
    copy_(model.x_covar_raw, torch.full((N, Q), KNOWN, dtype=torch.float64))
    return model


def dense_values(model: DPGPLVM, d: int) -> tuple[np.ndarray, float, float, np.ndarray]:
    """The ARD weights, the signal variance, the noise precision, and the weight variances of one dimension."""
    assert model.mean_function is not None
    return (
        model.kernel.ard_weights[d].detach().numpy(),
        float(model.kernel.signal_variance[d, 0].detach()),
        float(model.noise_precision[d, 0].detach()),
        model.mean_function.weight_variances[d].detach().numpy(),
    )


@with_each_mean
class TestExactGP:
    """With known latent points and ``X_u = X``, the models are GPs with a stochastic mean function.

    The formulas are those of Rasmussen and Williams (2006), section 2.7, with dense matrices.
    """

    def test_bound_is_the_evidence(
        self, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        model = known_latents_model(y, rng, mean_function)
        x = model.x_mean.detach().numpy()
        expected = 0.0
        for d in range(D):
            gamma, alpha, beta, v = dense_values(model, d)
            expected += oracles.gp_log_marginal_likelihood(y[:, d : d + 1], x, gamma, alpha, beta, v)
        np.testing.assert_allclose(float(model.free_energy().detach()), expected, rtol=1e-6)

    def test_prediction_and_weights_are_the_gp_posterior(
        self, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        model = known_latents_model(y, rng, mean_function)
        x, x_test = model.x_mean.detach().numpy(), 3.0 * rng.standard_normal((N_TEST, Q))
        with torch.no_grad():
            bound = model.missing_data_bound(
                rng.standard_normal((N_TEST, D_OBS)), t(x_test), torch.full((N_TEST, Q), 1e-16, dtype=torch.float64)
            )
        weight_mean, weight_variance = model.mean_weights()
        for d in range(D):
            gamma, alpha, beta, v = dense_values(model, d)
            noisy = oracles.covariance_with_mean(x, x, gamma, alpha, v) + np.eye(N) / beta
            h = oracles.linear_basis(x)[:, : len(v)]
            # The joint Gaussian of the weights and the data: cov(w, y) = diag(v) Hᵀ.
            gain = np.diag(v) @ h.T @ np.linalg.inv(noisy)
            np.testing.assert_allclose(weight_mean[d].numpy(), gain @ y[:, d], rtol=1e-5, atol=1e-7)
            expected = np.diag(np.diag(v) - gain @ h @ np.diag(v))
            np.testing.assert_allclose(weight_variance[d].numpy(), expected, rtol=1e-5, atol=1e-7)
            if d >= D_OBS:
                cross = oracles.covariance_with_mean(x_test, x, gamma, alpha, v)
                test = oracles.covariance_with_mean(x_test, x_test, gamma, alpha, v)
                mean = cross @ np.linalg.solve(noisy, y[:, d])
                variance = np.diag(test - cross @ np.linalg.solve(noisy, cross.T)) + 1.0 / beta
                np.testing.assert_allclose(bound.mean[:, d - D_OBS].numpy(), mean, rtol=1e-5, atol=1e-6)
                actual = torch.diagonal(bound.covariance[d - D_OBS]).numpy()
                np.testing.assert_allclose(actual, variance, rtol=1e-5)


def make_collapsed(name: str, y: np.ndarray, mean_function: type[PsiMeanFunction] | None, **kwargs: Any) -> Any:
    if name == "bgplvm":
        return BayesianGPLVM(y, Q, M, mean_function=mean_function, seed=0, **kwargs)
    if name == "mrd":
        return MRD([y[:, :2], y[:, 2:]], Q, M, mean_function=mean_function, seed=0, **kwargs)
    expectation = "mixture" if name == "mixture" else "plug_in"
    return DPGPLVM(y, Q, M, T, expectation=expectation, mean_function=mean_function, seed=0, **kwargs)


COLLAPSED = ["bgplvm", "mrd", "dp_gp_lvm", "mixture"]


@pytest.mark.parametrize("name", COLLAPSED)
class TestCollapsedModels:
    def test_zero_variances_give_the_zero_mean_model(self, name: str, y: np.ndarray) -> None:
        """With no prior variance, the weights are zero. The bound is then the bound of the model with a zero mean."""
        zero, linear = make_collapsed(name, y, None), make_collapsed(name, y, LinearMean)
        with torch.no_grad():
            for key, value in linear.named_parameters():
                if "variance" in key:
                    value.fill_(KNOWN)
            gap = (linear.objective() + linear.hyperprior_log_likelihood()) - (
                zero.objective() + zero.hyperprior_log_likelihood()
            )
        torch.testing.assert_close(gap, torch.zeros_like(gap), rtol=0.0, atol=1e-8)

    def test_a_zero_mean_is_the_default(self, name: str, y: np.ndarray) -> None:
        """Without a mean function, the model has no new parameters, and the kernel gives its ARD weights."""
        model = make_collapsed(name, y, None)
        assert not [key for key in model.state_dict() if "mean" in key and key != "x_mean"]
        if name == "mrd":
            assert model.mean_functions == [None, None]
            assert all(torch.equal(w, k.ard_weights) for w, k in zip(model.ard_weights, model.kernels, strict=True))
        else:
            assert model.mean_function is None
            assert torch.equal(model.ard_weights, model.kernel.ard_weights)
        if name != "mixture":
            with pytest.raises(ValueError, match="zero mean"):
                model.mean_weights()

    @with_each_mean
    def test_gradients_match_finite_differences(
        self, name: str, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        model = make_collapsed(name, y[:8], mean_function)
        randomise(model, rng)
        names = [key for key, _ in model.named_parameters()]
        values = tuple(p.detach().clone().requires_grad_(True) for p in model.parameters())

        def objective(*params: torch.Tensor) -> torch.Tensor:
            return torch.func.functional_call(model, dict(zip(names, params, strict=True)), ())

        assert torch.autograd.gradcheck(objective, values, fast_mode=True)

    def test_a_mean_function_without_psi_statistics_raises(self, name: str, y: np.ndarray) -> None:
        with pytest.raises(TypeError, match="QuadraticMean has no psi statistics"):
            make_collapsed(name, y, QuadraticMean)  # ty: ignore[invalid-argument-type]


class TestSpecialCases:
    @pytest.mark.parametrize("expectation", ["plug_in", "mixture"])
    @with_each_mean
    def test_one_component_equals_the_bayesian_gplvm(
        self, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction], expectation: str
    ) -> None:
        bgplvm = BayesianGPLVM(y, Q, M, mean_function=mean_function, seed=0)
        randomise(bgplvm, rng)
        model = matching_dp_gp_lvm(bgplvm, y, expectation=expectation)
        torch.testing.assert_close(model.hyperprior_log_likelihood(), bgplvm.hyperprior_log_likelihood())
        torch.testing.assert_close(model.objective() - model.dp.objective(), bgplvm.objective(), rtol=1e-12, atol=1e-9)
        if expectation == "plug_in":
            for actual, expected in zip(model.mean_weights(), bgplvm.mean_weights(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    @with_each_mean
    def test_one_view_equals_the_bayesian_gplvm(
        self, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        bgplvm = BayesianGPLVM(y, Q, M, mean_function=mean_function, seed=0)
        randomise(bgplvm, rng)
        mrd = MRD([y], Q, M, mean_function=mean_function, seed=0)
        copy_(mrd.x_mean, bgplvm.x_mean)
        copy_(mrd.x_covar_raw, bgplvm.x_covar_raw)
        copy_(mrd.x_us[0], bgplvm.x_u)
        copy_mean(mrd.means_raw[0], bgplvm.mean_raw)  # ty: ignore[invalid-argument-type]
        for target, source in zip(mrd.kernels_raw[0].parameters(), bgplvm.kernel_raw, strict=True):
            copy_(target, source)
        torch.testing.assert_close(mrd.objective(), bgplvm.objective(), rtol=1e-12, atol=1e-10)
        for actual, expected in zip(mrd.mean_weights()[0], bgplvm.mean_weights(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    def test_mixture_is_the_expected_bound_of_the_atoms(self, y: np.ndarray, rng: np.random.Generator) -> None:
        """The mixture bound is ``Σ_d Σ_t φ_dt F_d(θ_t)``. Each ``F_d(θ_t)`` comes from the oracle."""
        model = DPGPLVM(y, Q, M, T, expectation="mixture", mean_function=LinearMean, seed=0)
        randomise(model, rng)
        gamma, alpha, beta = (atom.detach().numpy() for atom in model.dp_atoms)
        v = torch.cat([model.mean_atoms["offset_variance"], model.mean_atoms["slope_variance"]], dim=1).detach().numpy()
        latents = model.latent_mean.detach().numpy(), model.latent_variance.detach().numpy()
        phi, x_u = model.assignments.detach().numpy(), model.x_u.detach().numpy()
        expected = sum(
            phi[d, k] * oracles.free_energy(y[:, d : d + 1], *latents, x_u, gamma[k], alpha[k, 0], beta[k, 0], v[k])
            for d in range(D)
            for k in range(T)
        )
        np.testing.assert_allclose(float(model.free_energy().detach()), expected, rtol=1e-9)
        with pytest.raises(NotImplementedError, match="plug_in"):
            model.mean_weights()


def test_the_dp_atoms_hold_the_weight_variances(y: np.ndarray, rng: np.random.Generator) -> None:
    """Each dimension uses the expected variances of its group, as paper eqs. 22 and 23 for the kernel."""
    model = DPGPLVM(y, Q, M, T, mean_function=LinearMean, seed=0)
    randomise(model, rng)
    mean, atoms = model.mean_function, model.mean_atoms
    assert isinstance(mean, LinearMean)
    torch.testing.assert_close(mean.slope_variance, model.assignments @ atoms["slope_variance"])
    torch.testing.assert_close(mean.offset_variance, model.assignments @ atoms["offset_variance"])
    torch.testing.assert_close(model.ard_weights, model.kernel.ard_weights + mean.slope_variance)
    kernel_prior = sum(log_normal_log_pdf(atom).sum() for atom in model.dp_atoms)
    mean_prior = sum(log_normal_log_pdf(atom).sum() for atom in atoms.values())
    torch.testing.assert_close(model.hyperprior_log_likelihood(), kernel_prior + mean_prior)


def test_a_group_can_have_slopes_with_different_signs(rng: np.random.Generator) -> None:
    """One DP component shares the variances of the slopes, not the slopes: the signs and the sizes are free."""
    x = rng.standard_normal((30, 2))
    slopes = np.array([[2.0, 0.0], [-2.0, 0.0], [0.5, 0.0], [-1.0, 0.0]])
    y = x @ slopes.T + 0.01 * rng.standard_normal((30, 4))
    model = DPGPLVM(y, 2, 30, 1, mean_function=LinearMean, seed=0)
    copy_(model.x_mean, t(x))
    copy_(model.x_u, t(x))
    copy_(model.x_covar_raw, torch.full((30, 2), KNOWN, dtype=torch.float64))
    copy_(model.beta_atoms_raw, torch.full((1, 1), 1e4, dtype=torch.float64))
    copy_(model.sig_var_atoms_raw, torch.full((1, 1), -9.0, dtype=torch.float64))
    weights, variances = model.mean_weights()
    assert weights.shape == variances.shape == (4, 3)
    np.testing.assert_allclose(weights[:, 1:].numpy(), slopes, atol=0.05)
