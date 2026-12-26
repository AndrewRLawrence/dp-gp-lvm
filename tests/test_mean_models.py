"""Tests of the models with a mean function: the exact GP as an oracle, the weights, special cases, and gradients."""

from __future__ import annotations

from typing import Any

import numpy as np
import oracles
import pytest
import torch
from helpers import (
    QuadraticMean,
    copy_,
    copy_mean,
    gaussian_rbf_expected_log_likelihood,
    gradcheck_module,
    matching_dp_gp_lvm,
    matching_svi_bgplvm,
    optimal_inducing_distribution,
    randomise,
    t,
)
from synthetic import smooth_data

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    ARDMatern52Kernel,
    BayesianGPLVM,
    ConstantMean,
    LinearMean,
    PoissonLikelihood,
    StudentTLikelihood,
    SVIBayesianGPLVM,
    fit,
)
from dp_gp_lvm._bound import with_mean
from dp_gp_lvm._numerics import JITTER
from dp_gp_lvm.distributions import log_normal_log_pdf
from dp_gp_lvm.means import MeanFunction, PsiMeanFunction, count_weights
from dp_gp_lvm.svi._bound import function_moments, inducing_features, lower_triangular, whitened_kl

N, N_TEST, D, D_OBS, M, Q, T = 12, 5, 4, 3, 5, 2, 3

#: The raw value of a very small q(X) variance. The latent points are then known points.
KNOWN = -40.0

with_each_mean = pytest.mark.parametrize(
    "mean_function", [None, ConstantMean, LinearMean], ids=["zero", "constant", "linear"]
)
with_each_weighted_mean = pytest.mark.parametrize(
    "mean_function", [ConstantMean, LinearMean], ids=["constant", "linear"]
)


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


def dense_values(model: DPGPLVM | BayesianGPLVM, d: int) -> tuple[np.ndarray, float, float, np.ndarray]:
    """The ARD weights, the signal variance, the noise precision, and the weight variances of one dimension."""
    assert model.mean_function is not None
    return (
        model.kernel.ard_weights[d].detach().numpy(),
        float(model.kernel.signal_variance[d, 0].detach()),
        float(model.noise_precision[d, 0].detach()),
        model.mean_function.weight_variances[d].detach().numpy(),
    )


@with_each_weighted_mean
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

    @with_each_weighted_mean
    def test_gradients_match_finite_differences(
        self, name: str, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        model = make_collapsed(name, y[:8], mean_function)
        randomise(model, rng)
        gradcheck_module(model, fast_mode=True)

    def test_a_mean_function_without_psi_statistics_raises(self, name: str, y: np.ndarray) -> None:
        with pytest.raises(TypeError, match="QuadraticMean has no psi statistics"):
            make_collapsed(name, y, QuadraticMean)  # ty: ignore[invalid-argument-type]


@with_each_weighted_mean
def test_the_bound_is_not_below_the_bound_of_the_function_values(
    y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
) -> None:
    """The inducing variables ``u = {g(X_u), w}`` determine ``f(X_u) = T u``. Thus, they can only make the bound better.

    The bound that uses ``f(X_u)`` has the statistics ``Ψ1 Tᵀ`` and ``T Ψ2 Tᵀ`` and the covariance ``T K_uu Tᵀ``.
    """
    model = BayesianGPLVM(y, Q, M, mean_function=mean_function, seed=0)
    randomise(model, rng)
    gamma, alpha, beta, v = dense_values(model, 0)
    latents = model.latent_mean.detach().numpy(), model.latent_variance.detach().numpy()
    x_u = model.x_u.detach().numpy()
    k_uu, psi_0, psi_1, psi_2 = oracles.statistics(*latents, x_u, gamma, alpha, v)
    transform = np.hstack([np.eye(M), oracles.linear_basis(x_u)[:, : len(v)]])
    function_values = oracles.free_energy_of_statistics(
        y, beta, transform @ k_uu @ transform.T, psi_0, psi_1 @ transform.T, transform @ psi_2 @ transform.T
    )
    bound = float((model.elbo() + model.kl_divergence()).detach())
    np.testing.assert_allclose(bound, oracles.free_energy(y, *latents, x_u, gamma, alpha, beta, v), rtol=1e-8)
    assert bound > function_values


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
        if expectation == "plug_in" and mean_function is not None:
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
        if mean_function is not None:
            copy_mean(mrd.means_raw[0], bgplvm.mean_raw)  # ty: ignore[invalid-argument-type]
        for target, source in zip(mrd.kernels_raw[0].parameters(), bgplvm.kernel_raw, strict=True):
            copy_(target, source)
        torch.testing.assert_close(mrd.objective(), bgplvm.objective(), rtol=1e-12, atol=1e-10)
        if mean_function is not None:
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


type Collapsed = BayesianGPLVM | MRD | DPGPLVM
type SVI = SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM


def matching_svi(collapsed: Collapsed, y: np.ndarray, **kwargs: Any) -> SVI:
    """Make the SVI model with the q(X), the inducing inputs, and the hyperparameters of a collapsed model."""
    if isinstance(collapsed, BayesianGPLVM):
        return matching_svi_bgplvm(collapsed, y, **kwargs)
    family = collapsed.mean_function_family
    if isinstance(collapsed, MRD):
        model = SVIMRD([y[:, :2], y[:, 2:]], Q, M, mean_function=family, seed=0, **kwargs)
        for v in range(2):
            gamma, alpha, beta = collapsed.kernels_raw[v].parameters()
            copy_(model.x_us[v], collapsed.x_us[v])
            copy_(model.kernel_parameters[v]["ard_weights"], gamma)
            copy_(model.kernel_parameters[v]["signal_variance"], alpha)
            copy_(model.likelihood_parameters[v]["noise_precision"], beta)
        model.means_raw.load_state_dict(collapsed.means_raw.state_dict())
    else:
        model = SVIDPGPLVM(y, Q, M, T, mean_function=family, seed=0, **kwargs)
        model.dp.load_state_dict(collapsed.dp.state_dict())
        copy_(model.x_u, collapsed.x_u)
        copy_(model.kernel_atoms_raw["ard_weights"], collapsed.gamma_atoms_raw)
        copy_(model.kernel_atoms_raw["signal_variance"], collapsed.sig_var_atoms_raw)
        copy_(model.likelihood_atoms_raw["noise_precision"], collapsed.beta_atoms_raw)
        copy_mean(model.mean_atoms_raw, collapsed.mean_atoms_raw)
    copy_(model.x_mean, collapsed.x_mean)
    copy_(model.x_covar_raw, collapsed.x_covar_raw)
    return model


def bound_arguments(collapsed: Collapsed, y: np.ndarray) -> list[tuple[Any, ...]]:
    """The kernel with its mean, the noise precision, the inducing inputs, q(X), and the data of each view."""
    latents = collapsed.latent_mean, collapsed.latent_variance
    if isinstance(collapsed, MRD):
        kernels = [with_mean(k, m) for k, m in zip(collapsed.kernels, collapsed.mean_functions, strict=True)]
        parts = zip(kernels, collapsed.noise_precision, collapsed.x_us, (y[:, :2], y[:, 2:]), strict=True)
        return [(kernel, beta, x_u, *latents, t(view)) for kernel, beta, x_u, view in parts]
    kernel = with_mean(collapsed.kernel, collapsed.mean_function)
    return [(kernel, collapsed.noise_precision, collapsed.x_u, *latents, t(y))]


@with_each_mean
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
class TestCollapsedOracles:
    """The collapsed bound with a mean function is the SVI bound with the best joint q(U, w)."""

    def test_closed_form_with_the_optimal_q_u_is_the_collapsed_bound(
        self, name: str, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        collapsed = make_collapsed(name, y, mean_function)
        randomise(collapsed, rng)
        bound = torch.zeros((), dtype=torch.float64)
        for arguments in bound_arguments(collapsed, y):
            u_mean, u_covariance = optimal_inducing_distribution(*arguments)
            u_tril = torch.linalg.cholesky(u_covariance)
            bound = bound + gaussian_rbf_expected_log_likelihood(*arguments, u_mean, u_tril)
            bound = bound - whitened_kl(u_mean, u_tril).sum()
        free_energy = collapsed.elbo() + collapsed.kl_divergence()
        if name == "dp_gp_lvm":
            free_energy = collapsed.free_energy()
        torch.testing.assert_close(bound, free_energy, rtol=1e-10, atol=1e-8)

    def test_svi_model_with_known_latents_is_the_collapsed_model(
        self, name: str, y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
    ) -> None:
        """Without variance in q(X), each sample gives the exact SVI bound. All terms then agree with the collapsed
        model: the objective, the weights, and the predictions."""
        collapsed = make_collapsed(name, y, mean_function)
        randomise(collapsed, rng)
        copy_(collapsed.x_covar_raw, torch.full((N, Q), KNOWN, dtype=torch.float64))
        model = matching_svi(collapsed, y, num_samples=4)
        optimal = [optimal_inducing_distribution(*arguments) for arguments in bound_arguments(collapsed, y)]
        model.set_inducing_distribution(torch.cat([m for m, _ in optimal]), torch.cat([s for _, s in optimal]))
        torch.testing.assert_close(model.hyperprior_log_likelihood(), collapsed.hyperprior_log_likelihood())
        torch.testing.assert_close(model.objective(), collapsed.objective(), rtol=1e-7, atol=1e-4)
        weights, expected = [], []
        if mean_function is not None:
            weights, expected = model.mean_weights(), collapsed.mean_weights()
        if isinstance(weights, tuple):
            weights, expected = [weights], [expected]
        if not isinstance(collapsed, MRD):
            ard_weights = [(model.ard_weights, collapsed.ard_weights)]
        else:
            ard_weights = zip(model.ard_weights, collapsed.ard_weights, strict=True)
        for (mean, variance), (expected_mean, expected_variance) in zip(weights, expected, strict=True):
            torch.testing.assert_close(mean, expected_mean, rtol=1e-8, atol=1e-10)
            torch.testing.assert_close(variance, expected_variance, rtol=1e-8, atol=1e-10)
        for actual, target in ard_weights:
            torch.testing.assert_close(actual, target)
        points, zeros = t(rng.standard_normal((N_TEST, Q))), torch.full((N_TEST, Q), 1e-16, dtype=torch.float64)
        observed = y[:N_TEST, :2]
        with torch.no_grad():
            mean, variance = model.predict_observations(points, zeros, num_samples=1)
            if isinstance(collapsed, MRD):
                views = collapsed.missing_data_bound([observed], points, zeros)
                expected_mean, covariance = views.means[0], views.covariances[0]
            else:
                bound = collapsed.missing_data_bound(observed, points, zeros)
                expected_mean, covariance = bound.mean, bound.covariance
        torch.testing.assert_close(mean[:, 2:], expected_mean, rtol=1e-5, atol=1e-6)
        expected_variance = torch.diagonal(covariance, dim1=-2, dim2=-1).T
        torch.testing.assert_close(variance[:, 2:], expected_variance, rtol=1e-5, atol=1e-6)


@with_each_mean
def test_monte_carlo_bound_is_the_collapsed_bound(
    y: np.ndarray, rng: np.random.Generator, mean_function: type[PsiMeanFunction]
) -> None:
    """With variance in q(X), many samples of the SVI model give the collapsed objective at the best q(U, w)."""
    collapsed = BayesianGPLVM(y, Q, M, mean_function=mean_function, seed=0)
    randomise(collapsed, rng)
    model = matching_svi_bgplvm(collapsed, y, num_samples=256)
    model.set_inducing_distribution(*optimal_inducing_distribution(*bound_arguments(collapsed, y)[0]))
    with torch.no_grad():
        np.testing.assert_allclose(float(model.evaluate(8192)), float(collapsed.objective()), rtol=5e-3)


def make_svi(name: str, y: np.ndarray, mean_function: type[MeanFunction] | None, **kwargs: Any) -> Any:
    if name == "bgplvm":
        return SVIBayesianGPLVM(y, Q, M, mean_function=mean_function, seed=0, **kwargs)
    if name == "mrd":
        return SVIMRD([y[:, :2], y[:, 2:]], Q, M, mean_function=mean_function, seed=0, **kwargs)
    return SVIDPGPLVM(y, Q, M, T, mean_function=mean_function, seed=0, **kwargs)


class TestSVIModels:
    @pytest.mark.parametrize("family", [None, ConstantMean, LinearMean, QuadraticMean])
    @pytest.mark.parametrize("batch", [1, D])
    def test_function_moments_match_dense_formulas(
        self, family: type[MeanFunction] | None, batch: int, rng: np.random.Generator
    ) -> None:
        """The moments are those of ``g(x) + h(x)ᵀ w`` with a joint Gaussian q(u, w), for a kernel that is not RBF."""

        def values(shape: tuple[int, ...]) -> torch.Tensor:
            return t(np.exp(0.3 * rng.standard_normal((batch, *shape))))

        kernel = ARDMatern52Kernel(values((Q,)), values((1,)))
        mean_function = None
        if family is not None:
            mean_function = family.build({k: values(shape) for k, shape in family.hyperparameter_shapes(Q).items()})
            assert mean_function.num_weights == count_weights(family, Q)
        size = M + count_weights(family, Q)
        x_u, x = t(rng.standard_normal((M, Q))), t(rng.standard_normal((6, Q)))
        u_mean, u_tril = t(rng.standard_normal((D, size))), lower_triangular(t(rng.standard_normal((D, size, size))))
        mean, variance = function_moments(*inducing_features(kernel, x_u, x, mean_function), u_mean, u_tril)
        jitter = JITTER * torch.eye(M, dtype=torch.float64)
        for d in range(D):
            index = slice(0, 1) if batch == 1 else slice(d, d + 1)
            one, v, h = kernel.select(index), t(np.zeros(0)), t(np.zeros((6, 0)))
            if mean_function is not None:
                v, h = mean_function.select(index).weight_variances[0], mean_function.basis(x)
            k_uu, k_fu = one.covariance_matrix(x_u)[0] + jitter, one.covariance_matrix(x, x_u)[0]
            # The joint variables are (u, w), with the prior covariance diag(K_uu, diag(v)).
            root = torch.block_diag(torch.linalg.cholesky(k_uu), torch.diag(v.sqrt()))
            projection = torch.cat([k_fu @ torch.linalg.inv(k_uu), h], dim=1)
            covariance = root @ u_tril[d] @ u_tril[d].T @ root.T
            residual = one.covariance_diag(x)[0] - torch.diagonal(k_fu @ torch.linalg.inv(k_uu) @ k_fu.T)
            expected = residual + torch.diagonal(projection @ covariance @ projection.T)
            torch.testing.assert_close(mean[d], projection @ (root @ u_mean[d]), rtol=1e-8, atol=1e-10)
            torch.testing.assert_close(variance[d], expected, rtol=1e-8, atol=1e-10)

    @pytest.mark.parametrize("family", [None, LinearMean])
    def test_special_cases_equal_the_bayesian_gplvm(
        self, family: type[MeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        """One DP component, or one view, gives the Bayesian GP-LVM, also with a mean function."""
        options: dict[str, Any] = {
            "kernel": ARDMatern52Kernel,
            "likelihood": StudentTLikelihood(),
            "mean_function": family,
            "seed": 0,
        }
        bgplvm = SVIBayesianGPLVM(y, Q, M, **options)
        randomise(bgplvm, rng)
        dp, mrd = SVIDPGPLVM(y, Q, M, 1, **options), SVIMRD([y], Q, M, **options)
        copy_(dp.x_u, bgplvm.x_u)
        copy_(mrd.x_us[0], bgplvm.x_u)
        copy_mean(dp.mean_atoms_raw, bgplvm.mean_raw)
        if family is not None:
            copy_mean(mrd.means_raw[0], bgplvm.mean_raw)  # ty: ignore[invalid-argument-type]
        for model, kernel, noise in (
            (dp, dp.kernel_atoms_raw, dp.likelihood_atoms_raw),
            (mrd, mrd.kernel_parameters[0], mrd.likelihood_parameters[0]),
        ):
            kernel.load_state_dict(bgplvm.kernel_raw.state_dict())
            noise.load_state_dict(bgplvm.likelihood_raw.state_dict())
            for key in ("x_mean", "x_covar_raw", "u_mean", "u_tril_raw"):
                copy_(getattr(model, key), getattr(bgplvm, key))
        assert bgplvm.base_samples is not None
        for model in (dp, mrd):
            assert model.base_samples is not None
            model.base_samples.copy_(bgplvm.base_samples)
        torch.testing.assert_close(dp.objective() - dp.dp.objective(), bgplvm.objective(), rtol=1e-12, atol=1e-10)
        torch.testing.assert_close(mrd.objective(), bgplvm.objective(), rtol=1e-12, atol=1e-10)
        if family is not None:
            for actual, expected in zip(dp.mean_weights(), bgplvm.mean_weights(), strict=True):
                torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
    def test_a_zero_mean_is_the_default(self, name: str, y: np.ndarray) -> None:
        model = make_svi(name, y, None)
        assert model.u_mean.shape == (D, M)
        assert not [key for key in model.state_dict() if "mean" in key and key not in ("x_mean", "u_mean")]
        with pytest.raises(ValueError, match="zero mean"):
            model.mean_weights()

    @pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
    def test_the_mean_function_replaces_the_bias(self, name: str, rng: np.random.Generator) -> None:
        """Only one of the bias and the offset is learned. The bias is then the prior mean of the offset."""
        counts = rng.poisson(3.0, (N, D)).astype(np.float64)
        biased = make_svi(name, counts, None, likelihood=PoissonLikelihood())
        linear = make_svi(name, counts, LinearMean, likelihood=PoissonLikelihood())
        assert "bias" in dict(biased.named_parameters())
        assert "bias" not in dict(linear.named_parameters())
        assert "bias" in dict(linear.named_buffers())
        torch.testing.assert_close(linear.bias, biased.bias.detach())
        points = t(rng.standard_normal((3, Q)))
        torch.testing.assert_close(linear._biased_function_moments(points)[0], linear.bias.unsqueeze(-1).expand(D, 3))
        assert make_svi(name, counts, LinearMean).bias is None

    @pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
    @pytest.mark.parametrize("family", [LinearMean, QuadraticMean])
    def test_gradients_match_finite_differences(
        self, name: str, family: type[MeanFunction], y: np.ndarray, rng: np.random.Generator
    ) -> None:
        model = make_svi(name, y[:8], family, kernel=ARDMatern52Kernel, num_samples=4)
        randomise(model, rng)
        gradcheck_module(model, fast_mode=True)

    def test_training_with_a_new_mean_function(self, y: np.ndarray) -> None:
        """A mean function that the package does not know trains in an SVI model with no other change."""
        model = make_svi("bgplvm", y, QuadraticMean)
        history = fit(model, 30, 0.05)
        assert history[-1] < history[0]
        weights, variances = model.mean_weights()
        assert weights.shape == variances.shape == (D, 1 + Q)
        torch.testing.assert_close(
            model.ard_weights, model.kernel.ard_weights + model.mean_function.hyperparameters["quadratic_variance"]
        )
