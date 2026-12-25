"""Tests of the priors on the latent space: dense oracles, the standard prior as a special case, and predictions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import oracles
import pytest
import torch
from helpers import QuadraticMean, copy_, kernel_columns, randomise
from torch import nn
from torch.distributions import MultivariateNormal, Normal, kl_divergence

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    ARDLinearKernel,
    ARDMatern32Kernel,
    ARDPeriodicKernel,
    ARDRBFKernel,
    BayesianGPLVM,
    ConstantMean,
    GPPrior,
    LinearMean,
    StandardNormalPrior,
    SumKernel,
    SVIBayesianGPLVM,
    fit,
)
from dp_gp_lvm._numerics import positive
from dp_gp_lvm.distributions import kl_standard_normal
from dp_gp_lvm.latent_priors import INITIAL_LAMBDA
from dp_gp_lvm.prediction import TestLatents, ViewsInputPrediction, ViewsMissingDataBound, frozen, optimise_test_latents

N, N_TEST, Q, D, M = 12, 4, 2, 5, 4

type Model = BayesianGPLVM | MRD | DPGPLVM


def t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


@pytest.fixture
def times() -> np.ndarray:
    return np.linspace(0.0, 3.0, N)


@pytest.fixture
def test_times() -> np.ndarray:
    return np.array([0.4, 1.3, 2.2, 3.4])


@pytest.fixture
def y(rng: np.random.Generator, times: np.ndarray) -> np.ndarray:
    """Standardised data that is a smooth function of the time."""
    latent = np.stack([np.sin(2.0 * times), np.cos(2.0 * times)], axis=1)
    data = np.tanh(latent @ rng.standard_normal((2, D))) + 0.05 * rng.standard_normal((N, D))
    return (data - data.mean(axis=0)) / data.std(axis=0)


@pytest.fixture
def free(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random free means and free variances of the training points."""
    return t(rng.standard_normal((N, Q))), t(np.exp(0.5 * rng.standard_normal((N, Q))))


def dense_posterior(
    k: torch.Tensor, free_mean: torch.Tensor, free_variance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The marginal means, the marginal variances, and the KL divergence, with explicit inverses."""
    prior = MultivariateNormal(torch.zeros(k.shape[0], dtype=k.dtype), covariance_matrix=k)
    means, variances, kl = [], [], torch.zeros((), dtype=k.dtype)
    for q in range(free_mean.shape[1]):
        covariance = torch.linalg.inv(torch.linalg.inv(k) + torch.diag(free_variance[:, q]))
        covariance = 0.5 * (covariance + covariance.T)
        mean = k @ free_mean[:, q]
        kl = kl + kl_divergence(MultivariateNormal(mean, covariance_matrix=covariance), prior)
        means.append(mean)
        variances.append(torch.diagonal(covariance))
    return torch.stack(means, dim=1), torch.stack(variances, dim=1), kl


def assert_posteriors_close(actual: Sequence[torch.Tensor], expected: Sequence[torch.Tensor]) -> None:
    """Compare the marginal means and variances and the KL divergence. The dense formulas have the larger errors."""
    for value, reference, rtol, atol in zip(actual, expected, (1e-9, 1e-7, 1e-7), (1e-10, 1e-9, 1e-8), strict=True):
        torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)


class TestStandardNormalPrior:
    def test_free_parameters_are_the_marginals(self, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        prior = StandardNormalPrior()
        mean, variance = free
        prior.check_num_points(N)
        posterior = prior.posterior(mean, variance)
        assert posterior.mean is mean
        assert posterior.variance is variance
        torch.testing.assert_close(posterior.kl, kl_standard_normal(mean, variance))
        assert prior.initial_free_mean(mean) is mean
        assert prior.initial_test_free_mean(mean) is mean
        assert prior.initial_test_free_mean(mean, np.zeros(N), np.zeros(N)) is mean
        assert prior.initial_free_variance(0.5) == 0.5

    def test_joint_factorises(self, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        mean, variance = free
        joint = StandardNormalPrior().joint(mean, variance, mean[:3], variance[:3])
        assert not joint.coupled
        assert joint.train_mean is mean
        assert joint.test_variance.shape == (3, Q)
        expected = kl_standard_normal(mean, variance) + kl_standard_normal(mean[:3], variance[:3])
        torch.testing.assert_close(joint.kl, expected)

    def test_inputs_raise(self, free: tuple[torch.Tensor, torch.Tensor], test_times: np.ndarray) -> None:
        mean, variance = free
        prior = StandardNormalPrior()
        with pytest.raises(ValueError, match="no inputs"):
            prior.joint(mean, variance, mean[:N_TEST], variance[:N_TEST], test_times)
        with pytest.raises(ValueError, match="no inputs"):
            prior.joint(mean, variance, mean[:N_TEST], variance[:N_TEST], None, np.zeros(N_TEST))
        with pytest.raises(ValueError, match="Use a GPPrior"):
            prior.predict(mean, variance, test_times)


class TestGPPrior:
    @pytest.mark.parametrize("kernel", [ARDRBFKernel, ARDMatern32Kernel])
    def test_marginals_and_kl_match_dense_formulas(
        self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor], kernel: type[ARDRBFKernel]
    ) -> None:
        prior = GPPrior(times, kernel)
        assert_posteriors_close(prior.posterior(*free), dense_posterior(prior._train_covariance(), *free))

    def test_identity_covariance_gives_the_standard_prior(self, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Inputs that are far apart are independent. The prior is then the standard normal prior."""
        prior = GPPrior(100.0 * np.arange(N), initial={"ard_weights": 1.0})
        torch.testing.assert_close(prior._train_covariance(), torch.eye(N, dtype=torch.float64))
        free_mean, free_variance = free
        variance = 1.0 / (1.0 + free_variance)
        posterior = prior.posterior(free_mean, free_variance)
        torch.testing.assert_close(posterior.mean, free_mean)
        torch.testing.assert_close(posterior.variance, variance)
        torch.testing.assert_close(posterior.kl, kl_standard_normal(free_mean, variance))

    def test_sequences_are_independent(self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        half = N // 2
        ids = np.repeat([3, 7], half)
        values = {"ard_weights": 2.0}
        prior = GPPrior(times, sequence_ids=ids, initial=values)
        first, second = GPPrior(times[:half], initial=values), GPPrior(times[half:], initial=values)
        k = prior._train_covariance()
        assert torch.count_nonzero(k[:half, half:]) == 0
        parts = [
            part.posterior(*(value[rows] for value in free))
            for part, rows in ((first, slice(None, half)), (second, slice(half, None)))
        ]
        mean, variance, kl = prior.posterior(*free)
        torch.testing.assert_close(mean, torch.cat([part.mean for part in parts]))
        torch.testing.assert_close(variance, torch.cat([part.variance for part in parts]))
        torch.testing.assert_close(kl, parts[0].kl + parts[1].kl)

    def test_predict_matches_the_dense_gp_conditional(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        prior = GPPrior(times, ARDMatern32Kernel)
        free_mean, free_variance = free
        kernel, x, x_test = prior.kernel, t(times[:, None]), t(test_times[:, None])
        k, k_test_train = kernel.covariance_matrix(x)[0], kernel.covariance_matrix(x_test, x)[0]
        k_test = kernel.covariance_matrix(x_test)[0]
        mean, variance = prior.predict(free_mean, free_variance, test_times)
        torch.testing.assert_close(mean, k_test_train @ free_mean)
        for q in range(Q):
            noisy = k + torch.diag(1.0 / free_variance[:, q])
            expected = torch.diagonal(k_test - k_test_train @ torch.linalg.solve(noisy, k_test_train.T))
            torch.testing.assert_close(variance[:, q], expected, rtol=1e-8, atol=1e-10)

    def test_predict_at_the_training_inputs_gives_the_training_marginals(
        self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        prior = GPPrior(times)
        mean, variance = prior.predict(*free, times)
        posterior = prior.posterior(*free)
        torch.testing.assert_close(mean, posterior.mean)
        torch.testing.assert_close(variance, posterior.variance, rtol=1e-8, atol=1e-10)

    def test_joint_matches_dense_formulas(
        self,
        times: np.ndarray,
        test_times: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        rng: np.random.Generator,
    ) -> None:
        prior = GPPrior(times, ARDMatern32Kernel)
        test_free = t(rng.standard_normal((N_TEST, Q))), t(np.exp(0.5 * rng.standard_normal((N_TEST, Q))))
        joint = prior.joint(*free, *test_free, test_times)
        assert joint.coupled
        all_times = t(np.concatenate([times, test_times])[:, None])
        k = prior.kernel.covariance_matrix(all_times)[0]
        mean, variance, kl = dense_posterior(k, torch.cat([free[0], test_free[0]]), torch.cat([free[1], test_free[1]]))
        torch.testing.assert_close(joint.train_mean, mean[:N], rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(joint.test_mean, mean[N:], rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(joint.train_variance, variance[:N], rtol=1e-7, atol=1e-9)
        torch.testing.assert_close(joint.test_variance, variance[N:], rtol=1e-7, atol=1e-9)
        torch.testing.assert_close(joint.kl, kl, rtol=1e-7, atol=1e-8)

    def test_joint_without_test_information_is_the_prediction(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """With zero free means and zero ``Λ`` for the test points, q(X, X*) is q(X) and the GP prediction."""
        prior = GPPrior(times)
        zeros = torch.zeros((N_TEST, Q), dtype=torch.float64)
        joint = prior.joint(*free, zeros, zeros + 1e-14, test_times)
        mean, variance = prior.predict(*free, test_times)
        torch.testing.assert_close(joint.test_mean, mean)
        torch.testing.assert_close(joint.test_variance, variance, rtol=1e-8, atol=1e-10)
        posterior = prior.posterior(*free)
        torch.testing.assert_close(joint.train_variance, posterior.variance, rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(joint.kl, posterior.kl, rtol=1e-8, atol=1e-8)

    def test_joint_with_sequences(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """A test point is independent of the training points of the other sequences."""
        ids = np.repeat([0, 1], N // 2)
        prior = GPPrior(times, sequence_ids=ids)
        test_ids = np.array([0, 0, 1, 2])
        mean, variance = prior.predict(*free, test_times, test_ids)
        assert mean.shape == variance.shape == (N_TEST, Q)
        # Sequence 2 has no training points, so the prediction is the prior.
        torch.testing.assert_close(mean[3], torch.zeros(Q, dtype=torch.float64))
        torch.testing.assert_close(variance[3], torch.ones(Q, dtype=torch.float64))
        joint = prior.joint(*free, torch.zeros_like(mean), torch.ones_like(mean), test_times, test_ids)
        assert joint.test_mean.shape == (N_TEST, Q)

    def test_initial_test_free_means_of_a_new_sequence(
        self,
        times: np.ndarray,
        test_times: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        rng: np.random.Generator,
    ) -> None:
        """A sequence without training points starts at a smooth version of the proposed means, not at zero."""
        prior = GPPrior(times, sequence_ids=np.repeat([0, 1], N // 2))
        proposed = t(rng.standard_normal((N_TEST, Q)))
        test_ids = np.array([2, 0, 2, 3])
        new = torch.as_tensor(test_ids >= 2)
        initial = prior.initial_test_free_mean(proposed, test_times, test_ids)
        assert torch.count_nonzero(initial[~new]) == 0
        # Sequences 2 and 3 are independent, so their points have separate GP regressions.
        new_times = t(test_times[test_ids >= 2]).unsqueeze(-1)
        k = prior.kernel.covariance_matrix(new_times)[0] * torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        expected = torch.linalg.inv(k + torch.eye(3, dtype=torch.float64) / INITIAL_LAMBDA) @ proposed[new]
        torch.testing.assert_close(initial[new], expected)
        joint = prior.joint(*free, initial, torch.ones_like(initial), test_times, test_ids)
        torch.testing.assert_close(joint.test_mean[new], k @ expected)
        assert (joint.test_mean[new] - proposed[new]).abs().max() < proposed[new].abs().max()
        # Zeros give the GP prediction, which is correct for a point in a sequence of the training data.
        assert torch.count_nonzero(prior.initial_test_free_mean(proposed, test_times, np.array([0, 0, 1, 1]))) == 0
        assert torch.count_nonzero(prior.initial_test_free_mean(proposed)) == 0
        assert torch.count_nonzero(GPPrior(times).initial_test_free_mean(proposed, test_times)) == 0

    def test_gradients_match_finite_differences(self, rng: np.random.Generator) -> None:
        terms = PriorTerms(GPPrior(np.linspace(0.0, 1.0, 5), ARDMatern32Kernel, fixed=()))
        names = [name for name, _ in terms.named_parameters()]
        assert names == ["prior.kernel_raw.ard_weights", "prior.kernel_raw.signal_variance"]
        free_mean = t(rng.standard_normal((5, Q))).requires_grad_(True)
        free_raw = t(rng.standard_normal((5, Q))).requires_grad_(True)
        values = tuple(p.detach().clone().requires_grad_(True) for p in terms.parameters())

        def evaluate(mean: torch.Tensor, raw: torch.Tensor, *parameters: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.func.functional_call(terms, dict(zip(names, parameters, strict=True)), (mean, raw))

        assert torch.autograd.gradcheck(evaluate, (free_mean, free_raw, *values))

    def test_gaussian_likelihood_gives_exact_gp_regression(self, times: np.ndarray, rng: np.random.Generator) -> None:
        """With Gaussian observations of x(t), the best q(X) is the GP posterior, and the bound is the evidence."""
        prior = GPPrior(times, ARDMatern32Kernel)
        k = prior._train_covariance().detach()
        targets = t(rng.standard_normal((N, Q)))
        precision = torch.full((N, Q), 4.0, dtype=torch.float64)
        noisy = k + 0.25 * torch.eye(N, dtype=torch.float64)
        # The optimum of Damianou et al. (2016), eq. (34): Λ = -2 ∂F/∂S = β, and μ̄ = ∂F/∂μ = β (targets - μ).
        free_mean = torch.linalg.solve(noisy, targets)
        mean, variance, kl = prior.posterior(free_mean, precision)
        torch.testing.assert_close(free_mean, precision * (targets - mean))
        expected_log_likelihood = (
            Normal(mean, precision**-0.5).log_prob(targets).sum() - 0.5 * (precision * variance).sum()
        )
        evidence = MultivariateNormal(torch.zeros(N, dtype=torch.float64), covariance_matrix=noisy)
        torch.testing.assert_close(expected_log_likelihood - kl, evidence.log_prob(targets.T).sum())

    def test_gradients_match_the_paper(self, y: np.ndarray, times: np.ndarray, rng: np.random.Generator) -> None:
        """The gradients of the bound match Damianou et al. (2016), appendix C.1, for each latent dimension."""
        model = BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times, ARDMatern32Kernel), seed=0)
        randomise(model, rng)
        free_mean = model.x_mean.detach().clone().requires_grad_(True)
        free_variance = positive(model.x_covar_raw).detach().clone().requires_grad_(True)
        mean, variance, kl = model.latent_prior.posterior(free_mean, free_variance)
        (view,) = model._views()
        f_hat = view.total(view.statistics(mean, variance, model.y_train), D)
        mean_gradient, variance_gradient = torch.autograd.grad(f_hat, (mean, variance), retain_graph=True)
        actual = torch.autograd.grad(f_hat - kl, (free_mean, free_variance))
        k = model.latent_prior._train_covariance().detach()  # ty: ignore[not-callable]
        torch.testing.assert_close(actual[0], k @ (mean_gradient - free_mean.detach()), rtol=1e-8, atol=1e-8)
        for q in range(Q):
            covariance = torch.linalg.inv(torch.linalg.inv(k) + torch.diag(free_variance[:, q].detach()))
            expected = -(covariance**2) @ (variance_gradient[:, q] + 0.5 * free_variance[:, q].detach())
            torch.testing.assert_close(actual[1][:, q], expected, rtol=1e-6, atol=1e-8)

    def test_a_free_variance_can_be_zero(self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        """With Λ = 0, the variance is the prior variance, and the gradient is finite."""
        prior = GPPrior(times)
        raw = torch.full((N, Q), -1000.0, dtype=torch.float64, requires_grad=True)
        _, variance, kl = prior.posterior(free[0], positive(raw))
        torch.testing.assert_close(variance, torch.ones(N, Q, dtype=torch.float64))
        (variance.sum() + kl).backward()
        assert raw.grad is not None
        assert bool(torch.isfinite(raw.grad).all())

    @pytest.mark.parametrize("kernel", [ARDRBFKernel, ARDMatern32Kernel])
    def test_unix_times_give_the_same_prior_as_times_from_zero(
        self, kernel: type[ARDRBFKernel | ARDMatern32Kernel], free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """The points are one minute apart. A Unix time in seconds is much larger than the length scale of 100 s."""
        seconds, new_seconds = 60.0 * np.arange(N), 60.0 * np.arange(N) + 30.0
        first, second = (GPPrior(seconds + start, kernel, initial={"ard_weights": 1e-4}) for start in (0.0, 1.7e9))
        kl, reference_kl = second.posterior(*free).kl, first.posterior(*free).kl
        torch.testing.assert_close(kl, reference_kl, rtol=1e-12, atol=0.0)
        expected, moved = first.predict(*free, new_seconds), second.predict(*free, new_seconds + 1.7e9)
        for value, reference in zip(moved, expected, strict=True):
            torch.testing.assert_close(value, reference, rtol=0.0, atol=1e-12)

    def test_initial_values_are_a_gp_regression(self, times: np.ndarray, rng: np.random.Generator) -> None:
        prior = GPPrior(times, ARDMatern32Kernel)
        targets = t(rng.standard_normal((N, Q)))
        free_mean, free_variance = prior.initial_free_mean(targets), prior.initial_free_variance(0.5)
        k = prior._train_covariance().detach()
        gain = k @ torch.linalg.inv(k + torch.eye(N, dtype=torch.float64) / free_variance)
        mean, variance, _ = prior.posterior(free_mean, torch.full((N, Q), free_variance, dtype=torch.float64))
        torch.testing.assert_close(mean, gain @ targets)
        torch.testing.assert_close(variance[:, 0], torch.diagonal(k - gain @ k))
        # The quadratic term of the first KL divergence has a limit, also for targets that are not smooth.
        smooth = GPPrior(times, initial={"ard_weights": 0.1})
        free_mean = smooth.initial_free_mean(targets)
        quadratic = (free_mean * smooth.posterior(free_mean, torch.ones_like(free_mean)).mean).sum()
        assert float(quadratic.detach()) <= 0.25 * free_variance * float((targets**2).sum())

    def test_hyperparameters(self, times: np.ndarray) -> None:
        prior = GPPrior(times)
        assert [name for name, _ in prior.named_parameters()] == ["kernel_raw.ard_weights"]
        # The default length scale is one tenth of the range of the inputs.
        torch.testing.assert_close(prior.kernel.ard_weights, torch.full((1, 1), (10.0 / 3.0) ** 2, dtype=torch.float64))
        torch.testing.assert_close(
            prior.kernel.hyperparameters["signal_variance"], torch.ones(1, 1, dtype=torch.float64)
        )
        periodic = GPPrior(times, ARDPeriodicKernel, initial={"period": 1.5, "signal_variance": 2.0}, fixed=("period",))
        assert sorted(name for name, _ in periodic.named_parameters()) == [
            "kernel_raw.ard_weights",
            "kernel_raw.signal_variance",
        ]
        torch.testing.assert_close(
            periodic.kernel.hyperparameters["period"], torch.full((1, 1), 1.5, dtype=torch.float64)
        )
        torch.testing.assert_close(
            periodic.kernel.hyperparameters["signal_variance"], torch.full((1, 1), 2.0, dtype=torch.float64)
        )

    def test_initial_values_of_a_periodic_kernel(self) -> None:
        frames = np.arange(41)
        kernel = SumKernel.of(ARDPeriodicKernel, ARDRBFKernel)
        values = GPPrior(frames, kernel).kernel.hyperparameters
        expected = {"k0_period": 20.0, "k0_ard_weights": 1.0, "k1_ard_weights": 1.0 / 16.0}
        for name, value in expected.items():
            torch.testing.assert_close(values[name], torch.full((1, 1), value, dtype=torch.float64))
        # With a period of 1, the covariance of integer inputs is one for all pairs of points.
        assert int(torch.linalg.matrix_rank(GPPrior(frames, ARDPeriodicKernel)._train_covariance().detach())) > 5

    def test_initial_ard_weight_of_a_linear_kernel(self) -> None:
        """The prior variance of a linear kernel is the ARD weight times ``t²``. The default keeps it at 1 or less."""
        frames = np.arange(60.0)
        values = GPPrior(frames, SumKernel.of(ARDRBFKernel, ARDLinearKernel)).kernel.hyperparameters
        expected = {"k0_ard_weights": (10.0 / 59.0) ** 2, "k1_ard_weights": 1.0 / 59.0**2}
        for name, value in expected.items():
            torch.testing.assert_close(values[name], torch.full((1, 1), value, dtype=torch.float64))
        variance = torch.diagonal(GPPrior(frames - 20.0, ARDLinearKernel)._train_covariance().detach())
        torch.testing.assert_close(variance.max(), torch.ones((), dtype=torch.float64), rtol=1e-6, atol=0.0)
        # An input dimension that is zero for all points has the default 1.
        inputs = np.stack([frames, np.zeros(60)], axis=1)
        weights = GPPrior(inputs, ARDLinearKernel).kernel.ard_weights
        torch.testing.assert_close(weights, t(np.array([[1.0 / 59.0**2, 1.0]])))

    def test_type_other_than_float64_gives_a_warning(self, times: np.ndarray) -> None:
        """The jitter is less than the resolution of float32, so the Cholesky factorisations can fail."""
        with pytest.warns(UserWarning, match="needs float64"):
            prior = GPPrior(times, dtype=torch.float32)
        assert prior.inputs.dtype == torch.float32

    def test_hyperparameters_of_a_combination(self, times: np.ndarray) -> None:
        kernel = SumKernel.of(ARDPeriodicKernel, ARDRBFKernel)
        names = {f"k0_{name}" for name in ("ard_weights", "signal_variance", "period")}
        names |= {f"k1_{name}" for name in ("ard_weights", "signal_variance")}
        # The default learns all hyperparameters of a combination.
        assert set(GPPrior(times, kernel).kernel_raw) == names
        # With fixed signal variances, the prior variance is their sum.
        variances = {"k0_signal_variance": 0.75, "k1_signal_variance": 0.25}
        prior = GPPrior(times, kernel, initial=variances, fixed=variances)
        assert set(prior.kernel_raw) == names - set(variances)
        torch.testing.assert_close(torch.diagonal(prior._train_covariance()), torch.ones(N, dtype=torch.float64))

    def test_inputs_with_more_dimensions_and_constant_inputs(self, rng: np.random.Generator) -> None:
        inputs = np.stack([np.linspace(0.0, 2.0, N), np.ones(N)], axis=1)
        prior = GPPrior(inputs)
        # A constant input dimension has no range. Its default length scale is one tenth of one.
        torch.testing.assert_close(prior.kernel.ard_weights, t(np.array([[25.0, 100.0]])))
        free_mean = t(rng.standard_normal((N, Q)))
        assert prior.posterior(free_mean, torch.ones_like(free_mean)).mean.shape == (N, Q)

    def test_invalid_arguments_raise(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        with pytest.raises(ValueError, match="shape"):
            GPPrior(np.zeros((N, 1, 1)))
        with pytest.raises(ValueError, match="sequence ids"):
            GPPrior(times, sequence_ids=np.zeros(N + 1))
        with pytest.raises(ValueError, match="no hyperparameters"):
            GPPrior(times, initial={"period": 1.0})
        with pytest.raises(ValueError, match=r"no hyperparameters with the names \['period'\]"):
            GPPrior(times, fixed=("signal_variance", "period"))
        with pytest.raises(ValueError, match="positive"):
            GPPrior(times, initial={"ard_weights": -1.0})
        prior = GPPrior(times)
        with pytest.raises(ValueError, match="12 inputs"):
            prior.check_num_points(N + 1)
        with pytest.raises(ValueError, match="Give the test inputs"):
            prior.joint(*free, free[0][:N_TEST], free[1][:N_TEST])
        with pytest.raises(ValueError, match="1 dimensions"):
            prior.predict(*free, np.zeros((N_TEST, 2)))
        with pytest.raises(ValueError, match="one sequence"):
            prior.predict(*free, test_times, np.zeros(N_TEST))
        sequences = GPPrior(times, sequence_ids=np.repeat([0, 1], N // 2))
        with pytest.raises(ValueError, match="more than one sequence"):
            sequences.predict(*free, test_times)


class TestGPPriorWithAMeanFunction:
    """A mean function with Gaussian weights adds ``H diag(v) Hᵀ`` to the covariance of the time prior."""

    @pytest.fixture
    def prior(self, times: np.ndarray) -> GPPrior:
        initial = {"mean_offset_variance": 0.7, "mean_slope_variance": 2.5}
        return GPPrior(times, ARDMatern32Kernel, mean_function=LinearMean, initial=initial)

    @staticmethod
    def dense_covariance(prior: GPPrior, times: np.ndarray, others: np.ndarray) -> torch.Tensor:
        """The covariance of the kernel plus a line, with explicit loops. The training times are from 0 to 3."""
        k = prior.kernel.covariance_matrix(t(times[:, None]), t(others[:, None]))[0].detach().numpy()
        line = np.zeros_like(k)
        for i, a in enumerate(times):
            for j, b in enumerate(others):
                line[i, j] = 0.7 + 2.5 * ((a - 1.5) / 1.5) * ((b - 1.5) / 1.5)
        return t(k + line)

    def test_covariance_matches_the_dense_formula(
        self, prior: GPPrior, times: np.ndarray, test_times: np.ndarray
    ) -> None:
        torch.testing.assert_close(prior._train_covariance(), self.dense_covariance(prior, times, times))
        cross = prior._covariance(t(test_times[:, None]), None, prior.inputs)
        torch.testing.assert_close(cross, self.dense_covariance(prior, test_times, times))

    def test_marginals_joint_and_prediction_match_dense_formulas(
        self,
        prior: GPPrior,
        times: np.ndarray,
        test_times: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        rng: np.random.Generator,
    ) -> None:
        k = self.dense_covariance(prior, times, times)
        assert_posteriors_close(prior.posterior(*free), dense_posterior(k, *free))
        test_free = t(rng.standard_normal((N_TEST, Q))), t(np.exp(0.5 * rng.standard_normal((N_TEST, Q))))
        all_times = np.concatenate([times, test_times])
        k_all = self.dense_covariance(prior, all_times, all_times)
        mean, variance, kl = dense_posterior(k_all, *(torch.cat(pair) for pair in zip(free, test_free, strict=True)))
        joint = prior.joint(*free, *test_free, test_times)
        torch.testing.assert_close(torch.cat([joint.train_mean, joint.test_mean]), mean, rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(
            torch.cat([joint.train_variance, joint.test_variance]), variance, rtol=1e-7, atol=1e-8
        )
        torch.testing.assert_close(joint.kl, kl, rtol=1e-7, atol=1e-8)
        mean, variance = prior.predict(*free, test_times)
        cross, test = self.dense_covariance(prior, test_times, times), k_all[N:, N:]
        torch.testing.assert_close(mean, cross @ free[0])
        for q in range(Q):
            noisy = k + torch.diag(1.0 / free[1][:, q])
            expected = torch.diagonal(test - cross @ torch.linalg.solve(noisy, cross.T))
            torch.testing.assert_close(variance[:, q], expected, rtol=1e-8, atol=1e-10)

    def test_a_linear_kernel_on_centred_inputs_is_the_same_prior(
        self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """Without an offset, the line is a linear kernel on inputs that are centred and scaled."""
        centred = (times - 1.5) / 1.5
        line = GPPrior(
            centred, mean_function=LinearMean, initial={"mean_offset_variance": 1e-12, "mean_slope_variance": 0.8}
        )
        kernel = GPPrior(
            centred,
            SumKernel.of(ARDRBFKernel, ARDLinearKernel),
            initial={"k0_ard_weights": 25.0, "k1_ard_weights": 0.8},
        )
        torch.testing.assert_close(line.posterior(*free).kl, kernel.posterior(*free).kl, rtol=1e-9, atol=1e-9)
        for actual, expected in zip(line.predict(*free, [1.5]), kernel.predict(*free, [1.5]), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)

    def test_the_unit_and_the_origin_of_the_times_do_not_matter(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        first = GPPrior(times, mean_function=LinearMean)
        second = GPPrior(100.0 + 7.0 * times, mean_function=LinearMean)
        torch.testing.assert_close(first.posterior(*free).kl, second.posterior(*free).kl)
        for a, b in zip(first.predict(*free, test_times), second.predict(*free, 100.0 + 7.0 * test_times), strict=True):
            torch.testing.assert_close(a, b)

    def test_each_sequence_has_its_own_line(
        self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor], rng: np.random.Generator
    ) -> None:
        ids = np.repeat([0, 1], N // 2)
        prior = GPPrior(times, sequence_ids=ids, mean_function=LinearMean)
        assert torch.count_nonzero(prior._train_covariance()[: N // 2, N // 2 :]) == 0
        # Data of the second sequence does not change the forecast of the first sequence.
        changed = free[0].clone()
        changed[N // 2 :] += t(rng.standard_normal((N // 2, Q)))
        forecast, same = (prior.predict(mean, free[1], [4.0], [0])[0] for mean in (free[0], changed))
        torch.testing.assert_close(forecast, same)
        # A new sequence has the prior variance: the kernel, the offset, and the slope at the scaled time 5 / 3.
        mean, variance = prior.predict(*free, [4.0], [5])
        torch.testing.assert_close(mean, torch.zeros((1, Q), dtype=torch.float64))
        torch.testing.assert_close(variance, torch.full((1, Q), 1.0 + 1.0 + (5.0 / 3.0) ** 2, dtype=torch.float64))

    def test_forecast_continues_a_trend(self, times: np.ndarray) -> None:
        """Far from the data, a zero mean goes back to zero. A linear mean with a wide prior continues the line.

        With a wide prior, the weights are the generalised least squares fit (Rasmussen and Williams 2006, eq. 2.42).
        For points on a line, that fit is the line.
        """
        targets = t(np.stack([0.5 + 0.8 * times, -1.0 * times], axis=1))
        precision = torch.full((N, Q), 1e4, dtype=torch.float64)
        wide = {"mean_offset_variance": 1e6, "mean_slope_variance": 1e6}
        forecasts = []
        for prior in (GPPrior(times), GPPrior(times, mean_function=LinearMean, initial=wide)):
            noisy = prior._train_covariance() + 1e-4 * torch.eye(N, dtype=torch.float64)
            forecasts.append(prior.predict(torch.linalg.solve(noisy, targets), precision, [6.0])[0])
        torch.testing.assert_close(forecasts[0], torch.zeros((1, Q), dtype=torch.float64), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(forecasts[1], t(np.array([[5.3, -6.0]])), rtol=1e-4, atol=0.0)

    def test_trend_and_season_match_the_dense_gp(self, rng: np.random.Generator) -> None:
        """A trend, a season, and a smooth remainder: the forecast is the exact GP regression on the sum."""
        months, future = np.arange(36.0), np.arange(36.0, 48.0)
        prior = GPPrior(
            months,
            SumKernel.of(ARDRBFKernel, ARDPeriodicKernel),
            mean_function=LinearMean,
            initial={"k1_period": 12.0, "k0_signal_variance": 0.1},
        )

        def covariance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            gamma = np.array([(10.0 / 35.0) ** 2])
            smooth = oracles.kernel_matrix("rbf", a[:, None], b[:, None], gamma, 0.1)
            season = oracles.kernel_matrix("periodic", a[:, None], b[:, None], np.ones(1), 1.0, 12.0)
            h, h1 = (oracles.linear_basis((v[:, None] - 17.5) / 17.5) for v in (a, b))
            return smooth + season + h @ h1.T

        def signal(month: np.ndarray) -> np.ndarray:
            return np.stack([0.05 * month + np.sin(np.pi * month / 6.0), -0.04 * month], axis=1)

        targets, noise = signal(months) + 0.05 * rng.standard_normal((36, 2)), 0.05**2
        noisy = covariance(months, months) + noise * np.eye(36)
        free_mean = np.linalg.solve(noisy, targets)
        mean, variance = prior.predict(t(free_mean), torch.full((36, 2), 1.0 / noise, dtype=torch.float64), future)
        cross = covariance(future, months)
        expected = np.diag(covariance(future, future) - cross @ np.linalg.solve(noisy, cross.T))
        np.testing.assert_allclose(mean.detach().numpy(), cross @ free_mean, rtol=1e-7)
        np.testing.assert_allclose(variance[:, 0].detach().numpy(), expected, rtol=1e-7)
        assert float(np.sqrt(np.mean((mean.detach().numpy() - signal(future)) ** 2))) < 0.2

    def test_hyperparameters(self, times: np.ndarray) -> None:
        prior = GPPrior(times, mean_function=LinearMean)
        assert [name for name, _ in prior.named_parameters()] == [
            "kernel_raw.ard_weights",
            "mean_raw.offset_variance",
            "mean_raw.slope_variance",
        ]
        assert prior.mean_function is not None
        torch.testing.assert_close(prior.mean_function.weight_variances, torch.ones(1, 2, dtype=torch.float64))
        fixed = GPPrior(
            times, mean_function=LinearMean, initial={"mean_slope_variance": 3.0}, fixed=("mean_slope_variance",)
        )
        assert sorted(name for name, _ in fixed.named_parameters()) == [
            "kernel_raw.ard_weights",
            "kernel_raw.signal_variance",
            "mean_raw.offset_variance",
        ]
        assert isinstance(fixed.mean_function, LinearMean)
        torch.testing.assert_close(fixed.mean_function.slope_variance, torch.full((1, 1), 3.0, dtype=torch.float64))
        assert GPPrior(times).mean_function is None
        with pytest.raises(ValueError, match="mean_slope_variance"):
            GPPrior(times, mean_function=ConstantMean, initial={"mean_slope_variance": 1.0})

    def test_an_input_dimension_with_one_value_is_not_scaled(self, times: np.ndarray) -> None:
        prior = GPPrior(np.stack([times, np.full(N, 4.0)], axis=1), mean_function=LinearMean)
        scaled = prior.scaled_inputs(prior.inputs)
        torch.testing.assert_close(scaled[:, 1], torch.zeros(N, dtype=torch.float64))
        torch.testing.assert_close(scaled[[0, -1], 0], t(np.array([-1.0, 1.0])))

    def test_a_new_basis_needs_no_change_to_the_prior(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        prior = GPPrior(times, mean_function=QuadraticMean, initial={"mean_quadratic_variance": 0.3})
        mean, _ = prior.predict(*free, test_times)
        h, h1 = ((v - 1.5) / 1.5 for v in (test_times, times))
        k = prior.kernel.covariance_matrix(t(test_times[:, None]), prior.inputs)[0]
        torch.testing.assert_close(mean, (k + 1.0 + 0.3 * t(np.outer(h**2, h1**2))) @ free[0])

    def test_gradients_match_finite_differences(self, rng: np.random.Generator) -> None:
        terms = PriorTerms(GPPrior(np.linspace(0.0, 1.0, 5), ARDMatern32Kernel, mean_function=LinearMean))
        names = [name for name, _ in terms.named_parameters()]
        assert len(names) == 3
        inputs = (t(rng.standard_normal((5, Q))), t(rng.standard_normal((5, Q))), *terms.parameters())
        values = tuple(value.detach().clone().requires_grad_(True) for value in inputs)

        def evaluate(mean: torch.Tensor, raw: torch.Tensor, *parameters: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.func.functional_call(terms, dict(zip(names, parameters, strict=True)), (mean, raw))

        assert torch.autograd.gradcheck(evaluate, values)


class PriorTerms(nn.Module):
    """The KL divergence and the marginals of a GP prior as one function, for the gradient check."""

    def __init__(self, prior: GPPrior) -> None:
        super().__init__()
        self.prior = prior

    def forward(self, free_mean: torch.Tensor, free_raw: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.prior.posterior(free_mean, positive(free_raw))


def far_prior() -> GPPrior:
    """A GP prior with inputs that are far apart: its covariance matrix is the identity."""
    return GPPrior(100.0 * np.arange(N), initial={"ard_weights": 1.0})


def build(name: str, y: np.ndarray, prior: GPPrior | None) -> Model:
    if name == "bgplvm":
        return BayesianGPLVM(y, Q, M, latent_prior=prior, seed=0)
    if name == "mrd":
        return MRD([y[:, :2], y[:, 2:]], Q, M, latent_prior=prior, seed=0)
    return DPGPLVM(y, Q, M, 3, latent_prior=prior, seed=0)


MODELS = ["bgplvm", "mrd", "dp_gp_lvm"]


@pytest.mark.parametrize("name", MODELS)
def test_model_with_identity_covariance_equals_the_standard_model(
    name: str, y: np.ndarray, rng: np.random.Generator
) -> None:
    model = build(name, y, far_prior())
    randomise(model, rng)
    standard = build(name, y, None)
    state = {key: value for key, value in model.state_dict().items() if not key.startswith("latent_prior.")}
    standard.load_state_dict(state)
    variance = 1.0 / (1.0 + positive(model.x_covar_raw))
    copy_(standard.x_covar_raw, torch.log(torch.expm1(variance)))
    torch.testing.assert_close(model.latent_mean, standard.latent_mean)
    torch.testing.assert_close(model.latent_variance, standard.latent_variance)
    torch.testing.assert_close(model.objective(), standard.objective(), rtol=1e-11, atol=1e-9)


@pytest.mark.parametrize("name", MODELS)
def test_model_objective_uses_the_gp_kl(name: str, y: np.ndarray, times: np.ndarray, rng: np.random.Generator) -> None:
    prior = GPPrior(times, ARDMatern32Kernel)
    model = build(name, y, prior)
    randomise(model, rng)
    mean, variance, kl = dense_posterior(prior._train_covariance(), model.x_mean, positive(model.x_covar_raw))
    torch.testing.assert_close(model.latent_mean, mean, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(model.latent_variance, variance, rtol=1e-7, atol=1e-9)
    torch.testing.assert_close(model.kl_divergence(), kl, rtol=1e-7, atol=1e-8)
    standard = build(name, y, None)
    state = {key: value for key, value in model.state_dict().items() if not key.startswith("latent_prior.")}
    standard.load_state_dict(state)
    copy_(standard.x_mean, mean)
    copy_(standard.x_covar_raw, torch.log(torch.expm1(variance)))
    # The free energy uses only the marginals. Only the KL term is different.
    expected = standard.objective() - standard.kl_divergence() + kl
    torch.testing.assert_close(model.objective(), expected, rtol=1e-9, atol=1e-7)


def test_initial_latent_means_follow_the_pca_values(y: np.ndarray, times: np.ndarray) -> None:
    model = BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times), seed=0)
    for q in range(Q):
        assert np.corrcoef(model.latent_mean.detach()[:, q], model.x_init[:, q])[0, 1] > 0.95
    torch.testing.assert_close(positive(model.x_covar_raw), torch.ones(N, Q, dtype=torch.float64))
    assert [name for name, _ in model.named_parameters() if name.startswith("latent_prior")] == [
        "latent_prior.kernel_raw.ard_weights"
    ]


def test_prior_must_have_one_input_for_each_training_point(y: np.ndarray, times: np.ndarray) -> None:
    with pytest.raises(ValueError, match="training points"):
        BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times[:-1]))


def test_gradients_of_a_model_with_a_gp_prior_match_finite_differences(y: np.ndarray, times: np.ndarray) -> None:
    model = DPGPLVM(y[:6, :4], 2, 3, 2, latent_prior=GPPrior(times[:6], ARDMatern32Kernel), seed=0)
    names = [name for name, _ in model.named_parameters()]
    values = tuple(p.detach().clone().requires_grad_(True) for p in model.parameters())

    def objective(*params: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(model, dict(zip(names, params, strict=True)), ())

    assert torch.autograd.gradcheck(objective, values)


def test_training_with_a_gp_prior_decreases_the_objective(y: np.ndarray, times: np.ndarray) -> None:
    model = BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times), seed=0)
    history = fit(model, 30, 0.05)
    assert history[-1] < history[0]
    assert np.all(np.isfinite(history))


def dense_joint(model: Model, prior: GPPrior, latents: TestLatents, test_times: np.ndarray) -> tuple[np.ndarray, ...]:
    """The marginals of the training and the test points and the KL divergence, with explicit inverses."""
    all_times = torch.cat([prior.inputs, t(test_times[:, None])])
    k = prior.kernel.covariance_matrix(all_times)[0]
    free_mean = torch.cat([model.x_mean, latents.mean])
    free_variance = torch.cat([positive(model.x_covar_raw), latents.variance])
    mean, variance, kl = dense_posterior(k, free_mean, free_variance)
    return tuple(a.detach().numpy() for a in (mean[:N], variance[:N], mean[N:], variance[N:], kl))


def gp_augmented_bound(
    model: Model,
    y_train: np.ndarray,
    y_test: np.ndarray,
    marginals: tuple[np.ndarray, ...],
) -> float:
    """The lower bound of the augmented data for a GP prior: the oracle bound with the dense KL divergence."""
    train_mean, train_variance, test_mean, test_variance, kl = marginals
    bound = oracles.augmented_bound(
        y_train, train_mean, train_variance, y_test, test_mean, test_variance, kernel_columns(model)
    )
    standard_kl = oracles.kl_standard_normal(train_mean, train_variance) + oracles.kl_standard_normal(
        test_mean, test_variance
    )
    return float(bound + standard_kl - kl)


@pytest.fixture
def trained(y: np.ndarray, times: np.ndarray, rng: np.random.Generator) -> Callable[[str], tuple[Model, GPPrior]]:
    def make(name: str) -> tuple[Model, GPPrior]:
        prior = GPPrior(times, ARDMatern32Kernel)
        model = build(name, y, prior)
        randomise(model, rng, scale=0.1)
        return model, prior

    return make


@pytest.fixture
def test_latents(rng: np.random.Generator) -> TestLatents:
    latents = TestLatents(t(0.3 * rng.standard_normal((N_TEST, Q))))
    copy_(latents.variance_raw, t(rng.standard_normal((N_TEST, Q))))
    return latents


@pytest.mark.parametrize("name", MODELS)
def test_new_data_bound_with_a_gp_prior_matches_the_oracle(
    name: str,
    y: np.ndarray,
    test_times: np.ndarray,
    trained: Callable[[str], tuple[Model, GPPrior]],
    test_latents: TestLatents,
    rng: np.random.Generator,
) -> None:
    model, prior = trained(name)
    y_test = rng.standard_normal((N_TEST, D))
    data = [y_test[:, :2], y_test[:, 2:]] if name == "mrd" else y_test
    bound = model.new_data_bound(data, test_latents.mean, test_latents.variance, test_inputs=test_times)  # ty: ignore[invalid-argument-type]
    marginals = dense_joint(model, prior, test_latents, test_times)
    expected = gp_augmented_bound(model, y, y_test, marginals)
    np.testing.assert_allclose(float(bound.lower_bound.detach()), expected, rtol=1e-7)
    training = model.free_energy() if isinstance(model, DPGPLVM) else model.elbo() + model.kl_divergence()
    training_bound = float((training - model.kl_divergence()).detach())
    np.testing.assert_allclose(
        float(bound.test_log_likelihood.detach()), expected - training_bound, rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("name", MODELS)
def test_missing_data_bound_with_a_gp_prior_matches_the_oracle(
    name: str,
    y: np.ndarray,
    test_times: np.ndarray,
    trained: Callable[[str], tuple[Model, GPPrior]],
    test_latents: TestLatents,
    rng: np.random.Generator,
) -> None:
    model, prior = trained(name)
    num_observed = 2
    y_observed = rng.standard_normal((N_TEST, num_observed))
    data = [y_observed] if name == "mrd" else y_observed
    bound = model.missing_data_bound(data, test_latents.mean, test_latents.variance, test_inputs=test_times)  # ty: ignore[invalid-argument-type]
    marginals = dense_joint(model, prior, test_latents, test_times)
    expected = gp_augmented_bound(model, y, y_observed, marginals)
    np.testing.assert_allclose(float(bound.lower_bound.detach()), expected, rtol=1e-7)
    # The prediction uses the marginals of q(X, X*), not the free parameters.
    train_mean, train_variance, test_mean, test_variance, _ = marginals
    columns = kernel_columns(model)
    if isinstance(bound, ViewsMissingDataBound):
        mean, covariance = bound.means[0], bound.covariances[0]
    else:
        mean, covariance = bound.mean, bound.covariance
    for d in range(num_observed, D):
        expected_mean, expected_variance = oracles.predictive_moments(
            y[:, d : d + 1], train_mean, train_variance, *columns[d], test_mean, test_variance
        )
        np.testing.assert_allclose(
            mean[:, d - num_observed].detach().numpy(), expected_mean[:, 0], rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            torch.diagonal(covariance[d - num_observed]).detach().numpy(),
            expected_variance[:, 0],
            rtol=1e-6,
            atol=1e-8,
        )


@pytest.mark.parametrize("name", MODELS)
def test_predict_from_inputs_matches_the_oracle(
    name: str,
    y: np.ndarray,
    test_times: np.ndarray,
    trained: Callable[[str], tuple[Model, GPPrior]],
) -> None:
    model, prior = trained(name)
    prediction = model.predict_from_inputs(test_times)
    latent_mean, latent_variance = prior.predict(model.x_mean, positive(model.x_covar_raw), test_times)
    torch.testing.assert_close(prediction.latent_mean, latent_mean.detach())
    torch.testing.assert_close(prediction.latent_variance, latent_variance.detach())
    if isinstance(prediction, ViewsInputPrediction):
        mean, variance = torch.hstack(prediction.means), torch.hstack(prediction.variances)
    else:
        mean, variance = prediction.mean, prediction.variance
    assert mean.shape == variance.shape == (N_TEST, D)
    train_mean, train_variance = model.latent_mean.detach().numpy(), model.latent_variance.detach().numpy()
    columns = kernel_columns(model)
    for d in range(D):
        expected_mean, expected_variance = oracles.predictive_moments(
            y[:, d : d + 1],
            train_mean,
            train_variance,
            *columns[d],
            latent_mean.detach().numpy(),
            latent_variance.detach().numpy(),
        )
        np.testing.assert_allclose(mean[:, d].numpy(), expected_mean[:, 0], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(variance[:, d].numpy(), expected_variance[:, 0], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("name", MODELS)
def test_prediction_with_a_gp_prior_fits_the_test_latents(
    name: str,
    y: np.ndarray,
    times: np.ndarray,
    trained: Callable[[str], tuple[Model, GPPrior]],
) -> None:
    model, _ = trained(name)
    # The test points are training points with new time stamps between the training times.
    test_times = times[:N_TEST] + 0.1
    y_test = y[:N_TEST]
    observed = [y_test[:, :2]] if name == "mrd" else y_test[:, :2]
    full = [y_test[:, :2], y_test[:, 2:]] if name == "mrd" else y_test
    before = {key: value.clone() for key, value in model.state_dict().items()}
    missing = model.predict_missing_data(observed, iterations=20, test_inputs=test_times)  # ty: ignore[invalid-argument-type]
    assert missing.history[-1] > missing.history[0]
    assert missing.latent_mean.shape == missing.latent_variance.shape == (N_TEST, Q)
    assert not missing.latent_mean.requires_grad
    new = model.predict_new_latent_variables(full, iterations=20, test_inputs=test_times)  # ty: ignore[invalid-argument-type]
    assert new.history[-1] > new.history[0]
    assert torch.isfinite(new.bound.test_log_likelihood)
    assert (new.latent_variance > 0.0).all()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


@pytest.mark.parametrize("name", MODELS)
def test_joint_latents_take_the_free_parameters_of_all_points(
    name: str,
    times: np.ndarray,
    test_times: np.ndarray,
    trained: Callable[[str], tuple[Model, GPPrior]],
    test_latents: TestLatents,
    rng: np.random.Generator,
) -> None:
    model, prior = trained(name)
    # With a copy of the free parameters of the model, the result does not change.
    free_mean = torch.cat([model.x_mean, test_latents.mean]).detach()
    free_variance = torch.cat([positive(model.x_covar_raw), test_latents.variance]).detach()
    expected = model._joint_latents(test_latents.mean, test_latents.variance, test_times)
    actual = model._joint_latents(free_mean, free_variance, test_times)
    for field in ("train_mean", "train_variance", "test_mean", "test_variance", "kl"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
    # With other free parameters, q(X, X*) is q(X) of a prior that has all inputs.
    free_mean = t(rng.standard_normal((N + N_TEST, Q)))
    free_variance = t(np.exp(rng.standard_normal((N + N_TEST, Q))))
    every = GPPrior(np.concatenate([times, test_times]), ARDMatern32Kernel)
    every.load_state_dict(prior.state_dict() | {"inputs": every.inputs})
    joint = model._joint_latents(free_mean, free_variance, test_times)
    posterior = every.posterior(free_mean, free_variance)
    torch.testing.assert_close(torch.cat([joint.train_mean, joint.test_mean]), posterior.mean)
    torch.testing.assert_close(torch.cat([joint.train_variance, joint.test_variance]), posterior.variance)
    torch.testing.assert_close(joint.kl, posterior.kl)


@pytest.mark.parametrize("name", [*MODELS, "svi_bgplvm", "svi_dp_gp_lvm"])
def test_prediction_with_a_gp_prior_fits_the_training_points_too(name: str, y: np.ndarray, times: np.ndarray) -> None:
    """The fit changes the free parameters of all points (Damianou et al. 2016, appendix D.1), but not the model."""
    prior = GPPrior(times, ARDMatern32Kernel)
    model: Model | SVIBayesianGPLVM | SVIDPGPLVM
    if name == "svi_bgplvm":
        model = SVIBayesianGPLVM(y, Q, M, latent_prior=prior, seed=0)
    elif name == "svi_dp_gp_lvm":
        model = SVIDPGPLVM(y, Q, M, 3, latent_prior=prior, seed=0)
    else:
        model = build(name, y, prior)
    fit(model, 60, 0.05)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    latents = model._initial_test_latents(torch.zeros(N_TEST, Q, dtype=torch.float64))
    assert latents.free_mean.shape == latents.free_variance.shape == (N + N_TEST, Q)
    torch.testing.assert_close(latents.free_mean[:N], model.x_mean)
    torch.testing.assert_close(latents.free_variance[:N], positive(model.x_covar_raw))
    torch.testing.assert_close(latents.free_variance[N:], torch.ones(N_TEST, Q, dtype=torch.float64))

    test_times = times[:N_TEST] + 0.1
    y_test = y[:N_TEST, :2]
    observed = [y_test] if name == "mrd" else y_test
    joint = model.predict_missing_data(observed, iterations=200, test_inputs=test_times)  # ty: ignore[invalid-argument-type]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])
    if not isinstance(model, BayesianGPLVM | DPGPLVM):
        assert joint.history[-1] > joint.history[0]
        return
    # A fit of the test points only gives a lower bound that is not better.
    only_test = TestLatents(torch.zeros(N_TEST, Q, dtype=torch.float64))
    with frozen(model.parameters()):
        optimise_test_latents(
            lambda m, v: model.missing_data_bound(y_test, m, v, test_inputs=test_times).lower_bound,
            only_test,
            iterations=200,
            learning_rate=0.05,
        )
    with torch.no_grad():
        bound = model.missing_data_bound(y_test, only_test.mean, only_test.variance, test_inputs=test_times)
    assert float(joint.bound.lower_bound) > float(bound.lower_bound)


def test_initial_test_latents_of_the_standard_prior_have_no_training_points(y: np.ndarray) -> None:
    model = BayesianGPLVM(y, Q, M, seed=0)
    latents = model._initial_test_latents(torch.zeros(N_TEST, Q, dtype=torch.float64))
    assert len(list(latents.parameters())) == 2
    assert latents.free_mean.shape == latents.free_variance.shape == (N_TEST, Q)


@pytest.mark.parametrize("family", [BayesianGPLVM, MRD, DPGPLVM, SVIBayesianGPLVM, SVIMRD, SVIDPGPLVM])
def test_predict_from_inputs_uses_the_sequence_of_each_point(
    family: Callable[..., Any], y: np.ndarray, times: np.ndarray, test_times: np.ndarray, rng: np.random.Generator
) -> None:
    prior = GPPrior(times, ARDMatern32Kernel, sequence_ids=np.arange(N) % 2)
    data = [y[:, :2], y[:, 2:]] if family in (MRD, SVIMRD) else y
    options = {"truncation_level": 3} if family in (DPGPLVM, SVIDPGPLVM) else {}
    model = family(data, Q, M, latent_prior=prior, seed=0, **options)
    randomise(model, rng)
    first, second = (
        model.predict_from_inputs(test_times, test_sequence_ids=np.full(N_TEST, index)) for index in (0, 1)
    )
    free = (model.x_mean, positive(model.x_covar_raw))
    for index, prediction in enumerate((first, second)):
        mean, variance = prior.predict(*free, test_times, np.full(N_TEST, index))
        torch.testing.assert_close(prediction.latent_mean, mean)
        torch.testing.assert_close(prediction.latent_variance, variance)
    assert not torch.allclose(first.latent_mean, second.latent_mean)
    with pytest.raises(ValueError, match="sequence"):
        model.predict_from_inputs(test_times)


def test_prediction_inputs_must_fit_the_prior(y: np.ndarray, times: np.ndarray, test_times: np.ndarray) -> None:
    standard = BayesianGPLVM(y, Q, M, seed=0)
    with pytest.raises(ValueError, match="no inputs"):
        standard.predict_missing_data(y[:N_TEST, :2], iterations=2, test_inputs=test_times)
    with pytest.raises(ValueError, match="Use a GPPrior"):
        standard.predict_from_inputs(test_times)
    model = BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times), seed=0)
    with pytest.raises(ValueError, match="Give the test inputs"):
        model.predict_missing_data(y[:N_TEST, :2], iterations=2)


def test_initial_test_means_with_a_gp_prior_are_zero(y: np.ndarray, times: np.ndarray, test_times: np.ndarray) -> None:
    model = BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times), seed=0)
    y_test = torch.as_tensor(y[:N_TEST])
    for use_pca in (False, True):
        for test_inputs in (None, test_times):
            initial = model._initial_test_free_mean(model.y_train, y_test, test_inputs, use_pca=use_pca)
            torch.testing.assert_close(initial, torch.zeros(N_TEST, Q, dtype=torch.float64))


@pytest.mark.parametrize("name", [*MODELS, "svi_bgplvm", "svi_mrd"])
def test_test_points_of_a_new_sequence_do_not_start_at_the_prior_mean(
    name: str, y: np.ndarray, times: np.ndarray, test_times: np.ndarray
) -> None:
    """Without optimiser steps, the result is the start: zero free means give latent means of exactly zero."""
    prior = GPPrior(times, sequence_ids=np.repeat([0, 1], N // 2))
    views = [y[:, :2], y[:, 2:]]
    if name == "svi_bgplvm":
        model = SVIBayesianGPLVM(y, Q, M, latent_prior=prior, seed=0)
    elif name == "svi_mrd":
        model = SVIMRD(views, Q, M, latent_prior=prior, seed=0)
    else:
        model = build(name, y, prior)
    y_test = [view[:N_TEST] for view in views] if name.endswith("mrd") else y[:N_TEST]
    test_ids = np.array([0, 5, 5, 1])
    new = torch.as_tensor(test_ids == 5)
    start = model.predict_new_latent_variables(y_test, iterations=0, test_inputs=test_times, test_sequence_ids=test_ids)  # ty: ignore[invalid-argument-type]
    # The test rows are training rows, so the nearest training row of each one is the row itself.
    nearest = model.latent_mean.detach()[:N_TEST]
    assert (start.latent_mean[new] - nearest[new]).abs().max() < 0.6 * nearest[new].abs().max()
    assert start.latent_mean[new].abs().min() > 0.0
