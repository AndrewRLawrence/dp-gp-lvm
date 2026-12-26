"""Tests of the priors on the latent space: dense oracles, the standard prior as a special case, and predictions."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, override

import numpy as np
import oracles
import pytest
import torch
from helpers import QuadraticMean, copy_, gradcheck_module, kernel_columns, randomise, t
from synthetic import time_data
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
    ProductKernel,
    StandardNormalPrior,
    SumKernel,
    SVIBayesianGPLVM,
    fit,
    refine,
    used_latent_dims,
)
from dp_gp_lvm._numerics import JITTER, ArrayInput, positive
from dp_gp_lvm.distributions import kl_standard_normal
from dp_gp_lvm.kernels import KernelFamily
from dp_gp_lvm.latent_priors import JointLatents
from dp_gp_lvm.prediction import TestLatents, ViewsInputPrediction, ViewsMissingDataBound, frozen, optimise_test_latents
from dp_gp_lvm.svi._bound import whitened_kl

N, N_TEST, Q, D, M = 12, 4, 2, 5, 4

type Model = BayesianGPLVM | MRD | DPGPLVM


class TensorOnAGPU(torch.Tensor):
    """A tensor that numpy cannot read before the method ``cpu``."""

    def __array__(self, *_: object, **__: object) -> np.ndarray:
        raise TypeError

    @override
    def cpu(self, *_: Any, **__: Any) -> torch.Tensor:
        return self.as_subclass(torch.Tensor)


@pytest.fixture
def times() -> np.ndarray:
    return np.linspace(0.0, 3.0, N)


@pytest.fixture
def test_times() -> np.ndarray:
    return np.array([0.4, 1.3, 2.2, 3.4])


@pytest.fixture
def y(rng: np.random.Generator, times: np.ndarray) -> np.ndarray:
    return time_data(rng, times, D)


@pytest.fixture
def free(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random free means and free variances of the training points: pseudo-observations and their noise variances."""
    return t(rng.standard_normal((N, Q))), t(np.exp(0.5 * rng.standard_normal((N, Q))))


def dense_posterior(
    k: torch.Tensor, free_mean: torch.Tensor, free_variance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The marginal means, the marginal variances, and the KL divergence, with explicit inverses."""
    prior = MultivariateNormal(torch.zeros(k.shape[0], dtype=k.dtype), covariance_matrix=k)
    means, variances, kl = [], [], torch.zeros((), dtype=k.dtype)
    for q in range(free_mean.shape[1]):
        precision = 1.0 / (free_variance[:, q] + JITTER)
        covariance = torch.linalg.inv(torch.linalg.inv(k) + torch.diag(precision))
        covariance = 0.5 * (covariance + covariance.T)
        mean = covariance @ (precision * free_mean[:, q])
        kl = kl + kl_divergence(MultivariateNormal(mean, covariance_matrix=covariance), prior)
        means.append(mean)
        variances.append(torch.diagonal(covariance))
    return torch.stack(means, dim=1), torch.stack(variances, dim=1), kl


def assert_posteriors_close(actual: Sequence[torch.Tensor], expected: Sequence[torch.Tensor]) -> None:
    """Compare the marginal means and variances and the KL divergence. The dense formulas have the larger errors."""
    for value, reference, rtol, atol in zip(actual, expected, (1e-9, 1e-7, 1e-7), (1e-10, 1e-9, 1e-8), strict=True):
        torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)


def dense_covariance(prior: GPPrior, times: np.ndarray, others: np.ndarray) -> torch.Tensor:
    """The covariance of the kernel, plus a line if there is a mean function. The training times are from 0 to 3."""
    k = prior.kernel.covariance_matrix(t(times[:, None]), t(others[:, None]))[0].detach().numpy()
    line = np.zeros_like(k)
    if prior.mean_function is not None:
        for i, a in enumerate(times):
            for j, b in enumerate(others):
                line[i, j] = 0.7 + 2.5 * ((a - 1.5) / 1.5) * ((b - 1.5) / 1.5)
    return t(k + line)


class TestStandardNormalPrior:
    def test_free_parameters_are_the_marginals(self, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        prior = StandardNormalPrior()
        mean, variance = free
        prior.check_num_points(N)
        posterior = prior.posterior(mean, variance)
        assert posterior.mean is mean
        assert posterior.variance is variance
        torch.testing.assert_close(posterior.kl, kl_standard_normal(mean, variance))
        assert prior.initial_test_free_mean(mean, mean, variance) is mean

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
    @pytest.mark.parametrize(
        ("kernel", "mean_function"),
        [(ARDRBFKernel, None), (ARDMatern32Kernel, None), (ARDMatern32Kernel, LinearMean)],
    )
    def test_marginals_joint_and_prediction_match_dense_formulas(
        self,
        kernel: type[ARDRBFKernel],
        mean_function: type[LinearMean] | None,
        times: np.ndarray,
        test_times: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        rng: np.random.Generator,
    ) -> None:
        initial = {"mean_offset_variance": 0.7, "mean_slope_variance": 2.5} if mean_function else None
        prior = GPPrior(times, kernel, mean_function=mean_function, initial=initial)
        k = dense_covariance(prior, times, times)
        assert_posteriors_close(prior.posterior(*free), dense_posterior(k, *free))
        test_free = t(rng.standard_normal((N_TEST, Q))), t(np.exp(0.5 * rng.standard_normal((N_TEST, Q))))
        all_times = np.concatenate([times, test_times])
        k_all = dense_covariance(prior, all_times, all_times)
        mean, variance, kl = dense_posterior(k_all, *(torch.cat(pair) for pair in zip(free, test_free, strict=True)))
        joint = prior.joint(*free, *test_free, test_times)
        assert joint.coupled
        torch.testing.assert_close(torch.cat([joint.train_mean, joint.test_mean]), mean, rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(
            torch.cat([joint.train_variance, joint.test_variance]), variance, rtol=1e-7, atol=1e-8
        )
        torch.testing.assert_close(joint.kl, kl, rtol=1e-7, atol=1e-8)
        mean, variance = prior.predict(*free, test_times)
        cross, test = dense_covariance(prior, test_times, times), k_all[N:, N:]
        for q in range(Q):
            gain = torch.linalg.solve(k + torch.diag(free[1][:, q] + JITTER), cross.T).T
            torch.testing.assert_close(mean[:, q], gain @ free[0][:, q], rtol=1e-8, atol=1e-10)
            expected = torch.diagonal(test - gain @ cross.T)
            torch.testing.assert_close(variance[:, q], expected, rtol=1e-8, atol=1e-10)

    def test_identity_covariance_gives_the_standard_prior(self, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Inputs that are far apart are independent. The prior is then the standard normal prior."""
        prior = GPPrior(100.0 * np.arange(N), initial={"ard_weights": 1.0})
        torch.testing.assert_close(prior._train_covariance()[0], torch.eye(N, dtype=torch.float64))
        free_mean, noise = free[0], free[1] + JITTER
        posterior = prior.posterior(*free)
        torch.testing.assert_close(posterior.mean, free_mean / (1.0 + noise))
        torch.testing.assert_close(posterior.variance, noise / (1.0 + noise))
        torch.testing.assert_close(posterior.kl, kl_standard_normal(posterior.mean, posterior.variance))

    @pytest.mark.parametrize("batch", [1, 128])
    def test_sequences_are_independent(
        self,
        times: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        rng: np.random.Generator,
        monkeypatch: pytest.MonkeyPatch,
        batch: int,
    ) -> None:
        """Sequences with different lengths, in a mixed order, agree with the covariance matrix of all points."""
        monkeypatch.setattr("dp_gp_lvm.latent_priors.SEQUENCE_BATCH", batch)
        ids = rng.permutation(np.repeat([3, 7, 8, 9], [N - 5, 2, 2, 1]))
        prior = GPPrior(times, sequence_ids=ids, initial={"ard_weights": 2.0})
        k = prior._train_covariance()[0].detach()
        assert torch.count_nonzero(k[torch.as_tensor(ids[:, None] != ids)]) == 0
        posterior = [value.detach() for value in prior.posterior(*free)]
        assert_posteriors_close(posterior, dense_posterior(k, *free))

    @pytest.mark.parametrize("noise", [1e8, 1e16])
    def test_joint_without_test_information_is_the_prediction(
        self, noise: float, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """With very large noise variances for the test points, q(X, X*) is q(X) and the GP prediction."""
        prior = GPPrior(times)
        zeros = torch.zeros((N_TEST, Q), dtype=torch.float64)
        joint = prior.joint(*free, zeros, zeros + noise, test_times)
        mean, variance = prior.predict(*free, test_times)
        torch.testing.assert_close(joint.test_mean, mean, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(joint.test_variance, variance, rtol=1e-6, atol=1e-7)
        posterior = prior.posterior(*free)
        torch.testing.assert_close(joint.train_variance, posterior.variance, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(joint.kl, posterior.kl, rtol=1e-6, atol=1e-7)

    def test_joint_with_sequences(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """A test point is independent of the points of the other sequences."""
        ids, test_ids = np.repeat([0, 1], N // 2), np.array([0, 0, 1, 2])
        initial = {"ard_weights": 1.0}
        prior = GPPrior(times, sequence_ids=ids, initial=initial)
        mean, variance = prior.predict(*free, test_times, test_ids)
        # Sequence 2 has no training points, so the prediction is the prior.
        torch.testing.assert_close(mean[3], torch.zeros(Q, dtype=torch.float64))
        torch.testing.assert_close(variance[3], torch.ones(Q, dtype=torch.float64))
        new = torch.full_like(mean, 0.3), torch.full_like(mean, 0.5)
        joint = prior.joint(*free, *new, test_times, test_ids)
        for sequence in (0, 1):
            rows, points = ids == sequence, test_ids == sequence
            old_free = (value[torch.as_tensor(rows)] for value in free)
            new_free = (value[torch.as_tensor(points)] for value in new)
            alone = GPPrior(times[rows], initial=initial).joint(*old_free, *new_free, test_times[points])
            torch.testing.assert_close(joint.test_mean[torch.as_tensor(points)], alone.test_mean)
            torch.testing.assert_close(joint.test_variance[torch.as_tensor(points)], alone.test_variance)

    def test_sequence_ids_on_a_gpu(
        self, times: np.ndarray, test_times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        ids, test_ids = torch.arange(N) % 2, torch.arange(N_TEST) % 2
        expected = GPPrior(times, sequence_ids=ids).predict(*free, test_times, test_ids)
        prior = GPPrior(times, sequence_ids=ids.as_subclass(TensorOnAGPU))
        torch.testing.assert_close(prior.predict(*free, test_times, test_ids.as_subclass(TensorOnAGPU)), expected)

    def test_the_prior_has_its_own_inputs(self) -> None:
        times, ids = np.arange(5.0), np.array([0, 0, 1, 1, 1])
        prior = GPPrior(times, sequence_ids=ids)
        prior.load_state_dict(GPPrior(times + 100.0, sequence_ids=ids + 7).state_dict())
        np.testing.assert_array_equal(times, np.arange(5.0))
        np.testing.assert_array_equal(ids, [0, 0, 1, 1, 1])

    def test_initial_test_free_means_of_a_new_sequence(
        self,
        times: np.ndarray,
        test_times: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        rng: np.random.Generator,
    ) -> None:
        """A new sequence starts at the proposed means. A sequence of the training data starts at the GP prediction."""
        prior = GPPrior(times, sequence_ids=np.repeat([0, 1], N // 2))
        proposed = t(rng.standard_normal((N_TEST, Q)))
        test_ids = np.array([2, 0, 2, 3])
        new = torch.as_tensor(test_ids >= 2)
        initial = prior.initial_test_free_mean(proposed, *free, test_times, test_ids)
        assert torch.equal(initial[new], proposed[new])
        predicted = prior.predict(*free, test_times, test_ids)[0]
        torch.testing.assert_close(initial[~new], predicted[~new])
        # The first marginal means are the GP prediction, and a smooth version of the proposed means.
        joint = prior.joint(*free, initial, torch.ones_like(initial), test_times, test_ids)
        torch.testing.assert_close(joint.test_mean[~new], predicted[~new])
        assert (joint.test_mean[new] - proposed[new]).abs().max() < proposed[new].abs().max()
        one = GPPrior(times)
        torch.testing.assert_close(
            one.initial_test_free_mean(proposed, *free, test_times), one.predict(*free, test_times)[0]
        )

    def test_gradients_match_finite_differences(self, rng: np.random.Generator) -> None:
        prior = GPPrior(np.linspace(0.0, 1.0, 5), ARDMatern32Kernel, mean_function=LinearMean, fixed=())
        terms = PriorTerms(prior)
        assert len(list(terms.parameters())) == 4
        gradcheck_module(terms, t(rng.standard_normal((5, Q))), t(rng.standard_normal((5, Q))))

    def test_gaussian_likelihood_gives_exact_gp_regression(self, times: np.ndarray, rng: np.random.Generator) -> None:
        """With Gaussian observations of x(t) as the pseudo-observations, the bound is the exact evidence."""
        prior = GPPrior(times, ARDMatern32Kernel)
        k = prior._train_covariance()[0].detach()
        targets = t(rng.standard_normal((N, Q)))
        mean, variance, kl = prior.posterior(targets, torch.full((N, Q), 0.25 - JITTER, dtype=torch.float64))
        expected_log_likelihood = Normal(mean, 0.5).log_prob(targets).sum() - 0.5 * (4.0 * variance).sum()
        noisy = k + 0.25 * torch.eye(N, dtype=torch.float64)
        evidence = MultivariateNormal(torch.zeros(N, dtype=torch.float64), covariance_matrix=noisy)
        torch.testing.assert_close(expected_log_likelihood - kl, evidence.log_prob(targets.T).sum())

    def test_gradients_match_the_paper(self, y: np.ndarray, times: np.ndarray, rng: np.random.Generator) -> None:
        """The gradients match Damianou et al. (2016), appendix C.1, and the chain rule, for each latent dimension.

        The paper has the free parameters ``Λ = R⁻¹`` and ``μ̄ = (K + R)⁻¹ x̃``, and the gradients
        ``K (∂F/∂μ - μ̄)`` and ``-(S ∘ S) (∂F/∂s + λ / 2)``.
        """
        model = BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times, ARDMatern32Kernel), seed=0)
        randomise(model, rng)
        free_mean = model.x_mean.detach().clone().requires_grad_(True)
        free_variance = positive(model.x_covar_raw).detach().clone().requires_grad_(True)
        mean, variance, kl = model.latent_prior.posterior(free_mean, free_variance)
        (view,) = model._views()
        f_hat = view.total(view.statistics(mean, variance, model.y_train), D)
        mean_gradient, variance_gradient = torch.autograd.grad(f_hat, (mean, variance), retain_graph=True)
        actual = torch.autograd.grad(f_hat - kl, (free_mean, free_variance))
        k = model.latent_prior._train_covariance()[0].detach()  # ty: ignore[not-callable]
        for q in range(Q):
            noise = free_variance[:, q].detach() + JITTER
            inverse = torch.linalg.inv(k + torch.diag(noise))
            weights = inverse @ free_mean[:, q].detach()
            covariance = torch.linalg.inv(torch.linalg.inv(k) + torch.diag(1.0 / noise))
            weights_gradient = k @ (mean_gradient[:, q] - weights)
            precision_gradient = -(covariance**2) @ (variance_gradient[:, q] + 0.5 / noise)
            expected = inverse @ weights_gradient
            torch.testing.assert_close(actual[0][:, q], expected, rtol=1e-6, atol=1e-8)
            expected = -precision_gradient / noise**2 - weights * expected
            torch.testing.assert_close(actual[1][:, q], expected, rtol=1e-6, atol=1e-8)

    def test_a_free_variance_can_be_zero(self, times: np.ndarray, free: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Without noise, the means are the pseudo-observations. The jitter keeps the gradient finite."""
        prior = GPPrior(times)
        raw = torch.full((N, Q), -1000.0, dtype=torch.float64, requires_grad=True)
        mean, variance, kl = prior.posterior(free[0], positive(raw))
        torch.testing.assert_close(mean, free[0], rtol=0.0, atol=1e-5)
        torch.testing.assert_close(variance, torch.full_like(variance, JITTER), rtol=1e-5, atol=0.0)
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

    def test_initial_values_are_a_gp_regression(self, y: np.ndarray, times: np.ndarray) -> None:
        """The principal components of the data are the first pseudo-observations."""
        prior = GPPrior(times, ARDMatern32Kernel)
        model = BayesianGPLVM(y, Q, M, latent_prior=prior, seed=0)
        k = prior._train_covariance()[0].detach()
        noise = (model.initial_latent_variance + JITTER) * torch.eye(N, dtype=torch.float64)
        torch.testing.assert_close(model.latent_mean.detach(), k @ torch.linalg.solve(k + noise, t(model.x_init)))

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
        assert int(torch.linalg.matrix_rank(GPPrior(frames, ARDPeriodicKernel)._train_covariance()[0].detach())) > 5

    def test_initial_ard_weight_of_a_linear_kernel(self) -> None:
        """The prior variance of a linear kernel is the ARD weight times ``t²``. The default keeps it at 1 or less."""
        frames = np.arange(60.0)
        values = GPPrior(frames, SumKernel.of(ARDRBFKernel, ARDLinearKernel)).kernel.hyperparameters
        expected = {"k0_ard_weights": (10.0 / 59.0) ** 2, "k1_ard_weights": 1.0 / 59.0**2}
        for name, value in expected.items():
            torch.testing.assert_close(values[name], torch.full((1, 1), value, dtype=torch.float64))
        variance = torch.diagonal(GPPrior(frames - 20.0, ARDLinearKernel)._train_covariance()[0].detach())
        torch.testing.assert_close(variance.max(), torch.ones((), dtype=torch.float64), rtol=1e-6, atol=0.0)
        # An input dimension that is zero for all points has the default 1.
        inputs = np.stack([frames, np.zeros(60)], axis=1)
        weights = GPPrior(inputs, ARDLinearKernel).kernel.ard_weights
        torch.testing.assert_close(weights, t(np.array([[1.0 / 59.0**2, 1.0]])))

    def test_type_other_than_float64_gives_a_warning(self, times: np.ndarray) -> None:
        """The jitter is less than the resolution of float32, so the Cholesky factorisations can fail."""
        with pytest.warns(UserWarning, match="Use float64") as record:
            prior = GPPrior(times, dtype=torch.float32)
        assert prior.inputs.dtype == torch.float32
        assert record[0].filename == __file__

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
        torch.testing.assert_close(torch.diagonal(prior._train_covariance()[0]), torch.ones(N, dtype=torch.float64))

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
        with pytest.raises(ValueError, match="inputs must have finite values"):
            GPPrior(np.where(times == times[2], np.nan, times))
        for ids in (np.zeros(N + 1), np.linspace(0.0, 1.0, N), np.full(N, np.inf), np.full(N, "walk")):
            with pytest.raises(ValueError, match=f"sequence ids must be {N} integers"):
                GPPrior(times, sequence_ids=ids)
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

    def test_covariance_matches_the_dense_formula(
        self, prior: GPPrior, times: np.ndarray, test_times: np.ndarray
    ) -> None:
        torch.testing.assert_close(prior._train_covariance()[0], dense_covariance(prior, times, times))
        cross = prior._covariance(t(test_times[:, None]), None, prior.inputs)[0]
        torch.testing.assert_close(cross, dense_covariance(prior, test_times, times))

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
        assert torch.count_nonzero(prior._train_covariance()[0, : N // 2, N // 2 :]) == 0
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
        """Far from the data, a zero mean returns to zero. A linear mean with a wide prior continues the line.

        With a wide prior, the weights are the generalised least squares fit (Rasmussen and Williams 2006, eq. 2.42).
        For points on a line, that fit is the line.
        """
        targets = t(np.stack([0.5 + 0.8 * times, -1.0 * times], axis=1))
        noise = torch.full((N, Q), 1e-4, dtype=torch.float64)
        wide = {"mean_offset_variance": 1e6, "mean_slope_variance": 1e6}
        priors = GPPrior(times), GPPrior(times, mean_function=LinearMean, initial=wide)
        forecasts = [prior.predict(targets, noise, [6.0])[0] for prior in priors]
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
        free_variance = torch.full((36, 2), noise - JITTER, dtype=torch.float64)
        mean, variance = prior.predict(t(targets), free_variance, future)
        cross = covariance(future, months)
        expected = np.diag(covariance(future, future) - cross @ np.linalg.solve(noisy, cross.T))
        np.testing.assert_allclose(mean.detach().numpy(), cross @ np.linalg.solve(noisy, targets), rtol=1e-7)
        np.testing.assert_allclose(variance[:, 0].detach().numpy(), expected, rtol=1e-7)
        assert float(np.sqrt(np.mean((mean.detach().numpy() - signal(future)) ** 2))) < 0.2

    def test_hyperparameters(self, times: np.ndarray) -> None:
        prior = GPPrior(times, mean_function=LinearMean)
        assert [name for name, _ in GPPrior(times).named_parameters()] == ["kernel_raw.ard_weights"]
        assert [name for name, _ in prior.named_parameters()] == [
            "kernel_raw.ard_weights",
            "kernel_raw.signal_variance",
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
        h, h1 = ((v - 1.5) / 1.5 for v in (test_times, times))
        expected = prior.kernel.covariance_matrix(t(test_times[:, None]), prior.inputs)[0] + 1.0
        expected = expected + 0.3 * t(np.outer(h**2, h1**2))
        inputs = prior._test_inputs(test_times, None)[0]
        torch.testing.assert_close(prior._covariance(inputs, None, prior.inputs, None)[0], expected)


COMBINATIONS: dict[str, type[SumKernel | ProductKernel]] = {"sum": SumKernel, "product": ProductKernel}

#: The hyperparameters of the two latent dimensions, for a Matérn 3/2 kernel, a periodic kernel, and a line.
SEPARATE = {
    "k0_ard_weights": [[6.0], [0.5]],
    "k0_signal_variance": [[0.7], [1.3]],
    "k1_ard_weights": [[0.4], [1.1]],
    "k1_signal_variance": [[0.5], [0.9]],
    "k1_period": [[1.7], [0.8]],
    "mean_offset_variance": [[0.2], [1.5]],
    "mean_slope_variance": [[2.5], [0.3]],
}


def separate_covariances(
    combination: str, a: np.ndarray, ids_a: np.ndarray, b: np.ndarray, ids_b: np.ndarray
) -> np.ndarray:
    """The covariance of each latent dimension for :data:`SEPARATE`, between points with the times ``a`` and ``b``."""
    lines = [oracles.linear_basis((times[:, None] - 1.5) / 1.5) for times in (a, b)]  # The training times are 0 to 3.
    covariances = []
    for q in range(Q):
        value = {name: values[q][0] for name, values in SEPARATE.items()}
        points = a[:, None], b[:, None]
        matern = oracles.kernel_matrix(
            "matern32", *points, np.array([value["k0_ard_weights"]]), value["k0_signal_variance"]
        )
        periodic = oracles.kernel_matrix(
            "periodic", *points, np.array([value["k1_ard_weights"]]), value["k1_signal_variance"], value["k1_period"]
        )
        k = matern + periodic if combination == "sum" else matern * periodic
        k = k + lines[0] @ np.diag([value["mean_offset_variance"], value["mean_slope_variance"]]) @ lines[1].T
        covariances.append(np.where(ids_a[:, None] == ids_b, k, 0.0))
    return np.stack(covariances)


class TestSeparateHyperparameters:
    """With ``num_latent_dims``, each latent dimension has its own kernel and its own variances of the mean function."""

    @pytest.fixture
    def ids(self, rng: np.random.Generator) -> np.ndarray:
        """Sequences with the lengths 5, 5, and 2, in a mixed order."""
        return rng.permutation(np.repeat([0, 1, 2], [5, 5, 2]))

    @pytest.fixture
    def test_free(self, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return t(rng.standard_normal((N_TEST, Q))), t(np.exp(0.5 * rng.standard_normal((N_TEST, Q))))

    @pytest.mark.parametrize("combination", COMBINATIONS)
    @pytest.mark.parametrize("sequences", [False, True])
    def test_each_latent_dimension_is_the_gp_regression_of_the_oracle(
        self,
        combination: str,
        sequences: bool,
        times: np.ndarray,
        test_times: np.ndarray,
        ids: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        test_free: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        test_ids = np.array([0, 2, 3, 3])  # The last two points are a new sequence.
        if not sequences:
            ids, test_ids = np.zeros_like(ids), np.zeros_like(test_ids)
        prior = GPPrior(
            times,
            COMBINATIONS[combination].of(ARDMatern32Kernel, ARDPeriodicKernel),
            mean_function=LinearMean,
            sequence_ids=ids if sequences else None,
            num_latent_dims=Q,
            initial=SEPARATE,
        )
        given_ids = test_ids if sequences else None
        train, test = (times, ids), (test_times, test_ids)
        every = np.concatenate([times, test_times]), np.concatenate([ids, test_ids])
        x, noise = free[0].numpy(), free[1].numpy() + JITTER
        k, cross = separate_covariances(combination, *train, *train), separate_covariances(combination, *test, *train)
        k_all = separate_covariances(combination, *every, *every)

        for actual, expected in zip(prior.posterior(*free), oracles.gp_posterior(k, x, noise), strict=True):
            np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-8, atol=1e-9)
        joint = prior.joint(*free, *test_free, test_times, given_ids)
        x_all, noise_all = np.vstack([x, test_free[0]]), np.vstack([noise, test_free[1].numpy() + JITTER])
        mean, variance, kl = oracles.gp_posterior(k_all, x_all, noise_all)
        for actual, expected in (
            (torch.cat([joint.train_mean, joint.test_mean]), mean),
            (torch.cat([joint.train_variance, joint.test_variance]), variance),
            (joint.kl, kl),
        ):
            np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-8, atol=1e-9)
        test_variances = np.diagonal(k_all[:, N:, N:], axis1=1, axis2=2)
        expected_prediction = oracles.gp_prediction(k, cross, test_variances, x, noise)
        for actual, expected in zip(prior.predict(*free, test_times, given_ids), expected_prediction, strict=True):
            np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-8, atol=1e-9)

    @pytest.mark.parametrize(
        "kernel",
        [
            ARDRBFKernel,
            ARDMatern32Kernel,
            SumKernel.of(ARDRBFKernel, ARDPeriodicKernel),
            ProductKernel.of(ARDRBFKernel, ARDPeriodicKernel),
        ],
        ids=["rbf", "matern32", "sum", "product"],
    )
    @pytest.mark.parametrize("mean_function", [None, LinearMean])
    @pytest.mark.parametrize("sequences", [False, True])
    def test_equal_hyperparameters_give_the_shared_kernel(
        self,
        kernel: KernelFamily,
        mean_function: type[LinearMean] | None,
        sequences: bool,
        times: np.ndarray,
        test_times: np.ndarray,
        ids: np.ndarray,
        free: tuple[torch.Tensor, torch.Tensor],
        test_free: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        inputs = (test_times, np.array([0, 1, 3, 3]) if sequences else None)
        results = []
        for num_latent_dims in (None, Q):
            prior = GPPrior(
                times,
                kernel,
                mean_function=mean_function,
                sequence_ids=ids if sequences else None,
                num_latent_dims=num_latent_dims,
            )
            joint = prior.joint(*free, *test_free, *inputs)
            marginals = joint.train_mean, joint.train_variance, joint.test_mean, joint.test_variance, joint.kl
            results.append([*prior.posterior(*free), *marginals, *prior.predict(*free, *inputs)])
        for shared, separate in zip(*results, strict=True):
            torch.testing.assert_close(separate, shared, rtol=1e-11, atol=1e-11)

    def test_two_input_dimensions(self, free: tuple[torch.Tensor, torch.Tensor], rng: np.random.Generator) -> None:
        """The result is that of one prior for each latent dimension."""
        inputs, weights = rng.standard_normal((N, 2)), rng.uniform(0.5, 3.0, (Q, 2))
        prior = GPPrior(inputs, num_latent_dims=Q, initial={"ard_weights": weights})
        posterior = prior.posterior(*free)
        alone = [
            GPPrior(inputs, initial={"ard_weights": weights[q]}).posterior(*(value[:, q : q + 1] for value in free))
            for q in range(Q)
        ]
        torch.testing.assert_close(posterior.mean, torch.hstack([one.mean for one in alone]))
        torch.testing.assert_close(posterior.variance, torch.hstack([one.variance for one in alone]))
        torch.testing.assert_close(posterior.kl, torch.stack([one.kl for one in alone]).sum())

    def test_gradients_match_finite_differences(self, rng: np.random.Generator) -> None:
        prior = GPPrior(
            np.linspace(0.0, 1.0, 5),
            ARDMatern32Kernel,
            mean_function=LinearMean,
            sequence_ids=[0, 0, 0, 1, 1],
            num_latent_dims=Q,
            initial={"ard_weights": [[50.0], [2.0]]},
        )
        assert {tuple(parameter.shape) for parameter in prior.parameters()} == {(Q, 1)}
        gradcheck_module(PriorTerms(prior), t(rng.standard_normal((5, Q))), t(rng.standard_normal((5, Q))))

    def test_hyperparameters(self, times: np.ndarray) -> None:
        prior = GPPrior(times, num_latent_dims=Q)
        assert [name for name, _ in prior.named_parameters()] == ["kernel_raw.ard_weights"]
        # All latent dimensions start with the length scale of a shared kernel, and with the fixed signal variance 1.
        torch.testing.assert_close(prior.kernel.ard_weights, GPPrior(times).kernel.ard_weights.expand(Q, 1))
        ones = torch.ones(Q, 1, dtype=torch.float64)
        torch.testing.assert_close(prior.kernel.hyperparameters["signal_variance"], ones)
        slopes = {"mean_slope_variance": [[1.0], [3.0]]}
        line = GPPrior(times, mean_function=LinearMean, num_latent_dims=Q, initial=slopes).mean_function
        assert line is not None
        torch.testing.assert_close(line.weight_variances, t([[1.0, 1.0], [1.0, 3.0]]))

    def test_state_dict_of_a_shared_kernel_does_not_change(self, times: np.ndarray) -> None:
        """A model that was saved without the option has these names and shapes."""
        state = GPPrior(times, mean_function=LinearMean, fixed=("signal_variance",)).state_dict()
        shapes = {name: tuple(value.shape) for name, value in state.items()}
        assert shapes == {
            "inputs": (N, 1),
            "fixed_signal_variance": (1, 1),
            "kernel_raw.ard_weights": (1, 1),
            "mean_raw.offset_variance": (1, 1),
            "mean_raw.slope_variance": (1, 1),
        }

    def test_number_of_latent_dimensions_must_be_that_of_the_model(self, y: np.ndarray, times: np.ndarray) -> None:
        with pytest.raises(ValueError, match="num_latent_dims=3, but the model has 2 latent dimensions"):
            BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times, num_latent_dims=3))
        for value in (0, 2.5, True):
            with pytest.raises(ValueError, match="num_latent_dims must be a positive integer"):
                GPPrior(times, num_latent_dims=value)  # ty: ignore[invalid-argument-type]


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


MODELS: dict[str, Any] = {"bgplvm": BayesianGPLVM, "mrd": MRD, "dp_gp_lvm": DPGPLVM}
SVI_MODELS: dict[str, Any] = {"svi_bgplvm": SVIBayesianGPLVM, "svi_mrd": SVIMRD, "svi_dp_gp_lvm": SVIDPGPLVM}


def build(name: str, y: np.ndarray, prior: GPPrior | None) -> Any:
    data = [y[:, :2], y[:, 2:]] if name.endswith("mrd") else y
    options = {"truncation_level": 3} if name.endswith("dp_gp_lvm") else {}
    return (MODELS | SVI_MODELS)[name](data, Q, M, latent_prior=prior, seed=0, **options)


@pytest.mark.parametrize("name", MODELS)
def test_model_with_identity_covariance_equals_the_standard_model(
    name: str, y: np.ndarray, rng: np.random.Generator
) -> None:
    model = build(name, y, far_prior())
    randomise(model, rng)
    standard = build(name, y, None)
    state = {key: value for key, value in model.state_dict().items() if not key.startswith("latent_prior.")}
    standard.load_state_dict(state)
    noise = positive(model.x_covar_raw) + JITTER
    copy_(standard.x_mean, model.x_mean / (1.0 + noise))
    copy_(standard.x_covar_raw, torch.log(torch.expm1(noise / (1.0 + noise))))
    torch.testing.assert_close(model.latent_mean, standard.latent_mean)
    torch.testing.assert_close(model.latent_variance, standard.latent_variance)
    torch.testing.assert_close(model.objective(), standard.objective(), rtol=1e-11, atol=1e-9)


@pytest.mark.parametrize("name", MODELS)
def test_model_objective_uses_the_gp_kl(name: str, y: np.ndarray, times: np.ndarray, rng: np.random.Generator) -> None:
    prior = GPPrior(times, ARDMatern32Kernel)
    model = build(name, y, prior)
    randomise(model, rng)
    mean, variance, kl = dense_posterior(prior._train_covariance()[0], model.x_mean, positive(model.x_covar_raw))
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
    assert [name for name, _ in model.named_parameters() if name.startswith("latent_prior")] == [
        "latent_prior.kernel_raw.ard_weights"
    ]


def test_prior_must_have_one_input_for_each_training_point(y: np.ndarray, times: np.ndarray) -> None:
    with pytest.raises(ValueError, match="training points"):
        BayesianGPLVM(y, Q, M, latent_prior=GPPrior(times[:-1]))


def test_gradients_of_a_model_with_a_gp_prior_match_finite_differences(y: np.ndarray, times: np.ndarray) -> None:
    model = DPGPLVM(y[:6, :4], 2, 3, 2, latent_prior=GPPrior(times[:6], ARDMatern32Kernel), seed=0)
    gradcheck_module(model)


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
    latents = TestLatents(t(0.3 * rng.standard_normal((N_TEST, Q))), t(np.zeros((N_TEST, Q))))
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
    expected = model._joint_latents(test_latents.mean, test_latents.variance, N_TEST, test_times)
    actual = model._joint_latents(free_mean, free_variance, N_TEST, test_times)
    for field in ("train_mean", "train_variance", "test_mean", "test_variance", "kl"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
    # With other free parameters, q(X, X*) is q(X) of a prior that has all inputs.
    free_mean = t(rng.standard_normal((N + N_TEST, Q)))
    free_variance = t(np.exp(rng.standard_normal((N + N_TEST, Q))))
    every = GPPrior(np.concatenate([times, test_times]), ARDMatern32Kernel)
    every.load_state_dict(prior.state_dict() | {"inputs": every.inputs})
    joint = model._joint_latents(free_mean, free_variance, N_TEST, test_times)
    posterior = every.posterior(free_mean, free_variance)
    torch.testing.assert_close(torch.cat([joint.train_mean, joint.test_mean]), posterior.mean)
    torch.testing.assert_close(torch.cat([joint.train_variance, joint.test_variance]), posterior.variance)
    torch.testing.assert_close(joint.kl, posterior.kl)


@pytest.mark.parametrize("name", [*MODELS, *SVI_MODELS])
def test_prediction_with_a_gp_prior_fits_the_training_points_too(name: str, y: np.ndarray, times: np.ndarray) -> None:
    """The fit changes the free parameters of all points (Damianou et al. 2016, appendix D.1), but not the model."""
    prior = GPPrior(times, ARDMatern32Kernel)
    model = build(name, y, prior)
    fit(model, 60, 0.05)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    test_times = times[:N_TEST] + 0.1
    (latents,) = model._initial_test_latents(t(y), t(y[:N_TEST]), test_times)
    assert latents.free_mean.shape == latents.free_variance.shape == (N + N_TEST, Q)
    torch.testing.assert_close(latents.free_mean[:N], model.x_mean)
    torch.testing.assert_close(latents.free_variance[:N], positive(model.x_covar_raw))
    torch.testing.assert_close(latents.free_variance[N:], torch.full((N_TEST, Q), 0.1, dtype=torch.float64))
    torch.testing.assert_close(latents.mean, prior.predict(model.x_mean, latents.free_variance[:N], test_times)[0])

    y_test = [y[:N_TEST, :2]] if name.endswith("mrd") else y[:N_TEST, :2]
    joint = model.predict_missing_data(y_test, iterations=50, test_inputs=test_times)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])
    if name in SVI_MODELS:
        # The objective of the fit includes the training data. It has other samples than the bound, and not KL(q(U)).
        last = joint.history[-1] - float(whitened_kl(model.u_mean, model.u_tril).sum().detach())
        assert last == pytest.approx(float(joint.bound.lower_bound), abs=2.0)
        return
    # A fit of the test points only gives a lower bound that is not better.
    only_test = TestLatents(latents.mean, latents.variance_raw)
    with frozen(model.parameters()):
        optimise_test_latents(
            lambda m, v: model.missing_data_bound(y_test, m, v, test_inputs=test_times).lower_bound,
            only_test,
            iterations=50,
            learning_rate=0.05,
        )
    with torch.no_grad():
        bound = model.missing_data_bound(y_test, only_test.mean, only_test.variance, test_inputs=test_times)
    assert float(joint.bound.lower_bound) > float(bound.lower_bound)


def test_initial_test_latents_of_the_standard_prior_have_no_training_points(y: np.ndarray) -> None:
    model = BayesianGPLVM(y, Q, M, seed=0)
    latents = model._initial_test_latents(t(y), t(y[:N_TEST]))[0]
    assert len(list(latents.parameters())) == 2
    assert latents.free_mean.shape == latents.free_variance.shape == (N_TEST, Q)


@pytest.mark.parametrize("name", [*MODELS, *SVI_MODELS])
def test_predict_from_inputs_uses_the_sequence_of_each_point(
    name: str, y: np.ndarray, times: np.ndarray, test_times: np.ndarray, rng: np.random.Generator
) -> None:
    prior = GPPrior(times, ARDMatern32Kernel, sequence_ids=np.arange(N) % 2)
    model = build(name, y, prior)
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
    for number in (N_TEST - 1, N):
        with pytest.raises(ValueError, match=f"There are {N_TEST} test points, but {number} test inputs"):
            model.predict_missing_data(y[:N_TEST, :2], iterations=2, test_inputs=times[:number])
        points = torch.ones((N_TEST, Q), dtype=torch.float64)
        with pytest.raises(ValueError, match=f"There are {N_TEST} test points, but {number} test inputs"):
            model.new_data_bound(y[:N_TEST], points, points, test_inputs=times[:number])


class CommonOffsetPrior(StandardNormalPrior):
    """A prior that couples the points without inputs: each point has the same unknown offset."""

    coupled = True

    @override
    def joint(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_free_mean: torch.Tensor,
        test_free_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> JointLatents:
        joint = super().joint(free_mean, free_variance, test_free_mean, test_free_variance)
        offset = torch.cat([free_mean, test_free_mean]).mean(dim=0)
        return replace(joint, train_mean=joint.train_mean + offset, test_mean=joint.test_mean + offset, coupled=True)


@pytest.mark.parametrize("model", [BayesianGPLVM, SVIBayesianGPLVM])
def test_prior_that_couples_the_points_without_inputs(
    model: type[BayesianGPLVM | SVIBayesianGPLVM], y: np.ndarray
) -> None:
    trained = model(y, Q, M, latent_prior=CommonOffsetPrior(), seed=0)
    prediction = trained.predict_new_latent_variables(y[:N_TEST], iterations=5)
    assert prediction.latent_mean.shape == prediction.latent_variance.shape == (N_TEST, Q)


@pytest.mark.parametrize("name", [*MODELS, *SVI_MODELS])
def test_test_points_of_a_new_sequence_start_at_the_nearest_training_points(
    name: str, y: np.ndarray, times: np.ndarray, test_times: np.ndarray
) -> None:
    model = build(name, y, GPPrior(times, sequence_ids=np.repeat([0, 1], N // 2)))
    test_ids = np.array([0, 5, 5, 1])
    (latents,) = model._initial_test_latents(t(y), t(y[:N_TEST]), test_times, test_ids)
    # The test rows are training rows, so the nearest training row of each one is the row itself.
    assert torch.equal(latents.mean[1:3], model.latent_mean[1:3])
    # Without optimiser steps, the result is the start.
    y_test = [y[:N_TEST, :2], y[:N_TEST, 2:]] if name.endswith("mrd") else y[:N_TEST]
    inputs = {"test_inputs": test_times, "test_sequence_ids": test_ids}
    start = model.predict_new_latent_variables(y_test, iterations=0, **inputs)
    joint = model._joint_latents(latents.free_mean, latents.free_variance, N_TEST, test_times, test_ids)
    torch.testing.assert_close(start.latent_mean, joint.test_mean)


def value(model: Any) -> float:
    """The objective of a model."""
    return float(model.objective().detach())


#: The names of the tensors of a model with one column for each latent dimension.
LATENT_COLUMNS = re.compile(
    r"x_mean|x_covar_raw|x_u|x_us\.\d|base_samples|gamma_atoms_raw|kernels?(_atoms)?_raw(\.\d)?\.(0|ard_weights)"
)


@pytest.mark.parametrize("name", [*MODELS, *SVI_MODELS])
def test_order_of_the_latent_dimensions_does_not_matter(
    name: str, y: np.ndarray, times: np.ndarray, rng: np.random.Generator
) -> None:
    """The objective stays the same if the latent dimensions and their time kernels change places."""
    model = build(name, y, GPPrior(times, mean_function=LinearMean, num_latent_dims=Q))
    randomise(model, rng)
    objective, state = value(model), {key: old.clone() for key, old in model.state_dict().items()}
    swapped = {key: old.flip(-1) if LATENT_COLUMNS.fullmatch(key) else old for key, old in state.items()}
    model.load_state_dict(swapped)
    assert abs(value(model) - objective) > 1e-3  # The time kernels did not change places.
    prior = {key: old.flip(0) for key, old in state.items() if re.match(r"latent_prior\.(kernel|mean)_raw", key)}
    assert len(prior) == 4
    model.load_state_dict(swapped | prior)
    assert value(model) == pytest.approx(objective, rel=1e-11)


@pytest.mark.parametrize("name", [*MODELS, *SVI_MODELS])
def test_models_with_a_time_kernel_for_each_latent_dimension(
    name: str, y: np.ndarray, times: np.ndarray, test_times: np.ndarray
) -> None:
    ids, test_ids = np.repeat([0, 1], N // 2), np.array([0, 1, 5, 5])

    def make(num_latent_dims: int | None) -> Any:
        return build(name, y, GPPrior(times, sequence_ids=ids, num_latent_dims=num_latent_dims))

    model = make(Q)
    # The first values are equal, so the model starts as the model with a shared kernel.
    assert value(model) == pytest.approx(value(make(None)), rel=1e-11)
    fit(model, 30, 0.05)
    first, second = model.latent_prior.kernel.ard_weights.detach().flatten().tolist()
    assert abs(first - second) > 1e-3
    if name.endswith("dp_gp_lvm"):
        assert refine(model, 10, trial_iterations=5, seed=0).moves
    assert set(used_latent_dims(model)) <= set(range(Q))

    observed = [y[:N_TEST, :2]] if name.endswith("mrd") else y[:N_TEST, :2]
    inputs = {"test_inputs": test_times, "test_sequence_ids": test_ids}
    missing = model.predict_missing_data(observed, iterations=10, **inputs)
    assert missing.history[-1] > missing.history[0]
    prediction = model.predict_from_inputs(**inputs)
    expected = model.latent_prior.predict(model.x_mean, positive(model.x_covar_raw), test_times, test_ids)
    torch.testing.assert_close((prediction.latent_mean, prediction.latent_variance), expected)

    same = make(Q)
    same.load_state_dict(model.state_dict())
    assert value(same) == value(model)
    with pytest.raises(RuntimeError, match="size mismatch"):
        make(None).load_state_dict(model.state_dict())
