"""Tests of the predictions of the SVI models: the collapsed models as oracles, missing values, and inputs."""

from __future__ import annotations

import copy
import functools

import numpy as np
import pytest
import torch
from helpers import matching_svi_bgplvm, optimal_inducing_distribution, randomise, t
from synthetic import smooth_data, time_data

from dp_gp_lvm import (
    SVIDPGPLVM,
    SVIMRD,
    ARDMatern52Kernel,
    BayesianGPLVM,
    GPPrior,
    PoissonLikelihood,
    SVIBayesianGPLVM,
    fit,
)
from dp_gp_lvm.distributions import kl_standard_normal
from dp_gp_lvm.prediction import InputPrediction, MissingDataBound, ViewsInputPrediction, ViewsMissingDataBound
from dp_gp_lvm.svi import TEST_FIT_SAMPLES, SVIModel

# The data must be large enough for a latent space. With 16 points and 5 dimensions, the best lower bound of each
# model, also of the collapsed model, is a model without latent structure.
N, N_TEST, D, M, Q = 40, 4, 8, 10, 2


@pytest.fixture
def y(rng: np.random.Generator) -> np.ndarray:
    return smooth_data(rng, N, D)


@functools.cache
def trained_model() -> SVIBayesianGPLVM:
    model = SVIBayesianGPLVM(smooth_data(np.random.default_rng(1234), N, D), Q, M, num_samples=8, seed=0)
    fit(model, 250, 0.05)
    return model


@pytest.fixture
def trained() -> SVIBayesianGPLVM:
    return copy.deepcopy(trained_model())


class TestPredictObservations:
    def test_optimal_q_u_gives_the_prediction_of_the_collapsed_model(
        self, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        """For an RBF kernel and Gaussian noise, the best q(U) gives the predictive moments of the collapsed model."""
        collapsed = BayesianGPLVM(y, Q, M, seed=0)
        randomise(collapsed, rng)
        model = matching_svi_bgplvm(collapsed, y, num_samples=256)
        model.set_inducing_distribution(
            *optimal_inducing_distribution(
                collapsed.kernel,
                collapsed.noise_precision,
                collapsed.x_u,
                collapsed.latent_mean,
                collapsed.latent_variance,
                collapsed.y_train,
            )
        )
        test_mean = t(rng.standard_normal((N_TEST, Q)))
        test_variance = t(np.exp(rng.standard_normal((N_TEST, Q)) - 1.0))
        with torch.no_grad():
            expected_mean, expected_variance = collapsed.predict_observations(test_mean, test_variance)
            mean, variance = model.predict_observations(test_mean, test_variance, num_samples=8192)
        assert mean.shape == variance.shape == (N_TEST, D)
        torch.testing.assert_close(mean, expected_mean, rtol=0.0, atol=0.03)
        torch.testing.assert_close(variance, expected_variance, rtol=0.05, atol=0.01)

    def test_point_without_variance_gives_the_moments_of_one_function_value(
        self, trained: SVIBayesianGPLVM, rng: np.random.Generator
    ) -> None:
        points = t(rng.standard_normal((N_TEST, Q)))
        zero = torch.zeros_like(points)
        with torch.no_grad():
            mean, variance = trained.predict_observations(points, zero, num_samples=3)
            f_mean, f_variance = trained.function_moments(points)
            noise = 1.0 / trained.likelihood_hyperparameters["noise_precision"]
        # The samples have a smallest variance of 1e-16, so the points move by approximately 1e-8.
        torch.testing.assert_close(mean, f_mean.T, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(variance, (f_variance + noise).T, rtol=1e-5, atol=1e-6)

    def test_predictive_log_density(self, trained: SVIBayesianGPLVM, rng: np.random.Generator) -> None:
        points = t(rng.standard_normal((N_TEST, Q)))
        zero = torch.zeros_like(points)
        values = t(rng.standard_normal((N_TEST, D)))
        values[1, 2] = np.nan
        with torch.no_grad():
            density = trained.predictive_log_density(values, points, zero, num_samples=3)
            mean, variance = trained.predict_observations(points, zero, num_samples=3)
        assert density.shape == (N_TEST, D)
        assert float(density[1, 2]) == pytest.approx(0.0, abs=1e-12)
        expected = -0.5 * (torch.log(2.0 * torch.pi * variance) + (values - mean) ** 2 / variance)
        observed = ~torch.isnan(values)
        torch.testing.assert_close(density[observed], expected[observed], rtol=1e-6, atol=1e-8)
        with pytest.raises(ValueError, match=rf"shape \({N_TEST}, {D}\)"):
            trained.predictive_log_density(values[:, :1], points, zero)
        with pytest.raises(ValueError, match="num_samples must be a positive integer"):
            trained.predictive_log_density(values, points, zero, num_samples=0)


class TestMissingData:
    def test_first_columns_predict_the_other_columns(self, y: np.ndarray, trained: SVIBayesianGPLVM) -> None:
        before = {key: value.clone() for key, value in trained.state_dict().items()}
        observed = 5
        result = trained.predict_missing_data(y[:N_TEST, :observed], iterations=60)
        assert isinstance(result.bound, MissingDataBound)
        assert result.latent_mean.shape == result.latent_variance.shape == (N_TEST, Q)
        assert result.bound.mean.shape == (N_TEST, D - observed)
        assert result.bound.covariance.shape == (D - observed, N_TEST, N_TEST)
        assert not result.latent_mean.requires_grad
        assert result.history[-1] > result.history[0]
        assert torch.isfinite(result.bound.lower_bound)
        # The test rows are training rows. The prediction of the other columns must be near their values.
        error = result.bound.mean - t(y[:N_TEST, observed:])
        assert float(error.pow(2).mean().sqrt()) < 0.6
        for key, value in trained.state_dict().items():
            torch.testing.assert_close(value, before[key])

    def test_missing_values_in_any_position_predict_all_columns(self, y: np.ndarray, trained: SVIBayesianGPLVM) -> None:
        data = y[:N_TEST].copy()
        data[0, 1] = data[1, 4] = data[2, 0] = np.nan
        result = trained.predict_missing_data(data, iterations=60)
        assert result.bound.mean.shape == (N_TEST, D)
        assert result.bound.covariance.shape == (D, N_TEST, N_TEST)
        assert torch.isfinite(result.bound.mean).all()
        variance = torch.diagonal(result.bound.covariance, dim1=-2, dim2=-1)
        assert (variance > 0.0).all()
        assert float((result.bound.mean[0, 1] - y[0, 1]).abs()) < 1.5

    def test_new_latent_variables(self, y: np.ndarray, trained: SVIBayesianGPLVM, rng: np.random.Generator) -> None:
        seen = trained.predict_new_latent_variables(y[:N_TEST], iterations=60)
        assert seen.latent_mean.shape == (N_TEST, Q)
        assert (seen.latent_variance > 0.0).all()
        assert seen.history[-1] > seen.history[0]
        assert torch.isfinite(seen.bound.lower_bound)
        # Rows from the training data have a larger log-likelihood than rows of noise.
        noise = trained.predict_new_latent_variables(3.0 * rng.standard_normal((N_TEST, D)), iterations=60)
        assert float(seen.bound.test_log_likelihood) > float(noise.bound.test_log_likelihood)
        # The latent points of training rows are near the latent points that training found.
        distance = (seen.latent_mean - trained.latent_mean.detach()[:N_TEST]).norm(dim=-1)
        assert float(distance.max()) < 1.0

    def test_more_samples(self, y: np.ndarray, trained: SVIBayesianGPLVM) -> None:
        result = trained.predict_missing_data(y[:N_TEST, :3], iterations=20, num_samples=32, optimiser="adam")
        assert len(result.history) == 20

    def test_invalid_test_data_raises(self, y: np.ndarray, trained: SVIBayesianGPLVM) -> None:
        with pytest.raises(ValueError, match="columns"):
            trained.predict_missing_data(np.zeros((N_TEST, D + 1)), iterations=2)
        with pytest.raises(ValueError, match="columns"):
            trained.predict_new_latent_variables(y[:N_TEST, :3], iterations=2)
        with pytest.raises(ValueError, match="observed value"):
            trained.predict_missing_data(np.full((N_TEST, D), np.nan), iterations=2)
        with pytest.raises(ValueError, match="no inputs"):
            trained.predict_missing_data(y[:N_TEST, :3], iterations=2, test_inputs=np.arange(N_TEST))
        with pytest.raises(ValueError, match="Use a GPPrior"):
            trained.predict_from_inputs(np.arange(N_TEST))

    def test_initial_test_means_use_the_observed_values(self, y: np.ndarray, trained: SVIBayesianGPLVM) -> None:
        data = t(y[[3, 7]].copy())
        data[0, 0] = np.nan
        initial = trained._initial_test_latents(trained.y_train, data)[0]
        assert torch.equal(initial.mean, trained.latent_mean[[3, 7]])
        # A row without a value in common with the training data starts at the first training point.
        empty = torch.full((1, D), np.nan, dtype=torch.float64)
        initial = trained._initial_test_latents(trained.y_train, empty)[0]
        assert torch.equal(initial.mean, trained.latent_mean[:1])


NEW_SAMPLES = 1024


def new_samples(model: SVIModel, num_points: int, seed: int) -> torch.Tensor:
    """Return standard normal samples that the model does not use, with the shape ``(1024, n, Q)``."""
    return model._standard_normal(NEW_SAMPLES, num_points, torch.Generator().manual_seed(seed))


def sample_terms(
    model: SVIModel, y: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor, samples: torch.Tensor
) -> torch.Tensor:
    """Return the expected log-likelihood of some data for each sample of the latent points."""
    with torch.no_grad():
        return torch.stack([model._data_term(y, mean, variance, sample[None]) for sample in samples])


def standard_error(terms: torch.Tensor) -> float:
    """Return the standard error of the difference of a mean of 64 samples and a mean of 1024 samples."""
    return float(terms.std() * (1.0 / 64.0 + 1.0 / NEW_SAMPLES) ** 0.5)


class TestReportedBounds:
    """The fit of test data must not report its lower bounds with the samples that it optimised."""

    @pytest.fixture
    def y_test(self) -> np.ndarray:
        return smooth_data(np.random.default_rng(7), N, D)[:8]

    @pytest.mark.parametrize("num_samples", [2, None])
    def test_test_log_likelihood_agrees_with_new_samples(
        self, trained: SVIBayesianGPLVM, y_test: np.ndarray, num_samples: int | None
    ) -> None:
        """With 2 fixed samples, the objective of the fit is far above the value for new samples."""
        result = trained.predict_new_latent_variables(y_test, iterations=200, num_samples=num_samples)
        mean, variance = result.latent_mean, result.latent_variance
        terms = sample_terms(trained, t(y_test), mean, variance, new_samples(trained, y_test.shape[0], 4321))
        expected = float(terms.mean() - kl_standard_normal(mean, variance))
        assert abs(float(result.bound.test_log_likelihood) - expected) < 3.0 * standard_error(terms)
        if num_samples == 2:
            fitted = result.history[-1] + float(trained.kl_divergence().detach())
            assert fitted - expected > 10.0 * standard_error(terms)

    def test_lower_bound_is_the_test_log_likelihood_plus_the_training_bound(
        self, trained: SVIBayesianGPLVM, y_test: np.ndarray
    ) -> None:
        """The training bound uses the samples of ``evaluate``. Thus, the two values are comparable."""
        result = trained.predict_new_latent_variables(y_test, iterations=20)
        with torch.no_grad():
            training_bound = -trained.evaluate() - trained.prior_terms()
        torch.testing.assert_close(
            result.bound.lower_bound - result.bound.test_log_likelihood, training_bound, rtol=1e-10, atol=1e-10
        )

    def test_gp_prior_uses_the_same_training_samples_for_the_two_bounds(
        self, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A GP prior couples the points. The test points then change the term of the training data.

        The test log-likelihood has the difference of two estimates of this term. With the same samples for the two
        estimates, its error is small. With different samples, its error is the error of the term itself.
        """
        times = np.linspace(0.0, 3.0, N)
        sequence = smooth_data(rng, N, D)
        model = SVIBayesianGPLVM(sequence, Q, M, latent_prior=GPPrior(times), seed=0)
        # The test needs a large error of the term of the training data, and a small change of this term. Gradient steps
        # for q(U) make the error large. Large free variances of the test points make the change small.
        fit(model, 40, 0.05, inducing="gradient")
        monkeypatch.setattr(GPPrior, "initial_test_variances", (1.0,))
        y_train, y_test, test_times = t(sequence), t(sequence[:N_TEST]), times[:N_TEST] + 0.03
        result = model.predict_new_latent_variables(y_test, iterations=0, test_inputs=test_times)
        assert result.history == []
        with torch.no_grad():
            (start,) = model._initial_test_latents(y_train, y_test, test_times)
            joint = model._joint_latents(start.free_mean, start.free_variance, N_TEST, test_times)
            assert float((joint.train_variance - model.latent_variance).abs().max()) > 1e-4
            train_samples, test_samples = new_samples(model, N, 4321), new_samples(model, N_TEST, 8765)
            training = sample_terms(model, y_train, model.latent_mean, model.latent_variance, train_samples)
            change = sample_terms(model, y_train, joint.train_mean, joint.train_variance, train_samples) - training
            terms = sample_terms(model, y_test, joint.test_mean, joint.test_variance, test_samples) + change
            expected = float(terms.mean() - (joint.kl - model.kl_divergence()))
            training_bound = -model.evaluate() - model.prior_terms()
        assert abs(float(result.bound.test_log_likelihood) - expected) < 3.0 * standard_error(terms)
        assert standard_error(training) > 3.0 * standard_error(change)
        torch.testing.assert_close(
            result.bound.lower_bound - result.bound.test_log_likelihood, training_bound, rtol=1e-8, atol=1e-8
        )

    def test_second_call_gives_the_same_result(self, trained: SVIBayesianGPLVM, y_test: np.ndarray) -> None:
        """The samples and the first values have fixed seeds. The call does not use the generators of the model."""
        torch_state = trained._generator.get_state()
        numpy_state = trained._rng.bit_generator.state
        first = trained.predict_missing_data(y_test[:, :5], iterations=30)
        second = trained.predict_missing_data(y_test[:, :5], iterations=30)
        assert first.history == second.history
        torch.testing.assert_close(first.latent_mean, second.latent_mean, rtol=0.0, atol=0.0)
        torch.testing.assert_close(first.bound.lower_bound, second.bound.lower_bound, rtol=0.0, atol=0.0)
        torch.testing.assert_close(first.bound.mean, second.bound.mean, rtol=0.0, atol=0.0)
        assert torch.equal(trained._generator.get_state(), torch_state)
        assert trained._rng.bit_generator.state == numpy_state

    def test_default_number_of_samples(
        self, y: np.ndarray, y_test: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fit uses at least 32 samples, or the number of the model if this is larger."""
        counts: list[int] = []
        original = SVIModel._standard_normal

        def record(model: SVIModel, num_samples: int, num_points: int, generator: torch.Generator) -> torch.Tensor:
            counts.append(num_samples)
            return original(model, num_samples, num_points, generator)

        monkeypatch.setattr(SVIModel, "_standard_normal", record)
        for num_samples in (4, 2 * TEST_FIT_SAMPLES):
            model = SVIBayesianGPLVM(y, Q, M, num_samples=num_samples, seed=0)
            counts.clear()
            model.predict_new_latent_variables(y_test, iterations=1)
            assert counts[0] == max(num_samples, TEST_FIT_SAMPLES)


class TestOtherModels:
    def test_dp_gp_lvm_with_counts(self, rng: np.random.Generator) -> None:
        latent = rng.standard_normal((N, 2))
        counts = rng.poisson(np.exp(1.0 + np.sin(latent @ rng.standard_normal((2, D))))).astype(np.float64)
        model = SVIDPGPLVM(counts, Q, M, 3, kernel=ARDMatern52Kernel, likelihood=PoissonLikelihood(), seed=0)
        fit(model, 60, 0.05)
        result = model.predict_missing_data(counts[:N_TEST, :3], iterations=30)
        assert result.bound.mean.shape == (N_TEST, D - 3)
        assert (result.bound.mean > 0.0).all()
        with torch.no_grad():
            density = model.predictive_log_density(t(counts[:N_TEST]), result.latent_mean, result.latent_variance)
        assert torch.isfinite(density).all()
        assert (density <= 0.0).all()
        new = model.predict_new_latent_variables(counts[:N_TEST], iterations=30)
        assert torch.isfinite(new.bound.test_log_likelihood)

    def test_mrd_views(self, y: np.ndarray) -> None:
        views = [y[:, :2], y[:, 2:]]
        model = SVIMRD(views, Q, M, sampling="fixed", seed=0)
        fit(model, 60, 0.05)
        result = model.predict_missing_data([y[:N_TEST, :2]], iterations=30)
        assert isinstance(result.bound, ViewsMissingDataBound)
        assert [mean.shape for mean in result.bound.means] == [(N_TEST, D - 2)]
        assert [covariance.shape for covariance in result.bound.covariances] == [(D - 2, N_TEST, N_TEST)]
        assert result.history[-1] > result.history[0]
        new = model.predict_new_latent_variables([y[:N_TEST, :2], y[:N_TEST, 2:]], iterations=30)
        assert new.latent_mean.shape == (N_TEST, Q)
        assert torch.isfinite(new.bound.test_log_likelihood)
        # With all views, the model predicts all views. Here, the first view has the values of ``result``.
        both = model.predict_missing_data([y[:N_TEST, :2], np.full((N_TEST, D - 2), np.nan)], iterations=30)
        assert [mean.shape for mean in both.bound.means] == [(N_TEST, 2), (N_TEST, D - 2)]
        torch.testing.assert_close(both.bound.means[1], result.bound.means[0], rtol=0.0, atol=0.0)
        with pytest.raises(ValueError, match="one or more test views"):
            model.predict_missing_data([], iterations=2)
        with pytest.raises(ValueError, match="number of test views"):
            model.predict_new_latent_variables([y[:N_TEST, :2]], iterations=2)
        with pytest.raises(ValueError, match="same number of dimensions"):
            model.predict_missing_data([y[:N_TEST, :3]], iterations=2)
        with pytest.raises(ValueError, match="same number of test points"):
            model.predict_new_latent_variables([y[:N_TEST, :2], y[:3, 2:]], iterations=2)


class TestGPPrior:
    @pytest.fixture
    def times(self) -> np.ndarray:
        return np.linspace(0.0, 3.0, N)

    @pytest.fixture
    def sequence(self, times: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return time_data(rng, times, D)

    def test_prediction_from_inputs(self, times: np.ndarray, sequence: np.ndarray) -> None:
        model = SVIBayesianGPLVM(sequence, Q, M, latent_prior=GPPrior(times), sampling="fixed", seed=0)
        fit(model, 80, 0.05)
        prediction = model.predict_from_inputs(times)
        assert isinstance(prediction, InputPrediction)
        assert prediction.mean.shape == prediction.variance.shape == (N, D)
        # At the training inputs, the latent points are the training latent points.
        torch.testing.assert_close(prediction.latent_mean, model.latent_mean.detach(), rtol=1e-8, atol=1e-10)
        with torch.no_grad():
            mean, variance = model.predict_observations(model.latent_mean, model.latent_variance)
        torch.testing.assert_close(prediction.mean, mean, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(prediction.variance, variance, rtol=1e-5, atol=1e-8)
        between = model.predict_from_inputs(0.5 * (times[:-1] + times[1:]))
        assert between.mean.shape == (N - 1, D)
        assert float((between.mean - 0.5 * (t(sequence[:-1]) + t(sequence[1:]))).pow(2).mean().sqrt()) < 0.7

    def test_test_data_with_inputs(self, times: np.ndarray, sequence: np.ndarray) -> None:
        model = SVIDPGPLVM(sequence, Q, M, 2, latent_prior=GPPrior(times), sampling="fixed", seed=0)
        fit(model, 60, 0.05)
        test_times = times[:N_TEST] + 0.05
        missing = model.predict_missing_data(sequence[:N_TEST, :3], iterations=30, test_inputs=test_times)
        assert missing.bound.mean.shape == (N_TEST, D - 3)
        assert missing.history[-1] > missing.history[0]
        new = model.predict_new_latent_variables(sequence[:N_TEST], iterations=30, test_inputs=test_times)
        assert torch.isfinite(new.bound.test_log_likelihood)
        assert torch.isfinite(new.bound.lower_bound)
        with pytest.raises(ValueError, match="Give the test inputs"):
            model.predict_missing_data(sequence[:N_TEST, :3], iterations=2)

    def test_mrd_prediction_from_inputs(self, times: np.ndarray, sequence: np.ndarray) -> None:
        model = SVIMRD([sequence[:, :2], sequence[:, 2:]], Q, M, latent_prior=GPPrior(times), seed=0)
        prediction = model.predict_from_inputs(times[:3])
        assert isinstance(prediction, ViewsInputPrediction)
        assert [mean.shape for mean in prediction.means] == [(3, 2), (3, D - 2)]
        assert [variance.shape for variance in prediction.variances] == [(3, 2), (3, D - 2)]
