"""Tests of the interface in the style of scikit-learn."""

from __future__ import annotations

import copy
from functools import partial
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from synthetic import smooth_data

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    ARDMatern32Kernel,
    BayesianGPLVM,
    Estimator,
    GaussianLikelihood,
    GPPrior,
    MixedLikelihood,
    PoissonLikelihood,
    SVIBayesianGPLVM,
    fit_restarts,
)

N, D, Q = 20, 6, 2
OPTIONS: dict[str, Any] = {
    "num_latent_dims": Q,
    "num_inducing_points": 6,
    "iterations": 15,
    "restarts": 2,
    "refine_iterations": 0,
    "test_iterations": 10,
}
MODELS: dict[Any, dict[str, Any]] = {
    DPGPLVM: {"truncation_level": 3},
    BayesianGPLVM: {},
    MRD: {"view_sizes": [2, 4]},
    SVIDPGPLVM: {"truncation_level": 3},
    SVIBayesianGPLVM: {},
    SVIMRD: {"view_sizes": np.array([2, 4])},
}


def make(model: Any = BayesianGPLVM, **options: Any) -> Estimator:
    return Estimator(model, **(OPTIONS | MODELS[model] | options))


@pytest.fixture
def data(rng: np.random.Generator) -> np.ndarray:
    """Data with a different offset and a different scale for each column."""
    return smooth_data(rng, N + 5, D) * np.geomspace(0.01, 100.0, D) + np.linspace(-50.0, 50.0, D)


@pytest.mark.parametrize("model", MODELS)
def test_the_results_are_those_of_the_model_with_the_scale_of_the_data(model: Any, data: np.ndarray) -> None:
    train, test = data[:N], data[N:].copy()
    test[1:3, 4] = np.nan
    test[4, 0] = np.nan
    missing = np.isnan(test)
    estimator = make(model).fit(train)
    trained, mean, scale = estimator.model_, estimator.mean_, estimator.scale_
    assert isinstance(trained, model)
    assert estimator.n_features_in_ == D
    np.testing.assert_array_equal(estimator.embedding_, trained.latent_mean.detach().numpy())
    has_views = issubclass(model, MRD | SVIMRD)
    scaled = np.split((test - mean) / scale, [2], axis=1) if has_views else (test - mean) / scale

    latents = trained.predict_new_latent_variables(scaled, iterations=10)
    np.testing.assert_array_equal(estimator.transform(test), latents.latent_mean.numpy())
    log_scales = np.where(missing, 0.0, np.log(scale)).sum()
    assert estimator.score(test) == pytest.approx((float(latents.bound.test_log_likelihood) - log_scales) / len(test))

    with torch.no_grad():
        predicted, _ = trained.predict_observations(latents.latent_mean, torch.zeros_like(latents.latent_mean))
    np.testing.assert_allclose(estimator.inverse_transform(latents.latent_mean), mean + scale * predicted.numpy())

    bound = trained.predict_missing_data(scaled, iterations=10).bound
    moments = (bound.means, bound.variances) if has_views else ([bound.mean], [bound.variance])
    filling, variance = (torch.hstack(values).numpy() for values in moments)
    filled, std = estimator.impute(test, return_std=True)
    np.testing.assert_allclose(filled, np.where(missing, mean + scale * filling, test))
    np.testing.assert_allclose(std, np.where(missing, scale * np.sqrt(variance), 0.0))
    np.testing.assert_array_equal(estimator.impute(test), filled)


def test_groups(data: np.ndarray) -> None:
    for model in (DPGPLVM, SVIDPGPLVM):
        dp = make(model, iterations=1).fit(data)
        assert len(set(dp.groups_)) > 1
        np.testing.assert_array_equal(dp.groups_, dp.model_.assignments.detach().numpy().argmax(axis=1))
    np.testing.assert_array_equal(make(MRD).fit(data).groups_, [0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(make().fit(data).groups_, np.zeros(D))


@pytest.mark.parametrize("model", [BayesianGPLVM, MRD])
def test_unit_of_the_data_changes_only_the_density(model: Any, data: np.ndarray) -> None:
    """With other units, the standardised data is the same. The log density changes by the log of the scale."""
    train, test = data[:N], data[N:].copy()
    test[0, 1] = np.nan
    first, second = make(model).fit(train), make(model).fit(1000.0 * train - 7.0)
    np.testing.assert_allclose(first.transform(test), second.transform(1000.0 * test - 7.0), rtol=1e-3, atol=1e-3)
    observed = np.count_nonzero(~np.isnan(test)) / len(test)
    change = first.score(test) - second.score(1000.0 * test - 7.0)
    assert change == pytest.approx(observed * np.log(1000.0), rel=1e-3)


def test_estimator_does_the_restarts_and_the_moves(data: np.ndarray) -> None:
    estimator = make(DPGPLVM, seed=3).fit(data)
    scaled = (data - data.mean(axis=0)) / data.std(axis=0)
    restarts = fit_restarts(lambda seed: DPGPLVM(scaled, Q, 6, 3, seed=seed), [3, 4], 15)
    assert estimator.objective_ == pytest.approx(restarts.objective, rel=1e-9)
    assert make(DPGPLVM, seed=3, refine_iterations=10).fit(data).objective_ < estimator.objective_


@pytest.mark.parametrize(("model", "expected"), [(DPGPLVM, [(1500, 5)]), (SVIDPGPLVM, []), (BayesianGPLVM, [])])
def test_default_moves_are_for_the_dp_gp_lvm(
    model: Any, expected: list[tuple[int, int]], data: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr("dp_gp_lvm.estimator.refine", lambda _, steps, seed: calls.append((steps, seed)))
    make(model, refine_iterations=None, seed=5).fit(data)
    assert calls == expected


def test_sequences(data: np.ndarray) -> None:
    times, ids = np.tile(np.arange(10.0), 2), np.repeat([0, 1], 10)
    prior = partial(GPPrior, kernel=ARDMatern32Kernel)
    estimator = make(prior=prior).fit(data[:N], inputs=times, sequence_ids=ids)
    assert estimator.model_.latent_prior.kernel_family is ARDMatern32Kernel
    np.testing.assert_array_equal(estimator.embedding_, estimator.model_.latent_mean.detach().numpy())
    mean, std = estimator.predict([10.0, 11.0, 12.0], [0, 1, 0], return_std=True)
    assert mean.shape == std.shape == (3, D)
    np.testing.assert_array_equal(estimator.predict([10.0, 11.0, 12.0], [0, 1, 0]), mean)
    expected = estimator.model_.predict_from_inputs([10.0, 11.0, 12.0], test_sequence_ids=[0, 1, 0])
    np.testing.assert_allclose(mean, estimator.mean_ + estimator.scale_ * expected.mean.numpy(), rtol=1e-12)
    np.testing.assert_allclose(std, estimator.scale_ * np.sqrt(expected.variance.numpy()), rtol=1e-12)
    new: dict[str, Any] = {"inputs": np.arange(5.0), "sequence_ids": np.full(5, 2)}
    assert estimator.transform(data[N:], **new).shape == (5, Q)
    assert np.isfinite(estimator.score(data[N:], **new))
    assert estimator.impute(np.where(data[N:] > 0.0, data[N:], np.nan), **new).shape == (5, D)


@pytest.mark.parametrize("model", MODELS)
def test_a_time_kernel_for_each_latent_dimension(model: Any, data: np.ndarray) -> None:
    prior = partial(GPPrior, num_latent_dims=Q)
    steps = 5 if issubclass(model, DPGPLVM | SVIDPGPLVM) else 0
    estimator = make(model, prior=prior, refine_iterations=steps).fit(data[:N], inputs=np.arange(N))
    assert estimator.model_.latent_prior.kernel.batch_size == Q
    new: dict[str, Any] = {"inputs": np.arange(N, N + 5)}
    assert estimator.transform(data[N:], **new).shape == (5, Q)
    assert estimator.impute(np.where(data[N:] > 0.0, data[N:], np.nan), **new).shape == (5, D)
    assert estimator.predict(**new).shape == (5, D)
    with pytest.raises(ValueError, match="num_latent_dims=2, but the model has 3 latent dimensions"):
        estimator.set_params(num_latent_dims=3).fit(data[:N], inputs=np.arange(N))


def test_missing_training_data_and_other_likelihoods(data: np.ndarray, rng: np.random.Generator) -> None:
    train = np.where(rng.random(data.shape) < 0.1, np.nan, data)
    estimator = make(SVIBayesianGPLVM).fit(train)
    np.testing.assert_allclose(estimator.mean_, np.nanmean(train, axis=0))
    np.testing.assert_allclose(estimator.scale_, np.nanstd(train, axis=0))
    # Counts keep their values. The real columns of mixed data do not.
    counts = rng.poisson(3.0, data.shape)
    estimator = make(SVIBayesianGPLVM, likelihood=PoissonLikelihood()).fit(counts)
    np.testing.assert_array_equal(estimator.scale_, np.ones(D))
    assert np.all(estimator.inverse_transform(estimator.embedding_) > 0.0)
    mixed = np.hstack([counts[:, :2], data[:, 2:]])
    likelihood = MixedLikelihood([GaussianLikelihood(), PoissonLikelihood()], [range(2, D), range(2)])
    estimator = make(SVIBayesianGPLVM, likelihood=likelihood).fit(mixed)
    np.testing.assert_array_equal(estimator.mean_[:2], np.zeros(2))
    np.testing.assert_allclose(estimator.scale_, [1.0, 1.0, *data[:, 2:].std(axis=0)])


def test_not_standardised_data(data: np.ndarray) -> None:
    estimator = make(standardise=False).fit(data)
    np.testing.assert_array_equal(estimator.mean_, np.zeros(D))
    np.testing.assert_array_equal(estimator.model_.y_train.numpy(), data)


def test_wrong_arguments(data: np.ndarray) -> None:
    times = np.arange(N + 5.0)
    for shape in ((N, D - 1), (N,)):
        with pytest.raises(ValueError, match=r"must have the shape \(N, D\) with D = 6"):
            make(MRD).fit(np.zeros(shape))
    for estimator in (make(MRD, view_sizes=None), make(view_sizes=[2, 4])):
        with pytest.raises(ValueError, match="MRD and SVIMRD need view_sizes"):
            estimator.fit(data)
    with pytest.raises(ValueError, match="sequence ids need the inputs"):
        make().fit(data, sequence_ids=np.zeros(N + 5))
    with pytest.raises(ValueError, match="but not both"):
        make(latent_prior=GPPrior(times)).fit(data, inputs=times)
    with pytest.raises(ValueError, match="finite values, or NaN"):
        make(SVIBayesianGPLVM).fit(np.where(data == data[2, 1], np.inf, data))
    options = {"callback": lambda *_: pytest.fail("The training started.")}
    with pytest.raises(TypeError, match="refine needs a DPGPLVM"):
        make(refine_iterations=5, fit_options=options).fit(data)


def test_new_data_must_have_all_columns(data: np.ndarray) -> None:
    """Without a check, numpy uses one column for all columns."""
    estimator = make().fit(data[:N])
    for method in (estimator.transform, estimator.impute, estimator.score):
        with pytest.raises(ValueError, match=r"must have the shape \(N, D\) with D = 6"):
            method(data[N:, :1])
    with pytest.raises(ValueError, match=r"must have the shape \(N\*, Q\) with Q = 2"):
        estimator.inverse_transform(estimator.embedding_[:, :1])


def test_fit_that_fails_removes_the_old_model(data: np.ndarray) -> None:
    """The old model with the new scale gives wrong predictions."""
    estimator = make().fit(data)
    with pytest.raises(ValueError, match="number of inducing points"):
        estimator.fit(1000.0 * data[:5])
    with pytest.raises(AttributeError, match="model_"):
        estimator.impute(data)
    assert not hasattr(estimator, "objective_")


def test_each_restart_has_its_own_prior(data: np.ndarray) -> None:
    """The training changes the hyperparameters of a prior."""
    times = np.arange(N + 5.0)
    estimator = make(latent_prior=GPPrior(times))
    first = estimator.fit(data).objective_
    assert first == min(estimator.restart_objectives_)
    assert first == make().fit(data, inputs=times).objective_
    assert first == estimator.fit(data).objective_


def test_parameters() -> None:
    estimator = make(DPGPLVM)
    parameters = estimator.get_params()
    assert parameters["model"] is DPGPLVM
    assert parameters["truncation_level"] == 3
    assert "model_options" not in parameters
    assert estimator.set_params(iterations=7, truncation_level=2) is estimator
    assert (estimator.iterations, estimator.model_options["truncation_level"]) == (7, 2)
    cloned = clone(estimator)
    assert cloned is not estimator
    assert cloned.get_params() == estimator.get_params()
    assert "truncation_level=2" in repr(cloned)
    copy.copy(estimator).set_params(truncation_level=4)
    assert estimator.get_params()["truncation_level"] == 2


def test_parameters_of_a_subclass() -> None:
    class Subclass(Estimator):
        def __init__(self, model: Any = BayesianGPLVM, *, extra: int = 1, **options: Any) -> None:
            super().__init__(model, **options)
            self.extra = extra

    estimator = clone(Subclass(extra=5, iterations=7, num_latent_dims=2)).set_params(restarts=1)
    assert (estimator.extra, estimator.iterations, estimator.restarts) == (5, 7, 1)
    assert estimator.model_options == {"num_latent_dims": 2}
    assert repr(estimator).startswith("Subclass(model=")


def test_options_of_the_training(data: np.ndarray) -> None:
    seeds = []
    options = {"optimiser": "adam", "callback": lambda seed, step, objective: seeds.append(seed)}
    estimator = make(fit_options=options).fit(data)
    assert seeds == 15 * [0] + 15 * [1]
    second = make(restarts=1, seed=1, fit_options=options).fit(data)
    assert estimator.restart_objectives_[1] == second.objective_ != estimator.restart_objectives_[0]


def test_tools_of_scikit_learn(data: np.ndarray) -> None:
    pipeline = make_pipeline(StandardScaler(), make())
    assert pipeline.fit_transform(data[:N]).shape == (N, Q)
    assert pipeline.transform(data[N:]).shape == (5, Q)
    GridSearchCV(make(restarts=1), {"num_latent_dims": [1, 2]}, cv=2).fit(data)
