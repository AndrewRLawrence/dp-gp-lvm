"""Tests of the interface in the style of scikit-learn."""

from __future__ import annotations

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
    GPPrior,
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
def test_each_model_works_with_the_scale_of_the_data(model: Any, data: np.ndarray) -> None:
    train, test = data[:N], data[N:].copy()
    estimator = make(model).fit(train)
    assert isinstance(estimator.model_, model)
    assert estimator.n_features_in_ == D
    assert estimator.embedding_.shape == (N, Q)
    assert estimator.transform(test).shape == (5, Q)
    np.testing.assert_array_equal(estimator.embedding_, estimator.model_.latent_mean.detach().numpy())
    # The predictions at the latent means are near the data, on its scale.
    error = (estimator.inverse_transform(estimator.embedding_) - train) / train.std(axis=0)
    assert np.sqrt(np.mean(error**2)) < 1.1

    test[1:3, 4] = np.nan
    test[4, 0] = np.nan
    filled, std = estimator.impute(test, return_std=True)
    missing = np.isnan(test)
    np.testing.assert_array_equal(filled[~missing], test[~missing])
    np.testing.assert_array_equal(estimator.impute(test), filled)
    assert np.all(std[missing] > 0.0)
    assert np.all(std[~missing] == 0.0)
    assert np.all(np.abs(filled - train.mean(axis=0))[missing] < 5.0 * train.std(axis=0)[np.nonzero(missing)[1]])


def test_groups(data: np.ndarray) -> None:
    dp = make(DPGPLVM).fit(data)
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


@pytest.mark.parametrize(("model", "steps"), [(DPGPLVM, 1500), (BayesianGPLVM, None)])
def test_default_moves_are_for_the_dp_gp_lvm(
    model: Any, steps: int | None, data: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr("dp_gp_lvm.estimator.refine", lambda _, steps, seed: calls.append(steps))
    make(model, refine_iterations=None).fit(data)
    assert calls == ([] if steps is None else [steps])


def test_sequences(data: np.ndarray) -> None:
    times, ids = np.tile(np.arange(10.0), 2), np.repeat([0, 1], 10)
    prior = partial(GPPrior, kernel=ARDMatern32Kernel)
    estimator = make(prior=prior).fit(data[:N], inputs=times, sequence_ids=ids)
    assert estimator.model_.latent_prior.kernel_family is ARDMatern32Kernel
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


def test_missing_training_data_and_other_likelihoods(data: np.ndarray, rng: np.random.Generator) -> None:
    train = np.where(rng.random(data.shape) < 0.1, np.nan, data)
    estimator = make(SVIBayesianGPLVM).fit(train)
    np.testing.assert_allclose(estimator.mean_, np.nanmean(train, axis=0))
    np.testing.assert_allclose(estimator.scale_, np.nanstd(train, axis=0))
    counts = rng.poisson(3.0, data.shape)
    with pytest.raises(ValueError, match="PoissonLikelihood must have values from 0"):
        make(SVIBayesianGPLVM, likelihood=PoissonLikelihood()).fit(counts)
    estimator = make(SVIBayesianGPLVM, likelihood=PoissonLikelihood(), standardise=False).fit(counts)
    assert np.all(estimator.scale_ == 1.0)
    assert np.all(estimator.inverse_transform(estimator.embedding_) > 0.0)


@pytest.mark.parametrize("shape", [(20, 5), (20,)])
def test_shape_of_the_data_must_agree_with_the_view_sizes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"must have the shape \(N, D\) with D = 6"):
        make(MRD).fit(np.zeros(shape))


def test_parameters() -> None:
    estimator = make(DPGPLVM)
    parameters = estimator.get_params()
    assert parameters["model"] is DPGPLVM
    assert parameters["truncation_level"] == 3
    assert "model_options" not in parameters
    assert estimator.set_params(iterations=7, truncation_level=2) is estimator
    assert (estimator.iterations, estimator.model_options["truncation_level"]) == (7, 2)
    copy = clone(estimator)
    assert copy is not estimator
    assert copy.get_params() == estimator.get_params()
    assert "truncation_level=2" in repr(copy)


def test_tools_of_scikit_learn(data: np.ndarray) -> None:
    pipeline = make_pipeline(StandardScaler(), make())
    assert pipeline.fit_transform(data[:N]).shape == (N, Q)
    assert pipeline.transform(data[N:]).shape == (5, Q)
    search = GridSearchCV(make(restarts=1), {"num_latent_dims": [1, 2]}, cv=2).fit(data)
    assert search.best_params_["num_latent_dims"] in (1, 2)
    assert torch.is_tensor(search.best_estimator_.model_.x_mean)
