"""Tests of the prediction API: q(X*) optimisation, predictive shapes, and input checks."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import randomise
from synthetic import smooth_data, standardise

from dp_gp_lvm import DPGPLVM, MRD, BayesianGPLVM, LatentPrediction, MissingDataPrediction, fit
from dp_gp_lvm._init import pca_latent_init
from dp_gp_lvm.optim import OptimiserName, minimise
from dp_gp_lvm.prediction import TestLatents, frozen, optimise_test_latents

N, N_TEST, D, D_OBS, M, Q, T = 20, 5, 6, 4, 5, 2, 3


@pytest.fixture
def data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = smooth_data(rng, N + N_TEST, D)
    return y[:N], y[N:]


def models(y: np.ndarray) -> list[BayesianGPLVM | DPGPLVM]:
    return [
        BayesianGPLVM(y, Q, M, seed=0),
        DPGPLVM(y, Q, M, T, seed=0),
        DPGPLVM(y, Q, M, T, expectation="mixture", seed=0),
    ]


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("optimiser", ["adam-lbfgs", "adam", "legacy"])
def test_predict_missing_data(data: tuple[np.ndarray, np.ndarray], index: int, optimiser: OptimiserName) -> None:
    y_train, y_test = data
    model = models(y_train)[index]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = model.predict_missing_data(y_test[:, :D_OBS], iterations=15, optimiser=optimiser)
    assert isinstance(result, MissingDataPrediction)
    assert result.latent_mean.shape == result.latent_variance.shape == (N_TEST, Q)
    assert result.bound.mean.shape == (N_TEST, D - D_OBS)
    assert result.bound.covariance.shape == (D - D_OBS, N_TEST, N_TEST)
    # L-BFGS can stop early. The Adam optimisers do all steps.
    assert 0 < len(result.history) <= 15 if optimiser == "adam-lbfgs" else len(result.history) == 15
    assert result.history[-1] > result.history[0]
    # Prediction must not change the model.
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("optimiser", ["adam-lbfgs", "adam", "legacy"])
def test_the_fit_of_the_test_latents_uses_its_arguments(optimiser: OptimiserName) -> None:
    """The training points start at their optimum, so the Adam steps of "adam-lbfgs" do not move them."""
    means: list[torch.Tensor] = []

    def bound(mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
        means.append(mean.detach().clone())
        return -(mean - 1.0).pow(2).sum() - variance.sum()

    test, train = torch.zeros(2, Q, dtype=torch.float64), torch.zeros(3, Q, dtype=torch.float64)
    first, second = (TestLatents(test, test, train, train) for _ in range(2))
    history = optimise_test_latents(bound, first, iterations=5, learning_rate=0.3, optimiser=optimiser)
    assert torch.equal(means[1][:3], train) == (optimiser == "adam-lbfgs")
    adam_parameters = [second.mean, second.variance_raw]
    objective = lambda: -bound(second.free_mean, second.free_variance)  # noqa: E731
    expected = minimise(objective, second.parameters(), 5, 0.3, optimiser=optimiser, adam_parameters=adam_parameters)
    assert history == [-value for value in expected]


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("use_pca", [False, True])
def test_predict_new_latent_variables(data: tuple[np.ndarray, np.ndarray], index: int, use_pca: bool) -> None:
    y_train, y_test = data
    model = models(y_train)[index]
    result = model.predict_new_latent_variables(y_test, iterations=10, use_pca=use_pca)
    assert isinstance(result, LatentPrediction)
    assert result.latent_mean.shape == (N_TEST, Q)
    assert torch.isfinite(result.bound.test_log_likelihood)
    assert torch.isfinite(result.bound.lower_bound)
    assert result.history[-1] > result.history[0]


def test_mrd_predictions(data: tuple[np.ndarray, np.ndarray]) -> None:
    y_train, y_test = data
    mrd = MRD([y_train[:, :D_OBS], y_train[:, D_OBS:]], Q, M, seed=0)
    new = mrd.predict_new_latent_variables([y_test[:, :D_OBS], y_test[:, D_OBS:]], iterations=5)
    assert torch.isfinite(new.bound.test_log_likelihood)
    missing = mrd.predict_missing_data([y_test[:, :D_OBS]], iterations=5, use_pca=False)
    means, covariances = missing.bound.means, missing.bound.covariances
    assert [m.shape for m in means] == [(N_TEST, D - D_OBS)]
    assert [c.shape for c in covariances] == [(D - D_OBS, N_TEST, N_TEST)]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_the_two_forms_of_missing_data_give_the_same_result(data: tuple[np.ndarray, np.ndarray], index: int) -> None:
    """The first columns, or all columns with NaN. A prediction has a fixed seed, so a second call is the same too."""
    y_train, y_test = data
    model = models(y_train)[index]
    state = model._rng.bit_generator.state
    first = model.predict_missing_data(y_test[:, :D_OBS], iterations=10)
    with_nan = y_test.copy()
    with_nan[:, D_OBS:] = np.nan
    second = model.predict_missing_data(with_nan, iterations=10)
    assert first.history == second.history
    torch.testing.assert_close(first.bound.mean, second.bound.mean[:, D_OBS:], rtol=0.0, atol=0.0)
    torch.testing.assert_close(first.bound.variance, second.bound.variance[:, D_OBS:], rtol=0.0, atol=0.0)
    assert model._rng.bit_generator.state == state


def test_test_points_start_at_the_nearest_training_points(
    data: tuple[np.ndarray, np.ndarray], rng: np.random.Generator
) -> None:
    model = BayesianGPLVM(data[0], Q, M, seed=0)
    randomise(model, rng)
    wide, narrow = model._initial_test_latents(model.y_train, model.y_train[:3])
    torch.testing.assert_close(wide.mean, model.x_mean[:3], atol=0.05, rtol=0.0)
    assert torch.equal(narrow.mean, wide.mean)
    torch.testing.assert_close(wide.variance, torch.ones_like(wide.variance))
    assert torch.equal(narrow.variance_raw, model.x_covar_raw[:3])


def test_a_fit_of_test_data_keeps_the_better_start(
    data: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    y_train, y_test = data
    model = BayesianGPLVM(y_train, Q, M, seed=0)
    fit(model, 50)
    starts = model._initial_test_latents
    fits = []
    for index in (0, 1):
        monkeypatch.setattr(model, "_initial_test_latents", lambda *args, i=index, **kw: [starts(*args, **kw)[i]])
        fits.append(model.predict_new_latent_variables(y_test, iterations=5))
    monkeypatch.undo()
    best = max(fits, key=lambda result: float(result.bound.lower_bound))
    assert fits[0].history != fits[1].history
    assert model.predict_new_latent_variables(y_test, iterations=5).history == best.history


def test_a_fit_of_test_data_can_fail_from_one_start(
    data: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With little noise, a Cholesky factorisation can fail. NaN in the start has the same effect here."""
    y_train, y_test = data
    model = BayesianGPLVM(y_train, Q, M, seed=0)
    good = model._initial_test_latents(model.y_train, torch.as_tensor(y_test))[1]
    bad = TestLatents(torch.full_like(good.mean, torch.nan), good.variance_raw)
    monkeypatch.setattr(model, "_initial_test_latents", lambda *args, **kwargs: [bad, good])
    assert np.isfinite(model.predict_new_latent_variables(y_test, iterations=5).history).all()
    monkeypatch.setattr(model, "_initial_test_latents", lambda *args, **kwargs: [bad, bad])
    with pytest.raises(torch.linalg.LinAlgError):
        model.predict_new_latent_variables(y_test, iterations=5)
    assert all(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("family", [BayesianGPLVM, DPGPLVM])
def test_missing_data_with_little_noise_are_accurate(family: type[BayesianGPLVM | DPGPLVM]) -> None:
    """The bound has many local optima here. From the start with the variances 1, the error can be more than 1."""
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(-2.0, 2.0, 40))[:, None]
    functions = np.sin(rng.uniform(0.5, 2.0, 8) * x + rng.uniform(0.0, 6.0, 8))
    y = standardise(functions + 0.01 * rng.standard_normal((40, 8)))
    is_test = np.arange(40) % 4 == 2
    model = family(y[~is_test], 2, 10, seed=0)
    fit(model, 200)
    prediction = model.predict_missing_data(y[is_test, :4], iterations=200)
    assert np.sqrt(np.mean((prediction.bound.mean.numpy() - y[is_test, 4:]) ** 2)) < 0.1


def test_pca_start_uses_the_columns_without_missing_values(data: tuple[np.ndarray, np.ndarray]) -> None:
    y_train, y_test = data
    model = BayesianGPLVM(y_train, Q, M, seed=0)
    y = torch.as_tensor(y_test.copy())
    y[0, 1] = torch.nan
    (initial,) = model._initial_test_latents(model.y_train, y, use_pca=True)
    expected = pca_latent_init(y_test[:, [0, 2, 3, 4, 5]], Q)
    np.testing.assert_allclose(initial.mean.detach().numpy(), expected, rtol=1e-12)
    torch.testing.assert_close(initial.variance, torch.ones_like(initial.variance))


def test_frozen_restores_gradient_flags(data: tuple[np.ndarray, np.ndarray]) -> None:
    model = BayesianGPLVM(data[0], Q, M, seed=0)
    model.x_u.requires_grad_(False)
    with frozen(model.parameters()):
        assert not any(p.requires_grad for p in model.parameters())
    assert not model.x_u.requires_grad
    assert model.x_mean.requires_grad


def test_invalid_test_data_raise(data: tuple[np.ndarray, np.ndarray]) -> None:
    y_train, y_test = data
    for model in models(y_train):
        with pytest.raises(ValueError, match="with not more than 6 columns"):
            model.predict_missing_data(np.zeros((N_TEST, D + 1)), iterations=1)
        with pytest.raises(ValueError, match="with 6 columns"):
            model.predict_new_latent_variables(y_test[:, :D_OBS], iterations=1)
        with pytest.raises(ValueError, match="observed value"):
            model.predict_missing_data(np.full((N_TEST, D), np.nan), iterations=1)


def test_invalid_mrd_views_raise(data: tuple[np.ndarray, np.ndarray]) -> None:
    y_train, y_test = data
    mrd = MRD([y_train[:, :D_OBS], y_train[:, D_OBS:]], Q, M, seed=0)
    mean, var = torch.zeros(N_TEST, Q, dtype=torch.float64), torch.ones(N_TEST, Q, dtype=torch.float64)
    with pytest.raises(ValueError, match="one or more test views"):
        mrd.missing_data_bound([], mean, var)
    with pytest.raises(ValueError, match="same as the number of training views"):
        mrd.new_data_bound([y_test[:, :D_OBS]], mean, var)
    with pytest.raises(ValueError, match="same number of test points"):
        mrd.new_data_bound([y_test[:, :D_OBS], y_test[:-1, D_OBS:]], mean, var)
    with pytest.raises(ValueError, match="same number of dimensions"):
        mrd.new_data_bound([y_test[:, :2], y_test[:, 2:]], mean, var)
