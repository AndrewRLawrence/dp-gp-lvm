"""Tests of the test bounds and the predictive distributions against the formulas of the papers.

The sources are Titsias and Lawrence (2010) [C], Damianou et al. (2016) [J], and Lawrence et al. (2019) [P].
``docs/legacy-quirks.md`` gives the item numbers of the legacy bugs that these tests cover.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import oracles
import pytest
import torch
from helpers import kernel_columns, matching_dp_gp_lvm, randomise
from synthetic import smooth_data

from dp_gp_lvm import DPGPLVM, MRD, BayesianGPLVM, ConstantMean, LinearMean
from dp_gp_lvm.means import PsiMeanFunction

N, N_TEST, D, D_OBS, M, Q, T = 15, 4, 5, 3, 4, 2, 3

type MeanFamily = type[PsiMeanFunction] | None

#: Each formula must also apply to a model with a mean function. ``None`` is the zero mean of the papers.
with_each_mean = pytest.mark.parametrize(
    "mean_function", [None, ConstantMean, LinearMean], ids=["zero", "constant", "linear"]
)


@pytest.fixture
def data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = smooth_data(rng, N + N_TEST, D)
    return y[:N], y[N:]


@pytest.fixture
def test_latents(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.as_tensor(rng.standard_normal((N_TEST, Q)), dtype=torch.float64)
    variance = torch.as_tensor(rng.uniform(0.05, 0.5, (N_TEST, Q)), dtype=torch.float64)
    return mean, variance


def numpy_latents(model) -> tuple[np.ndarray, np.ndarray]:
    return model.latent_mean.detach().numpy(), model.latent_variance.detach().numpy()


def make_model(
    name: str, y_train: np.ndarray, rng: np.random.Generator, mean_function: MeanFamily = None
) -> BayesianGPLVM | MRD | DPGPLVM:
    """Return a model with parameters away from their initial values. MRD has two views, split at ``D_OBS``."""
    views = [y_train[:, :D_OBS], y_train[:, D_OBS:]]
    models = {
        "bgplvm": lambda: BayesianGPLVM(y_train, Q, M, mean_function=mean_function, seed=0),
        "mrd": lambda: MRD(views, Q, M, mean_function=mean_function, seed=0),
        "dp_gp_lvm": lambda: DPGPLVM(y_train, Q, M, T, mean_function=mean_function, seed=0),
        "mixture": lambda: DPGPLVM(y_train, Q, M, T, expectation="mixture", mean_function=mean_function, seed=0),
    }
    model = models[name]()
    randomise(model, rng)
    return model


@with_each_mean
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_lower_bound_is_the_bound_of_the_augmented_data(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    name: str,
    missing: bool,
    mean_function: MeanFamily,
) -> None:
    """Items 5 and 7: [J] section 4.1 and eq. (52) use one collapsed bound on the augmented data (Y, Y*).

    The unobserved dimensions keep their training terms. DP-GP-LVM has one term for each dimension ([P] eq. 18).
    """
    y_train, y_test = data
    model = make_model(name, y_train, rng, mean_function)
    mean, variance = test_latents
    y_observed = y_test[:, :D_OBS] if missing else y_test
    with torch.no_grad():
        if isinstance(model, MRD):
            views = [y_test[:, :D_OBS]] if missing else [y_test[:, :D_OBS], y_test[:, D_OBS:]]
            bound = (
                model.missing_data_bound(views, mean, variance)
                if missing
                else model.new_data_bound(views, mean, variance)
            )
        elif missing:
            bound = model.missing_data_bound(y_observed, mean, variance)
        else:
            bound = model.new_data_bound(y_observed, mean, variance)
    x_mean, x_var = numpy_latents(model)
    expected = oracles.augmented_bound(
        y_train, x_mean, x_var, y_observed, mean.numpy(), variance.numpy(), kernel_columns(model)
    )
    np.testing.assert_allclose(bound.lower_bound.item(), expected, rtol=1e-9)


@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_each_test_point_can_have_different_missing_values(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    name: str,
) -> None:
    """Each observed dimension has one bound on the training points and on the test points at which it has a value."""
    y_train, y_test = data
    missing = np.array([[0, 1, 0, 1, 1], [0, 1, 0, 0, 1], [1, 0, 0, 1, 1], [0, 0, 0, 1, 1]], dtype=bool)
    y_test = np.where(missing, np.nan, y_test)
    model = make_model(name, y_train, rng)
    y: Any = [y_test[:, :D_OBS], y_test[:, D_OBS:]] if name == "mrd" else y_test
    with torch.no_grad():
        bound: Any = model.missing_data_bound(y, *test_latents)
        assert model.new_data_bound(y, *test_latents).lower_bound == bound.lower_bound
        mean, variance = model.predict_observations(*test_latents)
    latents = tuple(value.numpy() for value in test_latents)
    expected = oracles.augmented_bound(y_train, *numpy_latents(model), y_test, *latents, kernel_columns(model))
    np.testing.assert_allclose(bound.lower_bound.item(), expected, rtol=1e-9)
    # With all columns in the test data, the model predicts all columns.
    means, variances = (bound.means, bound.variances) if name == "mrd" else ([bound.mean], [bound.variance])
    torch.testing.assert_close(torch.hstack(means), mean, rtol=0.0, atol=0.0)
    torch.testing.assert_close(torch.hstack(variances), variance, rtol=0.0, atol=0.0)


@with_each_mean
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm", "mixture"])
def test_predictions_at_points_without_uncertainty(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    name: str,
    mean_function: MeanFamily,
) -> None:
    """The fast formula gives the results of the general formula, which the model uses if one point has a variance."""
    model = make_model(name, data[0], rng, mean_function)
    points, variance = test_latents[0], torch.zeros_like(test_latents[1])
    with torch.no_grad():
        fast = model.predict_observations(points, variance)
        variance[-1] = 0.1
        general = model.predict_observations(points, variance)
    for value, expected in zip(fast, general, strict=True):
        torch.testing.assert_close(value[:-1], expected[:-1], rtol=1e-10, atol=0.0)
        assert not torch.isclose(value[-1], expected[-1]).any()


@with_each_mean
def test_mixture_predictions_are_moments_of_the_mixture_of_the_atoms(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    mean_function: MeanFamily,
) -> None:
    """The bound is ``Σ_d Σ_t φ_dt F_d(θ_t)``, and the prediction of dimension ``d`` is a mixture with weights φ_d."""
    y_train, y_test = data
    model = make_model("mixture", y_train, rng, mean_function)
    assert isinstance(model, DPGPLVM)
    with torch.no_grad():
        bound = model.missing_data_bound(y_test[:, :D_OBS], *test_latents)
        predicted_mean, predicted_variance = model.predict_observations(*test_latents)
    phi, x_u = model.assignments.detach().numpy(), model.x_u.detach().numpy()
    gamma, alpha, beta = (atoms.detach().numpy() for atoms in model.dp_atoms)
    v = [None] * T if model.mean_function is None else model.mean_function.weight_variances.detach().numpy()
    latents, test = numpy_latents(model), tuple(value.numpy() for value in test_latents)
    kl = oracles.kl_standard_normal(*latents) + oracles.kl_standard_normal(*test)
    expected, moments = -kl, []
    for t in range(T):
        kernel = (x_u, gamma[t], alpha[t, 0], beta[t, 0], v[t])
        for d in range(D):
            y = np.concatenate([y_train[:, d], y_test[:, d] if d < D_OBS else []])[:, None]
            points = [np.vstack(values)[: len(y)] for values in zip(latents, test, strict=True)]
            expected += phi[d, t] * oracles.free_energy(y, *points, *kernel)
        moments.append(oracles.predictive_moments(y_train, *latents, *kernel, *test))
    np.testing.assert_allclose(bound.lower_bound.item(), expected, rtol=1e-9)
    mean = sum(phi[:, t] * moments[t][0] for t in range(T))
    second = sum(phi[:, t] * (moments[t][1] + moments[t][0] ** 2) for t in range(T))
    np.testing.assert_allclose(predicted_mean.numpy(), mean, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(predicted_variance.numpy(), second - mean**2, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(bound.mean, predicted_mean[:, D_OBS:], rtol=0.0, atol=0.0)


@with_each_mean
def test_dp_gp_lvm_with_one_component_has_the_test_bounds_of_the_bayesian_gplvm(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    mean_function: MeanFamily,
) -> None:
    """[P] section 3.1: with one DP component, DP-GP-LVM is the Bayesian GP-LVM. This includes the test bounds."""
    y_train, y_test = data
    bgplvm = BayesianGPLVM(y_train, Q, M, mean_function=mean_function, seed=0)
    randomise(bgplvm, rng)
    model = matching_dp_gp_lvm(bgplvm, y_train)
    mean, variance = test_latents
    with torch.no_grad():
        for method, y in (("new_data_bound", y_test), ("missing_data_bound", y_test[:, :D_OBS])):
            expected = getattr(bgplvm, method)(y, mean, variance)
            actual = getattr(model, method)(y, mean, variance)
            torch.testing.assert_close(actual.lower_bound, expected.lower_bound, rtol=1e-12, atol=1e-9)
        torch.testing.assert_close(
            model.new_data_bound(y_test, mean, variance).test_log_likelihood,
            bgplvm.new_data_bound(y_test, mean, variance).test_log_likelihood,
            rtol=1e-10,
            atol=1e-9,
        )
        expected = bgplvm.missing_data_bound(y_test[:, :D_OBS], mean, variance)
        actual = model.missing_data_bound(y_test[:, :D_OBS], mean, variance)
    torch.testing.assert_close(actual.mean, expected.mean, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(actual.covariance, expected.covariance, rtol=1e-10, atol=1e-12)


def test_mrd_predicts_each_view_with_its_own_kernel(
    data: tuple[np.ndarray, np.ndarray], test_latents: tuple[torch.Tensor, torch.Tensor], rng: np.random.Generator
) -> None:
    """Item 6: each unobserved view has its own kernel, inducing inputs, and training term, as in [C] section 4."""
    y_train, y_test = data
    model = MRD([y_train[:, :2], y_train[:, 2:4], y_train[:, 4:]], Q, M, seed=0)
    randomise(model, rng)
    mean, variance = test_latents
    with torch.no_grad():
        bound = model.missing_data_bound([y_test[:, :2]], mean, variance)
    x_mean, x_var = numpy_latents(model)
    columns = kernel_columns(model)
    for view, (start, stop) in enumerate([(2, 4), (4, 5)], start=1):
        expected_mean, _ = oracles.predictive_moments(
            y_train[:, start:stop], x_mean, x_var, *columns[start], mean.numpy(), variance.numpy()
        )
        np.testing.assert_allclose(bound.means[view - 1].numpy(), expected_mean, rtol=1e-8, atol=1e-10)


def _predict(
    model, y_test: np.ndarray, mean: torch.Tensor, variance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        if isinstance(model, MRD):
            bound = model.missing_data_bound([y_test[:, :D_OBS]], mean, variance)
            return bound.means[0], bound.covariances[0]
        bound = model.missing_data_bound(y_test[:, :D_OBS], mean, variance)
        return bound.mean, bound.covariance


@with_each_mean
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_predictive_variance_of_each_test_point(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    name: str,
    mean_function: MeanFamily,
) -> None:
    """Item 2: the formula of [C] section 4 and [J] eq. (41) is for one test point. Apply it to each test point."""
    y_train, y_test = data
    model = make_model(name, y_train, rng, mean_function)
    mean, variance = test_latents
    predicted_mean, covariance = _predict(model, y_test, mean, variance)
    assert covariance.shape == (D - D_OBS, N_TEST, N_TEST)
    diagonal = torch.diagonal(covariance, dim1=-2, dim2=-1)
    torch.testing.assert_close(covariance, torch.diag_embed(diagonal), rtol=0.0, atol=0.0)
    x_mean, x_var = numpy_latents(model)
    columns = kernel_columns(model)
    # The Bayesian GP-LVM and MRD use one kernel for all unobserved dimensions. DP-GP-LVM uses one for each dimension.
    groups = [range(D_OBS, D)] if name != "dp_gp_lvm" else [[d] for d in range(D_OBS, D)]
    for dims in groups:
        expected_mean, expected_variance = oracles.predictive_moments(
            y_train[:, list(dims)], x_mean, x_var, *columns[dims[0]], mean.numpy(), variance.numpy()
        )
        columns_u = [d - D_OBS for d in dims]
        np.testing.assert_allclose(predicted_mean[:, columns_u].numpy(), expected_mean, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(diagonal[columns_u].T.numpy(), expected_variance, rtol=1e-8)


@with_each_mean
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_predictions_with_some_test_points_at_a_time_are_the_same(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    name: str,
    mean_function: MeanFamily,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The predictions of all points in one step have the values and the gradients of one step for each point."""
    model = make_model(name, data[0], rng, mean_function)
    inputs = [*(value.requires_grad_() for value in test_latents), *model.parameters()]
    results = []
    for elements in (2**18, 1):
        monkeypatch.setattr("dp_gp_lvm._bound.PSI_2_ELEMENTS", elements)
        mean, variance = model.predict_observations(*test_latents)
        gradients = torch.autograd.grad(mean.sum() + variance.sum(), inputs, allow_unused=True)
        results.append([mean, variance, *(gradient for gradient in gradients if gradient is not None)])
    assert len(results[0]) == len(results[1]) > 2 + len(test_latents)
    for together, separate in zip(*results, strict=True):
        torch.testing.assert_close(together, separate, rtol=1e-11, atol=1e-12)


@with_each_mean
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_test_log_likelihood_is_the_difference_of_the_lower_bounds(
    data: tuple[np.ndarray, np.ndarray],
    test_latents: tuple[torch.Tensor, torch.Tensor],
    rng: np.random.Generator,
    name: str,
    mean_function: MeanFamily,
) -> None:
    """Item 3: [C] eq. (20) and [J] eq. (36) give log p(Y*|Y) ≈ F(q(X, X*)) - F(q(X)) for all models."""
    y_train, y_test = data
    mean, variance = test_latents
    model = make_model(name, y_train, rng, mean_function)
    y: Any = [y_test[:, :D_OBS], y_test[:, D_OBS:]] if name == "mrd" else y_test
    with torch.no_grad():
        bound = model.new_data_bound(y, mean, variance)
    x_mean, x_var = numpy_latents(model)
    training_bound = oracles.training_bound(y_train, x_mean, x_var, kernel_columns(model))
    np.testing.assert_allclose(bound.test_log_likelihood.item(), bound.lower_bound.item() - training_bound, rtol=1e-9)


@with_each_mean
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_test_bound_gradients_match_finite_differences(
    data: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    name: str,
    missing: bool,
    mean_function: MeanFamily,
) -> None:
    """The q(X*) fit uses the gradients of the augmented bound with respect to the means and the variances."""
    y_train, y_test = data
    model = make_model(name, y_train[:8], rng, mean_function)
    y: Any = y_test[:2, :D_OBS] if missing else y_test[:2]
    if isinstance(model, MRD):
        y = [y_test[:2, :D_OBS]] if missing else [y_test[:2, :D_OBS], y_test[:2, D_OBS:]]
    bound: Any = model.missing_data_bound if missing else model.new_data_bound
    mean = torch.as_tensor(rng.standard_normal((2, Q)), dtype=torch.float64).requires_grad_(True)
    raw = torch.as_tensor(rng.standard_normal((2, Q)), dtype=torch.float64).requires_grad_(True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert torch.autograd.gradcheck(lambda m, r: bound(y, m, torch.nn.functional.softplus(r)).lower_bound, (mean, raw))
