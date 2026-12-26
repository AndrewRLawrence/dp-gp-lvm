"""Tests of :func:`dp_gp_lvm.used_latent_dims`."""

from __future__ import annotations

import copy
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from helpers import copy_

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    ARDLinearKernel,
    BayesianGPLVM,
    GPPrior,
    SVIBayesianGPLVM,
    fit,
    used_latent_dims,
)
from dp_gp_lvm._numerics import inverse_softplus
from dp_gp_lvm.svi import SVIModel

type Model = BayesianGPLVM | MRD | DPGPLVM | SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM

N = 60
TIMES = np.linspace(0.0, 1.0, N)
MODELS: dict[str, Callable[[np.ndarray], Model]] = {
    "BayesianGPLVM": lambda y: BayesianGPLVM(y, 4, 8, seed=0),
    "GPPrior": lambda y: BayesianGPLVM(y, 4, 8, seed=0, latent_prior=GPPrior(TIMES)),
    "MRD": lambda y: MRD([y[:, :5], y[:, 5:]], 4, 8, seed=0),
    "DPGPLVM": lambda y: DPGPLVM(y, 4, 8, 3, seed=0),
    "mixture": lambda y: DPGPLVM(y, 4, 8, 3, expectation="mixture", seed=0),
    "SVIBayesianGPLVM": lambda y: SVIBayesianGPLVM(y, 4, 8, seed=0),
    "SVIMRD": lambda y: SVIMRD([y[:, :5], y[:, 5:]], 4, 8, seed=0),
    "SVIDPGPLVM": lambda y: SVIDPGPLVM(y, 4, 8, 3, seed=0),
}


def plane(rng: np.random.Generator) -> np.ndarray:
    """Return data of the shape ``(N, 10)`` that depend on two smooth latent curves, with equal noise in each column."""
    curves = np.stack([np.sin(2.0 * np.pi * TIMES), np.cos(2.0 * np.pi * TIMES)], axis=1)
    y = curves @ rng.standard_normal((2, 10))
    return (y - y.mean(axis=0)) / y.std(axis=0) + 0.1 * rng.standard_normal(y.shape)


@pytest.mark.parametrize(
    ("threshold", "expected"), [(None, [0, 2, 1]), (0.0, [0, 2, 1]), (0.3, [0, 2]), (0.5, [0]), (0.95, [])]
)
def test_the_relevance_of_known_predictions(threshold: float | None, expected: list[int]) -> None:
    """The latent dimensions change 0.9, 0.1, 0.4, and 0 of the variance of an observed dimension."""
    points = torch.cartesian_prod(*4 * [torch.tensor([2.0, 4.0], dtype=torch.float64)])  # Each variance is 1.

    def predict_observations(points: torch.Tensor, variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert not variance.any()
        mean = torch.stack([3.0 * points[:, 0], points[:, 1] - 2.0 * points[:, 2]], dim=1)  # The variances are 9 and 5.
        return mean, torch.tensor([1.0, 5.0], dtype=torch.float64).expand_as(mean)

    model: Any = SimpleNamespace(latent_mean=points, predict_observations=predict_observations)
    used = used_latent_dims(model) if threshold is None else used_latent_dims(model, threshold)
    np.testing.assert_array_equal(used, expected)


@pytest.mark.parametrize("name", MODELS)
def test_each_model(name: str, rng: np.random.Generator) -> None:
    """The latent dimensions 0 and 2 have the two curves of the data. The means of the other two are constant."""
    model = MODELS[name](plane(rng))
    copy_(model.x_mean, model.x_mean[:, [0, 3, 1, 3]] * torch.tensor([1.0, 0.0, 1.0, 0.0]))
    if isinstance(model, SVIModel):
        model.optimise_inducing_distribution()
    assert sorted(used_latent_dims(model)) == [0, 2]


def test_a_small_ard_weight_can_be_a_linear_effect(rng: np.random.Generator) -> None:
    """The latent dimensions 1 and 2 have the same small ARD weight, but only dimension 1 changes the data."""
    x = rng.standard_normal((N, 3))
    y = np.stack([np.sin(2.0 * x[:, 0]), np.cos(2.0 * x[:, 0]), x[:, 1], -x[:, 1]], axis=1)
    model = BayesianGPLVM(y + 0.01 * rng.standard_normal(y.shape), 3, 30, seed=0)
    copy_(model.x_mean, torch.as_tensor(x))
    copy_(model.x_u, torch.as_tensor(x[:30]))
    copy_(model.x_covar_raw, torch.as_tensor(inverse_softplus(1e-6, x.shape)))
    # The prior variance of a slope is the ARD weight times the signal variance: 1 for the dimensions 1 and 2.
    for raw, values in zip(model.kernel_raw, [[4.0, 1e-4, 1e-4], [1e4], [1e4]], strict=True):
        copy_(raw, torch.as_tensor(np.array([[inverse_softplus(value, (1,))[0] for value in values]])))
    np.testing.assert_array_equal(used_latent_dims(model), [0, 1])


def bound(model: SVIBayesianGPLVM) -> float:
    """Return the lower bound without the log density of the hyperparameters."""
    model.optimise_inducing_distribution()
    return (model.elbo() - model.hyperprior_log_likelihood()).item()


def test_a_trained_model_uses_the_dimensions_of_the_data(rng: np.random.Generator) -> None:
    """The bound is much lower without a used dimension. Without one of the other dimensions, it is not lower."""
    model = SVIBayesianGPLVM(plane(rng), 4, 4, kernel=ARDLinearKernel, seed=0)
    fit(model, 300, 0.05)
    used = used_latent_dims(model)
    assert len(used) == 2
    before = bound(model)
    for dimension in range(4):
        changed = copy.deepcopy(model)
        with torch.no_grad():
            changed.x_mean[:, dimension] = 0.0
            changed.x_covar_raw[:, dimension] = float(inverse_softplus(1.0))
            changed.kernel_raw["ard_weights"][:, dimension] = -30.0
        difference = bound(changed) - before
        assert difference < -1000.0 if dimension in used else difference > 0.0


def test_no_dimension_is_used_for_noise(rng: np.random.Generator) -> None:
    model = BayesianGPLVM(rng.standard_normal((N, 10)), 4, 8, seed=0)
    fit(model, 300, 0.05)
    assert len(used_latent_dims(model)) == 0


@pytest.mark.parametrize("threshold", [-0.1, 1.0, float("nan")])
def test_the_threshold_must_be_valid(threshold: float, rng: np.random.Generator) -> None:
    with pytest.raises(ValueError, match="threshold must be"):
        used_latent_dims(MODELS["BayesianGPLVM"](plane(rng)), threshold)
