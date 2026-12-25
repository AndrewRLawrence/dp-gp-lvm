"""Tests of :func:`dp_gp_lvm.used_latent_dims`."""

from __future__ import annotations

import copy
from collections.abc import Callable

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

type Model = BayesianGPLVM | MRD | DPGPLVM | SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM

MODELS: dict[str, Callable[[np.ndarray], Model]] = {
    "BayesianGPLVM": lambda y: BayesianGPLVM(y, 4, 8, seed=0),
    "GPPrior": lambda y: BayesianGPLVM(y, 4, 8, seed=0, latent_prior=GPPrior(np.linspace(0.0, 1.0, len(y)))),
    "MRD": lambda y: MRD([y[:, :5], y[:, 5:]], 4, 8, seed=0),
    "DPGPLVM": lambda y: DPGPLVM(y, 4, 8, 3, seed=0),
    "SVIBayesianGPLVM": lambda y: SVIBayesianGPLVM(y, 4, 8, seed=0),
    "SVIMRD": lambda y: SVIMRD([y[:, :5], y[:, 5:]], 4, 8, seed=0),
    "SVIDPGPLVM": lambda y: SVIDPGPLVM(y, 4, 8, 3, seed=0),
}


def plane(rng: np.random.Generator) -> np.ndarray:
    """Return data of the shape ``(60, 10)`` that depend on two latent dimensions, with equal noise in each column."""
    y = rng.standard_normal((60, 2)) @ rng.standard_normal((2, 10))
    return (y - y.mean(axis=0)) / y.std(axis=0) + 0.1 * rng.standard_normal(y.shape)


def set_latents(model: Model, mean_variance: list[float], variance: list[float]) -> None:
    """Give each latent dimension a variance of its means and a variance of its points."""
    signs = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(model.x_mean.shape[0] // 2)[:, None]
    copy_(model.x_mean, 3.0 + signs * torch.tensor(mean_variance, dtype=torch.float64).sqrt())
    raw = np.stack([inverse_softplus(value, (model.x_mean.shape[0],)) for value in variance], axis=1)
    copy_(model.x_covar_raw, torch.as_tensor(raw))


def test_the_two_conditions(rng: np.random.Generator) -> None:
    """The relevance is the ARD weight times the variance of the means: 0.5, 1, 0.003, and 0.45."""
    model = BayesianGPLVM(rng.standard_normal((10, 6)), 4, 5)
    set_latents(model, [1.0, 0.5, 1.0, 0.45], [0.1, 0.1, 0.1, 0.55])
    copy_(model.kernel_raw[0], torch.as_tensor([[inverse_softplus(v, (1,))[0] for v in (0.5, 2.0, 0.003, 1.0)]]))
    # The relevance of dimension 2 is too low. The data determine only 45% of the variance of dimension 3.
    np.testing.assert_array_equal(used_latent_dims(model, threshold=0.01), [1, 0])
    np.testing.assert_array_equal(used_latent_dims(model), [1, 0, 2])
    np.testing.assert_array_equal(used_latent_dims(model, threshold=0.6), [1])


@pytest.mark.parametrize("name", ["MRD", "SVIMRD"])
def test_a_dimension_of_one_view_is_used(name: str, rng: np.random.Generator) -> None:
    """Only the second view uses dimension 3, and no view uses the dimensions 1 and 2."""
    model = MODELS[name](plane(rng))
    set_latents(model, [1.0] * 4, [0.1] * 4)
    parameters = [value for key, value in model.named_parameters() if value.shape == (1, 4) and "x_" not in key]
    for raw, weights in zip(parameters, [[1.0, 1e-5, 1e-5, 1e-5], [1.0, 1e-5, 1e-5, 0.5]], strict=True):
        copy_(raw, torch.log(torch.expm1(torch.tensor([weights], dtype=torch.float64))))
    np.testing.assert_array_equal(used_latent_dims(model, threshold=0.4), [0, 3])


def test_a_mixture_ignores_components_without_observed_dimensions(rng: np.random.Generator) -> None:
    """All observed dimensions are in component 0. Component 1 has a large ARD weight for latent dimension 1."""
    model = DPGPLVM(rng.standard_normal((10, 6)), 2, 5, 3, expectation="mixture")
    set_latents(model, [1.0, 1.0], [0.1, 0.1])
    weights = torch.tensor([[1.0, 1.0e-4], [1.0, 5.0], [1.0, 1.0e-4]], dtype=torch.float64)
    copy_(model.gamma_atoms_raw, torch.log(torch.expm1(weights)))
    copy_(model.dp.phi_logits, torch.tensor([50.0, 0.0, 0.0]).expand_as(model.dp.phi_logits))
    np.testing.assert_array_equal(used_latent_dims(model), [0])


@pytest.mark.parametrize("name", MODELS)
def test_each_model(name: str, rng: np.random.Generator) -> None:
    """The means of the dimensions 1 and 3 are equal. The means of dimension 2 have the largest variance."""
    model = MODELS[name](plane(rng))
    copy_(model.x_mean, model.x_mean * torch.tensor([10.0, 0.0, 20.0, 0.0]))
    np.testing.assert_array_equal(used_latent_dims(model), [2, 0])


def linear_model(y: np.ndarray) -> SVIBayesianGPLVM:
    return SVIBayesianGPLVM(y, 4, 4, kernel=ARDLinearKernel, seed=0)


def bound(model: SVIBayesianGPLVM) -> float:
    """Return the lower bound without the log density of the hyperparameters."""
    model.optimise_inducing_distribution()
    return (model.elbo() - model.hyperprior_log_likelihood()).item()


def test_a_trained_model_uses_the_dimensions_of_the_data(rng: np.random.Generator) -> None:
    """The bound is much lower without a used dimension. Without one of the other dimensions, it is not lower."""
    model = linear_model(plane(rng))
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


@pytest.mark.parametrize("make_model", [MODELS["BayesianGPLVM"], linear_model], ids=["rbf", "linear"])
def test_no_dimension_is_used_for_noise(make_model: Callable[[np.ndarray], Model], rng: np.random.Generator) -> None:
    model = make_model(rng.standard_normal((60, 10)))
    fit(model, 300, 0.05)
    assert len(used_latent_dims(model)) == 0


@pytest.mark.parametrize("threshold", [-0.1, 1.0, float("nan")])
def test_the_threshold_must_be_valid(threshold: float, rng: np.random.Generator) -> None:
    with pytest.raises(ValueError, match="threshold must be"):
        used_latent_dims(MODELS["BayesianGPLVM"](plane(rng)), threshold)
