"""Each public argument must have an effect: a function that ignores one of them gives the same result."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from helpers import randomise
from synthetic import smooth_data

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    BayesianGPLVM,
    GPPrior,
    SVIBayesianGPLVM,
    fit,
    fit_restarts,
)

N, D, Q, M = 14, 5, 2, 5
FAMILIES = [BayesianGPLVM, MRD, DPGPLVM, SVIBayesianGPLVM, SVIMRD, SVIDPGPLVM]
SVI = [SVIBayesianGPLVM, SVIMRD, SVIDPGPLVM]


def build(family: Any, y: np.ndarray, **options: Any) -> Any:
    options = ({"truncation_level": 3} if family in (DPGPLVM, SVIDPGPLVM) else {}) | options
    model = family(views(family, y), Q, M, seed=0, **options)
    randomise(model, np.random.default_rng(0))  # At the start, q(U) is the prior, and the samples have no effect.
    return model


def views(family: Any, y: np.ndarray) -> Any:
    return [y[:, :3], y[:, 3:]] if family in (MRD, SVIMRD) else y


@pytest.fixture
def y(rng: np.random.Generator) -> np.ndarray:
    return smooth_data(rng, N, D)


@pytest.mark.parametrize(
    "train", [fit, lambda model, steps, rate: fit_restarts(lambda _: model, [0], steps, rate).history]
)
def test_the_training_uses_the_learning_rate(train: Callable[..., list[float]], y: np.ndarray) -> None:
    first, second = (train(build(BayesianGPLVM, y), 3, rate) for rate in (0.05, 0.2))
    assert first[0] == pytest.approx(second[0])
    assert first[1:] != pytest.approx(second[1:])


@pytest.mark.filterwarnings("ignore:.*float64:UserWarning")
@pytest.mark.parametrize(
    ("family", "option"),
    [
        *((family, {"dtype": torch.float32}) for family in FAMILIES),
        *((family, {"num_samples": 5}) for family in SVI),
        *((family, {"alpha_prior_params": (3.0, 1.0)}) for family in (DPGPLVM, SVIDPGPLVM)),
    ],
)
def test_the_model_uses_its_arguments(family: Any, option: dict[str, Any], y: np.ndarray) -> None:
    default, other = build(family, y).objective(), build(family, y, **option).objective()
    assert other.dtype == option.get("dtype", torch.float64)
    assert other.item() != default.item()


@pytest.mark.parametrize("method", ["predict_new_latent_variables", "predict_missing_data"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_prediction_uses_its_arguments(family: Any, method: str, y: np.ndarray) -> None:
    """In the context ``torch.no_grad()``, a prediction gives the same result."""
    prior = GPPrior(np.arange(N) / 4.0, sequence_ids=np.arange(N) % 2)
    predict = getattr(build(family, y, latent_prior=prior), method)
    y_test = views(family, y[:3])
    default = {"iterations": 6, "test_inputs": [0.1, 0.6, 0.2], "test_sequence_ids": [0, 1, 1]}
    expected = predict(y_test, **default).history
    with torch.no_grad():
        assert predict(y_test, **default).history == pytest.approx(expected)
    for option in (
        {"iterations": 5},
        {"learning_rate": 0.2},
        {"optimiser": "adam"},
        {"test_inputs": [0.1, 0.7, 0.2]},
        {"test_sequence_ids": [1, 1, 1]},
        {"num_samples": 5} if family in SVI else {"use_pca": True},
    ):
        assert predict(y_test, **(default | option)).history != pytest.approx(expected)


@pytest.mark.parametrize("method", ["new_data_bound", "missing_data_bound"])
@pytest.mark.parametrize("family", [BayesianGPLVM, MRD])
def test_a_bound_of_test_data_uses_the_sequences(family: Any, method: str, y: np.ndarray) -> None:
    prior = GPPrior(np.arange(N) / 4.0, sequence_ids=np.arange(N) % 2)
    model = build(family, y, latent_prior=prior)
    free = torch.full((2, Q), 0.3, dtype=torch.float64), torch.ones((2, Q), dtype=torch.float64)
    first, second = (
        getattr(model, method)(views(family, y[:2]), *free, test_inputs=[0.1, 0.6], test_sequence_ids=ids).lower_bound
        for ids in ([0, 1], [1, 1])
    )
    assert first.item() != second.item()


@pytest.mark.parametrize("name", ["evaluate", "predictive_log_density"])
def test_an_evaluation_uses_the_number_of_samples(name: str, y: np.ndarray) -> None:
    model = build(SVIBayesianGPLVM, y)
    arguments = () if name == "evaluate" else (y, model.latent_mean, model.latent_variance)
    default, other = (getattr(model, name)(*arguments, *samples).sum().item() for samples in ((), (5,)))
    assert other != default
