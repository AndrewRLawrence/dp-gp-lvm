"""Tests of the plotting helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib as mpl
import numpy as np
import pytest
import torch

mpl.use("Agg")

import matplotlib.pyplot as plt

from dp_gp_lvm import MRD
from dp_gp_lvm.plotting import plot_ard_weights, plot_assignments, plot_latent_space


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_ard_weights_accepts_tensors() -> None:
    ax = plot_ard_weights(torch.rand(6, 3, dtype=torch.float64, requires_grad=True))
    image = ax.get_images()[0].get_array()
    assert image is not None
    assert image.shape == (3, 6)


def test_plot_ard_weights_of_each_view(rng: np.random.Generator) -> None:
    model = MRD([rng.standard_normal((10, 3)), rng.standard_normal((10, 4))], 2, 5)
    image = plot_ard_weights(model.ard_weights, sqrt=False).get_images()[0].get_array()
    assert image is not None
    np.testing.assert_array_equal(np.asarray(image), torch.cat(model.ard_weights).detach().numpy().T)


def test_plot_ard_weights_without_square_root() -> None:
    weights = np.array([[4.0, 9.0]])
    ax = plot_ard_weights(weights, sqrt=False)
    image = ax.get_images()[0].get_array()
    assert image is not None
    np.testing.assert_allclose(np.asarray(image), weights.T)


@pytest.mark.parametrize("plot", [plot_ard_weights, plot_assignments, plot_latent_space])
def test_plots_use_the_axes_and_the_title(plot: Callable[..., Any]) -> None:
    _, ax = plt.subplots()
    assert plot(np.full((5, 2), 0.5), ax=ax, title="A title") is ax
    assert ax.get_title() == "A title"


def test_plot_assignments() -> None:
    ax = plot_assignments(np.full((5, 2), 0.5))
    assert ax.get_ylabel() == "DP component"


def test_plot_latent_space() -> None:
    ax = plot_latent_space(np.random.default_rng(0).standard_normal((10, 3)), dims=(1, 2))
    assert ax.get_xlabel() == "X[1]"
    assert ax.get_ylabel() == "X[2]"
