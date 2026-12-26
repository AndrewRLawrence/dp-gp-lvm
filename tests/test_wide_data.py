"""Tests of the fits for data with many more observed dimensions than observations.

If observed dimensions share a kernel, a fit replaces the data Y with an N x N matrix R that has R Rᵀ = Y Yᵀ. A result
with R must be equal to the result with Y.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from synthetic import smooth_data, standardise

from dp_gp_lvm import DPGPLVM, MRD, BayesianGPLVM, GPPrior, LinearMean, _collapsed, fit
from dp_gp_lvm._collapsed import compress

N, N_TEST, M, Q, WIDE = 12, 4, 4, 2, 120


def make_data(rng: np.random.Generator, rank: int | None = None) -> np.ndarray:
    """Standardised data for N + N_TEST points. With ``rank``, the columns are combinations of a few columns."""
    if rank is None:
        return smooth_data(rng, N + N_TEST, WIDE)
    return standardise(rng.standard_normal((N + N_TEST, rank)) @ rng.standard_normal((rank, WIDE)))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("rank", [None, 3])
def test_compressed_data_have_the_inner_products_of_the_rows(
    rng: np.random.Generator, rank: int | None, dtype: torch.dtype
) -> None:
    y = torch.as_tensor(make_data(rng, rank)[:N], dtype=dtype)
    small = compress(y)
    assert small.shape == (N, N)
    assert small.dtype == dtype
    products = (y.double() @ y.double().T).to(dtype)
    limit = 50.0 * torch.finfo(dtype).eps * float(torch.linalg.matrix_norm(products, 2))
    torch.testing.assert_close(small @ small.T, products, rtol=0.0, atol=limit)
    not_wide = y[:, : 4 * N]
    assert compress(not_wide) is not_wide


@pytest.mark.parametrize("options", [{}, {"mean_function": LinearMean}, {"prior": True}], ids=["", "mean", "prior"])
@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_a_fit_gives_the_same_result_with_the_smaller_matrix(
    rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch, name: str, options: dict[str, Any]
) -> None:
    y = make_data(rng)
    y_test = y[N:].copy()
    y_test[:, 80:] = np.nan
    y_test[0, 5:20] = np.nan
    shapes: list[tuple[int, ...]] = []

    def record(values: torch.Tensor) -> torch.Tensor:
        shapes.append(tuple(compress(values).shape))
        return compress(values)

    def results(ratio: float) -> tuple[list[float], list[float], torch.Tensor, torch.Tensor]:
        monkeypatch.setattr(_collapsed, "WIDE_DATA_RATIO", ratio)
        kwargs: dict[str, Any] = {key: value for key, value in options.items() if key != "prior"} | {"seed": 0}
        inputs = {}
        if options.get("prior"):
            kwargs["latent_prior"] = GPPrior(np.linspace(0.0, 1.0, N))
            inputs["test_inputs"] = np.linspace(1.1, 1.4, N_TEST)
        # The first view of the MRD is wide. The second one is not.
        views, test_views = ([x[:, :90], x[:, 90:]] for x in (y[:N], y_test))
        model: Any = {
            "bgplvm": lambda: BayesianGPLVM(y[:N], Q, M, **kwargs),
            "mrd": lambda: MRD(views, Q, M, **kwargs),
            "dp_gp_lvm": lambda: DPGPLVM(y[:N], Q, M, 2, expectation="mixture", **kwargs),
        }[name]()
        history = fit(model, 8, optimiser="adam")
        assert model._compressed is None
        data = test_views if name == "mrd" else y_test
        prediction = model.predict_missing_data(data, iterations=8, optimiser="adam", **inputs)
        mean = torch.hstack(prediction.bound.means) if name == "mrd" else prediction.bound.mean
        return history, prediction.history, prediction.latent_mean, mean

    monkeypatch.setattr(_collapsed, "compress", record)
    actual, expected = results(4), results(np.inf)
    # The fit and the prediction use the smaller matrices. In the DP-GP-LVM, each observed dimension has its own weights
    # for the kernels, so it needs the data.
    for size in (N, N + N_TEST):
        assert ((size, size) in shapes) == (name != "dp_gp_lvm")
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-8, atol=1e-10)


def test_an_error_in_a_fit_does_not_keep_the_smaller_matrix(rng: np.random.Generator) -> None:
    model = BayesianGPLVM(make_data(rng)[:N], Q, M, seed=0)
    objective = model.objective().detach()

    def stop(step: int, value: float) -> None:
        assert model._compressed is not None
        torch.testing.assert_close(value, float(objective), rtol=1e-12, atol=0.0)
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        fit(model, 2, callback=stop)
    assert model._compressed is None
