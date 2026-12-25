"""Tests of the numerical helpers and the initial values."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import heap_changes

from dp_gp_lvm import DPGPLVM, MRD, SVIDPGPLVM, SVIMRD, BayesianGPLVM, SVIBayesianGPLVM
from dp_gp_lvm._init import (
    eigenvectors_and_rank,
    leading_eigenvectors,
    nearest_observed_neighbour,
    pca_latent_init,
)
from dp_gp_lvm._numerics import (
    as_numpy,
    as_tensor,
    column_scale,
    inverse_softplus,
    positive,
    positive_values,
    raw_parameters,
)


def test_inverse_softplus_inverts_softplus() -> None:
    raw = inverse_softplus(0.5, (2, 3))
    assert raw.shape == (2, 3)
    torch.testing.assert_close(positive(torch.as_tensor(raw)), torch.full((2, 3), 0.5, dtype=torch.float64))
    assert inverse_softplus(2.0).shape == ()


def test_inverse_softplus_is_exact_for_small_and_large_values() -> None:
    """``log(exp(x) - 1)`` overflows for ``x > 709`` and loses all digits for ``x < 1e-16``."""
    values = np.array([1e-300, 1e-20, 1e-8, 1.0, 40.0, 710.0, 1e6])
    np.testing.assert_allclose(positive(torch.as_tensor(inverse_softplus(values))).numpy(), values, rtol=1e-13)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, [1.0, 0.0]])
def test_inverse_softplus_rejects_non_positive_values(value: float | list[float]) -> None:
    with pytest.raises(ValueError, match="positive"):
        inverse_softplus(value)


def test_raw_parameters_have_the_given_value_and_one_row_for_each_batch_entry() -> None:
    values = positive_values(raw_parameters({"ard_weights": (2,), "signal_variance": (1,)}, 3, 0.25))
    assert [tuple(values[name].shape) for name in ("ard_weights", "signal_variance")] == [(3, 2), (3, 1)]
    for value in values.values():
        torch.testing.assert_close(value, torch.full_like(value, 0.25))


def test_array_conversions() -> None:
    tensor = torch.arange(4, dtype=torch.float32)
    assert as_tensor(tensor).dtype == torch.float64
    assert as_tensor([1, 2]).dtype == torch.float64
    np.testing.assert_array_equal(as_numpy(tensor.requires_grad_(True)), np.arange(4.0))
    assert as_numpy([[1, 2]]).dtype == np.float64


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_as_numpy_makes_a_copy(dtype: torch.dtype) -> None:
    for value in (torch.ones(3, dtype=dtype), torch.ones(3, dtype=dtype).numpy()):
        result = as_numpy(value)
        value[0] = 5.0
        np.testing.assert_array_equal(result, np.ones(3))


def test_column_scale_gives_one_for_a_constant_column(rng: np.random.Generator) -> None:
    values = rng.standard_normal((10, 4))
    values[:, 1] = 0.0
    # The sum of ten copies of 0.1 is not 1, so the mean has a rounding error and the standard deviation is not
    # exactly zero. Use a constant, not the result of a function such as log1p, which can change with the CPU.
    values[:, 2] = 0.1
    values[:, 3] = -(2.0**20) * 0.1  # A power of two keeps the rounding error.
    assert (values.std(axis=0)[2:] > 0.0).all()
    scale = column_scale(values)
    np.testing.assert_allclose(scale, [values[:, 0].std(), 1.0, 1.0, 1.0])


def test_pca_has_a_fixed_sign_convention(rng: np.random.Generator) -> None:
    y = rng.standard_normal((10, 5))
    x = pca_latent_init(y, 2)
    for column in x.T:
        assert column[np.argmax(np.abs(column))] > 0


def test_pca_works_for_few_observations(rng: np.random.Generator) -> None:
    """The legacy code used an unsorted eigendecomposition when N < Q + 2."""
    y = rng.standard_normal((4, 6))
    x = pca_latent_init(y, 3)
    assert x.shape == (4, 3)
    assert np.all(np.isfinite(x))


@pytest.mark.parametrize("shape", [(80, 40), (40, 80)])
def test_pca_gives_the_same_bits_in_each_call(shape: tuple[int, int], rng: np.random.Generator) -> None:
    y = rng.standard_normal(shape)
    first = pca_latent_init(y, 3)
    for _ in heap_changes(rng, 100):
        np.testing.assert_array_equal(pca_latent_init(y, 3), first)


@pytest.mark.parametrize("shape", [(10, 5), (5, 10), (6, 6)])
def test_leading_eigenvectors_are_the_left_singular_vectors(shape: tuple[int, int], rng: np.random.Generator) -> None:
    y = rng.standard_normal(shape)
    vectors = leading_eigenvectors(y, 3)
    left, _, _ = np.linalg.svd(y, full_matrices=False)
    assert vectors.flags.c_contiguous
    np.testing.assert_allclose(np.abs(np.sum(vectors * left[:, :3], axis=0)), 1.0)


@pytest.mark.parametrize("difference", [0.0, 1.0e-6])
def test_leading_eigenvectors_are_orthonormal_for_equal_columns(difference: float, rng: np.random.Generator) -> None:
    """The data have two different columns and a copy of each, so the third eigenvalue is zero or nearly zero."""
    y = np.repeat(rng.standard_normal((10, 2)), 2, axis=1) + difference * rng.standard_normal((10, 4))
    vectors = leading_eigenvectors(y, 3)
    left, _, _ = np.linalg.svd(y, full_matrices=False)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.abs(np.sum(vectors[:, :2] * left[:, :2], axis=0)), 1.0)


@pytest.mark.parametrize("rank", [2, 5])
def test_leading_eigenvectors_are_orthonormal_for_linear_combinations(rank: int, rng: np.random.Generator) -> None:
    """Each column is a linear combination of ``rank`` columns, and no two columns are equal.

    With a rank of 2, the third vector has no information about the data. With a rank of 5, the data do not have full
    rank, but three vectors exist.
    """
    y = rng.standard_normal((20, rank)) @ rng.standard_normal((rank, 7))
    assert np.linalg.matrix_rank(y) == rank
    vectors = leading_eigenvectors(y, 3)
    left, _, _ = np.linalg.svd(y, full_matrices=False)
    known = min(rank, 3)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.abs(np.sum(vectors[:, :known] * left[:, :known], axis=0)), 1.0)
    np.testing.assert_allclose(y.T @ vectors[:, known:], 0.0, atol=1e-12)


@pytest.mark.parametrize("shape", [(20, 7), (7, 20)])
@pytest.mark.parametrize("rank", [1, 3, 5])
def test_rank_of_the_data(shape: tuple[int, int], rank: int, rng: np.random.Generator) -> None:
    """Columns that are nearly equal are not independent. ``numpy.linalg.matrix_rank`` counts them."""
    y = rng.standard_normal((shape[0], rank)) @ rng.standard_normal((rank, shape[1]))
    assert eigenvectors_and_rank(y, 3)[1] == rank
    y += 1.0e-8 * rng.standard_normal(shape)
    assert np.linalg.matrix_rank(y) == 7
    assert eigenvectors_and_rank(y, 3)[1] == rank
    assert eigenvectors_and_rank(rng.standard_normal(shape), 3)[1] == 7


@pytest.mark.parametrize(
    "make_model",
    [
        lambda y, q: BayesianGPLVM(y, q, 5),
        lambda y, q: DPGPLVM(y, q, 5, 3),
        lambda y, q: MRD([y[:, :4], y[:, 4:]], q, 5),
        lambda y, q: SVIBayesianGPLVM(y, q, 5),
        lambda y, q: SVIDPGPLVM(y, q, 5, 3),
        lambda y, q: SVIMRD([y[:, :4], y[:, 4:]], q, 5),
    ],
    ids=["BayesianGPLVM", "DPGPLVM", "MRD", "SVIBayesianGPLVM", "SVIDPGPLVM", "SVIMRD"],
)
def test_warning_for_more_latent_dimensions_than_independent_columns(
    make_model: Callable[[np.ndarray, int], torch.nn.Module], rng: np.random.Generator
) -> None:
    y = rng.standard_normal((20, 3)) @ rng.standard_normal((3, 8))
    with pytest.warns(UserWarning, match=r"independent columns of the data \(3\) .* latent dimensions \(4\)") as record:
        make_model(y, 4)
    # The warning shows the line that made the model, not a line of the package.
    assert [Path(warning.filename) for warning in record] == [Path(__file__)]
    make_model(y, 3)  # The test configuration changes each warning into an error.


@pytest.mark.parametrize(("shape", "q"), [((5,), 1), ((5, 4), 4), ((5, 4), 0)])
def test_pca_rejects_invalid_inputs(shape: tuple[int, ...], q: int) -> None:
    with pytest.raises(ValueError, match="dimension"):
        pca_latent_init(np.ones(shape), q)


def test_nearest_neighbour_returns_the_first_of_ties() -> None:
    train = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    test = np.array([[0.9, 0.0], [0.1, 0.0]])
    np.testing.assert_array_equal(nearest_observed_neighbour(train, test, np.ones((2, 1))), [[1], [0]])


def test_nearest_observed_neighbour_agrees_with_explicit_distances(rng: np.random.Generator) -> None:
    """The distance is the weighted mean of the squared differences of the values that the two rows have."""
    train, test = rng.standard_normal((30, 6)), rng.standard_normal((9, 6))
    train[rng.random(train.shape) < 0.3] = np.nan
    test[rng.random(test.shape) < 0.3] = np.nan
    test[4] = np.nan
    weights = np.column_stack([np.ones(6), rng.gamma(1.0, size=(6, 2)), np.eye(6)[2]])
    expected = np.zeros((9, 4), dtype=np.int64)
    for i, row in enumerate(test):
        for q, weight in enumerate(weights.T):
            distances = []
            for other in train:
                both = ~np.isnan(row) & ~np.isnan(other) & (weight > 0.0)
                distance = np.average((row[both] - other[both]) ** 2, weights=weight[both]) if both.any() else np.inf
                distances.append(distance)
            expected[i, q] = np.argmin(distances)
    assert (expected[4] == 0).all()
    np.testing.assert_array_equal(nearest_observed_neighbour(train, test, weights), expected)


def test_nearest_observed_neighbour_without_missing_values_is_the_nearest_neighbour(rng: np.random.Generator) -> None:
    train, test, ones = rng.standard_normal((40, 5)), rng.standard_normal((12, 5)), np.ones((5, 1))
    distances = ((test[:, None] - train) ** 2).sum(axis=-1)
    np.testing.assert_array_equal(nearest_observed_neighbour(train, test, ones)[:, 0], distances.argmin(axis=1))
    np.testing.assert_array_equal(nearest_observed_neighbour(train, train[[5, 17]], ones), [[5], [17]])


@pytest.mark.parametrize(("dtype", "offset"), [(np.float32, 1e3), (np.float64, 1e8)])
def test_nearest_observed_neighbour_is_correct_for_a_large_offset(
    dtype: type[np.floating], offset: float, rng: np.random.Generator
) -> None:
    """Matrix products ``x² - 2 x x' + x'²`` lose the small distances. The differences of the rows are exact."""
    train = (offset + rng.standard_normal((50, 5))).astype(dtype)
    test = (offset + rng.standard_normal((20, 5))).astype(dtype)
    exact = ((test[:, None].astype(np.longdouble) - train) ** 2).sum(axis=-1)
    nearest = nearest_observed_neighbour(train, test, np.ones((5, 1), dtype=dtype))
    np.testing.assert_array_equal(nearest[:, 0], exact.argmin(axis=1))
