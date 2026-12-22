"""Initial values for the latent means: PCA and nearest neighbours."""

from __future__ import annotations

import numpy as np
import torch


def leading_eigenvectors(y: np.ndarray, count: int) -> np.ndarray:
    """Return the leading eigenvectors of ``y @ y.T``. They are also the leading left singular vectors of ``y``.

    The function gives the same bits in each call. With MKL, the last bits of a LAPACK result depend on the memory
    alignment of the work array. ``numpy.linalg.eigh``, ``numpy.linalg.svd``, and ``torch.linalg.svd`` do not align this
    array, so their results can change from call to call. ``torch.linalg.eigh`` aligns it.

    Parameters
    ----------
    y : numpy.ndarray
        The data, with the shape ``(N, D)``.
    count : int
        The number of eigenvectors ``K``. It must not be more than ``N``.

    Returns
    -------
    numpy.ndarray
        The eigenvectors as columns, with the shape ``(N, K)``. The largest eigenvalue is first. Each sign is arbitrary.
    """
    y = np.asarray(y, dtype=np.float64)
    eigenvectors = torch.linalg.eigh(torch.from_numpy(y @ y.T)).eigenvectors
    return eigenvectors.contiguous().numpy()[:, ::-1][:, :count]


def pca_latent_init(y: np.ndarray, num_latent_dims: int) -> np.ndarray:
    """Return initial latent means from the leading eigenvectors of ``y @ y.T``.

    The legacy code used ARPACK, which gives random signs and, for small data, an unsorted order.
    This function uses a sorted symmetric eigendecomposition and a fixed sign convention.
    The column space is the same, so only the initial values change.

    Parameters
    ----------
    y : numpy.ndarray
        The observed data, with the shape ``(N, D)``.
    num_latent_dims : int
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.

    Returns
    -------
    numpy.ndarray
        The initial latent means, with the shape ``(N, Q)``. The mean standard deviation of the columns is one.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        msg = "The data must be a two-dimensional array."
        raise ValueError(msg)
    num_samples, num_dims = y.shape
    if not 0 < num_latent_dims < min(num_samples, num_dims):
        msg = (
            "The number of latent dimensions must be greater than zero and less than the minimum of the number of "
            f"observations and the number of observed dimensions. The values are Q={num_latent_dims}, "
            f"N={num_samples}, D={num_dims}."
        )
        raise ValueError(msg)
    x_0 = leading_eigenvectors(y, num_latent_dims)
    signs = np.sign(x_0[np.argmax(np.abs(x_0), axis=0), np.arange(num_latent_dims)])
    x_0 = x_0 * np.where(signs == 0.0, 1.0, signs)
    return x_0 / np.mean(x_0.std(axis=0, ddof=1))


def nearest_neighbour(x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Return, for each test row, the index of the nearest training row in Euclidean distance.

    Parameters
    ----------
    x_train : numpy.ndarray
        The training rows, with the shape ``(N, K)``.
    x_test : numpy.ndarray
        The test rows, with the shape ``(N*, K)``.

    Returns
    -------
    numpy.ndarray
        The integer indices, with the shape ``(N*,)``.
    """
    distances = np.linalg.norm(x_train[:, np.newaxis, :] - x_test[np.newaxis, :, :], axis=-1)
    return np.argmin(distances, axis=0)


def nearest_observed_neighbour(x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Return, for each test row, the index of the nearest training row, for data with missing values.

    The distance between two rows is the mean squared difference of the values that the two rows have. The function
    uses matrix products, so its largest array has the shape ``(N, N*)``. A test row that has no value in common with
    a training row gets the index 0. ``x_train`` has the shape ``(N, K)`` and ``x_test`` has the shape ``(N*, K)``.
    ``NaN`` marks a missing value.
    """
    observed_train = (~np.isnan(x_train)).astype(np.float64)
    observed_test = (~np.isnan(x_test)).astype(np.float64)
    train, test = np.nan_to_num(x_train, nan=0.0), np.nan_to_num(x_test, nan=0.0)
    sums = (train**2) @ observed_test.T + observed_train @ (test**2).T - 2.0 * train @ test.T
    counts = observed_train @ observed_test.T
    distances = np.where(counts > 0.0, np.maximum(sums, 0.0) / np.maximum(counts, 1.0), np.inf)
    return np.argmin(distances, axis=0)
