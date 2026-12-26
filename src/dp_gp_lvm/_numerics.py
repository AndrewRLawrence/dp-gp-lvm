"""Numerical constants and helpers for positive parameters and tensor conversion."""

from __future__ import annotations

import functools
import math
import os
import warnings
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional

#: The default floating point type. The Cholesky factors need double precision.
DTYPE = torch.float64

#: The jitter on the diagonal of a covariance matrix. It makes the Cholesky factorisation stable.
JITTER = 1.0e-8

#: The logarithm of 2π.
LOG_2PI = math.log(2.0 * math.pi)

#: A column is constant if its standard deviation is not more than this fraction of its largest absolute value.
CONSTANT_TOLERANCE = 1.0e-12

#: The warnings ignore the lines in this directory. They show the line of the user that made the model.
PACKAGE_DIRECTORY = f"{Path(__file__).parent}{os.sep}"

#: The type of array input that the public functions accept.
type ArrayInput = npt.ArrayLike | torch.Tensor


def check_positive_int(name: str, value: int) -> None:
    """Raise an error if ``value`` is not a positive integer. ``name`` is its name in the error message."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        msg = f"{name} must be a positive integer. The value is {value!r}."
        raise ValueError(msg)


def check_dtype(dtype: torch.dtype) -> None:
    """Give a warning if a floating point type is not float64."""
    if dtype != torch.float64:
        msg = (
            f"Use float64. With {dtype}, a rounding error can be larger than the jitter. Thus, a Cholesky "
            "factorisation can fail, and the training can stop far from an optimum."
        )
        warnings.warn(msg, UserWarning, skip_file_prefixes=(PACKAGE_DIRECTORY,))


def positive(raw: torch.Tensor) -> torch.Tensor:
    """Map raw, unconstrained values to positive values with the softplus function.

    For a very small raw value, the softplus function is zero, and the gradient of a square root is then infinite. Thus,
    the result is not less than the smallest normal number of the floating point type.
    """
    return functional.softplus(raw).clamp_min(torch.finfo(raw.dtype).tiny)


def inverse_positive(value: torch.Tensor) -> torch.Tensor:
    """Return the raw values that :func:`positive` maps to ``value``. The formula has no overflow for large values."""
    return value + torch.log(-torch.expm1(-value))


def inverse_softplus(value: npt.ArrayLike, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Return the raw initial values that :func:`positive` maps to ``value``, repeated to a shape.

    The default shape is the shape of ``value``.
    """
    values = np.asarray(value, dtype=np.float64)
    if not np.all(values > 0.0):
        msg = f"Each value must be positive. The value is {value}."
        raise ValueError(msg)
    raw = inverse_positive(torch.tensor(values)).numpy()
    return np.broadcast_to(raw, raw.shape if shape is None else shape).copy()


def raw_parameters(
    shapes: Mapping[str, tuple[int, ...]],
    batch: int,
    value: float,
    *,
    dtype: torch.dtype = DTYPE,
    device: torch.device | str | None = None,
) -> nn.ParameterDict:
    """Return a raw parameter with the shape ``(batch, *shape)`` for each name of ``shapes``.

    :func:`positive_values` maps each entry to ``value``.
    """
    return nn.ParameterDict(
        {
            name: nn.Parameter(as_tensor(inverse_softplus(value, (batch, *shape)), dtype=dtype, device=device))
            for name, shape in shapes.items()
        }
    )


def positive_values(raw: nn.ParameterDict) -> dict[str, torch.Tensor]:
    """Return the positive value of each raw parameter."""
    return {name: positive(value) for name, value in raw.items()}


def as_tensor(
    value: ArrayInput,
    *,
    dtype: torch.dtype = DTYPE,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Convert an array or a tensor to a tensor with the given type and device. The default device is the CPU."""
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype, device=device)
    return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)


def as_numpy(value: ArrayInput) -> np.ndarray:
    """Return a float64 copy of an array or a tensor as a numpy array."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.float64, copy=True).numpy()
    return np.array(value, dtype=np.float64)


def column_scale(values: np.ndarray) -> np.ndarray:
    """Return the standard deviation of each column of ``(N, D)`` values, and one for each constant column.

    ``NaN`` marks a missing value. The mean of equal values can have a rounding error. Thus, the standard deviation of
    a constant column is not always exactly zero, and a comparison with zero is not sufficient to find such a column.
    The result is safe as a divisor.
    """
    scale = np.nanstd(values, axis=0)
    scale[scale <= CONSTANT_TOLERANCE * np.nanmax(np.abs(values), axis=0)] = 1.0
    return scale


def add_identity(matrices: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Return each matrix in a batch ``(..., K, K)`` plus ``scale`` times the identity matrix."""
    return matrices + scale * torch.eye(matrices.shape[-1], dtype=matrices.dtype, device=matrices.device)


def trace(matrices: torch.Tensor) -> torch.Tensor:
    """Return the trace of each matrix in a batch ``(..., K, K)``."""
    return torch.diagonal(matrices, dim1=-2, dim2=-1).sum(dim=-1)


def jittered_cholesky(matrices: torch.Tensor) -> torch.Tensor:
    """Return the Cholesky factor of each matrix in a batch ``(..., K, K)``, with :data:`JITTER` on its diagonal."""
    return torch.linalg.cholesky(add_identity(matrices, JITTER))


def solve_lower(lower: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``lower @ x = rhs`` for ``x``. ``lower`` is a batch of lower triangular matrices ``(..., K, K)``."""
    return torch.linalg.solve_triangular(lower, rhs, upper=False)


def inverse_lower(lower: torch.Tensor) -> torch.Tensor:
    """Return the inverse of each lower triangular matrix in a batch ``(..., K, K)``."""
    return solve_lower(lower, add_identity(torch.zeros_like(lower)))


def transpose(matrices: torch.Tensor) -> torch.Tensor:
    """Swap the last two dimensions of a tensor."""
    return matrices.transpose(-2, -1)


@functools.lru_cache(maxsize=16)
def _gauss_hermite_arrays(num_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the Gauss-Hermite nodes and weights for a standard normal weight function."""
    nodes, weights = np.polynomial.hermite.hermgauss(num_points)
    return math.sqrt(2.0) * nodes, weights / math.sqrt(math.pi)


def gauss_hermite(
    num_points: int, *, dtype: torch.dtype = DTYPE, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the nodes and the weights of the Gauss-Hermite quadrature for a standard normal variable.

    The expectation of a function ``g`` of a standard normal variable is approximately ``Σ_k weights[k] g(nodes[k])``.
    The rule is exact for a polynomial of degree ``2 * num_points - 1`` or less. The nodes and the weights each have
    the shape ``(num_points,)``. The weights sum to one.
    """
    if num_points <= 0:
        msg = f"The number of quadrature points must be positive. The value is {num_points}."
        raise ValueError(msg)
    nodes, weights = _gauss_hermite_arrays(num_points)
    return torch.as_tensor(nodes, dtype=dtype, device=device), torch.as_tensor(weights, dtype=dtype, device=device)
