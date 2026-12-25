"""Likelihoods p(y | f): the distribution of each observed value, given the value of its latent function.

A likelihood is pointwise: each observed value depends on one function value. All tensor arguments broadcast. The
models use the layout ``(D, P)``: the observed dimensions first, then the points. Each hyperparameter then has the
shape ``(D, 1)``, so each observed dimension has its own value.

A ``NaN`` in the observed data is a missing value. Its term in each result is zero.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import override

import numpy as np
import torch
from torch.nn import functional

from dp_gp_lvm._numerics import LOG_2PI, column_scale, gauss_hermite

__all__ = [
    "UNIT_INTERVAL_MARGIN",
    "BernoulliLikelihood",
    "BetaLikelihood",
    "GaussianLikelihood",
    "LaplaceLikelihood",
    "Likelihood",
    "MixedLikelihood",
    "PoissonLikelihood",
    "StudentTLikelihood",
]

#: The default number of points of the Gauss-Hermite quadrature.
GAUSS_HERMITE_POINTS = 20

#: The number of points of the trapezoid rule for the predictive density of the Student-t likelihood.
TRAPEZOID_POINTS = 64

#: The number of Newton steps to the mode for the predictive density of the Poisson likelihood.
MODE_STEPS = 30

#: The smallest variance of a function value in the quadrature. The square root of zero has an infinite gradient.
MIN_VARIANCE = 1.0e-12

#: The distance from 0 and from 1 that keeps a probability or a proportion in the open interval.
UNIT_INTERVAL_MARGIN = 1.0e-6


type Hyperparameters = Mapping[str, torch.Tensor]


def _last(hyperparameters: Hyperparameters) -> dict[str, torch.Tensor]:
    """Add a last dimension to each hyperparameter, for the quadrature points."""
    return {name: value.unsqueeze(-1) for name, value in hyperparameters.items()}


def _logit(probability: np.ndarray) -> np.ndarray:
    """Return the logit of probabilities in the open unit interval."""
    return np.log(probability) - np.log1p(-probability)


class Likelihood(ABC):
    """The base class for a pointwise likelihood ``p(y | f)``.

    A subclass gives the log density and the mean and variance of ``y`` for a function value. The base class
    computes the expectations over a Gaussian ``q(f)`` with a Gauss-Hermite quadrature.

    In each method, ``y`` has the observed values and ``f`` has the function values. ``f_mean`` and ``f_variance``
    are the moments of a Gaussian ``q(f)``. These tensors broadcast against each other. ``hyperparameters`` maps
    each name of :meth:`hyperparameter_shapes` to its positive value. ``NaN`` in ``y`` marks a missing value.

    Parameters
    ----------
    num_quadrature_points : int, default 20
        The number of points of the Gauss-Hermite quadrature.
    """

    #: The value that replaces a missing observation in the calculations. The result for it is zero.
    fill_value: float = 0.0

    #: If true, the values for the PCA start are scaled to zero mean and unit variance for each observed dimension.
    standardise_start: bool = True

    #: The smallest and the largest value that the data can have. An ``Estimator`` scales only data without a limit.
    data_range: tuple[float, float] = (-math.inf, math.inf)

    def __init__(self, num_quadrature_points: int = GAUSS_HERMITE_POINTS) -> None:
        if num_quadrature_points <= 0:
            msg = f"The number of quadrature points must be positive. The value is {num_quadrature_points}."
            raise ValueError(msg)
        self.num_quadrature_points = num_quadrature_points

    def hyperparameter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the shape of each positive hyperparameter of one observed dimension.

        The shapes do not have the first dimension, for example ``{"noise_precision": (1,)}``. The default is no
        hyperparameters.
        """
        return {}

    @abstractmethod
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        """Return ``log p(y | f)`` for each observed value and its function value."""

    @abstractmethod
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        """Return the mean ``E[y | f]`` for each function value."""

    @abstractmethod
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        """Return the variance ``Var[y | f]`` for each function value."""

    def to_real_line(self, y: np.ndarray) -> np.ndarray:
        """Map the observed data ``(N, D)`` to the real line, for the PCA start. The default is no change."""
        return y

    def start_values(self, y: np.ndarray) -> np.ndarray:
        """Return real values without missing entries, for the PCA start of the latent means.

        The function maps the data ``(N, D)`` to the real line and replaces each missing value with the mean of its
        observed dimension. If :attr:`standardise_start` is true, it scales each dimension to zero mean and unit
        variance. Each observed dimension must have an observed value. The function raises a ``ValueError`` if a value
        is not in the :attr:`data_range`.
        """
        y = np.asarray(y, dtype=np.float64)
        low, high = self.data_range
        if np.nanmin(y) < low or np.nanmax(y) > high:
            msg = f"The data of a {type(self).__name__} must have values from {low:g} to {high:g}."
            raise ValueError(msg)
        values = self.to_real_line(y)
        values = np.where(np.isnan(values), np.nanmean(values, axis=0), values)
        if not self.standardise_start:
            return values
        return (values - values.mean(axis=0)) / column_scale(values)

    def initial_bias(self, y: np.ndarray) -> np.ndarray | None:
        """Return the initial constant that a model adds to the function values of each observed dimension.

        The result has the shape ``(D,)`` for data with the shape ``(N, D)``. ``None`` means that the model has no bias.
        This is the default, for data with zero mean.
        """
        del y
        return None

    def _observed(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mask of the observed values, and the values with :attr:`fill_value` for the missing ones."""
        observed = ~torch.isnan(y)
        return observed, torch.where(observed, y, self.fill_value)

    def _points(self, f_mean: torch.Tensor, f_variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the function values at the quadrature points, with a new last dimension, and the weights."""
        nodes, weights = gauss_hermite(self.num_quadrature_points, dtype=f_mean.dtype, device=f_mean.device)
        deviation = torch.sqrt(f_variance.clamp_min(MIN_VARIANCE))
        return f_mean.unsqueeze(-1) + deviation.unsqueeze(-1) * nodes, weights

    def expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the expectation of ``log p(y | f)`` for ``f ~ N(f_mean, f_variance)``.

        The result is zero for a missing value of ``y``.
        """
        observed, y = self._observed(y)
        return torch.where(observed, self._expected_log_prob(y, f_mean, f_variance, hyperparameters), 0.0)

    def _expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the expected log density without missing values. The default is the quadrature."""
        f, weights = self._points(f_mean, f_variance)
        return (self.log_prob(y.unsqueeze(-1), f, _last(hyperparameters)) * weights).sum(dim=-1)

    def predictive_moments(
        self, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and the variance of ``y`` for ``f ~ N(f_mean, f_variance)``."""
        f, weights = self._points(f_mean, f_variance)
        last = _last(hyperparameters)
        conditional_mean = self.conditional_mean(f, last)
        mean = (conditional_mean * weights).sum(dim=-1)
        second_moment = ((self.conditional_variance(f, last) + conditional_mean**2) * weights).sum(dim=-1)
        return mean, second_moment - mean**2

    def predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return ``log ∫ p(y | f) N(f | f_mean, f_variance) df``: the log predictive density of ``y``.

        The result is zero for a missing value of ``y``.
        """
        observed, y = self._observed(y)
        return torch.where(observed, self._predictive_log_prob(y, f_mean, f_variance, hyperparameters), 0.0)

    def _predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the log predictive density without missing values. The default is the quadrature."""
        f, weights = self._points(f_mean, f_variance)
        log_density = self.log_prob(y.unsqueeze(-1), f, _last(hyperparameters))
        return torch.logsumexp(log_density + torch.log(weights), dim=-1)


class GaussianLikelihood(Likelihood):
    r"""Gaussian noise: :math:`y = f + \epsilon` with :math:`\epsilon \sim N(0, \beta^{-1})` (paper eq. 4).

    The hyperparameter is the noise precision :math:`\beta`. All expectations have a closed form. Scale each
    observed dimension to zero mean and unit variance.
    """

    standardise_start = False

    @override
    def hyperparameter_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"noise_precision": (1,)}

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        beta = hyperparameters["noise_precision"]
        return 0.5 * (torch.log(beta) - LOG_2PI - beta * (y - f) ** 2)

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return f + torch.zeros_like(hyperparameters["noise_precision"])

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return torch.reciprocal(hyperparameters["noise_precision"]) + torch.zeros_like(f)

    @override
    def _expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return ``log N(y | f_mean, β⁻¹) - β f_variance / 2`` (closed form)."""
        beta = hyperparameters["noise_precision"]
        return 0.5 * (torch.log(beta) - LOG_2PI - beta * ((y - f_mean) ** 2 + f_variance))

    @override
    def predictive_moments(
        self, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean ``f_mean`` and the variance ``f_variance + β⁻¹`` of ``y`` (closed form)."""
        noise_variance = torch.reciprocal(hyperparameters["noise_precision"])
        return f_mean + torch.zeros_like(noise_variance), f_variance + noise_variance

    @override
    def _predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return ``log N(y | f_mean, f_variance + β⁻¹)`` (closed form)."""
        variance = f_variance + torch.reciprocal(hyperparameters["noise_precision"])
        return -0.5 * (torch.log(variance) + LOG_2PI + (y - f_mean) ** 2 / variance)


class StudentTLikelihood(Likelihood):
    r"""Student-t noise: :math:`y = f + s\,\epsilon`, where :math:`\epsilon` has a Student-t distribution.

    The noise has heavy tails, so outliers change the model less than with Gaussian noise. The hyperparameter is the
    scale :math:`s`. Scale each observed dimension to zero mean and unit variance.

    Parameters
    ----------
    degrees_of_freedom : float, default 4.0
        The degrees of freedom of the noise. The value must be more than 2, so the variance is finite. A small value
        gives heavy tails. A large value gives Gaussian noise.
    num_quadrature_points : int, default 20
        The number of points of the Gauss-Hermite quadrature.
    """

    standardise_start = False

    def __init__(self, degrees_of_freedom: float = 4.0, num_quadrature_points: int = GAUSS_HERMITE_POINTS) -> None:
        super().__init__(num_quadrature_points)
        if degrees_of_freedom <= 2.0:
            msg = f"The degrees of freedom must be more than 2. The value is {degrees_of_freedom}."
            raise ValueError(msg)
        self.degrees_of_freedom = float(degrees_of_freedom)

    @override
    def hyperparameter_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"scale": (1,)}

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        nu, scale = self.degrees_of_freedom, hyperparameters["scale"]
        constant = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
        return constant - torch.log(scale) - 0.5 * (nu + 1.0) * torch.log1p(((y - f) / scale) ** 2 / nu)

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return f + torch.zeros_like(hyperparameters["scale"])

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        nu = self.degrees_of_freedom
        return hyperparameters["scale"] ** 2 * (nu / (nu - 2.0)) + torch.zeros_like(f)

    @override
    def _predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the log density of the sum of a normal and a Student-t variable.

        The Student-t distribution is a mixture of normal distributions with the variances ``s² / g``, where ``g`` has
        a gamma distribution with the shape and the rate ``ν / 2``. The trapezoid rule for ``log g`` is accurate for
        each ``s``. A quadrature of q(f) is not accurate if the noise is much narrower than q(f).
        """
        shape, scale_squared = 0.5 * self.degrees_of_freedom, hyperparameters["scale"] ** 2
        squares = (y - f_mean) ** 2
        # Outside of these limits, the density of log g is less than exp(-20) times its maximum. There are two lower
        # limits. The second one is for many degrees of freedom: from g = 1 to a smaller g, the normal density increases
        # by a factor of not more than exp(squares / (2 (f_variance + s²))).
        ratio = 20.0 / shape
        high = min(math.sqrt(2.0 * ratio), math.log(2.0 + 2.0 * ratio))
        low = torch.log(scale_squared / (squares + scale_squared)) - ratio - min(math.sqrt(2.0 * ratio), 1.0)
        ratio = ratio + 0.5 * squares / (f_variance + scale_squared) / shape
        low = torch.maximum(low, -ratio - torch.sqrt(2.0 * ratio).clamp_max(1.0))
        step = (high - low) / (TRAPEZOID_POINTS - 1)
        index = torch.arange(TRAPEZOID_POINTS, dtype=low.dtype, device=low.device)
        log_g = low.unsqueeze(-1) + step.unsqueeze(-1) * index
        log_gamma = shape * (math.log(shape) + log_g - torch.exp(log_g)) - math.lgamma(shape)
        variance = f_variance.unsqueeze(-1) + scale_squared.unsqueeze(-1) * torch.exp(-log_g)
        log_normal = -0.5 * (LOG_2PI + torch.log(variance) + squares.unsqueeze(-1) / variance)
        return torch.logsumexp(log_gamma + log_normal, dim=-1) + torch.log(step)


class LaplaceLikelihood(Likelihood):
    r"""Laplace noise: :math:`p(y \mid f) = \exp(-|y - f| / b) / (2 b)`.

    The noise has heavier tails than Gaussian noise. The hyperparameter is the scale :math:`b`. The expected log
    density and the predictive density have closed forms. Scale each observed dimension to zero mean and unit
    variance.
    """

    standardise_start = False

    @override
    def hyperparameter_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"scale": (1,)}

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        scale = hyperparameters["scale"]
        return -torch.log(2.0 * scale) - torch.abs(y - f) / scale

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return f + torch.zeros_like(hyperparameters["scale"])

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return 2.0 * hyperparameters["scale"] ** 2 + torch.zeros_like(f)

    @override
    def _expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the expected log density with the mean of a folded normal distribution (closed form)."""
        scale = hyperparameters["scale"]
        deviation = torch.sqrt(f_variance.clamp_min(MIN_VARIANCE))
        difference = f_mean - y
        absolute = deviation * math.sqrt(2.0 / math.pi) * torch.exp(
            -0.5 * (difference / deviation) ** 2
        ) + difference * torch.erf(difference / (deviation * math.sqrt(2.0)))
        return -torch.log(2.0 * scale) - absolute / scale

    @override
    def _predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the log density of the sum of a normal and a Laplace variable (closed form)."""
        scale = hyperparameters["scale"]
        f_variance = f_variance.clamp_min(MIN_VARIANCE)
        deviation = torch.sqrt(f_variance)
        difference = (y - f_mean) / scale
        shift = f_variance / scale
        log_ndtr = torch.special.log_ndtr
        tails = torch.stack(
            [
                -difference + log_ndtr((y - f_mean - shift) / deviation),
                difference + log_ndtr(-(y - f_mean + shift) / deviation),
            ]
        )
        return -torch.log(2.0 * scale) + 0.5 * f_variance / scale**2 + torch.logsumexp(tails, dim=0)


class BernoulliLikelihood(Likelihood):
    r"""Binary data with a logit link: :math:`p(y = 1 \mid f) = 1 / (1 + e^{-f})`.

    The observed values are 0 or 1. The likelihood has no hyperparameters.
    """

    data_range = (0.0, 1.0)

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        del hyperparameters
        return y * f - functional.softplus(f)

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        del hyperparameters
        return torch.sigmoid(f)

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        del hyperparameters
        probability = torch.sigmoid(f)
        return probability * (1.0 - probability)

    @override
    def initial_bias(self, y: np.ndarray) -> np.ndarray:
        """Return the logit of the mean of each observed dimension."""
        return _logit(np.clip(np.nanmean(y, axis=0), 0.05, 0.95))

    @override
    def _expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return ``y f_mean - E[softplus(f)]``. Only the second term needs the quadrature."""
        del hyperparameters
        f, weights = self._points(f_mean, f_variance)
        return y * f_mean - functional.softplus(f) @ weights


class PoissonLikelihood(Likelihood):
    r"""Count data with a log link: :math:`y \sim \mathrm{Poisson}(e^{f})`.

    The observed values are integers that are not negative. The likelihood has no hyperparameters. The expected log
    probability has a closed form.
    """

    data_range = (0.0, math.inf)

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        del hyperparameters
        return y * f - torch.exp(f) - torch.lgamma(y + 1.0)

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        del hyperparameters
        return torch.exp(f)

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        del hyperparameters
        return torch.exp(f)

    @override
    def to_real_line(self, y: np.ndarray) -> np.ndarray:
        """Return ``log(1 + y)``."""
        return np.log1p(y)

    @override
    def initial_bias(self, y: np.ndarray) -> np.ndarray:
        """Return the log of the mean of each observed dimension."""
        return np.log(np.nanmean(y, axis=0) + 1.0e-3)

    @override
    def _expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return ``y f_mean - exp(f_mean + f_variance / 2) - log y!`` (closed form)."""
        del hyperparameters
        return y * f_mean - torch.exp(f_mean + 0.5 * f_variance) - torch.lgamma(y + 1.0)

    @override
    def predictive_moments(
        self, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and the variance of ``y`` from the moments of a log-normal rate (closed form)."""
        del hyperparameters
        mean = torch.exp(f_mean + 0.5 * f_variance)
        return mean, mean + torch.expm1(f_variance) * mean**2

    @override
    def _predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        """Return the log predictive density from a quadrature around the mode of ``p(y | f) q(f)``.

        A quadrature of q(f) is not accurate for large counts: ``p(y | f)`` is then much narrower than q(f). Newton's
        method finds the mode. It starts at the smaller of two upper limits of the mode. From the right of the mode, the
        steps cannot go too far.
        """
        prior_precision = torch.reciprocal(f_variance.clamp_min(MIN_VARIANCE))
        limit = torch.log1p(y + prior_precision * f_mean.clamp_min(0.0))
        mode = torch.minimum(torch.maximum(f_mean, torch.log(y.clamp_min(torch.finfo(y.dtype).tiny))), limit)
        for _ in range(MODE_STEPS):
            rate = torch.exp(mode)
            mode = mode + (y - rate - prior_precision * (mode - f_mean)) / (rate + prior_precision)
        precision = torch.exp(mode) + prior_precision
        f, weights = self._points(mode, torch.reciprocal(precision))
        # The ratio of q(f) to the normal distribution of the quadrature.
        log_ratio = 0.5 * (torch.log(prior_precision / precision).unsqueeze(-1)) + 0.5 * (
            precision.unsqueeze(-1) * (f - mode.unsqueeze(-1)) ** 2
            - prior_precision.unsqueeze(-1) * (f - f_mean.unsqueeze(-1)) ** 2
        )
        log_density = self.log_prob(y.unsqueeze(-1), f, hyperparameters)
        return torch.logsumexp(log_density + log_ratio + torch.log(weights), dim=-1)


class BetaLikelihood(Likelihood):
    r"""Data in the unit interval with a logit link: :math:`y \sim \mathrm{Beta}(\mu s, (1 - \mu) s)`.

    The mean is :math:`\mu = 1 / (1 + e^{-f})`. The hyperparameter is the concentration :math:`s`. A large
    concentration gives a small variance. The observed values are proportions, for example pixel intensities.

    The density of a beta distribution is not finite at 0 and at 1. The class moves each observed value into the
    interval from :data:`UNIT_INTERVAL_MARGIN` to ``1 - UNIT_INTERVAL_MARGIN``. For a value of exactly 0 or 1, the
    log density then depends on this margin, and so do the lower bound and the concentration that the model learns.
    If the data has such values, move all values into the open interval first, for example with
    ``(y * (n - 1) + 0.5) / n`` for ``n`` rows (Smithson and Verkuilen, 2006). A model gives a warning if the
    training data has a value of exactly 0 or 1.

    The predictive density uses a quadrature of q(f). It is not accurate if the beta distribution is much narrower than
    q(f): with a concentration of 1000 and a standard deviation of 1 of q(f), the error is several nats. Then use more
    quadrature points.
    """

    fill_value = 0.5
    data_range = (0.0, 1.0)

    @override
    def hyperparameter_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"concentration": (1,)}

    @staticmethod
    def _unit(value: torch.Tensor) -> torch.Tensor:
        """Keep values in the open unit interval."""
        return value.clamp(UNIT_INTERVAL_MARGIN, 1.0 - UNIT_INTERVAL_MARGIN)

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        """Return the log density of a beta distribution with the mean ``sigmoid(f)``.

        The function moves ``y`` and the mean into the open interval by :data:`UNIT_INTERVAL_MARGIN`.
        """
        concentration = hyperparameters["concentration"]
        y = self._unit(y)
        first = self._unit(torch.sigmoid(f)) * concentration
        second = concentration - first
        return (
            torch.lgamma(concentration)
            - torch.lgamma(first)
            - torch.lgamma(second)
            + (first - 1.0) * torch.log(y)
            + (second - 1.0) * torch.log1p(-y)
        )

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return torch.sigmoid(f) + torch.zeros_like(hyperparameters["concentration"])

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        mean = torch.sigmoid(f)
        return mean * (1.0 - mean) / (1.0 + hyperparameters["concentration"])

    @override
    def to_real_line(self, y: np.ndarray) -> np.ndarray:
        """Return the logit of the observed values. Give a warning if a value is exactly 0 or 1."""
        if np.any((y == 0.0) | (y == 1.0)):
            msg = (
                "The data has values of exactly 0 or 1. The beta likelihood moves them to "
                f"{UNIT_INTERVAL_MARGIN:g} and 1 - {UNIT_INTERVAL_MARGIN:g}, and the lower bound depends on this "
                "margin. Move the data into the open interval first, for example with (y * (n - 1) + 0.5) / n for "
                "n rows."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        return _logit(np.clip(y, 1.0e-3, 1.0 - 1.0e-3))

    @override
    def initial_bias(self, y: np.ndarray) -> np.ndarray:
        """Return the logit of the mean of each observed dimension."""
        return _logit(np.clip(np.nanmean(y, axis=0), 0.05, 0.95))


def _rows(value: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Return some rows of a tensor. A tensor with one row keeps it, so it broadcasts to all rows."""
    return value if value.shape[0] == 1 else value[index]


class MixedLikelihood(Likelihood):
    """A different likelihood for each group of observed dimensions, for data with more than one type.

    For example, some observed dimensions can be binary and the others can be real. The first dimension of each
    tensor argument must be the observed dimension, with the size ``D`` or 1.

    Parameters
    ----------
    likelihoods : sequence of Likelihood
        The likelihood of each group.
    columns : sequence of sequence of int
        The observed dimensions of each group. Each observed dimension from 0 to ``D - 1`` must be in one group.

    Examples
    --------
    >>> likelihood = MixedLikelihood([GaussianLikelihood(), BernoulliLikelihood()], [range(0, 8), range(8, 12)])
    """

    def __init__(self, likelihoods: Sequence[Likelihood], columns: Sequence[Sequence[int]]) -> None:
        super().__init__()
        if not likelihoods or len(likelihoods) != len(columns):
            msg = "Give one group of observed dimensions for each likelihood, and at least one likelihood."
            raise ValueError(msg)
        self.likelihoods = tuple(likelihoods)
        self.columns = tuple(tuple(int(c) for c in group) for group in columns)
        order = [c for group in self.columns for c in group]
        if sorted(order) != list(range(len(order))):
            msg = f"Each observed dimension from 0 to {len(order) - 1} must be in one group. The groups are {columns}."
            raise ValueError(msg)
        self.num_dims = len(order)
        self._inverse = np.argsort(np.asarray(order))

    @override
    def hyperparameter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the shape of each hyperparameter of all likelihoods.

        The name of each hyperparameter starts with the position of its likelihood, for example
        ``"l0_noise_precision"``.
        """
        return {
            f"l{position}_{name}": shape
            for position, likelihood in enumerate(self.likelihoods)
            for name, shape in likelihood.hyperparameter_shapes().items()
        }

    def _dispatch(
        self,
        call: Callable[[Likelihood, dict[str, torch.Tensor], tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]],
        hyperparameters: Hyperparameters,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Call a function of each likelihood with the rows of its group, and put the results in the row order."""
        device = tensors[0].device
        parts = []
        for position, (likelihood, group) in enumerate(zip(self.likelihoods, self.columns, strict=True)):
            index = torch.as_tensor(group, dtype=torch.int64, device=device)
            prefix = f"l{position}_"
            values = {
                name.removeprefix(prefix): _rows(value, index)
                for name, value in hyperparameters.items()
                if name.startswith(prefix)
            }
            results = call(likelihood, values, tuple(_rows(tensor, index) for tensor in tensors))
            shape = torch.broadcast_shapes(*(r.shape for r in results), (len(group),) + (1,) * (results[0].ndim - 1))
            parts.append(tuple(r.expand(shape) for r in results))
        inverse = torch.as_tensor(self._inverse, dtype=torch.int64, device=device)
        return tuple(torch.cat(column, dim=0)[inverse] for column in zip(*parts, strict=True))

    @override
    def log_prob(self, y: torch.Tensor, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return self._dispatch(lambda lik, h, t: (lik.log_prob(t[0], t[1], h),), hyperparameters, y, f)[0]

    @override
    def conditional_mean(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return self._dispatch(lambda lik, h, t: (lik.conditional_mean(t[0], h),), hyperparameters, f)[0]

    @override
    def conditional_variance(self, f: torch.Tensor, hyperparameters: Hyperparameters) -> torch.Tensor:
        return self._dispatch(lambda lik, h, t: (lik.conditional_variance(t[0], h),), hyperparameters, f)[0]

    @override
    def expected_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        return self._dispatch(
            lambda lik, h, t: (lik.expected_log_prob(t[0], t[1], t[2], h),), hyperparameters, y, f_mean, f_variance
        )[0]

    @override
    def predictive_moments(
        self, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, variance = self._dispatch(
            lambda lik, h, t: lik.predictive_moments(t[0], t[1], h), hyperparameters, f_mean, f_variance
        )
        return mean, variance

    @override
    def predictive_log_prob(
        self, y: torch.Tensor, f_mean: torch.Tensor, f_variance: torch.Tensor, hyperparameters: Hyperparameters
    ) -> torch.Tensor:
        return self._dispatch(
            lambda lik, h, t: (lik.predictive_log_prob(t[0], t[1], t[2], h),), hyperparameters, y, f_mean, f_variance
        )[0]

    @override
    def start_values(self, y: np.ndarray) -> np.ndarray:
        """Return the start values of each group from its likelihood."""
        y = np.asarray(y, dtype=np.float64)
        if y.shape[1] != self.num_dims:
            msg = f"The groups have {self.num_dims} observed dimensions, but the data has {y.shape[1]}."
            raise ValueError(msg)
        values = np.empty_like(y)
        for likelihood, group in zip(self.likelihoods, self.columns, strict=True):
            values[:, list(group)] = likelihood.start_values(y[:, list(group)])
        return values

    @override
    def initial_bias(self, y: np.ndarray) -> np.ndarray | None:
        """Return the initial bias of each observed dimension from its likelihood.

        It is zero for a likelihood without a bias. If no likelihood has a bias, the result is ``None``.
        """
        y = np.asarray(y, dtype=np.float64)
        bias = np.zeros(self.num_dims)
        found = False
        for likelihood, group in zip(self.likelihoods, self.columns, strict=True):
            initial = likelihood.initial_bias(y[:, list(group)])
            if initial is not None:
                bias[list(group)] = initial
                found = True
        return bias if found else None
