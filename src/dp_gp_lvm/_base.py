"""Shared parts of the latent variable models: q(X), the prior p(X), validation, and test initialisation."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from numbers import Integral

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._init import nearest_observed_neighbour, pca_latent_init
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_tensor, check_dtype, inverse_softplus, positive
from dp_gp_lvm.distributions import log_normal_prior
from dp_gp_lvm.latent_priors import JointLatents, LatentPrior, Posterior, StandardNormalPrior
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import TestLatents, frozen, optimise_test_latents

#: The default number of latent dimensions ``Q``.
DEFAULT_LATENT_DIMS = 10

#: The default number of inducing points ``M``.
DEFAULT_INDUCING_POINTS = 25

#: The standard deviation of the noise that the initial inducing inputs and test means get.
INIT_NOISE_SCALE = 0.01

#: The seed of the initial values in a fit of test data, and of its fixed samples in an SVI model. A second call with
#: the same arguments thus gives the same result.
TEST_FIT_SEED = 20190610


def check_positive_int(name: str, value: int) -> None:
    """Raise an error if ``value`` is not a positive integer. ``name`` is its name in the error message."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        msg = f"{name} must be a positive integer. The value is {value!r}."
        raise ValueError(msg)


def check_truncation_level(truncation_level: int, shape: tuple[int, ...]) -> None:
    """Raise an error if the number of DP components ``T`` is not possible for data with the shape ``(N, D)``."""
    check_positive_int("truncation_level", truncation_level)
    if truncation_level > min(shape):
        msg = "The truncation level must not be more than the number of observations or observed dimensions."
        raise ValueError(msg)


def expand_test_data(y: torch.Tensor, num_dims: int, *, partial: bool) -> tuple[torch.Tensor, slice]:
    """Return test data with ``D`` columns, and the columns that a prediction returns.

    Partial test data can have fewer columns. The function then adds columns of ``NaN``, and the prediction returns
    these columns. With ``D`` columns, the prediction returns all columns.
    """
    width = y.shape[-1]
    if y.ndim != 2 or width == 0 or width > num_dims or (not partial and width != num_dims):
        limit = f"not more than {num_dims}" if partial else str(num_dims)
        msg = f"The test data must have the shape (N*, K), with {limit} columns. The shape is {tuple(y.shape)}."
        raise ValueError(msg)
    if torch.isnan(y).all():
        msg = "The test data must have at least one observed value."
        raise ValueError(msg)
    if torch.isinf(y).any():
        msg = "The test data must have finite values, or NaN for a missing value."
        raise ValueError(msg)
    if width == num_dims:
        return y, slice(None)
    missing = torch.full((y.shape[0], num_dims - width), math.nan, dtype=y.dtype, device=y.device)
    return torch.cat([y, missing], dim=1), slice(width, None)


def expand_test_views(
    views: Sequence[torch.Tensor], view_dims: Sequence[int], *, partial: bool
) -> tuple[torch.Tensor, list[slice]]:
    """Return the test views as one array with ``D`` columns, and the columns of each view that a prediction returns.

    Partial test data can have only the first views. The function then adds columns of ``NaN``, and the prediction
    returns the other views. With all views, the prediction returns all views.
    """
    count, stops = len(views), np.cumsum(view_dims).tolist()
    if partial and not 0 < count <= len(view_dims):
        msg = "For missing data, give one or more test views, and not more than the number of training views."
        raise ValueError(msg)
    if not partial and count != len(view_dims):
        msg = "The number of test views must be the same as the number of training views."
        raise ValueError(msg)
    if len({v.shape[0] for v in views}) != 1:
        msg = "Each test view must have the same number of test points."
        raise ValueError(msg)
    if [v.shape[1] for v in views] != list(view_dims[:count]):
        msg = "Each test view must have the same number of dimensions as the training view."
        raise ValueError(msg)
    slices = [slice(stop - size, stop) for size, stop in zip(view_dims, stops, strict=True)]
    data, _ = expand_test_data(torch.hstack(list(views)), stops[-1], partial=True)
    return data, slices if count == len(view_dims) else slices[count:]


class LatentVariableModel(nn.Module, ABC):
    """The base class for models with a Gaussian q(X) over ``N`` latent points.

    The model keeps two free parameters for q(X), each with the shape ``(N, Q)``: ``x_mean`` and ``x_covar_raw``. With
    the standard normal prior, they are the means and the raw variances of q(X). With a
    :class:`~dp_gp_lvm.GPPrior`, they are the pseudo-observations of the latent points and their raw noise variances.

    Parameters
    ----------
    y_train : numpy.ndarray
        The training data that sets the initial latent means, with the shape ``(N, D)``.
    num_latent_dims : int
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.
    num_inducing_points : int
        The number of inducing points ``M``. It must not be more than ``N``.
    latent_prior : LatentPrior, optional
        The prior p(X). The default is the standard normal prior.
    seed : int, optional
        The seed of the random generator for the initial values.
    dtype : torch.dtype
        The floating point type of the parameters. A type other than float64 gives a warning.
    device : torch.device or str, optional
        The device of the parameters.
    """

    #: The initial value of each free variance of q(X).
    initial_latent_variance = 1.0

    def __init__(
        self,
        y_train: np.ndarray,
        num_latent_dims: int,
        num_inducing_points: int,
        *,
        latent_prior: LatentPrior | None = None,
        seed: int | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        check_positive_int("num_latent_dims", num_latent_dims)
        check_positive_int("num_inducing_points", num_inducing_points)
        if num_inducing_points > y_train.shape[0]:
            msg = "The number of inducing points must not be more than the number of observations."
            raise ValueError(msg)
        if not np.isfinite(y_train).all():
            msg = (
                "The training data must have finite values. Only the SVI models, for example SVIDPGPLVM, take NaN for "
                "a missing value."
            )
            raise ValueError(msg)
        check_dtype(dtype)
        super().__init__()
        self.num_latent_dims = num_latent_dims
        self.num_inducing_points = num_inducing_points
        self._rng = np.random.default_rng(seed)
        self.x_init = pca_latent_init(y_train, num_latent_dims, warn=True)
        num_samples = y_train.shape[0]
        self.latent_prior = StandardNormalPrior() if latent_prior is None else latent_prior
        self.latent_prior.check_num_points(num_samples)
        self.latent_prior.to(dtype=dtype, device=device)
        self.x_mean = nn.Parameter(as_tensor(self.x_init, dtype=dtype, device=device))
        shape = (num_samples, num_latent_dims)
        self.x_covar_raw = nn.Parameter(self._tensor(inverse_softplus(self.initial_latent_variance, shape)))

    def _tensor(self, value: ArrayInput) -> torch.Tensor:
        """Convert a value to a tensor with the present type and device of the model."""
        return as_tensor(value, dtype=self.x_mean.dtype, device=self.x_mean.device)

    def _inducing_parameter(self) -> nn.Parameter:
        """Return new inducing inputs: a random subset of the PCA means plus a little noise."""
        subset = self._rng.permutation(self.x_init)[: self.num_inducing_points]
        return nn.Parameter(self._tensor(subset + self._rng.normal(scale=INIT_NOISE_SCALE, size=subset.shape)))

    def _posterior(self) -> Posterior:
        """Return the marginal means and variances of q(X), and KL(q(X) || p(X))."""
        return self.latent_prior.posterior(self.x_mean, positive(self.x_covar_raw))

    @property
    def latent_mean(self) -> torch.Tensor:
        """The marginal means of q(X), with the shape ``(N, Q)``."""
        return self._posterior().mean

    @property
    def latent_variance(self) -> torch.Tensor:
        """The marginal variances of q(X), with the shape ``(N, Q)``."""
        return self._posterior().variance

    def kl_divergence(self) -> torch.Tensor:
        """Return KL(q(X) || p(X))."""
        return self._posterior().kl

    def _check_latent_points(self, mean: torch.Tensor, variance: torch.Tensor) -> None:
        """Raise an error if the means and the variances of some latent points do not have ``Q`` columns."""
        if mean.ndim != 2 or mean.shape[1] != self.num_latent_dims or variance.shape != mean.shape:
            msg = (
                f"The means and the variances of the latent points must have the shape (N*, Q) with "
                f"Q = {self.num_latent_dims}. The shapes are {tuple(mean.shape)} and {tuple(variance.shape)}."
            )
            raise ValueError(msg)

    def _joint_latents(
        self,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        num_test: int,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> JointLatents:
        """Return q(X, X*) of the training points and ``N*`` (``num_test``) test points.

        ``test_mean`` and ``test_variance`` have the free parameters of the test points, with the shape ``(N*, Q)``.
        With a prior that couples the points, they can have ``N + N*`` rows. The first ``N`` rows then replace the free
        parameters of the training points in the model.
        """
        self._check_latent_points(test_mean, test_variance)
        mean, variance = self.x_mean, positive(self.x_covar_raw)
        num_train = mean.shape[0]
        if self.latent_prior.coupled and test_mean.shape[0] == num_train + num_test:
            mean, test_mean = test_mean.split([num_train, num_test])
            variance, test_variance = test_variance.split([num_train, num_test])
        if test_mean.shape[0] != num_test:
            msg = f"There are {num_test} test points, but {test_mean.shape[0]} latent points. Give one for each point."
            raise ValueError(msg)
        return self.latent_prior.joint(mean, variance, test_mean, test_variance, test_inputs, test_sequence_ids)

    def _predict_latents_from_inputs(
        self, test_inputs: ArrayInput, test_sequence_ids: ArrayInput | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the marginals of q(X*) at new inputs of a GP prior, without test data."""
        return self.latent_prior.predict(self.x_mean, positive(self.x_covar_raw), test_inputs, test_sequence_ids)

    def _initial_test_latents(
        self,
        y_train: torch.Tensor,
        y_test: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
        *,
        use_pca: bool = False,
    ) -> list[TestLatents]:
        """Return the starts of a fit of test data: the free parameters that the fit changes, at their initial values.

        ``y_train`` has the shape ``(N, D)``, and ``y_test`` has the shape ``(N*, D)`` with ``NaN`` for a missing value.
        By default, each test row starts at the mean of its nearest training row, with a little noise. The distance
        between two rows is the weighted mean of the squared differences of the values that the two rows have. The
        weights are the ARD weights of a latent dimension, so each latent dimension has its own nearest training row.
        If groups of observed dimensions are independent of each other, no training row is near to all of them. The
        noise has a fixed seed, so each call gives the same values.

        The prior gives the free variances of each start. Large variances let the means move far. If the data have
        little noise, small variances are much better in most cases. With ``use_pca``, the only start is the PCA of the
        observed dimensions without missing values, with the free variances 1.

        A GP prior couples the points. Thus, the result also has a copy of the free parameters of the training points
        (Damianou et al. 2016, section 4.2 and appendix D.1). A test point in a training sequence starts at the GP
        prediction from the training points.
        """
        train, test = y_train.detach().cpu().numpy(), y_test.detach().cpu().numpy()
        shape = (test.shape[0], self.num_latent_dims)
        if use_pca:
            variances: tuple[float, ...] = (1.0,)
            mean = self._tensor(pca_latent_init(test[:, ~np.isnan(test).any(axis=0)], self.num_latent_dims))
        else:
            variances = self.latent_prior.initial_test_variances
            weights = self._dimension_weights().detach().cpu().numpy()
            index = torch.as_tensor(nearest_observed_neighbour(train, test, weights), device=self.x_mean.device)
            noise = np.random.default_rng(TEST_FIT_SEED).normal(scale=INIT_NOISE_SCALE, size=shape)
            mean = self.latent_mean.gather(0, index) + self._tensor(noise)
        free_parameters = self.x_mean, positive(self.x_covar_raw)
        mean = self.latent_prior.initial_test_free_mean(mean, *free_parameters, test_inputs, test_sequence_ids)
        train_parameters = (self.x_mean, self.x_covar_raw) if self.latent_prior.coupled else ()
        return [
            TestLatents(mean, self._tensor(inverse_softplus(variance, shape)), *train_parameters)
            for variance in variances
        ]

    def _fit_test_latents(
        self,
        lower_bound: Callable[[JointLatents], torch.Tensor],
        y_train: torch.Tensor,
        y_test: torch.Tensor,
        inputs: tuple[ArrayInput | None, ArrayInput | None],
        iterations: int,
        learning_rate: float,
        optimiser: OptimiserName,
        *,
        use_pca: bool = False,
    ) -> tuple[JointLatents, list[float]]:
        """Maximise a lower bound with respect to q(X*). The parameters of the model do not change.

        ``inputs`` has the inputs and the sequences of the test points for a :class:`~dp_gp_lvm.GPPrior`. The result
        has the best q(X, X*) of all starts, and the lower bound before each optimiser step of its fit. If the noise is
        small, a Cholesky factorisation can fail in the fit from one start. This is an error only if each fit fails.
        """
        num_test = y_test.shape[0]
        with torch.no_grad():
            starts = self._initial_test_latents(y_train, y_test, *inputs, use_pca=use_pca)
        fits, failures = [], []
        for latents in starts:
            try:
                with frozen(self.parameters()):
                    history = optimise_test_latents(
                        lambda mean, variance: lower_bound(self._joint_latents(mean, variance, num_test, *inputs)),
                        latents,
                        iterations=iterations,
                        learning_rate=learning_rate,
                        optimiser=optimiser,
                    )
                with torch.no_grad():
                    joint = self._joint_latents(latents.free_mean.detach(), latents.free_variance, num_test, *inputs)
                    fits.append((float(lower_bound(joint)), joint, history))
            except torch.linalg.LinAlgError as error:
                failures.append(error)
        if not fits:
            raise failures[0]
        _, joint, history = max(fits, key=lambda fit: fit[0])
        return joint, history

    @abstractmethod
    def _dimension_weights(self) -> torch.Tensor:
        """Return the ARD weights of each observed dimension, with the shape ``(D, Q)``."""

    @abstractmethod
    def _raw_hyperparameters(self) -> list[torch.Tensor]:
        """Return the raw hyperparameters of the kernels, the noise or likelihood, and the mean functions, in order."""

    def _hyperparameters(self) -> list[torch.Tensor]:
        """Return the positive value of each raw hyperparameter, in the same order."""
        return [positive(raw) for raw in self._raw_hyperparameters()]

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of all hyperparameters (paper eq. 9), as a scalar.

        In a model with a Dirichlet process, the hyperparameters are the DP atoms.
        """
        return log_normal_prior(self._hyperparameters())

    def prior_terms(self) -> torch.Tensor:
        """Return the terms of the objective that do not depend on the data, on q(X), or on q(U).

        The result is the log density of the hyperparameters. In a model with a Dirichlet process, the lower bound of
        its terms is added.
        """
        return self.hyperprior_log_likelihood()

    @abstractmethod
    def objective(self) -> torch.Tensor:
        """Return the objective as a scalar. Training minimises it."""

    def forward(self) -> torch.Tensor:
        """Return :meth:`objective`."""
        return self.objective()
