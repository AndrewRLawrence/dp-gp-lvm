"""The base classes of the models with the collapsed lower bound: the bound, test data, and predictions.

The models differ only in the kernels of the observed dimensions. :class:`~dp_gp_lvm.BayesianGPLVM` has one kernel for
all observed dimensions, :class:`~dp_gp_lvm.MRD` has one for each view, and :class:`~dp_gp_lvm.DPGPLVM` has one for each
observed dimension. A model gives its kernels as :class:`~dp_gp_lvm._bound.View` objects. All other steps are here.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import override

import torch
from torch import nn

from dp_gp_lvm._base import LatentVariableModel, expand_test_data
from dp_gp_lvm._bound import View
from dp_gp_lvm._numerics import ArrayInput
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.latent_priors import JointLatents
from dp_gp_lvm.means import PsiMeanFunction, total_ard_weights
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import (
    InputPrediction,
    LatentPrediction,
    MissingDataBound,
    MissingDataPrediction,
    NewDataBound,
)

#: The fits use a smaller matrix in place of the data of a view if ``D`` is more than this number times ``N``. For
#: ``D = 2 N``, the smaller matrix did not make an evaluation of the bound measurably faster.
WIDE_DATA_RATIO = 4


def compress(y: torch.Tensor) -> torch.Tensor:
    """Return an ``N x N`` matrix ``R`` with ``R Rᵀ = Y Yᵀ`` if the data ``(N, D)`` are wide. If not, return the data.

    The bound of observed dimensions that share a kernel uses the data only through ``Y Yᵀ`` (Damianou et al. 2016,
    section 3.4). With ``R = U Λ^½`` from the eigendecomposition ``Y Yᵀ = U Λ Uᵀ``, the time for one evaluation does not
    depend on ``D``. The error of ``R Rᵀ`` is a small multiple of the rounding error of ``Y Yᵀ``.
    """
    if y.shape[1] <= WIDE_DATA_RATIO * y.shape[0]:
        return y
    values = y.to(dtype=torch.float64, device="cpu")
    # torch.linalg.eigh gives the same bits in each call. See dp_gp_lvm._init.leading_eigenvectors.
    eigenvalues, eigenvectors = torch.linalg.eigh(values @ values.T)
    # A rounding error can make an eigenvalue of zero negative.
    return (eigenvectors * eigenvalues.clamp_min(0.0).sqrt()).to(dtype=y.dtype, device=y.device)


@dataclass(frozen=True)
class _Block:
    """Some observed dimensions with values at the same test points ``rows``.

    ``dims`` has their positions in the :class:`_JointView`, and ``y_test`` has their values. ``num_dims`` is their
    number before the use of :func:`compress`.
    """

    dims: slice
    rows: torch.Tensor
    y_test: torch.Tensor
    num_dims: int


class _JointView:
    """A view with training data and test data, which can have missing values.

    Each observed dimension uses the training points and the test points at which it has a value. The bound has the
    formula of the training bound (Damianou et al. 2016, section 4.1 and eq. 52). The observed dimensions with values at
    the same test points are one block, and the order of the observed dimensions is the order of the blocks.

    ``y_train`` has the shape ``(N, D)``, and ``y_test`` has the shape ``(N*, D)`` with ``NaN`` for a missing value.
    ``training`` has the means and the variances of the training points, or ``None`` if they depend on the test points.
    With ``fast``, the blocks use :func:`compress`, and the bound has no gradient with respect to the data.
    """

    def __init__(
        self,
        view: View,
        y_train: torch.Tensor,
        y_test: torch.Tensor,
        training: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        fast: bool,
    ) -> None:
        patterns, pattern_of_dim = torch.unique(~torch.isnan(y_test), dim=1, return_inverse=True)
        order, train, blocks, start = [], [], [], 0
        for index, observed in enumerate(patterns.T):
            dims, rows = torch.nonzero(pattern_of_dim == index)[:, 0], torch.nonzero(observed)[:, 0]
            values = torch.cat([y_train[:, dims], y_test[rows][:, dims]])
            if fast and view.shared:
                values = compress(values)
            stop = start + values.shape[1]
            blocks.append(_Block(slice(start, stop), rows, values[y_train.shape[0] :], dims.shape[0]))
            order.append(dims)
            train.append(values[: y_train.shape[0]])
            start = stop
        self.view = view.select(torch.cat(order))
        self.y_train = torch.hstack(train)
        self.blocks = blocks
        self.statistics = None if training is None else self.view.statistics(*training, self.y_train)

    def bound(self, latents: JointLatents) -> torch.Tensor:
        """Return the lower bound of the view without the KL divergence."""
        training = self.statistics
        if training is None:
            training = self.view.statistics(latents.train_mean, latents.train_variance, self.y_train)
        terms = []
        for block in self.blocks:
            view, statistics = self.view.select(block.dims), self.view.select_statistics(training, block.dims)
            if block.rows.shape[0] > 0:
                mean, variance = latents.test_mean[block.rows], latents.test_variance[block.rows]
                statistics = statistics + view.statistics(mean, variance, block.y_test)
            terms.append(view.total(statistics, block.num_dims))
        return torch.stack(terms).sum()


class CollapsedModel(LatentVariableModel):
    """The base class for the models with the collapsed lower bound.

    A subclass implements :meth:`_views`, :meth:`_view_data`, :meth:`_dimension_weights`, and
    :meth:`_raw_hyperparameters`.
    """

    #: The smaller matrices in place of the training data of each view, only in the context :meth:`constant_data`.
    _compressed: list[torch.Tensor] | None = None

    @abstractmethod
    def _views(self) -> list[View]:
        """Return the kernels of the observed dimensions, with the current hyperparameters."""

    @abstractmethod
    def _view_data(self) -> list[torch.Tensor]:
        """Return the training data of each view, each with the shape ``(N, Dv)``."""

    @contextmanager
    def constant_data(self) -> Generator[None]:
        """Make many evaluations of the bound faster for wide data. Do not change the training data in the context.

        If the ``Dv`` observed dimensions of a view share one kernel and ``Dv`` is more than ``4 N``, the bound uses an
        ``N x N`` matrix in place of the data. :func:`~dp_gp_lvm.fit` uses this context.
        """
        with torch.no_grad():
            pairs = zip(self._views(), self._view_data(), strict=True)
            self._compressed = [compress(y) if view.shared else y for view, y in pairs]
        try:
            yield
        finally:
            self._compressed = None

    def _free_energy(self, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
        """Return :meth:`free_energy` for the marginal means and variances of q(X)."""
        data = self._view_data()
        values = data if self._compressed is None else self._compressed
        terms = [
            view.total(view.statistics(mean, variance, value), y.shape[1])
            for view, value, y in zip(self._views(), values, data, strict=True)
        ]
        return torch.stack(terms).sum()

    def _lower_bound(self) -> torch.Tensor:
        """Return :meth:`free_energy` minus the KL divergence of q(X)."""
        mean, variance, kl = self._posterior()
        return self._free_energy(mean, variance) - kl

    def free_energy(self) -> torch.Tensor:
        """Return the lower bound of the training data without the KL divergence of q(X): ``Σ_d F_d`` (paper eq. 18)."""
        mean, variance, _ = self._posterior()
        return self._free_energy(mean, variance)

    def elbo(self) -> torch.Tensor:
        """Return the lower bound of the log evidence: :meth:`free_energy` minus the KL divergence of q(X), as a scalar.

        The value does not include the log density of the hyperparameters. The value of ``elbo`` of the other models and
        :meth:`objective` of all models include it.
        """
        return self._lower_bound()

    @override
    def objective(self) -> torch.Tensor:
        """Return the negative sum of the lower bound and the prior terms, as a scalar. Training minimises it."""
        return -(self._lower_bound() + self.prior_terms())

    def _joint_views(self, y_test: torch.Tensor, *, fast: bool) -> list[_JointView]:
        """Return each view with its part of the test data ``(N*, D)``. See :class:`_JointView` for ``fast``."""
        training = None if self.latent_prior.coupled else self._posterior()[:2]
        data = self._view_data()
        parts = y_test.split([y.shape[1] for y in data], dim=1)
        return [_JointView(*values, training, fast=fast) for values in zip(self._views(), data, parts, strict=True)]

    def _joint_bound(self, joint: list[_JointView], latents: JointLatents) -> torch.Tensor:
        """Return the lower bound of the training data and the test data together."""
        return torch.stack([view.bound(latents) for view in joint]).sum() - latents.kl

    def _fit_test_data(
        self,
        y_test: torch.Tensor,
        inputs: tuple[ArrayInput | None, ArrayInput | None],
        iterations: int,
        learning_rate: float,
        optimiser: OptimiserName,
        *,
        use_pca: bool,
    ) -> tuple[JointLatents, list[float]]:
        """Fit q(X*) to the test data ``(N*, D)`` of all observed dimensions. ``NaN`` marks a missing value."""
        with torch.no_grad():
            joint = self._joint_views(y_test, fast=True)
        return self._fit_test_latents(
            lambda latents: self._joint_bound(joint, latents),
            torch.hstack(self._view_data()),
            y_test,
            inputs,
            iterations,
            learning_rate,
            optimiser,
            use_pca=use_pca,
        )

    def _new_data_bound(self, y_test: torch.Tensor, latents: JointLatents) -> NewDataBound:
        """Return the lower bound terms for test data ``(N*, D)`` of all observed dimensions."""
        lower_bound = self._joint_bound(self._joint_views(y_test, fast=False), latents)
        return NewDataBound(lower_bound, lower_bound - self._lower_bound())

    def _view_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return the posterior means and variances of the weights of the mean functions of each view, ``(Dv, K)``."""
        with torch.no_grad():
            mean, variance, _ = self._posterior()
            return [
                view.mean_weights(view.statistics(mean, variance, y))
                for view, y in zip(self._views(), self._view_data(), strict=True)
            ]

    def _predict(
        self, train_mean: torch.Tensor, train_variance: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive mean and variance of each observed dimension at test points, each ``(N*, D)``.

        The arguments are the moments of the training points and of the test points. The prediction uses the training
        statistics, as in Damianou et al. (2016), appendix D.2.
        """
        moments = [
            view.predict(view.statistics(train_mean, train_variance, y), mean, variance)
            for view, y in zip(self._views(), self._view_data(), strict=True)
        ]
        means, variances = zip(*moments, strict=True)
        return torch.hstack(means), torch.hstack(variances)

    def predict_observations(
        self, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive mean and variance of each observed dimension at latent points with uncertainty.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The marginal means of the latent points, with the shape ``(N*, Q)``.
        latent_variance : torch.Tensor
            The marginal variances of the latent points, with the shape ``(N*, Q)``.

        Returns
        -------
        tuple of torch.Tensor
            The predictive means and variances, each with the shape ``(N*, D)``.
        """
        self._check_latent_points(latent_mean, latent_variance)
        train_mean, train_variance, _ = self._posterior()
        return self._predict(train_mean, train_variance, latent_mean, latent_variance)


class SingleViewModel(CollapsedModel):
    """The base class for the collapsed models with one data array ``y_train``. It has their prediction methods."""

    y_train: torch.Tensor
    x_u: nn.Parameter

    @property
    @abstractmethod
    def kernel(self) -> ARDRBFKernel:
        """The ARD RBF kernels with the current hyperparameters."""

    @property
    @abstractmethod
    def mean_function(self) -> PsiMeanFunction | None:
        """The mean functions with the current weight variances, or ``None`` for a zero mean."""

    @property
    def ard_weights(self) -> torch.Tensor:
        """The ARD weights of each kernel, with the shape ``(B, Q)``. They include the weights of the mean function."""
        return total_ard_weights(self.kernel, self.mean_function)

    @override
    def _dimension_weights(self) -> torch.Tensor:
        return self.ard_weights.expand(self.y_train.shape[1], -1)

    @property
    def signal_variance(self) -> torch.Tensor:
        """The signal variance of each kernel, with the shape ``(B, 1)``."""
        return self.kernel.signal_variance

    @property
    def inducing_input(self) -> torch.Tensor:
        """The inducing inputs, with the shape ``(M, Q)``."""
        return self.x_u

    @override
    def _view_data(self) -> list[torch.Tensor]:
        return [self.y_train]

    def mean_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior means and variances of the weights of the mean function, each with the shape ``(D, K)``.

        The order of the weights is the order of the basis functions: for :class:`~dp_gp_lvm.LinearMean`, the offset
        and then the slopes.
        """
        return self._view_weights()[0]

    def _test_data(self, y: ArrayInput, *, partial: bool) -> tuple[torch.Tensor, slice]:
        """Return test data with ``D`` columns, and the columns that a prediction returns."""
        return expand_test_data(self._tensor(y), self.y_train.shape[1], partial=partial)

    def new_data_bound(
        self,
        y_test: ArrayInput,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> NewDataBound:
        """Return the lower bound terms for test data at a given q(X*).

        Parameters
        ----------
        y_test : array_like
            The test data, with the shape ``(N*, D)``. ``NaN`` marks a missing value.
        test_mean : torch.Tensor
            The means of q(X*), with the shape ``(N*, Q)``.
        test_variance : torch.Tensor
            The diagonal variances of q(X*), with the shape ``(N*, Q)``.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        NewDataBound
            The joint lower bound and the approximate test log-likelihood.
        """
        data, _ = self._test_data(y_test, partial=False)
        latents = self._joint_latents(test_mean, test_variance, len(data), test_inputs, test_sequence_ids)
        return self._new_data_bound(data, latents)

    def missing_data_bound(
        self,
        y_observed: ArrayInput,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> MissingDataBound:
        """Return the lower bound and the predictive distribution for partly observed test data at a given q(X*).

        Parameters
        ----------
        y_observed : array_like
            The test data. See :meth:`predict_missing_data`.
        test_mean : torch.Tensor
            The means of q(X*), with the shape ``(N*, Q)``.
        test_variance : torch.Tensor
            The diagonal variances of q(X*), with the shape ``(N*, Q)``.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataBound
            The joint lower bound and the predictive distribution.
        """
        data, predicted = self._test_data(y_observed, partial=True)
        latents = self._joint_latents(test_mean, test_variance, len(data), test_inputs, test_sequence_ids)
        return self._missing_data_bound(data, predicted, latents)

    def _missing_data_bound(self, data: torch.Tensor, predicted: slice, latents: JointLatents) -> MissingDataBound:
        """Return the lower bound for test data ``(N*, D)``, and the predictive distribution of some columns."""
        lower_bound = self._joint_bound(self._joint_views(data, fast=False), latents)
        moments = (latents.train_mean, latents.train_variance, latents.test_mean, latents.test_variance)
        mean, variance = self._predict(*moments)
        return MissingDataBound(lower_bound, mean[:, predicted], variance[:, predicted])

    def predict_new_latent_variables(
        self,
        y_test: ArrayInput,
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        use_pca: bool = False,
        optimiser: OptimiserName = "adam-lbfgs",
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> LatentPrediction:
        """Fit q(X*) for test data. The model parameters do not change.

        Parameters
        ----------
        y_test : array_like
            The test data, with the shape ``(N*, D)``. ``NaN`` marks a missing value.
        iterations : int, default 1000
            The maximum number of optimiser steps from each start.
        learning_rate : float, default 0.05
            The Adam learning rate.
        use_pca : bool, default False
            If true, start q(X*) at the PCA of the test data. If false, start at the nearest training points. Without a
            :class:`~dp_gp_lvm.GPPrior`, the fit then has two starts, with large and with small variances. With a
            :class:`~dp_gp_lvm.GPPrior`, a test point in a training sequence always starts at the GP prediction.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        LatentPrediction
            The optimised q(X*) and the lower bound terms.
        """
        data, _ = self._test_data(y_test, partial=False)
        inputs = (test_inputs, test_sequence_ids)
        latents, history = self._fit_test_data(data, inputs, iterations, learning_rate, optimiser, use_pca=use_pca)
        with torch.no_grad():
            bound = self._new_data_bound(data, latents)
        return LatentPrediction(latents.test_mean, latents.test_variance, bound, history)

    def predict_missing_data(
        self,
        y_observed: ArrayInput,
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        use_pca: bool = False,
        optimiser: OptimiserName = "adam-lbfgs",
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> MissingDataPrediction[MissingDataBound]:
        """Fit q(X*) for partly observed test data, and predict the missing values.

        Parameters
        ----------
        y_observed : array_like
            The test data. Give the first ``Do`` dimensions with the shape ``(N*, Do)``: the model predicts the
            other ``D - Do`` dimensions. Or give all dimensions with the shape ``(N*, D)`` and ``NaN`` for each
            missing value: the model predicts all ``D`` dimensions.
        iterations : int, default 1000
            The maximum number of optimiser steps from each start.
        learning_rate : float, default 0.05
            The Adam learning rate.
        use_pca : bool, default False
            If true, start q(X*) at the PCA of the test data. If false, start at the nearest training points. Without a
            :class:`~dp_gp_lvm.GPPrior`, the fit then has two starts, with large and with small variances. With a
            :class:`~dp_gp_lvm.GPPrior`, a test point in a training sequence always starts at the GP prediction.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataPrediction
            The optimised q(X*) and the predictive distribution.
        """
        data, predicted = self._test_data(y_observed, partial=True)
        inputs = (test_inputs, test_sequence_ids)
        latents, history = self._fit_test_data(data, inputs, iterations, learning_rate, optimiser, use_pca=use_pca)
        with torch.no_grad():
            bound = self._missing_data_bound(data, predicted, latents)
        return MissingDataPrediction(latents.test_mean, latents.test_variance, bound, history)

    def predict_from_inputs(
        self, test_inputs: ArrayInput, *, test_sequence_ids: ArrayInput | None = None
    ) -> InputPrediction:
        """Predict the observed dimensions at new inputs of the GP prior, without test data.

        The latent points come from the GP prediction at the test inputs (Damianou et al. 2016, section 4.2). Use
        this method to interpolate or to forecast a sequence.

        Parameters
        ----------
        test_inputs : array_like
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        InputPrediction
            The marginals of q(X*) and the predictive mean and variance of each observed dimension.
        """
        with torch.no_grad():
            latent_mean, latent_variance = self._predict_latents_from_inputs(test_inputs, test_sequence_ids)
            mean, variance = self.predict_observations(latent_mean, latent_variance)
        return InputPrediction(latent_mean, latent_variance, mean, variance)
