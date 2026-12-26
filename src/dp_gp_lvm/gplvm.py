"""The Bayesian Gaussian process latent variable model (Bayesian GP-LVM) and Manifold Relevance Determination (MRD).

Both models use the collapsed variational lower bound of Damianou et al. (2016) with the psi statistics of an ARD RBF
kernel. MRD has one kernel and one set of inducing inputs for each view. All views share one latent space.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import override

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS, expand_test_views
from dp_gp_lvm._bound import View, check_psi_mean, with_mean
from dp_gp_lvm._collapsed import CollapsedModel, SingleViewModel
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_numpy, as_tensor, inverse_softplus, positive, positive_values
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.latent_priors import JointLatents, LatentPrior
from dp_gp_lvm.means import PsiMeanFunction, raw_mean_parameters, total_ard_weights
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import (
    LatentPrediction,
    MissingDataPrediction,
    NewDataBound,
    ViewsInputPrediction,
    ViewsMissingDataBound,
)

#: The initial value of every kernel hyperparameter.
INITIAL_HYPERPARAMETER = 1.0


def _kernel_parameters(num_latent_dims: int, dtype: torch.dtype, device: torch.device | str | None) -> nn.ParameterList:
    """Return the raw ARD weights, signal variance, and noise precision of one kernel."""
    shapes = [(1, num_latent_dims), (1, 1), (1, 1)]
    values = [inverse_softplus(INITIAL_HYPERPARAMETER, shape) for shape in shapes]
    return nn.ParameterList([nn.Parameter(as_tensor(value, dtype=dtype, device=device)) for value in values])


class BayesianGPLVM(SingleViewModel):
    """The Bayesian Gaussian process latent variable model.

    All observed dimensions share one kernel. The model optimises a collapsed variational lower bound.

    Parameters
    ----------
    y_train : array_like
        The training data, with the shape ``(N, D)``. Standardise each column to zero mean and unit variance.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.
    num_inducing_points : int, default 25
        The number of inducing points ``M``. It must not be more than ``N``.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior. Use a
        :class:`~dp_gp_lvm.GPPrior` for sequence data.
    mean_function : type of PsiMeanFunction, optional
        The mean function of the mapping from the latent space to the data: :class:`~dp_gp_lvm.LinearMean` or
        :class:`~dp_gp_lvm.ConstantMean`. The model integrates its weights out. The default is a zero mean.
    seed : int, optional
        The seed of the random generator for the initial values.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters. A type other than float64 gives a warning.
    device : torch.device or str, optional
        The device of the parameters.
    """

    initial_latent_variance = 0.5

    def __init__(
        self,
        y_train: ArrayInput,
        num_latent_dims: int = DEFAULT_LATENT_DIMS,
        num_inducing_points: int = DEFAULT_INDUCING_POINTS,
        *,
        latent_prior: LatentPrior | None = None,
        mean_function: type[PsiMeanFunction] | None = None,
        seed: int | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        check_psi_mean(mean_function)
        y_np = as_numpy(y_train)
        super().__init__(
            y_np, num_latent_dims, num_inducing_points, latent_prior=latent_prior, seed=seed, dtype=dtype, device=device
        )
        self.register_buffer("y_train", self._tensor(y_np))
        self.kernel_raw = _kernel_parameters(num_latent_dims, dtype, device)
        self.mean_function_family = mean_function
        self.mean_raw = raw_mean_parameters(mean_function, num_latent_dims, 1, dtype, device)
        self.x_u = self._inducing_parameter()

    @property
    def kernel(self) -> ARDRBFKernel:
        """The ARD RBF kernel with the current hyperparameters."""
        return ARDRBFKernel(positive(self.kernel_raw[0]), positive(self.kernel_raw[1]))

    @property
    def mean_function(self) -> PsiMeanFunction | None:
        """The mean function with the current weight variances, or ``None`` for a zero mean. The batch size is one."""
        if self.mean_function_family is None:
            return None
        return self.mean_function_family.build(positive_values(self.mean_raw))

    @property
    def noise_precision(self) -> torch.Tensor:
        """The noise precision, with the shape ``(1, 1)``."""
        return positive(self.kernel_raw[2])

    @override
    def _views(self) -> list[View]:
        kernel = with_mean(self.kernel, self.mean_function)
        return [View.build(kernel, self.noise_precision, self.x_u)]

    @override
    def _raw_hyperparameters(self) -> list[torch.Tensor]:
        return [*self.kernel_raw, *self.mean_raw.values()]


class MRD(CollapsedModel):
    """Manifold Relevance Determination: a Bayesian GP-LVM with one kernel for each known view.

    Parameters
    ----------
    views_train : sequence of array_like
        The training views. View ``v`` has the shape ``(N, Dv)``. All views must have the same ``N``.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``N`` and less than the total number of dimensions.
    num_inducing_points : int, default 25
        The number of inducing points ``M`` for each view. It must not be more than ``N``.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior. Use a
        :class:`~dp_gp_lvm.GPPrior` for sequence data.
    mean_function : type of PsiMeanFunction, optional
        The mean function of the mapping from the latent space to the data: :class:`~dp_gp_lvm.LinearMean` or
        :class:`~dp_gp_lvm.ConstantMean`. The model integrates its weights out. The default is a zero mean.
    seed : int, optional
        The seed of the random generator for the initial values.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters. A type other than float64 gives a warning.
    device : torch.device or str, optional
        The device of the parameters.
    """

    def __init__(
        self,
        views_train: Sequence[ArrayInput],
        num_latent_dims: int = DEFAULT_LATENT_DIMS,
        num_inducing_points: int = DEFAULT_INDUCING_POINTS,
        *,
        latent_prior: LatentPrior | None = None,
        mean_function: type[PsiMeanFunction] | None = None,
        seed: int | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        views = [as_numpy(v) for v in views_train]
        if not views:
            msg = "MRD needs at least one view."
            raise ValueError(msg)
        if len({v.shape[0] for v in views}) != 1:
            msg = "Each view must have the same number of observations."
            raise ValueError(msg)
        check_psi_mean(mean_function)
        super().__init__(
            np.hstack(views),
            num_latent_dims,
            num_inducing_points,
            latent_prior=latent_prior,
            seed=seed,
            dtype=dtype,
            device=device,
        )
        self.view_dims = [v.shape[1] for v in views]
        for index, view in enumerate(views):
            self.register_buffer(f"view_train_{index}", self._tensor(view))
        self.kernels_raw = nn.ModuleList([_kernel_parameters(num_latent_dims, dtype, device) for _ in views])
        self.mean_function_family = mean_function
        self.means_raw = nn.ModuleList(
            [raw_mean_parameters(mean_function, num_latent_dims, 1, dtype, device) for _ in views]
        )
        self.x_us = nn.ParameterList([self._inducing_parameter() for _ in views])

    @property
    def views_train(self) -> list[torch.Tensor]:
        """The training views, each with the shape ``(N, Dv)``."""
        return [getattr(self, f"view_train_{index}") for index in range(len(self.view_dims))]

    @property
    def number_of_views(self) -> int:
        """The number of views ``V``."""
        return len(self.view_dims)

    @property
    def kernels(self) -> list[ARDRBFKernel]:
        """The ARD RBF kernel of each view with the current hyperparameters."""
        parameters = [list(raw.parameters()) for raw in self.kernels_raw]
        return [ARDRBFKernel(positive(gamma), positive(alpha)) for gamma, alpha, _ in parameters]

    @property
    def mean_functions(self) -> list[PsiMeanFunction | None]:
        """The mean function of each view with the current weight variances, or ``None`` for a zero mean."""
        if self.mean_function_family is None:
            return [None] * self.number_of_views
        values = [{name: positive(p) for name, p in raw.named_parameters()} for raw in self.means_raw]
        return [self.mean_function_family.build(value) for value in values]

    @property
    def ard_weights(self) -> list[torch.Tensor]:
        """The ARD weights of each view, each with the shape ``(1, Q)``. They include those of the mean function."""
        return [total_ard_weights(k, m) for k, m in zip(self.kernels, self.mean_functions, strict=True)]

    @override
    def _dimension_weights(self) -> torch.Tensor:
        pairs = zip(self.ard_weights, self.view_dims, strict=True)
        return torch.cat([weights.expand(size, -1) for weights, size in pairs])

    @property
    def signal_variance(self) -> list[torch.Tensor]:
        """The signal variance of each view, each with the shape ``(1, 1)``."""
        return [k.signal_variance for k in self.kernels]

    @property
    def noise_precision(self) -> list[torch.Tensor]:
        """The noise precision of each view, each with the shape ``(1, 1)``."""
        return [positive(list(raw.parameters())[2]) for raw in self.kernels_raw]

    @property
    def inducing_input(self) -> list[torch.Tensor]:
        """The inducing inputs of each view, each with the shape ``(M, Q)``."""
        return list(self.x_us)

    @override
    def _views(self) -> list[View]:
        kernels = [with_mean(k, m) for k, m in zip(self.kernels, self.mean_functions, strict=True)]
        return [View.build(*values) for values in zip(kernels, self.noise_precision, self.x_us, strict=True)]

    @override
    def _view_data(self) -> list[torch.Tensor]:
        return self.views_train

    def mean_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return the posterior distribution of the weights of the mean function for each view.

        Returns
        -------
        list of tuple of torch.Tensor
            The means and the variances of the weights of each view, each with the shape ``(Dv, K)``. The order of
            the weights is the order of the basis functions.
        """
        return self._view_weights()

    @override
    def _raw_hyperparameters(self) -> list[torch.Tensor]:
        return [*self.kernels_raw.parameters(), *self.means_raw.parameters()]

    def _test_data(self, views: Sequence[ArrayInput], *, partial: bool) -> tuple[torch.Tensor, list[slice]]:
        """Return the test views as one array with ``D`` columns, and the columns of each view to predict."""
        return expand_test_views([self._tensor(view) for view in views], self.view_dims, partial=partial)

    def new_data_bound(
        self,
        views_test: Sequence[ArrayInput],
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> NewDataBound:
        """Return the lower bound terms for test views at a given q(X*).

        ``views_test`` has one test array for each view, each with the shape ``(N*, Dv)``. The other parameters are
        those of :meth:`BayesianGPLVM.new_data_bound <dp_gp_lvm.BayesianGPLVM.new_data_bound>`.
        """
        data, _ = self._test_data(views_test, partial=False)
        latents = self._joint_latents(test_mean, test_variance, len(data), test_inputs, test_sequence_ids)
        return self._new_data_bound(data, latents)

    def missing_data_bound(
        self,
        views_observed: Sequence[ArrayInput],
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> ViewsMissingDataBound:
        """Return the lower bound and the predictive distribution of the other views at a given q(X*).

        See :meth:`predict_missing_data` for ``views_observed``. The other parameters are those of
        :meth:`BayesianGPLVM.missing_data_bound <dp_gp_lvm.BayesianGPLVM.missing_data_bound>`.
        """
        data, predicted = self._test_data(views_observed, partial=True)
        latents = self._joint_latents(test_mean, test_variance, len(data), test_inputs, test_sequence_ids)
        return self._missing_data_bound(data, predicted, latents)

    def _missing_data_bound(
        self, data: torch.Tensor, predicted: list[slice], latents: JointLatents
    ) -> ViewsMissingDataBound:
        """Return the lower bound for test data ``(N*, D)``, and the predictive distribution of some views."""
        lower_bound = self._joint_bound(self._joint_views(data, fast=False), latents)
        moments = (latents.train_mean, latents.train_variance, latents.test_mean, latents.test_variance)
        mean, variance = self._predict(*moments)
        return ViewsMissingDataBound(
            lower_bound, [mean[:, dims] for dims in predicted], [variance[:, dims] for dims in predicted]
        )

    def predict_new_latent_variables(
        self,
        views_test: Sequence[ArrayInput],
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        use_pca: bool = False,
        optimiser: OptimiserName = "adam-lbfgs",
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> LatentPrediction:
        """Fit q(X*) for test views. The model parameters do not change.

        ``views_test`` has one test array for each view, each with the shape ``(N*, Dv)``. ``NaN`` marks a missing
        value. The other parameters and the result are those of
        :meth:`BayesianGPLVM.predict_new_latent_variables <dp_gp_lvm.BayesianGPLVM.predict_new_latent_variables>`.
        """
        data, _ = self._test_data(views_test, partial=False)
        inputs = (test_inputs, test_sequence_ids)
        latents, history = self._fit_test_data(data, inputs, iterations, learning_rate, optimiser, use_pca=use_pca)
        with torch.no_grad():
            bound = self._new_data_bound(data, latents)
        return LatentPrediction(latents.test_mean, latents.test_variance, bound, history)

    def predict_missing_data(
        self,
        views_observed: Sequence[ArrayInput],
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        use_pca: bool = False,
        optimiser: OptimiserName = "adam-lbfgs",
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> MissingDataPrediction[ViewsMissingDataBound]:
        """Fit q(X*) for the observed test views, and predict the other views.

        Give the first ``Vo`` views in ``views_observed``, each with the shape ``(N*, Dv)``: the model predicts the
        other views. Or give all views with ``NaN`` for each missing value: the model predicts all views. The other
        parameters are those of
        :meth:`BayesianGPLVM.predict_missing_data <dp_gp_lvm.BayesianGPLVM.predict_missing_data>`.
        """
        data, predicted = self._test_data(views_observed, partial=True)
        inputs = (test_inputs, test_sequence_ids)
        latents, history = self._fit_test_data(data, inputs, iterations, learning_rate, optimiser, use_pca=use_pca)
        with torch.no_grad():
            bound = self._missing_data_bound(data, predicted, latents)
        return MissingDataPrediction(latents.test_mean, latents.test_variance, bound, history)

    def predict_from_inputs(
        self, test_inputs: ArrayInput, *, test_sequence_ids: ArrayInput | None = None
    ) -> ViewsInputPrediction:
        """Predict each view at new inputs of the GP prior, without test data.

        The parameters are those of
        :meth:`BayesianGPLVM.predict_from_inputs <dp_gp_lvm.BayesianGPLVM.predict_from_inputs>`.
        """
        with torch.no_grad():
            latents = self._predict_latents_from_inputs(test_inputs, test_sequence_ids)
            moments = [value.split(self.view_dims, dim=1) for value in self.predict_observations(*latents)]
        return ViewsInputPrediction(*latents, *(list(views) for views in moments))
