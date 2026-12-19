"""Manifold relevance determination with the SVI bound."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import override

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_numpy
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel, KernelFamily
from dp_gp_lvm.latent_priors import LatentPrior
from dp_gp_lvm.likelihoods import Likelihood
from dp_gp_lvm.means import MeanFunction, positive_mean_parameters, raw_mean_parameters, total_ard_weights
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import (
    LatentPrediction,
    MissingDataPrediction,
    NewDataBound,
    ViewsInputPrediction,
    ViewsMissingDataBound,
)
from dp_gp_lvm.svi._base import DEFAULT_SAMPLES, Sampling, SVIModel, log_normal_prior, positive_values, raw_parameters
from dp_gp_lvm.svi._bound import function_moments, inducing_features


class SVIMRD(SVIModel):
    """Manifold Relevance Determination with stochastic variational inference.

    Each known view has its own kernel, its own inducing inputs, and its own likelihood hyperparameters, as in
    :class:`~dp_gp_lvm.MRD`. All views share one latent space. One view for each observed dimension gives the fully
    independent MRD.

    Parameters
    ----------
    views_train : sequence of array_like
        The training views. View ``v`` has the shape ``(N, Dv)``. All views must have the same ``N``. ``NaN`` marks a
        missing value.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``N`` and less than the total number of dimensions.
    num_inducing_points : int, default 25
        The number of inducing points ``M`` for each view. It must not be more than ``N``.
    kernel : KernelFamily, default ARDRBFKernel
        The kernel family of each view.
    likelihood : Likelihood, optional
        The likelihood of the observed values of all views. The default is
        :class:`~dp_gp_lvm.GaussianLikelihood`. The observed dimensions of a
        :class:`~dp_gp_lvm.MixedLikelihood` are the dimensions of all views, in the order of the views.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior.
    mean_function : type of MeanFunction, optional
        The mean function of the mapping from the latent space to the data, for example
        :class:`~dp_gp_lvm.LinearMean`. The default is a zero mean. q(U) then also has the weights of the mean
        function. The bias of each observed dimension keeps its first value, because the offset of the mean function
        has the same effect.
    num_samples : int, default 8
        The number of samples of each latent point for one evaluation of the objective.
    batch_size : int, optional
        The number of training points in each mini-batch. The default uses all training points.
    sampling : {"fixed", "fresh"}, optional
        ``"fixed"`` keeps the samples, so the objective is deterministic. ``"fresh"`` draws new samples for each
        evaluation of the objective. The default is ``"fixed"``, or ``"fresh"`` with a mini-batch.
    seed : int, optional
        The seed of the random generators for the initial values and for the samples.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters.
    device : torch.device or str, optional
        The device of the parameters.
    """

    def __init__(
        self,
        views_train: Sequence[ArrayInput],
        num_latent_dims: int = DEFAULT_LATENT_DIMS,
        num_inducing_points: int = DEFAULT_INDUCING_POINTS,
        *,
        kernel: KernelFamily = ARDRBFKernel,
        likelihood: Likelihood | None = None,
        latent_prior: LatentPrior | None = None,
        mean_function: type[MeanFunction] | None = None,
        num_samples: int = DEFAULT_SAMPLES,
        batch_size: int | None = None,
        sampling: Sampling | None = None,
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
        super().__init__(
            np.hstack(views),
            num_latent_dims,
            num_inducing_points,
            likelihood=likelihood,
            latent_prior=latent_prior,
            mean_function=mean_function,
            num_samples=num_samples,
            batch_size=batch_size,
            sampling=sampling,
            seed=seed,
            dtype=dtype,
            device=device,
        )
        self.view_dims = [v.shape[1] for v in views]
        self.kernel_family = kernel
        kernel_shapes = kernel.hyperparameter_shapes(num_latent_dims)
        likelihood_shapes = self.likelihood.hyperparameter_shapes()
        self.kernels_raw = nn.ModuleList([raw_parameters(kernel_shapes, 1, dtype, device) for _ in views])
        self.likelihoods_raw = nn.ModuleList([raw_parameters(likelihood_shapes, 1, dtype, device) for _ in views])
        means_raw = [raw_mean_parameters(mean_function, num_latent_dims, 1, dtype, device) for _ in views]
        self.means_raw = nn.ModuleList([raw for raw in means_raw if raw is not None])
        self.x_us = nn.ParameterList(
            [nn.Parameter(self._tensor(self._inducing_init(num_inducing_points))) for _ in views]
        )

    @property
    def number_of_views(self) -> int:
        """The number of views ``V``."""
        return len(self.view_dims)

    @property
    def view_slices(self) -> list[slice]:
        """The observed dimensions of each view, as slices of all observed dimensions."""
        stops = np.cumsum(self.view_dims)
        return [slice(int(stop - size), int(stop)) for stop, size in zip(stops, self.view_dims, strict=True)]

    @property
    def views_train(self) -> list[torch.Tensor]:
        """The training views, each with the shape ``(N, Dv)``."""
        return [self.y_train[:, dims] for dims in self.view_slices]

    @property
    def kernel_parameters(self) -> list[nn.ParameterDict]:
        """The raw kernel hyperparameters of each view."""
        return [raw for raw in self.kernels_raw if isinstance(raw, nn.ParameterDict)]

    @property
    def likelihood_parameters(self) -> list[nn.ParameterDict]:
        """The raw likelihood hyperparameters of each view."""
        return [raw for raw in self.likelihoods_raw if isinstance(raw, nn.ParameterDict)]

    @property
    def kernels(self) -> list[Kernel]:
        """The kernel of each view with the current hyperparameters. Each batch size is one."""
        return [self.kernel_family.build(positive_values(raw)) for raw in self.kernel_parameters]

    @property
    def mean_functions(self) -> list[MeanFunction | None]:
        """The mean function of each view with the current weight variances, or ``None`` for a zero mean."""
        if self.mean_function_family is None:
            return [None] * self.number_of_views
        parameters = [raw for raw in self.means_raw if isinstance(raw, nn.ParameterDict)]
        return [self.mean_function_family.build(positive_mean_parameters(raw)) for raw in parameters]

    @property
    def ard_weights(self) -> list[torch.Tensor]:
        """The ARD weights of each view, each with the shape ``(1, Q)``. They include those of the mean function."""
        return [total_ard_weights(k, m) for k, m in zip(self.kernels, self.mean_functions, strict=True)]

    @property
    def inducing_input(self) -> list[torch.Tensor]:
        """The inducing inputs of each view, each with the shape ``(M, Q)``."""
        return list(self.x_us)

    @property
    @override
    def likelihood_hyperparameters(self) -> dict[str, torch.Tensor]:
        """The hyperparameters of the likelihood, each with the shape ``(D, K)``. Each view has its own values."""
        values: dict[str, list[torch.Tensor]] = {name: [] for name in self.likelihood.hyperparameter_shapes()}
        for raw, size in zip(self.likelihood_parameters, self.view_dims, strict=True):
            for name, value in positive_values(raw).items():
                values[name].append(value.expand(size, *value.shape[1:]))
        return {name: torch.cat(parts) for name, parts in values.items()}

    @override
    def function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_tril = self.u_tril
        moments = [
            function_moments(kernel, x_u, x, self.u_mean[dims], u_tril[dims], mean_function)
            for kernel, x_u, dims, mean_function in zip(
                self.kernels, self.x_us, self.view_slices, self.mean_functions, strict=True
            )
        ]
        return torch.cat([mean for mean, _ in moments]), torch.cat([variance for _, variance in moments])

    @override
    def inducing_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [
            inducing_features(kernel, x_u, x, mean_function)
            for kernel, x_u, mean_function in zip(self.kernels, self.x_us, self.mean_functions, strict=True)
        ]
        sizes = self.view_dims
        a = torch.cat([a.expand(size, -1, -1) for (a, _), size in zip(parts, sizes, strict=True)])
        c = torch.cat([c.expand(size, -1) for (_, c), size in zip(parts, sizes, strict=True)])
        return a, c

    def mean_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return the posterior means and variances of the weights of the mean function of each view.

        Each has the shape ``(Dv, K)``. The order of the weights is the order of the basis functions. The offset does
        not include the bias.
        """
        return [self._weight_moments(m, dims) for m, dims in zip(self.mean_functions, self.view_slices, strict=True)]

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of the hyperparameters of all views."""
        kernels = [kernel.prior_log_likelihood for kernel in self.kernels]
        likelihoods = [log_normal_prior(positive_values(raw)) for raw in self.likelihood_parameters]
        means = [mean.prior_log_likelihood for mean in self.mean_functions if mean is not None]
        return torch.stack(kernels + likelihoods + means).sum()

    @override
    def prior_terms(self) -> torch.Tensor:
        """Return the log density of the hyperparameters. This model has no other prior terms."""
        return self.hyperprior_log_likelihood()

    def _test_data(self, views_test: Sequence[ArrayInput], *, partial: bool) -> torch.Tensor:
        """Return the test views as one array with ``D`` columns. The views without test data have ``NaN``."""
        views = [self._tensor(v) for v in views_test]
        count = len(views)
        if partial and not 0 < count < self.number_of_views:
            msg = "For missing data, give fewer test views than training views."
            raise ValueError(msg)
        if not partial and count != self.number_of_views:
            msg = "The number of test views must be the same as the number of training views."
            raise ValueError(msg)
        if len({v.shape[0] for v in views}) != 1:
            msg = "Each test view must have the same number of test points."
            raise ValueError(msg)
        if [v.shape[1] for v in views] != self.view_dims[:count]:
            msg = "Each test view must have the same number of dimensions as the training view."
            raise ValueError(msg)
        data = torch.hstack(views)
        width = self.num_dims - data.shape[1]
        missing = torch.full((data.shape[0], width), math.nan, dtype=data.dtype, device=data.device)
        return torch.cat([data, missing], dim=1)

    def predict_new_latent_variables(
        self,
        views_test: Sequence[ArrayInput],
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        optimiser: OptimiserName = "adam-lbfgs",
        num_samples: int | None = None,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> LatentPrediction:
        """Fit q(X*) for test views. The model parameters do not change.

        Parameters
        ----------
        views_test : sequence of array_like
            One test array for each view, each with the shape ``(N*, Dv)``. ``NaN`` marks a missing value.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        num_samples : int, optional
            The number of fixed samples of each latent point in the fit. The default is the larger of the number of
            the model and 32. With fewer samples, the fit can stop far from the best q(X*).
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        LatentPrediction
            The optimised q(X*) and the lower bound terms.
        """
        fit = self._fit_test_data(
            self._test_data(views_test, partial=False),
            iterations=iterations,
            learning_rate=learning_rate,
            optimiser=optimiser,
            num_samples=num_samples,
            test_inputs=test_inputs,
            test_sequence_ids=test_sequence_ids,
        )
        bound = NewDataBound(fit.lower_bound, fit.test_log_likelihood)
        return LatentPrediction(fit.latent_mean, fit.latent_variance, bound, fit.history)

    def predict_missing_data(
        self,
        views_observed: Sequence[ArrayInput],
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        optimiser: OptimiserName = "adam-lbfgs",
        num_samples: int | None = None,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> MissingDataPrediction[ViewsMissingDataBound]:
        """Fit q(X*) for the observed test views, and predict the other views.

        Parameters
        ----------
        views_observed : sequence of array_like
            The test arrays of the first ``Vo`` views, each with the shape ``(N*, Dv)``.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        num_samples : int, optional
            The number of fixed samples of each latent point in the fit. The default is the larger of the number of
            the model and 32. With fewer samples, the fit can stop far from the best q(X*).
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataPrediction
            The optimised q(X*) and the predictive distribution of each unobserved view. Each covariance matrix is
            diagonal. The diagonal holds the predictive variance of each test point.
        """
        fit = self._fit_test_data(
            self._test_data(views_observed, partial=True),
            iterations=iterations,
            learning_rate=learning_rate,
            optimiser=optimiser,
            num_samples=num_samples,
            test_inputs=test_inputs,
            test_sequence_ids=test_sequence_ids,
        )
        with torch.no_grad():
            mean, variance = self.predict_observations(fit.latent_mean, fit.latent_variance)
        unobserved = self.view_slices[len(views_observed) :]
        bound = ViewsMissingDataBound(
            fit.lower_bound,
            [mean[:, dims] for dims in unobserved],
            [torch.diag_embed(variance[:, dims].T) for dims in unobserved],
        )
        return MissingDataPrediction(fit.latent_mean, fit.latent_variance, bound, fit.history)

    def predict_from_inputs(
        self, test_inputs: ArrayInput, *, test_sequence_ids: ArrayInput | None = None
    ) -> ViewsInputPrediction:
        """Predict each view at new inputs of the GP prior, without test data.

        Parameters
        ----------
        test_inputs : array_like
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        ViewsInputPrediction
            The marginals of q(X*) and the predictive mean and variance of each view.
        """
        with torch.no_grad():
            latent_mean, latent_variance = self._predict_latents_from_inputs(test_inputs, test_sequence_ids)
            mean, variance = self.predict_observations(latent_mean, latent_variance)
        slices = self.view_slices
        return ViewsInputPrediction(
            latent_mean, latent_variance, [mean[:, dims] for dims in slices], [variance[:, dims] for dims in slices]
        )
