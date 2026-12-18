"""The Bayesian GP-LVM with the SVI bound."""

from __future__ import annotations

from typing import override

import torch
from torch import nn

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_numpy
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel, KernelFamily
from dp_gp_lvm.latent_priors import LatentPrior
from dp_gp_lvm.likelihoods import Likelihood
from dp_gp_lvm.svi._base import (
    DEFAULT_SAMPLES,
    Sampling,
    SingleViewSVIModel,
    log_normal_prior,
    positive_values,
    raw_parameters,
)
from dp_gp_lvm.svi._bound import function_moments


class SVIBayesianGPLVM(SingleViewSVIModel):
    """The Bayesian GP-LVM with stochastic variational inference.

    All observed dimensions share one kernel, as in :class:`~dp_gp_lvm.BayesianGPLVM`. The model works with each
    kernel family and each likelihood.

    Parameters
    ----------
    y_train : array_like
        The training data, with the shape ``(N, D)``. ``NaN`` marks a missing value. For a Gaussian likelihood,
        standardise each column to zero mean and unit variance.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.
    num_inducing_points : int, default 25
        The number of inducing points ``M``. It must not be more than ``N``.
    kernel : KernelFamily, default ARDRBFKernel
        The kernel family, for example :class:`~dp_gp_lvm.ARDMatern52Kernel` or
        ``SumKernel.of(ARDRBFKernel, ARDLinearKernel)``.
    likelihood : Likelihood, optional
        The likelihood of the observed values. The default is :class:`~dp_gp_lvm.GaussianLikelihood`.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior. Use a
        :class:`~dp_gp_lvm.GPPrior` for sequence data.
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

    #: The initial variance of each entry of q(X).
    initial_latent_variance = 0.5

    def __init__(
        self,
        y_train: ArrayInput,
        num_latent_dims: int = DEFAULT_LATENT_DIMS,
        num_inducing_points: int = DEFAULT_INDUCING_POINTS,
        *,
        kernel: KernelFamily = ARDRBFKernel,
        likelihood: Likelihood | None = None,
        latent_prior: LatentPrior | None = None,
        num_samples: int = DEFAULT_SAMPLES,
        batch_size: int | None = None,
        sampling: Sampling | None = None,
        seed: int | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            as_numpy(y_train),
            num_latent_dims,
            num_inducing_points,
            likelihood=likelihood,
            latent_prior=latent_prior,
            num_samples=num_samples,
            batch_size=batch_size,
            sampling=sampling,
            seed=seed,
            dtype=dtype,
            device=device,
        )
        self.kernel_family = kernel
        self.kernel_raw = raw_parameters(kernel.hyperparameter_shapes(num_latent_dims), 1, dtype, device)
        self.likelihood_raw = raw_parameters(self.likelihood.hyperparameter_shapes(), 1, dtype, device)
        self.x_u = nn.Parameter(self._tensor(self._inducing_init(num_inducing_points)))

    @property
    def kernel(self) -> Kernel:
        """The kernel with the current hyperparameters. The batch size is one."""
        return self.kernel_family.build(positive_values(self.kernel_raw))

    @property
    def ard_weights(self) -> torch.Tensor:
        """The ARD weights, with the shape ``(1, Q)``."""
        return self.kernel.ard_weights

    @property
    def inducing_input(self) -> torch.Tensor:
        """The inducing inputs, with the shape ``(M, Q)``."""
        return self.x_u

    @property
    @override
    def likelihood_hyperparameters(self) -> dict[str, torch.Tensor]:
        """The hyperparameters of the likelihood, each with the shape ``(1, K)``. All dimensions share them."""
        return positive_values(self.likelihood_raw)

    @override
    def function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return function_moments(self.kernel, self.x_u, x, self.u_mean, self.u_tril)

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of the hyperparameters of the kernel and of the likelihood."""
        return self.kernel.prior_log_likelihood + log_normal_prior(self.likelihood_hyperparameters)

    @override
    def prior_terms(self) -> torch.Tensor:
        """Return the log density of the hyperparameters. This model has no other prior terms."""
        return self.hyperprior_log_likelihood()
