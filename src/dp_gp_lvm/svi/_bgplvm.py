"""The Bayesian GP-LVM with the SVI bound."""

from __future__ import annotations

from typing import override

import torch

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_numpy, positive_values
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel, KernelFamily
from dp_gp_lvm.latent_priors import LatentPrior
from dp_gp_lvm.likelihoods import Likelihood
from dp_gp_lvm.means import MeanFunction, raw_mean_parameters
from dp_gp_lvm.svi._base import DEFAULT_SAMPLES, Sampling, SingleViewSVIModel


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
        The floating point type of the parameters. A type other than float64 gives a warning.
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
        mean_function: type[MeanFunction] | None = None,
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
            mean_function=mean_function,
            num_samples=num_samples,
            batch_size=batch_size,
            sampling=sampling,
            seed=seed,
            dtype=dtype,
            device=device,
        )
        self.kernel_family = kernel
        self.kernel_raw = self._initial_parameters(kernel.hyperparameter_shapes(num_latent_dims))
        self.likelihood_raw = self._initial_parameters(self.likelihood.hyperparameter_shapes())
        self.mean_raw = raw_mean_parameters(mean_function, num_latent_dims, 1, dtype, device)
        self.x_u = self._inducing_parameter()

    @property
    @override
    def kernel(self) -> Kernel:
        """The kernel with the current hyperparameters. The batch size is one."""
        return self.kernel_family.build(positive_values(self.kernel_raw))

    @property
    @override
    def mean_function(self) -> MeanFunction | None:
        """The mean function with the current weight variances, or ``None`` for a zero mean. The batch size is one."""
        if self.mean_function_family is None:
            return None
        return self.mean_function_family.build(positive_values(self.mean_raw))

    @property
    @override
    def likelihood_hyperparameters(self) -> dict[str, torch.Tensor]:
        """The hyperparameters of the likelihood, each with the shape ``(1, K)``. All dimensions share them."""
        return positive_values(self.likelihood_raw)

    @override
    def _raw_hyperparameters(self) -> list[torch.Tensor]:
        return [*self.kernel_raw.values(), *self.likelihood_raw.values(), *self.mean_raw.values()]
