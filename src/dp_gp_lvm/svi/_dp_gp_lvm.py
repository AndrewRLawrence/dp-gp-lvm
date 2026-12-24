"""The DP-GP-LVM with the SVI bound."""

from __future__ import annotations

from collections.abc import Sequence
from typing import override

import torch
from torch import nn

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS, check_positive_int
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_numpy
from dp_gp_lvm.dirichlet_process import DEFAULT_ALPHA_PRIOR, DEFAULT_TRUNCATION_LEVEL, DirichletProcess
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel, KernelFamily
from dp_gp_lvm.latent_priors import LatentPrior
from dp_gp_lvm.likelihoods import Likelihood
from dp_gp_lvm.means import MeanFunction, positive_mean_parameters, raw_mean_parameters, total_ard_weights
from dp_gp_lvm.svi._base import (
    DEFAULT_SAMPLES,
    Sampling,
    SingleViewSVIModel,
    log_normal_prior,
    positive_values,
    raw_parameters,
)
from dp_gp_lvm.svi._bound import function_moments, inducing_features


class SVIDPGPLVM(SingleViewSVIModel):
    """The DP-GP-LVM with stochastic variational inference.

    A Dirichlet process prior over the hyperparameters of the kernel and of the likelihood groups the observed
    dimensions, as in :class:`~dp_gp_lvm.DPGPLVM`. Each observed dimension uses the expected hyperparameters of its
    group assignments (paper eqs. 22 and 23). The model works with each kernel family and each likelihood.

    As for :class:`~dp_gp_lvm.DPGPLVM` with ``expectation="plug_in"``, the expected hyperparameters are an
    approximation. The value of ``elbo()`` is an estimate of a lower bound only if each observed dimension has all its
    probability in one group.

    Parameters
    ----------
    y_train : array_like
        The training data, with the shape ``(N, D)``. ``NaN`` marks a missing value. For a Gaussian likelihood,
        standardise each column to zero mean and unit variance.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.
    num_inducing_points : int, default 25
        The number of inducing points ``M``. It must not be more than ``N``.
    truncation_level : int, default 8
        The number of DP components ``T``. It must not be more than ``min(N, D)``. With ``T = 1``, the model is the
        Bayesian GP-LVM.
    alpha_prior_params : sequence of float, default (1.0, 1.0)
        The shape and the rate of the gamma prior on the DP concentration parameter.
    mask_size : int, default 1
        The number of adjacent observed dimensions that share one group assignment. It must divide ``D``.
    kernel : KernelFamily, default ARDRBFKernel
        The kernel family. Each DP atom holds one set of its hyperparameters.
    likelihood : Likelihood, optional
        The likelihood of the observed values. The default is :class:`~dp_gp_lvm.GaussianLikelihood`. Each DP atom
        holds one set of its hyperparameters.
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
        y_train: ArrayInput,
        num_latent_dims: int = DEFAULT_LATENT_DIMS,
        num_inducing_points: int = DEFAULT_INDUCING_POINTS,
        truncation_level: int = DEFAULT_TRUNCATION_LEVEL,
        alpha_prior_params: Sequence[float] = DEFAULT_ALPHA_PRIOR,
        mask_size: int = 1,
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
        y_np = as_numpy(y_train)
        check_positive_int("truncation_level", truncation_level)
        if truncation_level > min(y_np.shape):
            msg = "The truncation level must not be more than the number of observations or observed dimensions."
            raise ValueError(msg)
        super().__init__(
            y_np,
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
        self.truncation_level = truncation_level
        self.kernel_family = kernel
        self.x_u = nn.Parameter(self._tensor(self._inducing_init(num_inducing_points)))
        self.dp = DirichletProcess(
            self.num_dims, truncation_level, alpha_prior_params, mask_size, rng=self._rng, dtype=dtype, device=device
        )
        kernel_shapes = kernel.hyperparameter_shapes(num_latent_dims)
        self.kernel_atoms_raw = raw_parameters(kernel_shapes, truncation_level, dtype, device)
        self.likelihood_atoms_raw = raw_parameters(
            self.likelihood.hyperparameter_shapes(), truncation_level, dtype, device
        )
        self.mean_atoms_raw = raw_mean_parameters(mean_function, num_latent_dims, truncation_level, dtype, device)

    @property
    def assignments(self) -> torch.Tensor:
        """The assignment probabilities ``Φ`` of each observed dimension, with the shape ``(D, T)``."""
        return self.dp.assignments

    @property
    def kernel_atoms(self) -> dict[str, torch.Tensor]:
        """The kernel hyperparameters of each DP atom, each with the shape ``(T, K)``."""
        return positive_values(self.kernel_atoms_raw)

    @property
    def likelihood_atoms(self) -> dict[str, torch.Tensor]:
        """The likelihood hyperparameters of each DP atom, each with the shape ``(T, K)``."""
        return positive_values(self.likelihood_atoms_raw)

    @property
    def kernel(self) -> Kernel:
        """The kernel of each observed dimension, with the expected hyperparameters. The batch size is ``D``."""
        phi = self.assignments
        return self.kernel_family.build({name: phi @ atom for name, atom in self.kernel_atoms.items()})

    @property
    def mean_atoms(self) -> dict[str, torch.Tensor]:
        """The weight variances of the mean function of each DP atom, each with the shape ``(T, K)``."""
        return positive_mean_parameters(self.mean_atoms_raw)

    @property
    def mean_function(self) -> MeanFunction | None:
        """The mean function of each observed dimension, or ``None`` for a zero mean. The batch size is ``D``.

        It has the expected weight variances of the group assignments, as the kernel has.
        """
        if self.mean_function_family is None:
            return None
        phi = self.assignments
        return self.mean_function_family.build({name: phi @ atom for name, atom in self.mean_atoms.items()})

    @property
    def ard_weights(self) -> torch.Tensor:
        """The ARD weights of each observed dimension, with the shape ``(D, Q)``, with those of the mean function."""
        return total_ard_weights(self.kernel, self.mean_function)

    @property
    def inducing_input(self) -> torch.Tensor:
        """The inducing inputs, with the shape ``(M, Q)``."""
        return self.x_u

    @property
    @override
    def likelihood_hyperparameters(self) -> dict[str, torch.Tensor]:
        """The expected likelihood hyperparameters of each observed dimension, each with the shape ``(D, K)``."""
        phi = self.assignments
        return {name: phi @ atom for name, atom in self.likelihood_atoms.items()}

    @override
    def function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return function_moments(self.kernel, self.x_u, x, self.u_mean, self.u_tril, self.mean_function)

    @override
    def inducing_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return inducing_features(self.kernel, self.x_u, x, self.mean_function)

    def mean_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior means and variances of the weights of the mean function, each with the shape ``(D, K)``.

        The order of the weights is the order of the basis functions: for :class:`~dp_gp_lvm.LinearMean`, the offset
        and then the slopes. The offset does not include the bias.
        """
        return self._weight_moments(self.mean_function)

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of all DP atoms (paper eq. 9)."""
        prior = log_normal_prior(self.kernel_atoms) + log_normal_prior(self.likelihood_atoms)
        return prior if self.mean_function_family is None else prior + log_normal_prior(self.mean_atoms)

    @override
    def prior_terms(self) -> torch.Tensor:
        """Return the log density of the DP atoms plus the lower bound of the DP terms (paper eq. 14)."""
        return self.hyperprior_log_likelihood() + self.dp.elbo()
