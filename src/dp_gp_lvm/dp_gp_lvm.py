"""The DP-GP-LVM model of Lawrence, Ek, and Campbell (ICML 2019).

A Dirichlet process prior over the kernel hyperparameters groups the observed dimensions. Each group shares one
functional prior. The model learns the groups, the latent space, and the hyperparameters with one objective.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, get_args, override

import torch
from torch import nn

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS, check_truncation_level
from dp_gp_lvm._bound import View, check_psi_mean, with_mean
from dp_gp_lvm._collapsed import SingleViewModel
from dp_gp_lvm._numerics import DTYPE, ArrayInput, as_numpy, inverse_softplus, positive, positive_values
from dp_gp_lvm.dirichlet_process import DEFAULT_ALPHA_PRIOR, DEFAULT_TRUNCATION_LEVEL, DirichletProcess
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.latent_priors import LatentPrior
from dp_gp_lvm.means import PsiMeanFunction, raw_mean_parameters

#: The initial value of every DP atom (ARD weights, signal variance, and noise precision).
INITIAL_ATOM = 1.0

type Expectation = Literal["plug_in", "mixture"]


class DPGPLVM(SingleViewModel):
    """The Dirichlet process Gaussian process latent variable model (DP-GP-LVM).

    Parameters
    ----------
    y_train : array_like
        The training data, with the shape ``(N, D)``. Standardise each column to zero mean and unit variance.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.
    num_inducing_points : int, default 25
        The number of inducing points ``M``. It must not be more than ``N``.
    truncation_level : int, default 8
        The number of DP components ``T``. It must not be more than ``min(N, D)``.
    alpha_prior_params : sequence of float, default (1.0, 1.0)
        The shape and the rate of the gamma prior on the DP concentration parameter.
    mask_size : int, default 1
        The number of adjacent observed dimensions that share one group assignment. It must divide ``D``.
        For example, use 2 for (x, y) coordinates or 3 for (x, y, z) coordinates. The DP terms of the lower bound
        count each shared assignment once.
    expectation : {"plug_in", "mixture"}, default "plug_in"
        How the GP bound uses q(Z).

        - ``"plug_in"`` uses the expected hyperparameters of each dimension (paper eqs. 22 and 23).
          The paper experiments use this option. The value of :meth:`elbo` is always a lower bound only if each
          dimension has all its probability on one component.
        - ``"mixture"`` uses the expected bound ``Σ_t φ_dt F_d(θ_t)``. It is always a lower bound. It is faster when
          ``T < D``.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior. Use a
        :class:`~dp_gp_lvm.GPPrior` for sequence data.
    mean_function : type of PsiMeanFunction, optional
        The mean function of the mapping from the latent space to the data: :class:`~dp_gp_lvm.LinearMean` or
        :class:`~dp_gp_lvm.ConstantMean`. The model integrates its weights out. The default is a zero mean.
        Each DP atom holds one set of prior variances of the weights. Each observed dimension has its own weights, so
        the dimensions of one group can have slopes with different signs and sizes. A linear mean can make it more
        difficult to find the groups. See ``docs/mean-functions.md`` in the repository.
    seed : int, optional
        The seed of the random generator for the initial values.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters. A type other than float64 gives a warning.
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
        expectation: Expectation = "plug_in",
        latent_prior: LatentPrior | None = None,
        mean_function: type[PsiMeanFunction] | None = None,
        seed: int | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        y_np = as_numpy(y_train)
        check_truncation_level(truncation_level, y_np.shape)
        if expectation not in get_args(Expectation.__value__):
            msg = f"The expectation must be 'plug_in' or 'mixture'. The value is {expectation!r}."
            raise ValueError(msg)
        check_psi_mean(mean_function)
        super().__init__(
            y_np, num_latent_dims, num_inducing_points, latent_prior=latent_prior, seed=seed, dtype=dtype, device=device
        )
        self.expectation: Expectation = expectation
        self.truncation_level = truncation_level
        self.register_buffer("y_train", self._tensor(y_np))
        self.x_u = self._inducing_parameter()
        self.dp = DirichletProcess(
            y_np.shape[1], truncation_level, alpha_prior_params, mask_size, rng=self._rng, dtype=dtype, device=device
        )
        shapes = [(truncation_level, num_latent_dims), (truncation_level, 1), (truncation_level, 1)]
        self.gamma_atoms_raw, self.sig_var_atoms_raw, self.beta_atoms_raw = (
            nn.Parameter(self._tensor(inverse_softplus(INITIAL_ATOM, shape))) for shape in shapes
        )
        self.mean_function_family = mean_function
        self.mean_atoms_raw = raw_mean_parameters(mean_function, num_latent_dims, truncation_level, dtype, device)

    @property
    def assignments(self) -> torch.Tensor:
        """The assignment probabilities ``Φ`` of each observed dimension, with the shape ``(D, T)``."""
        return self.dp.assignments

    @property
    def dp_atoms(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The DP atoms: ARD weights ``(T, Q)``, signal variances ``(T, 1)``, and noise precisions ``(T, 1)``."""
        return positive(self.gamma_atoms_raw), positive(self.sig_var_atoms_raw), positive(self.beta_atoms_raw)

    @property
    def mean_atoms(self) -> dict[str, torch.Tensor]:
        """The weight variances of the mean function of each DP atom, each with the shape ``(T, K)``."""
        return positive_values(self.mean_atoms_raw)

    @override
    def _raw_hyperparameters(self) -> list[torch.Tensor]:
        return [self.gamma_atoms_raw, self.sig_var_atoms_raw, self.beta_atoms_raw, *self.mean_atoms_raw.values()]

    def _build(self, values: Sequence[torch.Tensor]) -> tuple[ARDRBFKernel, torch.Tensor, PsiMeanFunction | None]:
        """Return the kernels, the noise precisions, and the mean functions for ``B`` sets of hyperparameters.

        ``values`` has the hyperparameters in the order of :meth:`_raw_hyperparameters`, each with ``B`` rows.
        """
        ard_weights, signal_variance, noise_precision, *weight_variances = values
        variances = dict(zip(self.mean_atoms_raw, weight_variances, strict=True))
        mean_function = None if self.mean_function_family is None else self.mean_function_family.build(variances)
        return ARDRBFKernel(ard_weights, signal_variance), noise_precision, mean_function

    def _current(self) -> tuple[ARDRBFKernel, torch.Tensor, PsiMeanFunction | None]:
        """Return :meth:`_build` of the DP atoms for ``"mixture"``, and of the expected atoms for ``"plug_in"``."""
        atoms = self._hyperparameters()
        if self.expectation == "mixture":
            return self._build(atoms)
        phi = self.assignments
        return self._build([phi @ values for values in atoms])

    @property
    def kernel(self) -> ARDRBFKernel:
        """The kernel batch.

        For ``"plug_in"``, there is one kernel for each observed dimension (batch ``D``).
        For ``"mixture"``, there is one kernel for each DP atom (batch ``T``).
        """
        return self._current()[0]

    @property
    def noise_precision(self) -> torch.Tensor:
        """The noise precisions of the kernel batch, with the shape ``(D, 1)`` or ``(T, 1)``."""
        return self._current()[1]

    @property
    def mean_function(self) -> PsiMeanFunction | None:
        """The mean function batch, or ``None`` for a zero mean. The batch is that of :attr:`kernel`."""
        return self._current()[2]

    @override
    def _dimension_weights(self) -> torch.Tensor:
        return self.assignments @ self.ard_weights if self.expectation == "mixture" else self.ard_weights

    @override
    def _views(self) -> list[View]:
        kernel, noise_precision, mean_function = self._current()
        kernel = with_mean(kernel, mean_function)
        if self.expectation == "mixture":
            return [View.build(kernel, noise_precision, self.x_u, weights=self.assignments.T)]
        return [View.build(kernel, noise_precision, self.x_u, paired=True)]

    @override
    def prior_terms(self) -> torch.Tensor:
        """Return the log density of the DP atoms plus the lower bound of the DP terms, as a scalar."""
        return self.hyperprior_log_likelihood() + self.dp.elbo()

    @override
    def elbo(self) -> torch.Tensor:
        """Return the full variational objective ``E[L_GP] + L_DP + log p(Θ, β)`` (paper eq. 14), as a scalar.

        The value includes the log density of the DP atoms. With ``expectation="mixture"``, it is a lower bound of
        ``log p(Y, Θ, β)``. With ``expectation="plug_in"``, it is an approximation, which can be above
        ``log p(Y, Θ, β)``.

        Notes
        -----
        The variational bound contains the expected bound ``Σ_t φ_dt F_d(θ_t)`` of each observed dimension. The option
        ``"plug_in"`` replaces it with ``F_d(Σ_t φ_dt θ_t)``, as paper eq. 17 does. The two values are equal if each
        dimension has all its probability on one component. In other cases, either value can be larger, because ``F_d``
        is not a convex or a concave function of the hyperparameters. Thus, do not compare the ``"plug_in"`` value with
        the lower bound of a different model. To get a lower bound for a trained model, load its ``state_dict`` into a
        model with ``expectation="mixture"``.
        """
        return -self.objective()
