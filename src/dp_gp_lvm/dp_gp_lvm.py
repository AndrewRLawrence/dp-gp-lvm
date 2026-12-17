"""The DP-GP-LVM model of Lawrence, Ek, and Campbell (ICML 2019).

A Dirichlet process prior over the kernel hyperparameters groups the observed dimensions. Each group shares one
functional prior. The model learns the groups, the latent space, and the hyperparameters with one lower bound.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS, LatentVariableModel, check_positive_int
from dp_gp_lvm._bound import (
    CollapsedKernel,
    check_psi_mean,
    cholesky_a,
    collapsed_factors,
    inducing_cholesky,
    predictive_variance,
    whiten,
    whitened_posterior,
    with_mean,
)
from dp_gp_lvm._numerics import (
    DTYPE,
    ArrayInput,
    as_numpy,
    inverse_softplus,
    positive,
    solve_lower,
    transpose,
)
from dp_gp_lvm.dirichlet_process import DEFAULT_ALPHA_PRIOR, DEFAULT_TRUNCATION_LEVEL, DirichletProcess
from dp_gp_lvm.distributions import log_normal_log_pdf
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.latent_priors import JointLatents, LatentPrior
from dp_gp_lvm.means import (
    PsiMeanFunction,
    check_mean_function,
    positive_mean_parameters,
    raw_mean_parameters,
    total_ard_weights,
    weight_moments,
)
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import (
    InputPrediction,
    LatentPrediction,
    MissingDataBound,
    MissingDataPrediction,
    NewDataBound,
)

#: The initial value of every DP atom (ARD weights, signal variance, and noise precision).
INITIAL_ATOM = 1.0

_LOG_2PI = math.log(2.0 * math.pi)

type Expectation = Literal["plug_in", "mixture"]


@dataclass(frozen=True)
class _State:
    """The training quantities that the objective, the test bounds, and the predictions use."""

    kernel: CollapsedKernel
    beta: torch.Tensor
    beta_d11: torch.Tensor
    psi_0: torch.Tensor
    psi_1: torch.Tensor
    psi_2: torch.Tensor
    l_uu: torch.Tensor
    whitened: torch.Tensor
    l_a: torch.Tensor
    c: torch.Tensor
    f_hat: torch.Tensor


def _free_energy(
    beta: torch.Tensor, l_a: torch.Tensor, whitened: torch.Tensor, psi_0: torch.Tensor, c: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Return the free energy ``Σ_d F̂_d`` (paper eq. 18). Column ``d`` of ``y`` uses kernel ``d`` of the batch.

    The rows of ``y`` are the latent points of the statistics. :func:`collapsed_factors` gives ``whitened``, ``l_a``,
    and ``c``.
    """
    num_samples, num_dims = y.shape
    log_det_l_a = torch.log(torch.diagonal(l_a, dim1=-2, dim2=-1)).sum()
    c_t_c = transpose(c) @ c
    y_beta_d1n = (y.T * beta).unsqueeze(1)
    trace_whitened = torch.diagonal(whitened, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
    return (
        0.5 * num_samples * (torch.log(beta).sum() - num_dims * _LOG_2PI)
        - log_det_l_a
        + 0.5 * (beta * (trace_whitened - psi_0)).sum()
        - 0.5 * (beta * torch.diagonal(y.T @ y).unsqueeze(-1)).sum()
        + 0.5 * ((y_beta_d1n @ c_t_c) @ transpose(y_beta_d1n)).sum()
    )


def _augmented_free_energy(
    state: _State,
    dims: slice,
    x_u: torch.Tensor,
    test_mean: torch.Tensor,
    test_variance: torch.Tensor,
    y_train: torch.Tensor,
    y_test: torch.Tensor,
) -> torch.Tensor:
    """Return ``Σ_d F̂_d`` over some dimensions for the training data augmented with the test data.

    The bound has the same form as the training bound (Damianou et al. 2016, section 4.1). The statistics of the
    augmented data are the sums of the training statistics and the test statistics.
    """
    kernel = state.kernel.select(dims)
    psi_0 = state.psi_0[dims] + kernel.psi_0(x_u, test_mean, test_variance)
    psi_1 = torch.cat([state.psi_1[dims], kernel.psi_1(x_u, test_mean, test_variance)], dim=1)
    psi_2 = state.psi_2[dims] + kernel.psi_2(x_u, test_mean, test_variance)
    whitened, l_a, c = collapsed_factors(state.beta_d11[dims], state.l_uu[dims], psi_1, psi_2)
    return _free_energy(state.beta[dims], l_a, whitened, psi_0, c, torch.cat([y_train, y_test]))


class DPGPLVM(LatentVariableModel):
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
          The paper experiments use this option.
        - ``"mixture"`` uses the expected bound ``Σ_t φ_dt F_d(θ_t)``. It is faster when ``T < D``.
          Prediction is not available for this option.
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
        The floating point type of the parameters.
    device : torch.device or str, optional
        The device of the parameters.
    """

    #: The initial variance of each entry of q(X).
    initial_latent_variance = 1.0

    y_train: torch.Tensor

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
        num_samples, num_dims = y_np.shape
        check_positive_int("num_latent_dims", num_latent_dims)
        check_positive_int("num_inducing_points", num_inducing_points)
        check_positive_int("truncation_level", truncation_level)
        if num_inducing_points > num_samples:
            msg = "The number of inducing points must not be more than the number of observations."
            raise ValueError(msg)
        if truncation_level > min(num_samples, num_dims):
            msg = "The truncation level must not be more than the number of observations or observed dimensions."
            raise ValueError(msg)
        if expectation not in ("plug_in", "mixture"):
            msg = f"The expectation must be 'plug_in' or 'mixture'. The value is {expectation!r}."
            raise ValueError(msg)
        check_psi_mean(mean_function)
        rng = np.random.default_rng(seed)
        super().__init__(
            y_np,
            num_latent_dims,
            self.initial_latent_variance,
            rng=rng,
            latent_prior=latent_prior,
            dtype=dtype,
            device=device,
        )
        self.expectation: Expectation = expectation
        self.truncation_level = truncation_level
        self.register_buffer("y_train", self._tensor(y_np))
        self.x_u = nn.Parameter(self._tensor(self._inducing_init(num_inducing_points)))
        self.dp = DirichletProcess(
            num_dims, truncation_level, alpha_prior_params, mask_size, rng=rng, dtype=dtype, device=device
        )
        self.gamma_atoms_raw = nn.Parameter(
            self._tensor(inverse_softplus(INITIAL_ATOM, (truncation_level, num_latent_dims)))
        )
        self.sig_var_atoms_raw = nn.Parameter(self._tensor(inverse_softplus(INITIAL_ATOM, (truncation_level, 1))))
        self.beta_atoms_raw = nn.Parameter(self._tensor(inverse_softplus(INITIAL_ATOM, (truncation_level, 1))))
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
    def kernel(self) -> ARDRBFKernel:
        """The kernel batch.

        For ``"plug_in"``, there is one kernel for each observed dimension (batch ``D``).
        For ``"mixture"``, there is one kernel for each DP atom (batch ``T``).
        """
        gamma_atoms, sig_var_atoms, _ = self.dp_atoms
        if self.expectation == "mixture":
            return ARDRBFKernel(gamma_atoms, sig_var_atoms)
        phi = self.assignments
        return ARDRBFKernel(phi @ gamma_atoms, phi @ sig_var_atoms)

    @property
    def mean_atoms(self) -> dict[str, torch.Tensor]:
        """The weight variances of the mean function of each DP atom, each with the shape ``(T, K)``."""
        return positive_mean_parameters(self.mean_atoms_raw)

    @property
    def mean_function(self) -> PsiMeanFunction | None:
        """The mean function batch, or ``None`` for a zero mean. The batch is that of :attr:`kernel`."""
        if self.mean_function_family is None:
            return None
        atoms = self.mean_atoms
        if self.expectation == "mixture":
            return self.mean_function_family.build(atoms)
        phi = self.assignments
        return self.mean_function_family.build({name: phi @ atom for name, atom in atoms.items()})

    @property
    def ard_weights(self) -> torch.Tensor:
        """The ARD weights, with the shape ``(D, Q)`` or ``(T, Q)``. They include the weights of the mean function."""
        return total_ard_weights(self.kernel, self.mean_function)

    @property
    def signal_variance(self) -> torch.Tensor:
        """The signal variances of the kernel batch, with the shape ``(D, 1)`` or ``(T, 1)``."""
        return self.kernel.signal_variance

    @property
    def noise_precision(self) -> torch.Tensor:
        """The noise precisions of the kernel batch, with the shape ``(D, 1)`` or ``(T, 1)``."""
        beta_atoms = positive(self.beta_atoms_raw)
        return beta_atoms if self.expectation == "mixture" else self.assignments @ beta_atoms

    @property
    def inducing_input(self) -> torch.Tensor:
        """The inducing inputs, with the shape ``(M, Q)``."""
        return self.x_u

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of all DP atoms (paper eq. 9).

        Returns
        -------
        torch.Tensor
            The log density as a scalar.
        """
        gamma_atoms, sig_var_atoms, beta_atoms = self.dp_atoms
        prior = (
            log_normal_log_pdf(gamma_atoms).sum()
            + log_normal_log_pdf(sig_var_atoms).sum()
            + log_normal_log_pdf(beta_atoms).sum()
        )
        for atoms in self.mean_atoms.values():
            prior = prior + log_normal_log_pdf(atoms).sum()
        return prior

    def _state(self, latents: JointLatents | None = None) -> _State:
        """Return the plug-in training quantities (kernel batch ``D``).

        A coupled ``latents`` gives the training marginals of q(X, X*).
        """
        kernel = with_mean(self.kernel, self.mean_function)
        coupled = latents is not None and latents.coupled
        mean = latents.train_mean if latents is not None and coupled else self.latent_mean
        var = latents.train_variance if latents is not None and coupled else self.latent_variance
        beta = self.noise_precision
        beta_d11 = beta.unsqueeze(-1)
        psi_0 = kernel.psi_0(self.x_u, mean, var)
        psi_1 = kernel.psi_1(self.x_u, mean, var)
        psi_2 = kernel.psi_2(self.x_u, mean, var)
        l_uu = inducing_cholesky(kernel, self.x_u)
        whitened, l_a, c = collapsed_factors(beta_d11, l_uu, psi_1, psi_2)
        f_hat = _free_energy(beta, l_a, whitened, psi_0, c, self.y_train)
        return _State(kernel, beta, beta_d11, psi_0, psi_1, psi_2, l_uu, whitened, l_a, c, f_hat)

    def _mixture_free_energy(self) -> torch.Tensor:
        """Return ``Σ_d Σ_t φ_dt F_d(θ_t)`` with the kernel batch ``T`` (the legacy ``dp_gp_lvm_t``)."""
        y = self.y_train
        num_samples, num_dims = y.shape
        phi_td = self.assignments.T
        kernel = with_mean(self.kernel, self.mean_function)
        mean, var = self.latent_mean, self.latent_variance
        beta_atoms = self.noise_precision
        beta_t11 = beta_atoms.unsqueeze(-1)
        psi_0 = kernel.psi_0(self.x_u, mean, var)
        psi_1 = kernel.psi_1(self.x_u, mean, var)
        psi_2 = kernel.psi_2(self.x_u, mean, var)
        l_uu = inducing_cholesky(kernel, self.x_u)
        whitened = whiten(l_uu, psi_2)
        trace_whitened = torch.diagonal(whitened, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
        l_a = cholesky_a(beta_t11, whitened)
        log_det_l_a = torch.log(torch.diagonal(l_a, dim1=-2, dim2=-1)).sum(dim=1, keepdim=True)
        c = solve_lower(l_a, solve_lower(l_uu, transpose(psi_1)))
        g = beta_t11 * c
        y_tiled = y.unsqueeze(0).expand(self.truncation_level, num_samples, num_dims)
        reconstruction = (phi_td * ((g @ y_tiled) ** 2).sum(dim=1)).sum()
        y_squared = (y**2).sum(dim=0, keepdim=True)
        return (
            -0.5 * num_samples * num_dims * _LOG_2PI
            + (
                phi_td
                * (0.5 * (num_samples * torch.log(beta_atoms) + beta_atoms * (trace_whitened - psi_0)) - log_det_l_a)
            ).sum()
            - 0.5 * (phi_td * beta_atoms * y_squared).sum()
            + 0.5 * reconstruction
        )

    def free_energy(self) -> torch.Tensor:
        """Return the GP free energy ``Σ_d F_d`` (paper eqs. 17 and 18).

        Returns
        -------
        torch.Tensor
            The free energy as a scalar.
        """
        if self.expectation == "mixture":
            return self._mixture_free_energy()
        return self._state().f_hat

    def elbo(self) -> torch.Tensor:
        """Return the full lower bound ``E[L_GP] + L_DP + log p(Θ, β)`` (paper eq. 14).

        Returns
        -------
        torch.Tensor
            The lower bound as a scalar.
        """
        return -self.objective()

    def objective(self) -> torch.Tensor:
        """Return the negative lower bound, which training minimises.

        Returns
        -------
        torch.Tensor
            The objective as a scalar.
        """
        gp_elbo = self.free_energy() - self.kl_divergence()
        return self.dp.objective() - gp_elbo - self.hyperprior_log_likelihood()

    def _check_plug_in(self) -> None:
        if self.expectation != "plug_in":
            msg = "Prediction is available only for expectation='plug_in'. The legacy code had no working version."
            raise NotImplementedError(msg)

    def mean_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior distribution of the weights of the mean function for each observed dimension.

        Returns
        -------
        tuple of torch.Tensor
            The means and the variances of the weights, each with the shape ``(D, K)``. The order of the weights is
            the order of the basis functions: for :class:`~dp_gp_lvm.LinearMean`, the offset and then the slopes.
        """
        self._check_plug_in()
        mean_function = check_mean_function(self.mean_function)
        with torch.no_grad():
            state = self._state()
            mean, variance = whitened_posterior(state.beta_d11, state.l_a, state.c, self.y_train.T.unsqueeze(-1))
            return weight_moments(mean_function, mean.squeeze(-1), variance)

    def new_data_bound(
        self,
        y_test: ArrayInput,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> NewDataBound:
        """Return the lower bound terms for fully observed test data at a given q(X*).

        Parameters
        ----------
        y_test : array_like
            The test data, with the shape ``(N*, D)``.
        test_mean : torch.Tensor
            The means of q(X*), with the shape ``(N*, Q)``.
        test_variance : torch.Tensor
            The diagonal variances of q(X*), with the shape ``(N*, Q)``.
        test_inputs : array_like, optional
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``. Give them only if the prior on
            the latent space is a :class:`~dp_gp_lvm.GPPrior`. ``test_mean`` and ``test_variance`` are then the free
            parameters of the test points, not the marginals of q(X*). They can also have the free parameters of the
            ``N`` training points in their first rows. These rows then replace the values of the model.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        NewDataBound
            The joint lower bound and the approximate test log-likelihood.
        """
        self._check_plug_in()
        y = self._tensor(y_test)
        state, latents, lower_bound = self._new_bound(y, test_mean, test_variance, test_inputs, test_sequence_ids)
        training = self._state() if latents.coupled else state
        return NewDataBound(lower_bound, lower_bound - (training.f_hat - self.kl_divergence()))

    def _new_bound(
        self,
        y: torch.Tensor,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[_State, JointLatents, torch.Tensor]:
        """Return the state, q(X, X*), and the lower bound of the training data augmented with the test data."""
        latents = self.joint_latents(test_mean, test_variance, test_inputs, test_sequence_ids)
        state = self._state(latents)
        f_hat_joint = _augmented_free_energy(
            state, slice(None), self.x_u, latents.test_mean, latents.test_variance, self.y_train, y
        )
        return state, latents, f_hat_joint - latents.kl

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
            The observed test dimensions, with the shape ``(N*, Do)``. They must be the first ``Do`` dimensions.
        test_mean : torch.Tensor
            The means of q(X*), with the shape ``(N*, Q)``.
        test_variance : torch.Tensor
            The diagonal variances of q(X*), with the shape ``(N*, Q)``.
        test_inputs : array_like, optional
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``. Give them only if the prior on
            the latent space is a :class:`~dp_gp_lvm.GPPrior`. ``test_mean`` and ``test_variance`` are then the free
            parameters of the test points, not the marginals of q(X*). They can also have the free parameters of the
            ``N`` training points in their first rows. These rows then replace the values of the model.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        MissingDataBound
            The joint lower bound and the predictive distribution of the other ``D - Do`` dimensions.
        """
        self._check_plug_in()
        y = self._tensor(y_observed)
        state, latents, lower_bound = self._missing_bound(y, test_mean, test_variance, test_inputs, test_sequence_ids)
        mean, covariance = self._predict_missing(state, y.shape[1], latents.test_mean, latents.test_variance)
        return MissingDataBound(lower_bound, mean, covariance)

    def _missing_bound(
        self,
        y: torch.Tensor,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[_State, JointLatents, torch.Tensor]:
        """Return the training state, q(X, X*), and the lower bound for partly observed test data.

        The observed dimensions use one bound on the augmented data. The unobserved dimensions use their training
        terms (Damianou et al. 2016, eq. 52).
        """
        num_observed = y.shape[1]
        if not 0 < num_observed < self.y_train.shape[1]:
            msg = "The number of observed test dimensions must be less than the number of training dimensions."
            raise ValueError(msg)
        latents = self.joint_latents(test_mean, test_variance, test_inputs, test_sequence_ids)
        state = self._state(latents)
        observed, unobserved = slice(None, num_observed), slice(num_observed, None)
        f_hat_observed = _augmented_free_energy(
            state, observed, self.x_u, latents.test_mean, latents.test_variance, self.y_train[:, observed], y
        )
        f_hat_unobserved = _free_energy(
            state.beta[unobserved],
            state.l_a[unobserved],
            state.whitened[unobserved],
            state.psi_0[unobserved],
            state.c[unobserved],
            self.y_train[:, unobserved],
        )
        return state, latents, f_hat_observed + f_hat_unobserved - latents.kl

    def _predict_missing(
        self, state: _State, num_observed: int, test_mean: torch.Tensor, test_variance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive mean ``(N*, Du)`` and the diagonal covariances ``(Du, N*, N*)``.

        Each unobserved dimension uses its own kernel and the training statistics (Damianou et al. 2016, appendix
        D.2). The diagonal holds the variance of each test point.
        """
        unobserved = slice(num_observed, None)
        kernel_u, beta_u = state.kernel.select(unobserved), state.beta[unobserved]
        l_uu, l_a = state.l_uu[unobserved], state.l_a[unobserved]
        y_unobserved_du_n1 = self.y_train[:, unobserved].T.unsqueeze(-1)
        psi_1 = kernel_u.psi_1(self.x_u, test_mean, test_variance)
        c_predict = solve_lower(l_a, solve_lower(l_uu, transpose(psi_1)))
        c_predict_c = transpose(c_predict) @ state.c[unobserved]
        mean = (beta_u * (c_predict_c @ y_unobserved_du_n1).squeeze(-1)).T
        variance = predictive_variance(
            kernel_u,
            beta_u,
            l_uu,
            l_a,
            state.psi_1[unobserved],
            y_unobserved_du_n1,
            self.x_u,
            test_mean,
            test_variance,
        )
        return mean, torch.diag_embed(variance.squeeze(-1).T)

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
        """Fit q(X*) for fully observed test data. The model parameters do not change.

        Parameters
        ----------
        y_test : array_like
            The test data, with the shape ``(N*, D)``.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        use_pca : bool, default False
            If true, start q(X*) at the PCA of the test data. If false, start at the nearest training points.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        test_inputs : array_like, optional
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``. Give them only if the prior on
            the latent space is a :class:`~dp_gp_lvm.GPPrior`.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        LatentPrediction
            The optimised q(X*) and the lower bound terms.
        """
        self._check_plug_in()
        y = self._tensor(y_test)
        inputs = {"test_inputs": test_inputs, "test_sequence_ids": test_sequence_ids}
        latents, history = self.fit_test_latents(
            lambda m, v: self._new_bound(y, m, v, **inputs)[2],
            self.y_train,
            y,
            iterations=iterations,
            learning_rate=learning_rate,
            use_pca=use_pca,
            optimiser=optimiser,
        )
        with torch.no_grad():
            bound = self.new_data_bound(y, latents.free_mean, latents.free_variance, **inputs)
            mean, variance = self.test_marginals(latents, **inputs)
        return LatentPrediction(mean, variance, bound, history)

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
        """Fit q(X*) for partly observed test data, and predict the unobserved dimensions.

        Parameters
        ----------
        y_observed : array_like
            The observed test dimensions, with the shape ``(N*, Do)``. They must be the first ``Do`` dimensions.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        use_pca : bool, default False
            If true, start q(X*) at the PCA of the test data. If false, start at the nearest training points.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        test_inputs : array_like, optional
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``. Give them only if the prior on
            the latent space is a :class:`~dp_gp_lvm.GPPrior`.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        MissingDataPrediction
            The optimised q(X*) and the predictive distribution of the unobserved dimensions.
        """
        self._check_plug_in()
        y = self._tensor(y_observed)
        inputs = {"test_inputs": test_inputs, "test_sequence_ids": test_sequence_ids}
        latents, history = self.fit_test_latents(
            lambda m, v: self._missing_bound(y, m, v, **inputs)[2],
            self.y_train[:, : y.shape[1]],
            y,
            iterations=iterations,
            learning_rate=learning_rate,
            use_pca=use_pca,
            optimiser=optimiser,
        )
        with torch.no_grad():
            bound = self.missing_data_bound(y, latents.free_mean, latents.free_variance, **inputs)
            mean, variance = self.test_marginals(latents, **inputs)
        return MissingDataPrediction(mean, variance, bound, history)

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
        self._check_plug_in()
        with torch.no_grad():
            latent_mean, latent_variance = self.predict_latents_from_inputs(test_inputs, test_sequence_ids)
            mean, covariance = self._predict_missing(self._state(), 0, latent_mean, latent_variance)
        return InputPrediction(latent_mean, latent_variance, mean, torch.diagonal(covariance, dim1=-2, dim2=-1).T)
