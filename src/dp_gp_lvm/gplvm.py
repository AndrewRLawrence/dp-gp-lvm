"""The Bayesian GP-LVM and Manifold Relevance Determination (MRD) models.

Both models use the collapsed variational lower bound of Damianou et al. (2016) with the psi statistics of an ARD RBF
kernel. MRD has one kernel and one set of inducing inputs for each view. All views share one latent space.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, override

import numpy as np
import torch
from torch import nn
from torch.autograd import forward_ad

from dp_gp_lvm._base import DEFAULT_INDUCING_POINTS, DEFAULT_LATENT_DIMS, LatentVariableModel, check_positive_int
from dp_gp_lvm._bound import (
    CollapsedKernel,
    check_psi_mean,
    collapsed_factors,
    inducing_cholesky,
    predictive_variance,
    whitened_posterior,
    with_mean,
)
from dp_gp_lvm._numerics import (
    DTYPE,
    ArrayInput,
    as_numpy,
    as_tensor,
    inverse_softplus,
    positive,
    solve_lower,
    transpose,
)
from dp_gp_lvm._numerics import trace as batch_trace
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
    ViewsInputPrediction,
    ViewsMissingDataBound,
)

#: The initial value of every kernel hyperparameter.
INITIAL_HYPERPARAMETER = 1.0

#: A bound uses an ``N x N`` factor of the data if ``D`` is more than this number times ``N``. For ``D = 2 N``, the
#: factor did not make an evaluation measurably faster. For ``D = 4 N`` and ``N`` from 100 to 2000, the time to compute
#: it was equal to the gain of 15 to 63 evaluations.
WIDE_DATA_RATIO = 4

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class _ViewState:
    """The training quantities of one kernel that the test bounds and the predictions reuse."""

    kernel: CollapsedKernel
    beta: torch.Tensor
    beta_b11: torch.Tensor
    psi_0: torch.Tensor
    psi_1: torch.Tensor
    psi_2: torch.Tensor
    l_uu: torch.Tensor
    whitened: torch.Tensor
    l_a: torch.Tensor
    c: torch.Tensor
    f_hat: torch.Tensor


def _kernel_parameters(num_latent_dims: int, dtype: torch.dtype, device: torch.device | str | None) -> nn.ParameterList:
    """Return the raw ARD weights, signal variance, and noise precision of one kernel."""
    shapes = [(1, num_latent_dims), (1, 1), (1, 1)]
    return nn.ParameterList(
        [
            nn.Parameter(as_tensor(inverse_softplus(INITIAL_HYPERPARAMETER, s), dtype=dtype, device=device))
            for s in shapes
        ]
    )


@dataclass(frozen=True)
class _DataFactor:
    """What the lower bound uses of some data ``Y``, with the shape ``(N, D)``: the matrix ``Y Yᵀ`` and ``D``.

    ``values`` is a matrix ``R`` with ``R Rᵀ = Y Yᵀ``. It is ``Y``, or a smaller matrix from :func:`_data_factor`.
    ``num_dims`` is the number of observed dimensions ``D``, not the number of columns of ``R``.
    """

    values: torch.Tensor
    num_dims: int


def _full_factor(y: torch.Tensor) -> _DataFactor:
    """Return the data ``(N, D)`` as their own factor. Use it for data that only one evaluation of a bound uses."""
    return _DataFactor(y, y.shape[1])


def _is_wide(y: torch.Tensor) -> bool:
    """Return true if :func:`_data_factor` computes a smaller matrix for the data ``(N, D)``.

    The function returns false for these data, because the smaller matrix would give an incorrect result:

    - Data that can need a derivative. The smaller matrix has no gradient with respect to the data, and the forward-mode
      derivative of ``eigh`` is not finite for equal eigenvalues. In ``torch.func.vmap``, a tensor does not show that it
      needs a gradient. Thus, the function returns false for each tensor that a ``torch.func`` transform wraps.
    - All data in ``torch.compile``. The compiled code would contain the smaller matrix as a constant, also after a
      change of the data.
    - An inference tensor. It has no version, so :class:`_DataFactorCache` cannot find a change of its values.
    """
    num_samples, num_dims = y.shape
    if num_dims <= WIDE_DATA_RATIO * num_samples or torch.compiler.is_compiling():
        return False
    if y.requires_grad or y.is_inference() or torch._C._functorch.is_functorch_wrapped_tensor(y):
        return False
    return forward_ad.unpack_dual(y).tangent is None


def _data_factor(y: torch.Tensor) -> _DataFactor:
    """Return an ``N x N`` factor of the data ``(N, D)`` if ``D`` is much more than ``N``. If not, return the data.

    Damianou et al. (2016), section 3.4, describe this method. The factor is ``R = U Λ^½``, with the eigendecomposition
    ``Y Yᵀ = U Λ Uᵀ``. An evaluation of a bound then costs ``O(M N²)`` in place of ``O(D M N)``. The decomposition costs
    ``O(N³)``, which can be more than one evaluation. Thus, use this function only for data that many evaluations use.

    The error of ``R Rᵀ`` is a small multiple of the rounding error of ``Y Yᵀ``, also if ``Y`` has a low rank. The bound
    multiplies this error by ``β² Cᵀ C``, which is not more than ``β I``. Thus, the error that the factor adds to the
    bound is a small multiple of the rounding error of the term ``β ‖Y‖²``.

    ``torch.linalg.eigh`` gives the same bits in each call. See :func:`~dp_gp_lvm._init.leading_eigenvectors`.
    """
    if not _is_wide(y):
        return _full_factor(y)
    # Autograd cannot use a tensor that is made in the inference mode, and the first evaluation can be in that mode.
    with torch.inference_mode(mode=False), torch.no_grad():
        values = y.to(dtype=torch.float64, device="cpu")
        eigenvalues, eigenvectors = torch.linalg.eigh(values @ values.T)
        # A rounding error can make an eigenvalue of zero negative.
        factor = eigenvectors * eigenvalues.clamp_min(0.0).sqrt()
        return _DataFactor(factor.to(dtype=y.dtype, device=y.device), y.shape[1])


class _DataFactorCache:
    """The factor of one training matrix. It computes the factor again if the matrix changes.

    ``load_state_dict`` changes the values of a buffer in place, or replaces the tensor or its memory. The cache thus
    compares the tensor, its memory, and its version. Each operation in place increments the version. Only a change of
    the values through a second tensor or array that shares the memory but not the version is not visible. Examples are
    ``Tensor.data``, ``Tensor.numpy()``, and DLPack.
    """

    def __init__(self) -> None:
        self._entry: tuple[torch.Tensor, torch.Tensor, int, _DataFactor] | None = None

    def __call__(self, y: torch.Tensor) -> _DataFactor:
        """Return the factor of the data, with the shape ``(N, D)``."""
        if not _is_wide(y):
            return _full_factor(y)
        if self._entry is not None:
            tensor, memory, version, factor = self._entry
            if tensor is y and memory.is_set_to(y) and version == y._version:
                return factor
        factor = _data_factor(y)
        # The detached tensor keeps the memory of the data. Thus, other data cannot get the same address.
        self._entry = (y, y.detach(), y._version, factor)
        return factor

    def __reduce__(self) -> tuple[type[Self], tuple[()]]:
        """Return an empty cache for a copy or a pickle, because the version of a copied tensor can be any number."""
        return type(self), ()


def _free_energy(
    beta: torch.Tensor,
    l_a: torch.Tensor,
    whitened: torch.Tensor,
    psi_0: torch.Tensor,
    c: torch.Tensor,
    data: _DataFactor,
) -> torch.Tensor:
    """Return the free energy ``F̂`` of the columns of some data ``Y``. All columns share one kernel of batch size one.

    The rows of ``Y`` are the latent points of the statistics. :func:`collapsed_factors` gives ``whitened``, ``l_a``,
    and ``c``. The data terms are ``tr(Y Yᵀ) = ‖R‖²`` and ``tr(Cᵀ C Y Yᵀ) = ‖C R‖²``, with the Frobenius norm and the
    factor ``R`` of the data. Thus, the function makes no ``N x N`` matrix if ``D`` is less than ``N``.
    """
    y, num_dims = data.values, data.num_dims
    num_samples = y.shape[0]
    log_det_l_a = torch.log(torch.diagonal(l_a, dim1=-2, dim2=-1)).sum()
    y_squared = torch.tensordot(y, y)  # The sum of all y², without a temporary tensor that is as large as y.
    return (
        0.5 * num_samples * num_dims * (torch.log(beta).sum() - _LOG_2PI)
        - num_dims * log_det_l_a
        + 0.5 * num_dims * (beta * (batch_trace(whitened) - psi_0)).sum()
        + 0.5 * (beta**2 * ((c @ y) ** 2).sum()).sum()
        - 0.5 * (beta * y_squared).sum()
    )


def _view_state(
    kernel: CollapsedKernel,
    beta: torch.Tensor,
    x_u: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    data: _DataFactor,
) -> _ViewState:
    """Return the training quantities and the free energy ``F̂`` of one kernel with batch size one.

    ``beta`` is the noise precision, with the shape ``(1, 1)``. ``data`` is the factor of the training data.
    """
    beta_b11 = beta.unsqueeze(-1)
    psi_0 = kernel.psi_0(x_u, mean, var)
    psi_1 = kernel.psi_1(x_u, mean, var)
    psi_2 = kernel.psi_2(x_u, mean, var)
    l_uu = inducing_cholesky(kernel, x_u)
    whitened, l_a, c = collapsed_factors(beta_b11, l_uu, psi_1, psi_2)
    f_hat = _free_energy(beta, l_a, whitened, psi_0, c, data)
    return _ViewState(kernel, beta, beta_b11, psi_0, psi_1, psi_2, l_uu, whitened, l_a, c, f_hat)


def _augmented_free_energy(
    state: _ViewState,
    x_u: torch.Tensor,
    test_mean: torch.Tensor,
    test_variance: torch.Tensor,
    data: _DataFactor,
) -> torch.Tensor:
    """Return the free energy ``F̂`` of the training data augmented with the test data, for one kernel.

    The bound has the same form as the training bound (Damianou et al. 2016, section 4.1). The statistics of the
    augmented data are the sums of the training statistics and the test statistics. ``data`` is the factor of the
    ``N + N*`` rows of the augmented data.
    """
    kernel = state.kernel
    psi_0 = state.psi_0 + kernel.psi_0(x_u, test_mean, test_variance)
    psi_1 = torch.cat([state.psi_1, kernel.psi_1(x_u, test_mean, test_variance)], dim=1)
    psi_2 = state.psi_2 + kernel.psi_2(x_u, test_mean, test_variance)
    whitened, l_a, c = collapsed_factors(state.beta_b11, state.l_uu, psi_1, psi_2)
    return _free_energy(state.beta, l_a, whitened, psi_0, c, data)


def _view_weights(
    state: _ViewState, mean_function: PsiMeanFunction, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the posterior means and variances, each ``(Dv, K)``, of the weights of the mean function."""
    mean, variance = whitened_posterior(state.beta_b11, state.l_a, state.c, y.unsqueeze(0))
    return weight_moments(mean_function, mean.squeeze(0).T, variance)


def _view_moments(
    state: _ViewState,
    x_u: torch.Tensor,
    test_mean: torch.Tensor,
    test_variance: torch.Tensor,
    y_unobserved: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the predictive mean and variance, each ``(N*, Du)``, of one kernel with batch size one.

    The prediction uses the training statistics, as in Damianou et al. (2016), appendix D.2.
    """
    psi_1 = state.kernel.psi_1(x_u, test_mean, test_variance)
    c_predict = solve_lower(state.l_a, solve_lower(state.l_uu, transpose(psi_1)))
    mean = state.beta * ((transpose(c_predict) @ state.c).squeeze(0) @ y_unobserved)
    variance = predictive_variance(
        state.kernel,
        state.beta,
        state.l_uu,
        state.l_a,
        state.psi_1,
        y_unobserved.unsqueeze(0),
        x_u,
        test_mean,
        test_variance,
    )
    return mean, variance.squeeze(1)


def _predict_view(
    state: _ViewState,
    x_u: torch.Tensor,
    test_mean: torch.Tensor,
    test_variance: torch.Tensor,
    y_unobserved: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the predictive mean ``(N*, Du)`` and covariance ``(Du, N*, N*)`` of one kernel with batch size one.

    Each covariance matrix is diagonal. The diagonal holds the predictive variance of each test point.
    """
    mean, variance = _view_moments(state, x_u, test_mean, test_variance, y_unobserved)
    return mean, torch.diag_embed(variance.T)


class BayesianGPLVM(LatentVariableModel):
    """The Bayesian Gaussian process latent variable model.

    All observed dimensions share one kernel. The model optimises a collapsed variational lower bound.

    Parameters
    ----------
    y_train : array_like
        The training data, with the shape ``(N, D)``. Standardise each column to zero mean and unit variance.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than ``D``.
    num_inducing_points : int, default 25
        The number of inducing points ``M``. It must be less than ``N``.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior. Use a
        :class:`~dp_gp_lvm.GPPrior` for sequence data.
    mean_function : type of PsiMeanFunction, optional
        The mean function of the mapping from the latent space to the data: :class:`~dp_gp_lvm.LinearMean` or
        :class:`~dp_gp_lvm.ConstantMean`. The model integrates its weights out. The default is a zero mean.
    seed : int, optional
        The seed of the random generator for the initial values.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters.
    device : torch.device or str, optional
        The device of the parameters.

    Notes
    -----
    If ``D`` is more than ``4 N``, the model computes an ``N x N`` matrix from ``y_train`` one time and uses it in each
    evaluation of the bound. The model computes this matrix again after ``load_state_dict`` or an operation in place on
    ``y_train``. It cannot find a change through ``y_train.data`` or ``y_train.numpy()``.
    """

    #: The initial variance of each entry of q(X).
    initial_latent_variance = 0.5

    y_train: torch.Tensor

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
        y_np = as_numpy(y_train)
        num_samples, num_dims = y_np.shape
        check_positive_int("num_latent_dims", num_latent_dims)
        check_positive_int("num_inducing_points", num_inducing_points)
        if num_latent_dims >= num_dims:
            msg = "The number of latent dimensions must be less than the number of observed dimensions."
            raise ValueError(msg)
        if num_inducing_points >= num_samples:
            msg = "The number of inducing points must be less than the number of observations."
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
        self.register_buffer("y_train", self._tensor(y_np))
        self._training_factor = _DataFactorCache()
        self.kernel_raw = _kernel_parameters(num_latent_dims, dtype, device)
        self.mean_function_family = mean_function
        self.mean_raw = raw_mean_parameters(mean_function, num_latent_dims, 1, dtype, device)
        self.x_u = nn.Parameter(self._tensor(self._inducing_init(num_inducing_points)))

    @property
    def kernel(self) -> ARDRBFKernel:
        """The ARD RBF kernel with the current hyperparameters."""
        return ARDRBFKernel(positive(self.kernel_raw[0]), positive(self.kernel_raw[1]))

    @property
    def mean_function(self) -> PsiMeanFunction | None:
        """The mean function with the current weight variances, or ``None`` for a zero mean. The batch size is one."""
        if self.mean_function_family is None:
            return None
        return self.mean_function_family.build(positive_mean_parameters(self.mean_raw))

    @property
    def ard_weights(self) -> torch.Tensor:
        """The ARD weights, with the shape ``(1, Q)``. They include the weights of the mean function."""
        return total_ard_weights(self.kernel, self.mean_function)

    @property
    def signal_variance(self) -> torch.Tensor:
        """The signal variance, with the shape ``(1, 1)``."""
        return self.kernel.signal_variance

    @property
    def noise_precision(self) -> torch.Tensor:
        """The noise precision, with the shape ``(1, 1)``."""
        return positive(self.kernel_raw[2])

    @property
    def inducing_input(self) -> torch.Tensor:
        """The inducing inputs, with the shape ``(M, Q)``."""
        return self.x_u

    def _state(self, latents: JointLatents | None = None) -> _ViewState:
        """Return the training quantities. A coupled ``latents`` gives the training marginals of q(X, X*)."""
        mean, variance = self._training_marginals(latents)
        kernel = with_mean(self.kernel, self.mean_function)
        return _view_state(kernel, self.noise_precision, self.x_u, mean, variance, self._training_factor(self.y_train))

    def mean_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior means and variances of the weights of the mean function, each with the shape ``(D, K)``.

        The order of the weights is the order of the basis functions: for :class:`~dp_gp_lvm.LinearMean`, the offset
        and then the slopes.
        """
        mean_function = check_mean_function(self.mean_function)
        with torch.no_grad():
            return _view_weights(self._state(), mean_function, self.y_train)

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of the kernel, the mean function, and the noise precision."""
        prior = self.kernel.prior_log_likelihood + log_normal_log_pdf(self.noise_precision).sum()
        mean_function = self.mean_function
        return prior if mean_function is None else prior + mean_function.prior_log_likelihood

    def elbo(self) -> torch.Tensor:
        """Return the evidence lower bound ``F̂ - KL``.

        Returns
        -------
        torch.Tensor
            The lower bound as a scalar.
        """
        return self._state().f_hat - self.kl_divergence()

    @override
    def objective(self) -> torch.Tensor:
        """Return the negative sum of the lower bound and the hyperprior log density.

        Returns
        -------
        torch.Tensor
            The objective as a scalar.
        """
        return -(self.elbo() + self.hyperprior_log_likelihood())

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
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        NewDataBound
            The joint lower bound and the approximate test log-likelihood.
        """
        data = _full_factor(torch.cat([self.y_train, self._tensor(y_test)]))
        state, latents, lower_bound = self._new_bound(data, test_mean, test_variance, test_inputs, test_sequence_ids)
        training = self._state() if latents.coupled else state
        return NewDataBound(lower_bound, lower_bound - (training.f_hat - self.kl_divergence()))

    def _new_bound(
        self,
        data: _DataFactor,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[_ViewState, JointLatents, torch.Tensor]:
        """Return the state, q(X, X*), and the lower bound of the training data augmented with the test data.

        ``data`` is the factor of the augmented data, with ``N + N*`` rows.
        """
        latents = self._joint_latents(test_mean, test_variance, test_inputs, test_sequence_ids)
        state = self._state(latents)
        f_hat_joint = _augmented_free_energy(state, self.x_u, latents.test_mean, latents.test_variance, data)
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
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataBound
            The joint lower bound and the predictive distribution of the other ``D - Do`` dimensions.
        """
        y = self._tensor(y_observed)
        observed, unobserved = (_full_factor(part) for part in self._missing_data(y))
        state, latents, lower_bound = self._missing_bound(
            observed, unobserved, test_mean, test_variance, test_inputs, test_sequence_ids
        )
        mean, covariance = _predict_view(
            state, self.x_u, latents.test_mean, latents.test_variance, self.y_train[:, y.shape[1] :]
        )
        return MissingDataBound(lower_bound, mean, covariance)

    def _missing_data(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two parts of the data for partly observed test data ``y``, with the shape ``(N*, Do)``.

        The parts are the augmented data of the observed dimensions, with the shape ``(N + N*, Do)``, and the training
        data of the other dimensions, with the shape ``(N, D - Do)``.
        """
        num_observed = y.shape[1]
        if not 0 < num_observed < self.y_train.shape[1]:
            msg = "The number of observed test dimensions must be less than the number of training dimensions."
            raise ValueError(msg)
        return torch.cat([self.y_train[:, :num_observed], y]), self.y_train[:, num_observed:]

    def _missing_bound(
        self,
        observed: _DataFactor,
        unobserved: _DataFactor,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[_ViewState, JointLatents, torch.Tensor]:
        """Return the training state, q(X, X*), and the lower bound for partly observed test data.

        The observed dimensions use one bound on the augmented data. The unobserved dimensions use their training
        term (Damianou et al. 2016, eq. 52). ``observed`` and ``unobserved`` are the factors of the two parts of the
        data from :meth:`_missing_data`.
        """
        latents = self._joint_latents(test_mean, test_variance, test_inputs, test_sequence_ids)
        state = self._state(latents)
        f_hat_joint = _augmented_free_energy(
            state, self.x_u, latents.test_mean, latents.test_variance, observed
        ) + _free_energy(state.beta, state.l_a, state.whitened, state.psi_0, state.c, unobserved)
        return state, latents, f_hat_joint - latents.kl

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
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        LatentPrediction
            The optimised q(X*) and the lower bound terms.
        """
        y = self._tensor(y_test)
        data = _data_factor(torch.cat([self.y_train, y]))
        inputs = {"test_inputs": test_inputs, "test_sequence_ids": test_sequence_ids}
        latents, history = self.fit_test_latents(
            lambda m, v: self._new_bound(data, m, v, **inputs)[2],
            self.y_train,
            y,
            iterations=iterations,
            learning_rate=learning_rate,
            use_pca=use_pca,
            optimiser=optimiser,
            **inputs,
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
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataPrediction
            The optimised q(X*) and the predictive distribution of the unobserved dimensions.
        """
        y = self._tensor(y_observed)
        observed, unobserved = (_data_factor(part) for part in self._missing_data(y))
        inputs = {"test_inputs": test_inputs, "test_sequence_ids": test_sequence_ids}
        reference = self.y_train[:, : y.shape[1]]
        latents, history = self.fit_test_latents(
            lambda m, v: self._missing_bound(observed, unobserved, m, v, **inputs)[2],
            reference,
            y,
            iterations=iterations,
            learning_rate=learning_rate,
            use_pca=use_pca,
            optimiser=optimiser,
            **inputs,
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
        with torch.no_grad():
            latent_mean, latent_variance = self._predict_latents_from_inputs(test_inputs, test_sequence_ids)
            mean, variance = _view_moments(self._state(), self.x_u, latent_mean, latent_variance, self.y_train)
        return InputPrediction(latent_mean, latent_variance, mean, variance)


class MRD(LatentVariableModel):
    """Manifold Relevance Determination: a Bayesian GP-LVM with one kernel for each known view.

    Parameters
    ----------
    views_train : sequence of array_like
        The training views. View ``v`` has the shape ``(N, Dv)``. All views must have the same ``N``.
    num_latent_dims : int, default 10
        The number of latent dimensions ``Q``. It must be less than the total number of dimensions.
    num_inducing_points : int, default 25
        The number of inducing points ``M`` for each view. It must be less than ``N``.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior. Use a
        :class:`~dp_gp_lvm.GPPrior` for sequence data.
    mean_function : type of PsiMeanFunction, optional
        The mean function of the mapping from the latent space to the data: :class:`~dp_gp_lvm.LinearMean` or
        :class:`~dp_gp_lvm.ConstantMean`. The model integrates its weights out. The default is a zero mean.
    seed : int, optional
        The seed of the random generator for the initial values.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters.
    device : torch.device or str, optional
        The device of the parameters.

    Notes
    -----
    If ``Dv`` is more than ``4 N``, the model computes an ``N x N`` matrix from view ``v`` one time and uses it in each
    evaluation of the bound. The model computes this matrix again after ``load_state_dict`` or an operation in place on
    the view. It cannot find a change through ``Tensor.data`` or ``Tensor.numpy()``.
    """

    #: The initial variance of each entry of q(X).
    initial_latent_variance = 1.0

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
        num_samples = {v.shape[0] for v in views}
        if len(num_samples) != 1:
            msg = "Each view must have the same number of observations."
            raise ValueError(msg)
        (n,) = num_samples
        check_positive_int("num_latent_dims", num_latent_dims)
        check_positive_int("num_inducing_points", num_inducing_points)
        if num_latent_dims >= sum(v.shape[1] for v in views):
            msg = "The number of latent dimensions must be less than the total number of observed dimensions."
            raise ValueError(msg)
        if num_inducing_points >= n:
            msg = "The number of inducing points must be less than the number of observations."
            raise ValueError(msg)
        check_psi_mean(mean_function)
        rng = np.random.default_rng(seed)
        super().__init__(
            np.hstack(views),
            num_latent_dims,
            self.initial_latent_variance,
            rng=rng,
            latent_prior=latent_prior,
            dtype=dtype,
            device=device,
        )
        self.view_dims = [v.shape[1] for v in views]
        for index, view in enumerate(views):
            self.register_buffer(f"view_train_{index}", self._tensor(view))
        self._training_factors = [_DataFactorCache() for _ in views]
        self.kernels_raw = nn.ModuleList([_kernel_parameters(num_latent_dims, dtype, device) for _ in views])
        self.mean_function_family = mean_function
        means_raw = [raw_mean_parameters(mean_function, num_latent_dims, 1, dtype, device) for _ in views]
        self.means_raw = nn.ModuleList([raw for raw in means_raw if raw is not None])
        self.x_us = nn.ParameterList(
            [nn.Parameter(self._tensor(self._inducing_init(num_inducing_points))) for _ in views]
        )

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
        kernels = []
        for raw in self.kernels_raw:
            gamma, alpha, _ = (positive(p) for p in raw.parameters())
            kernels.append(ARDRBFKernel(gamma, alpha))
        return kernels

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

    def _states(self, latents: JointLatents | None = None) -> list[_ViewState]:
        """Return the training quantities of each view. A coupled ``latents`` gives the training marginals."""
        mean, var = self._training_marginals(latents)
        kernels = [with_mean(k, m) for k, m in zip(self.kernels, self.mean_functions, strict=True)]
        factors = [factor(y) for factor, y in zip(self._training_factors, self.views_train, strict=True)]
        return [
            _view_state(kernel, beta, x_u, mean, var, data)
            for kernel, beta, x_u, data in zip(kernels, self.noise_precision, self.x_us, factors, strict=True)
        ]

    def mean_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return the posterior distribution of the weights of the mean function for each view.

        Returns
        -------
        list of tuple of torch.Tensor
            The means and the variances of the weights of each view, each with the shape ``(Dv, K)``. The order of
            the weights is the order of the basis functions.
        """
        mean_functions = [check_mean_function(m) for m in self.mean_functions]
        with torch.no_grad():
            return [
                _view_weights(state, mean_function, y)
                for state, mean_function, y in zip(self._states(), mean_functions, self.views_train, strict=True)
            ]

    def hyperprior_log_likelihood(self) -> torch.Tensor:
        """Return the standard log-normal log density of the hyperparameters and noise precisions of all views."""
        kernels = [k.prior_log_likelihood for k in self.kernels]
        noises = [log_normal_log_pdf(beta).sum() for beta in self.noise_precision]
        means = [m.prior_log_likelihood for m in self.mean_functions if m is not None]
        return torch.stack(kernels + noises + means).sum()

    def elbo(self) -> torch.Tensor:
        """Return the evidence lower bound: the sum of ``F̂`` over the views, minus the KL divergence.

        Returns
        -------
        torch.Tensor
            The lower bound as a scalar.
        """
        return torch.stack([s.f_hat for s in self._states()]).sum() - self.kl_divergence()

    @override
    def objective(self) -> torch.Tensor:
        """Return the negative sum of the lower bound and the hyperprior log densities of all views.

        Returns
        -------
        torch.Tensor
            The objective as a scalar.
        """
        return -(self.elbo() + self.hyperprior_log_likelihood())

    def _check_views(self, views_test: Sequence[ArrayInput], *, partial: bool) -> list[torch.Tensor]:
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
        return views

    def _augmented_views(self, views: list[torch.Tensor]) -> list[torch.Tensor]:
        """Return the training data augmented with the test data, ``(N + N*, Dv)``, of each view with test data."""
        return [torch.cat([y_train, y]) for y_train, y in zip(self.views_train, views, strict=False)]

    def _test_bound(
        self,
        augmented: list[_DataFactor],
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[list[_ViewState], JointLatents, torch.Tensor]:
        """Return the states, q(X, X*), and the lower bound of the training views augmented with the test views.

        Each test view augments its training view. A view without test data uses its training term (Damianou et al.
        2016, eq. 52). ``augmented`` has the factor of the augmented data of each view with test data.
        """
        latents = self._joint_latents(test_mean, test_variance, test_inputs, test_sequence_ids)
        states = self._states(latents)
        terms = [state.f_hat for state in states]
        for v, data in enumerate(augmented):
            terms[v] = _augmented_free_energy(states[v], self.x_us[v], latents.test_mean, latents.test_variance, data)
        return states, latents, torch.stack(terms).sum() - latents.kl

    def new_data_bound(
        self,
        views_test: Sequence[ArrayInput],
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> NewDataBound:
        """Return the lower bound for fully observed test views at a given q(X*).

        Parameters
        ----------
        views_test : sequence of array_like
            One test array for each view, each with the shape ``(N*, Dv)``.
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
        views = self._check_views(views_test, partial=False)
        augmented = [_full_factor(y) for y in self._augmented_views(views)]
        states, latents, lower_bound = self._test_bound(
            augmented, test_mean, test_variance, test_inputs, test_sequence_ids
        )
        training = self._states() if latents.coupled else states
        training_bound = torch.stack([s.f_hat for s in training]).sum() - self.kl_divergence()
        return NewDataBound(lower_bound, lower_bound - training_bound)

    def missing_data_bound(
        self,
        views_observed: Sequence[ArrayInput],
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        *,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> ViewsMissingDataBound:
        """Return the lower bound and the predictive distribution of the unobserved views at a given q(X*).

        Parameters
        ----------
        views_observed : sequence of array_like
            The test arrays of the first ``Vo`` views, each with the shape ``(N*, Dv)``.
        test_mean : torch.Tensor
            The means of q(X*), with the shape ``(N*, Q)``.
        test_variance : torch.Tensor
            The diagonal variances of q(X*), with the shape ``(N*, Q)``.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        ViewsMissingDataBound
            The joint lower bound and the predictive distribution of each unobserved view.
        """
        views = self._check_views(views_observed, partial=True)
        augmented = [_full_factor(y) for y in self._augmented_views(views)]
        states, latents, lower_bound = self._test_bound(
            augmented, test_mean, test_variance, test_inputs, test_sequence_ids
        )
        means, covariances = [], []
        for v in range(len(views), self.number_of_views):
            mean, covariance = _predict_view(
                states[v], self.x_us[v], latents.test_mean, latents.test_variance, self.views_train[v]
            )
            means.append(mean)
            covariances.append(covariance)
        return ViewsMissingDataBound(lower_bound, means, covariances)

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
        """Fit q(X*) for fully observed test views. The model parameters do not change.

        Parameters
        ----------
        views_test : sequence of array_like
            One test array for each view, each with the shape ``(N*, Dv)``.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        use_pca : bool, default False
            If true, start q(X*) at the PCA of the test data. If false, start at the nearest training points.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        LatentPrediction
            The optimised q(X*) and the lower bound.
        """
        views = self._check_views(views_test, partial=False)
        augmented = [_data_factor(y) for y in self._augmented_views(views)]
        inputs = {"test_inputs": test_inputs, "test_sequence_ids": test_sequence_ids}
        reference = torch.hstack(self.views_train)
        latents, history = self.fit_test_latents(
            lambda m, v: self._test_bound(augmented, m, v, **inputs)[2],
            reference,
            torch.hstack(views),
            iterations=iterations,
            learning_rate=learning_rate,
            use_pca=use_pca,
            optimiser=optimiser,
            **inputs,
        )
        with torch.no_grad():
            bound = self.new_data_bound(views, latents.free_mean, latents.free_variance, **inputs)
            mean, variance = self.test_marginals(latents, **inputs)
        return LatentPrediction(mean, variance, bound, history)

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

        Parameters
        ----------
        views_observed : sequence of array_like
            The test arrays of the first ``Vo`` views, each with the shape ``(N*, Dv)``.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        use_pca : bool, default False
            If true, start q(X*) at the PCA of the test data. If false, start at the nearest training points.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataPrediction
            The optimised q(X*) and the predictive distribution of each unobserved view.
        """
        views = self._check_views(views_observed, partial=True)
        augmented = [_data_factor(y) for y in self._augmented_views(views)]
        inputs = {"test_inputs": test_inputs, "test_sequence_ids": test_sequence_ids}
        reference = torch.hstack(self.views_train[: len(views)])
        latents, history = self.fit_test_latents(
            lambda m, v: self._test_bound(augmented, m, v, **inputs)[2],
            reference,
            torch.hstack(views),
            iterations=iterations,
            learning_rate=learning_rate,
            use_pca=use_pca,
            optimiser=optimiser,
            **inputs,
        )
        with torch.no_grad():
            bound = self.missing_data_bound(views, latents.free_mean, latents.free_variance, **inputs)
            mean, variance = self.test_marginals(latents, **inputs)
        return MissingDataPrediction(mean, variance, bound, history)

    def predict_from_inputs(
        self, test_inputs: ArrayInput, *, test_sequence_ids: ArrayInput | None = None
    ) -> ViewsInputPrediction:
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
        ViewsInputPrediction
            The marginals of q(X*) and the predictive mean and variance of each observed dimension.
        """
        with torch.no_grad():
            latent_mean, latent_variance = self._predict_latents_from_inputs(test_inputs, test_sequence_ids)
            moments = [
                _view_moments(state, x_u, latent_mean, latent_variance, y)
                for state, x_u, y in zip(self._states(), self.x_us, self.views_train, strict=True)
            ]
        return ViewsInputPrediction(latent_mean, latent_variance, [m for m, _ in moments], [v for _, v in moments])
