r"""Shared steps of the stable collapsed lower bound (supplemental section B).

A mean function changes only the inducing variables. The function is :math:`f(x) = g(x) + \phi(x)^\top v`, with the
scaled basis functions :math:`\phi` and the weights :math:`v \sim N(0, I)`. The weights are ``K`` more inducing
variables after the ``M`` values :math:`g(X_u)`. Their covariance matrix is :math:`\mathrm{diag}(K_{uu}, I)`, and their
psi statistics have ``K`` more rows and columns. The bound then has the same formula.

The Cholesky factor ``L`` of ``K_uu`` can be ill-conditioned. Then ``L⁻¹ Ψ2 L⁻ᵀ`` multiplies the rounding errors of
``Ψ2`` by up to 1 / :data:`~dp_gp_lvm._numerics.JITTER`. For data with little noise, the bound is then not correct.
Thus, the functions divide the statistic into two parts, ``Ψ2 = Ψ1ᵀ Ψ1 + C``. They calculate the first part as
``V Vᵀ`` with ``V = L⁻¹ Ψ1ᵀ``. The second part ``C`` has the covariances of the features under q(X), which are small if
the data has little noise.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

import torch
from torch.nn import functional

from dp_gp_lvm._numerics import LOG_2PI, add_identity, inverse_lower, jittered_cholesky, solve_lower, transpose
from dp_gp_lvm._numerics import trace as batch_trace
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.kernels._rbf import PSI_2_ELEMENTS
from dp_gp_lvm.means import MeanFunction, PsiMeanFunction, check_mean_function


@dataclass(frozen=True)
class KernelWithMean:
    """An RBF kernel batch and a mean function batch, with the psi statistics of all ``M + K`` inducing variables.

    The two batches have the same size ``B``, and the mean function has ``K`` basis functions. The methods have the
    arguments of the methods of :class:`~dp_gp_lvm.ARDRBFKernel`.
    """

    kernel: ARDRBFKernel
    mean_function: PsiMeanFunction

    def select(self, index: slice | torch.Tensor) -> Self:
        """Return the kernels and the mean functions of some batch entries."""
        return type(self)(self.kernel.select(index), self.mean_function.select(index))

    def covariance_diag(self, input_0: torch.Tensor) -> torch.Tensor:
        """Return the prior variances at the inputs without uncertainty, with the shape ``(B, N)``."""
        return self.kernel.covariance_diag(input_0) + self.mean_function.covariance_diag(input_0)

    def psi_0(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the sum of the expected prior variances of the latent points, with the shape ``(B, 1)``."""
        basis = self.mean_function.expected_basis(latent_mean, latent_variance)
        covariance = self.mean_function.basis_covariance(latent_mean, latent_variance)
        expected_squares = (basis**2).sum(dim=0) + torch.diagonal(covariance)  # (K,)
        basis_variance = self.mean_function.weight_variances @ expected_squares.unsqueeze(-1)
        return self.kernel.psi_0(inducing_input, latent_mean, latent_variance) + basis_variance

    def psi_1(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the Psi-1 statistic of the kernel and the expected scaled basis functions, ``(B, N, M + K)``."""
        scale = torch.sqrt(self.mean_function.weight_variances).unsqueeze(1)
        basis = scale * self.mean_function.expected_basis(latent_mean, latent_variance)
        return torch.cat([self.kernel.psi_1(inducing_input, latent_mean, latent_variance), basis], dim=-1)

    def psi_2_covariance(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the covariances of all inducing features under q(X), summed over the data, ``(B, M + K, M + K)``."""
        latents = (latent_mean, latent_variance)
        scale = torch.sqrt(self.mean_function.weight_variances).unsqueeze(1)  # (B, 1, K)
        cross = scale * self.mean_function.kernel_covariance(self.kernel, inducing_input, *latents)
        weights = transpose(scale) * self.mean_function.basis_covariance(*latents) * scale
        kernel_rows = torch.cat([self.kernel.psi_2_covariance(inducing_input, *latents), cross], dim=-1)
        return torch.cat([kernel_rows, torch.cat([transpose(cross), weights], dim=-1)], dim=-2)


#: A kernel batch with psi statistics: an RBF kernel, or an RBF kernel with a mean function.
type CollapsedKernel = ARDRBFKernel | KernelWithMean


def with_mean(kernel: ARDRBFKernel, mean_function: PsiMeanFunction | None) -> CollapsedKernel:
    """Return the kernel batch with a mean function, or the same kernel batch for a zero mean."""
    return kernel if mean_function is None else KernelWithMean(kernel, mean_function)


def check_psi_mean(mean_function: type[MeanFunction] | None) -> None:
    """Raise an error if a mean function has no psi statistics, which the collapsed lower bound needs."""
    if mean_function is not None and not issubclass(mean_function, PsiMeanFunction):
        msg = (
            f"The collapsed lower bound needs a subclass of PsiMeanFunction. {mean_function.__name__} has no psi "
            "statistics. Use it with an SVI model or with a GPPrior."
        )
        raise TypeError(msg)


def inducing_cholesky(kernel: CollapsedKernel, inducing_input: torch.Tensor) -> torch.Tensor:
    """Return the Cholesky factors of the prior covariance ``K_uu`` of the inducing variables, ``(B, M, M)``.

    With a mean function, the matrices also have an identity block for its ``K`` weights: ``(B, M + K, M + K)``.
    """
    if not isinstance(kernel, KernelWithMean):
        return jittered_cholesky(kernel.covariance_matrix(inducing_input))
    l_uu = inducing_cholesky(kernel.kernel, inducing_input)
    num_weights = kernel.mean_function.num_weights
    ones = functional.pad(l_uu.new_ones(num_weights), (l_uu.shape[-1], 0))
    return functional.pad(l_uu, (0, num_weights, 0, num_weights)) + torch.diag(ones)


def whiten(l_uu: torch.Tensor, matrices: torch.Tensor) -> torch.Tensor:
    """Return ``L⁻¹ C L⁻ᵀ`` for symmetric matrices ``C``, where ``L`` is ``l_uu``. Each shape is ``(B, M, M)``."""
    return transpose(solve_lower(l_uu, transpose(solve_lower(l_uu, matrices))))


def cholesky_a(beta: torch.Tensor, whitened_psi_2: torch.Tensor) -> torch.Tensor:
    """Return the Cholesky factors of ``A = β L⁻¹ Ψ2 L⁻ᵀ + I``, with the shape ``(B, M, M)``.

    ``beta`` has the noise precisions, with the shape ``(B, 1)``, and ``whitened_psi_2`` has the matrices
    ``L⁻¹ Ψ2 L⁻ᵀ``.
    """
    return torch.linalg.cholesky(add_identity(beta.unsqueeze(-1) * whitened_psi_2))


@dataclass(frozen=True)
class Statistics:
    """The sums over some latent points that the lower bound of ``B`` kernels needs.

    The lower bound uses the data and q(X) only through these sums. Thus, the statistics of the training points and the
    test points together are the sum of two objects of this class. ``L`` is the output of :func:`inducing_cholesky`.

    Attributes
    ----------
    num_points : int
        The number of latent points ``N``.
    psi_0 : torch.Tensor
        The psi-0 statistics, with the shape ``(B, 1)``.
    psi_1_y : torch.Tensor
        The products ``L⁻¹ Ψ1ᵀ Y`` of the Psi-1 statistics and the data, with the shape ``(B, M, K)``.
    psi_2 : torch.Tensor
        The Psi-2 statistics ``L⁻¹ Ψ2 L⁻ᵀ``, with the shape ``(B, M, M)``.
    y_squared : torch.Tensor
        The sums of the squared data, with the shape ``(B, K)``, or ``(1, K)`` if all kernels have the same data.
    """

    num_points: int
    psi_0: torch.Tensor
    psi_1_y: torch.Tensor
    psi_2: torch.Tensor
    y_squared: torch.Tensor

    def __add__(self, other: Statistics) -> Statistics:
        """Return the statistics of the latent points of the two objects together."""
        return Statistics(
            self.num_points + other.num_points,
            self.psi_0 + other.psi_0,
            self.psi_1_y + other.psi_1_y,
            self.psi_2 + other.psi_2,
            self.y_squared + other.y_squared,
        )


@dataclass(frozen=True)
class View:
    """Some observed dimensions, and the hyperparameters of their ``B`` kernels.

    There are three cases. If ``B`` is one, all observed dimensions share the kernel. If ``paired`` is true, each
    observed dimension has its own kernel. With ``weights``, the bound of each observed dimension is a weighted sum of
    its bounds with all kernels.

    Attributes
    ----------
    kernel : ARDRBFKernel or KernelWithMean
        The kernel batch.
    beta : torch.Tensor
        The noise precisions, with the shape ``(B, 1)``.
    inducing_input : torch.Tensor
        The inducing inputs, with the shape ``(M, Q)``.
    l_uu : torch.Tensor
        The output of :func:`inducing_cholesky`, with the shape ``(B, M, M)``.
    paired : bool
        If true, each observed dimension has its own kernel.
    weights : torch.Tensor or None
        The weight of each kernel for each observed dimension, with the shape ``(B, D)``.
    """

    kernel: CollapsedKernel
    beta: torch.Tensor
    inducing_input: torch.Tensor
    l_uu: torch.Tensor
    paired: bool = False
    weights: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        kernel: CollapsedKernel,
        beta: torch.Tensor,
        inducing_input: torch.Tensor,
        *,
        paired: bool = False,
        weights: torch.Tensor | None = None,
    ) -> Self:
        """Return a view. The arguments are the attributes."""
        return cls(kernel, beta, inducing_input, inducing_cholesky(kernel, inducing_input), paired, weights)

    @property
    def shared(self) -> bool:
        """True if all observed dimensions share one kernel."""
        return not self.paired and self.weights is None

    def select(self, dims: slice | torch.Tensor) -> View:
        """Return the view of some observed dimensions."""
        if self.paired:
            return replace(self, kernel=self.kernel.select(dims), beta=self.beta[dims], l_uu=self.l_uu[dims])
        return self if self.weights is None else replace(self, weights=self.weights[:, dims])

    def select_statistics(self, statistics: Statistics, dims: slice) -> Statistics:
        """Return the statistics of some observed dimensions of this view."""
        psi_1_y, y_squared = statistics.psi_1_y, statistics.y_squared
        if self.paired:
            psi_0, psi_2 = statistics.psi_0[dims], statistics.psi_2[dims]
            return Statistics(statistics.num_points, psi_0, psi_1_y[dims], psi_2, y_squared[dims])
        return replace(statistics, psi_1_y=psi_1_y[:, :, dims], y_squared=y_squared[:, dims])

    def statistics(self, mean: torch.Tensor, variance: torch.Tensor, y: torch.Tensor) -> Statistics:
        """Return the statistics of latent points with the moments ``(N, Q)`` and the data ``(N, D)``."""
        points = (self.inducing_input, mean, variance)
        data = y.T.unsqueeze(-1) if self.paired else y.unsqueeze(0)
        psi_1 = self._whitened_psi_1(mean, variance)
        psi_2 = psi_1 @ transpose(psi_1) + whiten(self.l_uu, self.kernel.psi_2_covariance(*points))
        return Statistics(y.shape[0], self.kernel.psi_0(*points), psi_1 @ data, psi_2, (data**2).sum(dim=1))

    def _whitened_psi_1(self, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
        """Return ``L⁻¹ Ψ1ᵀ`` of ``N`` latent points, with the shape ``(B, M, N)``."""
        return solve_lower(self.l_uu, transpose(self.kernel.psi_1(self.inducing_input, mean, variance)))

    def _terms(self, statistics: Statistics) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the terms of the bound without the data ``(B, 1)``, and the terms with the data ``(B, K)``."""
        beta = self.beta
        l_a = cholesky_a(beta, statistics.psi_2)
        c_y = solve_lower(l_a, statistics.psi_1_y)
        constant = (
            0.5 * statistics.num_points * (torch.log(beta) - LOG_2PI)
            + 0.5 * beta * (batch_trace(statistics.psi_2).unsqueeze(-1) - statistics.psi_0)
            - torch.log(torch.diagonal(l_a, dim1=-2, dim2=-1)).sum(dim=-1, keepdim=True)
        )
        return constant, 0.5 * beta**2 * (c_y**2).sum(dim=1) - 0.5 * beta * statistics.y_squared

    def bounds(self, statistics: Statistics) -> torch.Tensor:
        """Return the lower bound of each observed dimension with each of its kernels (paper eq. 18).

        The shape is ``(D, 1)`` for a paired view, and ``(B, D)`` for all others.
        """
        constant, data_terms = self._terms(statistics)
        return constant + data_terms

    def total(self, statistics: Statistics, num_dims: int) -> torch.Tensor:
        """Return the sum of the lower bounds of the ``D`` observed dimensions. ``num_dims`` is ``D``.

        If all observed dimensions share one kernel, the data of the statistics can have fewer than ``D`` columns. They
        must have the same inner products of the rows as the data with ``D`` columns.
        """
        if self.weights is not None:
            return (self.weights * self.bounds(statistics)).sum()
        constant, data_terms = self._terms(statistics)
        return num_dims / constant.shape[0] * constant.sum() + data_terms.sum()

    def posterior(self, statistics: Statistics) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the moments of the best whitened q(U), which the lower bound integrates out.

        The means are ``β A⁻¹ L⁻¹ Ψ1ᵀ y``, with the shape ``(B, M, K)``. The covariances are ``A⁻¹``, with the shape
        ``(B, M, M)``.
        """
        l_a_inv = inverse_lower(cholesky_a(self.beta, statistics.psi_2))
        covariance = transpose(l_a_inv) @ l_a_inv
        return self.beta.unsqueeze(-1) * (transpose(l_a_inv) @ (l_a_inv @ statistics.psi_1_y)), covariance

    def predict_mean(self, statistics: Statistics, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
        """Return the predictive means of :meth:`predict` for a view without ``weights``, with the shape ``(N*, D)``."""
        u_mean, _ = self.posterior(statistics)
        return (transpose(self._whitened_psi_1(mean, variance)) @ u_mean).transpose(0, 1).flatten(1)

    def _moments(self, mean: torch.Tensor, variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the moments ``(P, D)`` of ``P`` values of each observed dimension from those of each kernel.

        ``mean`` and ``variance`` have the shape ``(P, B, K)``. With ``weights``, the results are the moments of the
        mixture of the ``B`` distributions.
        """
        if self.weights is None:
            return mean.flatten(1), variance.flatten(1)
        mixture_mean = (self.weights * mean).sum(dim=1)
        spread = (mean - mixture_mean.unsqueeze(1)) ** 2
        return mixture_mean, (self.weights * (variance + spread)).sum(dim=1)

    def mean_weights(self, statistics: Statistics) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior means and variances of the ``J`` weights of the mean function, each ``(D, J)``.

        ``statistics`` has the statistics of the training points. The scaled basis functions are the last ``J`` inducing
        variables, and their prior is a standard normal distribution.
        """
        kernel = self.kernel
        mean_function = check_mean_function(kernel.mean_function if isinstance(kernel, KernelWithMean) else None)
        prior, last = mean_function.weight_variances.unsqueeze(-1), slice(-mean_function.num_weights, None)
        u_mean, u_covariance = self.posterior(statistics)
        mean = torch.sqrt(prior) * u_mean[:, last]  # (B, J, K)
        variance = (prior * torch.diagonal(u_covariance, dim1=-2, dim2=-1)[:, last].unsqueeze(-1)).expand_as(mean)
        weight_mean, weight_variance = self._moments(mean.transpose(0, 1), variance.transpose(0, 1))
        return weight_mean.T, weight_variance.T

    def predict(
        self, statistics: Statistics, mean: torch.Tensor, variance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive mean and variance of each observed dimension at new latent points, each ``(N*, D)``.

        ``mean`` and ``variance`` are the moments of the new points, each ``(N*, Q)``. ``statistics`` has the statistics
        of the training points. The formulas are those of one test point in Titsias and Lawrence (2010), section 4, and
        Damianou et al. (2016), eqs. (40) and (41), plus the noise variance. ``m`` and ``S`` are the moments of
        :meth:`posterior`, ``v = L⁻¹ ψ1*ᵀ``, and ``C`` has the covariances of the features, ``L⁻¹ Ψ2* L⁻ᵀ - v vᵀ``:

        - The mean is ``vᵀ m``.
        - The variance is ``mᵀ C m + ψ0* - tr[(I - S) (v vᵀ + C)] + β⁻¹``.

        With ``weights``, the results are the moments of the mixture of the predictions with each kernel. On each
        device, the function does some test points at a time, because each one has its own ``(B, M, M)`` matrices. If
        ``variance`` is zero, ``C`` is zero. The function then does all test points together, which is much faster.
        """
        u_mean, u_covariance = self.posterior(statistics)
        reduction = add_identity(-u_covariance)
        if not variance.any():
            psi_1 = self._whitened_psi_1(mean, variance)  # (B, M, N*)
            f_variance = self.kernel.covariance_diag(mean) - (psi_1 * (reduction @ psi_1)).sum(dim=1)
            y_mean = (transpose(psi_1) @ u_mean).transpose(0, 1)  # (N*, B, K)
            y_variance = (f_variance + torch.reciprocal(self.beta)).T.unsqueeze(-1)
            return self._moments(y_mean, y_variance.expand_as(y_mean))

        def predict_point(mean: torch.Tensor, variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return the moments ``(B, K)`` of one test point. The arguments have the shape ``(Q,)``."""
            point = (mean.unsqueeze(0), variance.unsqueeze(0))
            psi_1 = self._whitened_psi_1(*point)  # (B, M, 1)
            covariance = whiten(self.l_uu, self.kernel.psi_2_covariance(self.inducing_input, *point))
            trace_term = (reduction * (psi_1 * transpose(psi_1) + covariance)).sum(dim=(1, 2)).unsqueeze(-1)
            model_term = (u_mean * (covariance @ u_mean)).sum(dim=1)
            prior_term = self.kernel.psi_0(self.inducing_input, *point) - trace_term
            return (transpose(psi_1) @ u_mean).squeeze(1), model_term + prior_term + torch.reciprocal(self.beta)

        rows = max(1, PSI_2_ELEMENTS // self.l_uu.numel())
        return self._moments(*torch.func.vmap(predict_point, chunk_size=rows)(mean, variance))
