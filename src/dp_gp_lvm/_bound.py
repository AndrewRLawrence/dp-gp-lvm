r"""Shared steps of the stable collapsed lower bound (supplemental section B).

A mean function changes only the inducing variables. The function is :math:`f(x) = g(x) + \phi(x)^\top v`, with the
scaled basis functions :math:`\phi` and the weights :math:`v \sim N(0, I)`. The weights are ``K`` more inducing
variables after the ``M`` values :math:`g(X_u)`. Their covariance matrix is :math:`\mathrm{diag}(K_{uu}, I)`, and their
psi statistics have ``K`` more rows and columns. The bound then has the same formula.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import torch
from torch.nn import functional

from dp_gp_lvm._numerics import batch_eye, solve_lower, transpose
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.means import MeanFunction, PsiMeanFunction


@dataclass(frozen=True)
class KernelWithMean:
    """An RBF kernel batch and a mean function batch, with the psi statistics of all ``M + K`` inducing variables.

    The methods have the arguments of the methods of :class:`~dp_gp_lvm.ARDRBFKernel`.

    Parameters
    ----------
    kernel : ARDRBFKernel
        The kernel batch, with the batch size ``B``.
    mean_function : PsiMeanFunction
        The mean function batch, with the batch size ``B`` and ``K`` basis functions.
    """

    kernel: ARDRBFKernel
    mean_function: PsiMeanFunction

    def select(self, index: slice | torch.Tensor) -> Self:
        """Return the kernels and the mean functions of some batch entries.

        Parameters
        ----------
        index : slice or torch.Tensor
            The batch entries to keep.

        Returns
        -------
        KernelWithMean
            A batch with the selected entries.
        """
        return type(self)(self.kernel.select(index), self.mean_function.select(index))

    def psi_0(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the psi-0 statistic: the sum of the expected prior variances of the latent points.

        Parameters
        ----------
        inducing_input : torch.Tensor
            The inducing inputs, with the shape ``(M, Q)``.
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The statistic, with the shape ``(B, 1)``.
        """
        product = self.mean_function.expected_basis_product(latent_mean, latent_variance)
        basis_variance = self.mean_function.weight_variances @ torch.diagonal(product).unsqueeze(-1)
        return self.kernel.psi_0(inducing_input, latent_mean, latent_variance) + basis_variance

    def psi_1(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the Psi-1 statistic: the statistic of the kernel, and the expected scaled basis functions.

        Parameters
        ----------
        inducing_input : torch.Tensor
            The inducing inputs, with the shape ``(M, Q)``.
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The statistic, with the shape ``(B, N, M + K)``.
        """
        scale = torch.sqrt(self.mean_function.weight_variances).unsqueeze(1)
        basis = scale * self.mean_function.expected_basis(latent_mean, latent_variance)
        return torch.cat([self.kernel.psi_1(inducing_input, latent_mean, latent_variance), basis], dim=-1)

    def psi_2(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the Psi-2 statistic: the expected products of all inducing features, summed over the data.

        Parameters
        ----------
        inducing_input : torch.Tensor
            The inducing inputs, with the shape ``(M, Q)``.
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The statistic, with the shape ``(B, M + K, M + K)``.
        """
        latents = (latent_mean, latent_variance)
        scale = torch.sqrt(self.mean_function.weight_variances).unsqueeze(1)  # (B, 1, K)
        cross = scale * self.mean_function.expected_kernel_product(self.kernel, inducing_input, *latents)
        basis = transpose(scale) * self.mean_function.expected_basis_product(*latents) * scale
        kernel_rows = torch.cat([self.kernel.psi_2(inducing_input, *latents), cross], dim=-1)
        return torch.cat([kernel_rows, torch.cat([transpose(cross), basis], dim=-1)], dim=-2)


#: A kernel batch with psi statistics: an RBF kernel, or an RBF kernel with a mean function.
type CollapsedKernel = ARDRBFKernel | KernelWithMean


def with_mean(kernel: ARDRBFKernel, mean_function: PsiMeanFunction | None) -> CollapsedKernel:
    """Return the kernel batch with a mean function, or the same kernel batch for a zero mean.

    Parameters
    ----------
    kernel : ARDRBFKernel
        The kernel batch.
    mean_function : PsiMeanFunction or None
        The mean function batch, or ``None`` for a zero mean.

    Returns
    -------
    ARDRBFKernel or KernelWithMean
        The object that gives the psi statistics.
    """
    return kernel if mean_function is None else KernelWithMean(kernel, mean_function)


def check_psi_mean(mean_function: type[MeanFunction] | None) -> None:
    """Raise an error if a mean function has no psi statistics.

    Parameters
    ----------
    mean_function : type of MeanFunction or None
        The mean function family of a model with the collapsed lower bound.

    Raises
    ------
    TypeError
        If the family is not a subclass of :class:`~dp_gp_lvm.means.PsiMeanFunction`.
    """
    if mean_function is not None and not issubclass(mean_function, PsiMeanFunction):
        msg = (
            f"The collapsed lower bound needs a subclass of PsiMeanFunction. {mean_function.__name__} has no psi "
            "statistics. Use it with an SVI model or with a GPPrior."
        )
        raise TypeError(msg)


def inducing_cholesky(kernel: CollapsedKernel, inducing_input: torch.Tensor) -> torch.Tensor:
    """Return the Cholesky factor of the prior covariance of the inducing variables.

    Parameters
    ----------
    kernel : ARDRBFKernel or KernelWithMean
        The kernel batch, with the batch size ``B``.
    inducing_input : torch.Tensor
        The inducing inputs, with the shape ``(M, Q)``.

    Returns
    -------
    torch.Tensor
        The Cholesky factors of ``K_uu``, with the shape ``(B, M, M)``. With a mean function, the matrices also have
        an identity block for the ``K`` weights, and the shape is ``(B, M + K, M + K)``.
    """
    if not isinstance(kernel, KernelWithMean):
        return torch.linalg.cholesky(kernel.covariance_matrix(inducing_input, include_jitter=True))
    l_uu = inducing_cholesky(kernel.kernel, inducing_input)
    batch, num_inducing, _ = l_uu.shape
    num_weights = kernel.mean_function.num_weights
    weight_rows = functional.pad(batch_eye(num_weights, batch, l_uu), (num_inducing, 0))
    return torch.cat([functional.pad(l_uu, (0, num_weights)), weight_rows], dim=-2)


def whitened_posterior(
    beta_b11: torch.Tensor, l_a: torch.Tensor, c: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the moments of the best whitened q(U), which the collapsed lower bound integrates out.

    The covariance is ``A⁻¹``, and the mean is ``β A⁻¹ L⁻¹ Ψ1ᵀ y``.

    Parameters
    ----------
    beta_b11 : torch.Tensor
        The noise precisions, with the shape ``(B, 1, 1)``.
    l_a : torch.Tensor
        The Cholesky factors of ``A``, with the shape ``(B, M, M)``.
    c : torch.Tensor
        The matrices ``C = L_A⁻¹ L⁻¹ Ψ1ᵀ``, with the shape ``(B, M, N)``.
    y : torch.Tensor
        The training data of the ``K`` dimensions of each kernel, with the shape ``(B, N, K)``.

    Returns
    -------
    tuple of torch.Tensor
        The means, with the shape ``(B, M, K)``, and the marginal variances, with the shape ``(B, M)``.
    """
    l_a_inv = inverse_lower(l_a)
    return beta_b11 * (transpose(l_a_inv) @ (c @ y)), (l_a_inv**2).sum(dim=-2)


def whiten(l_uu: torch.Tensor, psi_2: torch.Tensor) -> torch.Tensor:
    """Return ``L⁻¹ Ψ2 L⁻ᵀ``, where ``L`` is the Cholesky factor of ``K_uu``.

    Parameters
    ----------
    l_uu : torch.Tensor
        The Cholesky factors of ``K_uu``, with the shape ``(B, M, M)``.
    psi_2 : torch.Tensor
        The Psi-2 statistics, with the shape ``(B, M, M)``.

    Returns
    -------
    torch.Tensor
        The whitened Psi-2 statistics, with the shape ``(B, M, M)``.
    """
    l_uu_inv_psi_2 = solve_lower(l_uu, psi_2)
    return transpose(solve_lower(l_uu, transpose(l_uu_inv_psi_2)))


def cholesky_a(beta_b11: torch.Tensor, whitened_psi_2: torch.Tensor) -> torch.Tensor:
    """Return the Cholesky factor of ``A = β L⁻¹ Ψ2 L⁻ᵀ + I``.

    Parameters
    ----------
    beta_b11 : torch.Tensor
        The noise precisions, with the shape ``(B, 1, 1)``.
    whitened_psi_2 : torch.Tensor
        The output of :func:`whiten`, with the shape ``(B, M, M)``.

    Returns
    -------
    torch.Tensor
        The Cholesky factors, with the shape ``(B, M, M)``.
    """
    batch, size, _ = whitened_psi_2.shape
    return torch.linalg.cholesky(beta_b11 * whitened_psi_2 + batch_eye(size, batch, whitened_psi_2))


def collapsed_factors(
    beta_b11: torch.Tensor, l_uu: torch.Tensor, psi_1: torch.Tensor, psi_2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the factors of the collapsed lower bound: ``L⁻¹ Ψ2 L⁻ᵀ``, the Cholesky factor of ``A``, and ``C``.

    Parameters
    ----------
    beta_b11 : torch.Tensor
        The noise precisions, with the shape ``(B, 1, 1)``.
    l_uu : torch.Tensor
        The Cholesky factors ``L`` of ``K_uu``, with the shape ``(B, M, M)``.
    psi_1 : torch.Tensor
        The Psi-1 statistics, with the shape ``(B, N, M)``.
    psi_2 : torch.Tensor
        The Psi-2 statistics, with the shape ``(B, M, M)``.

    Returns
    -------
    tuple of torch.Tensor
        The whitened Psi-2 statistics ``(B, M, M)``, the Cholesky factors ``L_A`` of ``A`` ``(B, M, M)``, and
        ``C = L_A⁻¹ L⁻¹ Ψ1ᵀ`` ``(B, M, N)``.
    """
    whitened = whiten(l_uu, psi_2)
    l_a = cholesky_a(beta_b11, whitened)
    return whitened, l_a, solve_lower(l_a, solve_lower(l_uu, transpose(psi_1)))


def inverse_lower(lower: torch.Tensor) -> torch.Tensor:
    """Return the inverse of each lower triangular matrix in a batch.

    Parameters
    ----------
    lower : torch.Tensor
        The lower triangular matrices, with the shape ``(B, M, M)``.

    Returns
    -------
    torch.Tensor
        The inverses, with the shape ``(B, M, M)``.
    """
    batch, size, _ = lower.shape
    return solve_lower(lower, batch_eye(size, batch, lower))


def predictive_operators(l_uu: torch.Tensor, l_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the two matrices that the predictive covariance uses.

    Parameters
    ----------
    l_uu : torch.Tensor
        The Cholesky factors of ``K_uu``, with the shape ``(B, M, M)``.
    l_a : torch.Tensor
        The Cholesky factors of ``A``, with the shape ``(B, M, M)``.

    Returns
    -------
    tuple of torch.Tensor
        ``(K_uu + βΨ2)⁻¹`` and ``K_uu⁻¹ - (K_uu + βΨ2)⁻¹``, each with the shape ``(B, M, M)``.
        The legacy code computes them through the inverse Cholesky factors in this order.
    """
    l_uu_inv = inverse_lower(l_uu)
    l_a_inv = inverse_lower(l_a)
    a_inv = transpose(l_a_inv) @ l_a_inv
    batch, size, _ = l_a.shape
    posterior = (transpose(l_uu_inv) @ a_inv) @ l_uu_inv
    difference = (transpose(l_uu_inv) @ (batch_eye(size, batch, l_a) - a_inv)) @ l_uu_inv
    return posterior, difference


def psi_2_of_each_point(
    kernel: CollapsedKernel, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
) -> torch.Tensor:
    """Return the Psi-2 statistic of each latent point. The sum over the points is :meth:`ARDRBFKernel.psi_2`.

    Parameters
    ----------
    kernel : ARDRBFKernel or KernelWithMean
        The kernel batch, with the batch size ``B``.
    inducing_input : torch.Tensor
        The inducing inputs, with the shape ``(M, Q)``.
    latent_mean : torch.Tensor
        The means of the latent points, with the shape ``(N, Q)``.
    latent_variance : torch.Tensor
        The diagonal variances of the latent points, with the shape ``(N, Q)``.

    Returns
    -------
    torch.Tensor
        The statistics, with the shape ``(N, B, M, M)``.
    """
    points = range(latent_mean.shape[0])
    return torch.stack(
        [kernel.psi_2(inducing_input, latent_mean[i : i + 1], latent_variance[i : i + 1]) for i in points]
    )


def predictive_variance(
    kernel: CollapsedKernel,
    beta: torch.Tensor,
    l_uu: torch.Tensor,
    l_a: torch.Tensor,
    psi_1: torch.Tensor,
    y: torch.Tensor,
    inducing_input: torch.Tensor,
    test_mean: torch.Tensor,
    test_variance: torch.Tensor,
) -> torch.Tensor:
    """Return the predictive variance of each test point and each predicted dimension.

    The formula is the predictive covariance of one test point ``x*`` in Titsias and Lawrence (2010), section 4, and
    Damianou et al. (2016), eq. (41), plus the noise variance:

    ``β² sᵀ (Ψ2* - ψ1* ψ1*ᵀ) s + ψ0* - tr[(K_uu⁻¹ - (K_uu + βΨ2)⁻¹) Ψ2*] + β⁻¹``, with ``s = (K_uu + βΨ2)⁻¹ Ψ1ᵀ y``.

    The test statistics ``ψ0*``, ``ψ1*``, and ``Ψ2*`` are those of one test point. The function returns the diagonal
    of the covariance matrix over the predicted dimensions.

    Parameters
    ----------
    kernel : ARDRBFKernel or KernelWithMean
        The kernel batch, with the batch size ``B``.
    beta : torch.Tensor
        The noise precision of each kernel, with the shape ``(B, 1)``.
    l_uu : torch.Tensor
        The Cholesky factors of ``K_uu``, with the shape ``(B, M, M)``.
    l_a : torch.Tensor
        The Cholesky factors of ``A`` of the training data, with the shape ``(B, M, M)``.
    psi_1 : torch.Tensor
        The Psi-1 statistics of the training data, with the shape ``(B, N, M)``.
    y : torch.Tensor
        The training data of the ``K`` predicted dimensions of each kernel, with the shape ``(B, N, K)``.
    inducing_input : torch.Tensor
        The inducing inputs, with the shape ``(M, Q)``.
    test_mean : torch.Tensor
        The means of q(X*), with the shape ``(N*, Q)``.
    test_variance : torch.Tensor
        The diagonal variances of q(X*), with the shape ``(N*, Q)``.

    Returns
    -------
    torch.Tensor
        The predictive variances, with the shape ``(N*, B, K)``.
    """
    posterior, difference = predictive_operators(l_uu, l_a)
    scale = (posterior @ transpose(psi_1)) @ y
    points = [(test_mean[i : i + 1], test_variance[i : i + 1]) for i in range(test_mean.shape[0])]
    psi_0_test = torch.cat([kernel.psi_0(inducing_input, *point).T for point in points])
    psi_1_test = kernel.psi_1(inducing_input, test_mean, test_variance).transpose(0, 1)
    psi_2_test = psi_2_of_each_point(kernel, inducing_input, test_mean, test_variance)
    centred = psi_2_test - psi_1_test.unsqueeze(-1) * psi_1_test.unsqueeze(-2)
    model_term = beta**2 * torch.einsum("bmk,nbmp,bpk->nbk", scale, centred, scale)
    trace_term = torch.einsum("bmp,nbpm->nb", difference, psi_2_test)
    return model_term + (psi_0_test + torch.reciprocal(beta).T - trace_term).unsqueeze(-1)
