"""The exponentiated quadratic (RBF) kernel with its psi statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import torch

from dp_gp_lvm._numerics import transpose
from dp_gp_lvm.kernels._base import ElementaryKernel, _centred

#: The number of elements of the largest temporary array of :meth:`ARDRBFKernel.psi_2_covariance` on a CPU. If an array
#: is larger than the cache of the CPU, the function is approximately two times slower.
PSI_2_ELEMENTS = 2**18


@dataclass(frozen=True, eq=False)
class ARDRBFKernel(ElementaryKernel):
    """A batch of RBF kernels with ARD weights.

    This kernel has psi statistics, so the models with the collapsed lower bound can use it.

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights (inverse squared length scales), with the shape ``(B, Q)``.
    signal_variance : torch.Tensor
        The signal variance, with the shape ``(B, 1)``.
    """

    ard_weights: torch.Tensor
    signal_variance: torch.Tensor

    @classmethod
    @override
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        return {"ard_weights": (num_input_dims,), "signal_variance": (1,)}

    @override
    def covariance_matrix(self, input_0: torch.Tensor, input_1: torch.Tensor | None = None) -> torch.Tensor:
        input_0, input_1 = _centred(input_0, input_1)
        sqrt_gamma = torch.sqrt(self.ard_weights.unsqueeze(1))
        x_gamma = sqrt_gamma * input_0.unsqueeze(0)
        z_gamma = x_gamma if input_1 is None else sqrt_gamma * input_1.unsqueeze(0)
        xx = -0.5 * (x_gamma**2).sum(dim=-1, keepdim=True)
        zz = xx if input_1 is None else -0.5 * (z_gamma**2).sum(dim=-1, keepdim=True)
        return self.signal_variance.unsqueeze(-1) * torch.exp(xx + transpose(zz) + x_gamma @ transpose(z_gamma))

    @override
    def covariance_diag(self, input_0: torch.Tensor) -> torch.Tensor:
        return self.signal_variance.expand(-1, input_0.shape[0])

    def psi_0(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the psi-0 statistic: the trace of the expected covariance of the latent inputs.

        Parameters
        ----------
        inducing_input : torch.Tensor
            The inducing inputs, with the shape ``(M, Q)``. The stationary kernel does not use them.
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``. The stationary kernel does not use them.

        Returns
        -------
        torch.Tensor
            The statistic, with the shape ``(B, 1)``.
        """
        del inducing_input, latent_variance
        return self.signal_variance * float(latent_mean.shape[0])

    def psi_1(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the Psi-1 statistic: the expected cross-covariance of the latent and inducing inputs.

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
            The statistic, with the shape ``(B, N, M)``.

        Notes
        -----
        A batched matrix product calculates the sum over the latent dimensions. The squared distances ``(N, Q, M)``
        do not depend on the kernel batch. Thus, the intermediate tensors have the shapes ``(N, B, Q)``,
        ``(N, Q, M)``, and ``(N, B, M)``. The legacy code made a ``(B, N, M, Q)`` tensor. Each term is the same.
        Only the order of the operations is different.
        """
        gamma_1bq = self.ard_weights.unsqueeze(0)
        denominator = gamma_1bq * latent_variance.unsqueeze(1) + 1.0  # (N, B, Q)
        squared_distance = (latent_mean.unsqueeze(-1) - inducing_input.T) ** 2  # (N, Q, M)
        log_scale = torch.log(self.signal_variance.T) - 0.5 * torch.log(denominator).sum(dim=-1)  # (N, B)
        log_psi_1 = torch.baddbmm(log_scale.unsqueeze(-1), gamma_1bq / denominator, squared_distance, alpha=-0.5)
        return torch.exp(log_psi_1).transpose(0, 1).contiguous()

    def psi_2(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        """Return the Psi-2 statistic: the expected outer product of cross-covariances, summed over the data.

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
            The statistic ``Ψ1ᵀ Ψ1`` plus :meth:`psi_2_covariance`, with the shape ``(B, M, M)``.
        """
        psi_1 = self.psi_1(inducing_input, latent_mean, latent_variance)
        return transpose(psi_1) @ psi_1 + self.psi_2_covariance(inducing_input, latent_mean, latent_variance)

    def psi_2_covariance(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        r"""Return the covariances of the cross-covariances under q(X), summed over the data: ``Ψ2 - Ψ1ᵀ Ψ1``.

        The parameters are those of :meth:`psi_2`, and the result has the same shape.

        Notes
        -----
        For the inducing inputs ``z`` and ``z'`` and one latent point with the mean ``μ`` and the variance ``s``:

        .. math::

            \mathrm{Cov}[k(z, x), k(z', x)] = E[k(z, x)] \, E[k(z', x)] \, (e^δ - 1), \quad
            δ = \sum_q \tfrac{1}{2} \log\Bigl(1 + \frac{u_q^2}{1 + 2 u_q}\Bigr)
            + \frac{γ_q u_q}{(1 + u_q) (1 + 2 u_q)}
            \Bigl((μ_q - z_q) (μ_q - z'_q) - \frac{u_q}{2} (z_q - z'_q)^2\Bigr),

        with ``u = γ s``. This form has no difference of two almost equal numbers. For small latent variances, the
        result is small, and so are its rounding errors.

        The matrix is symmetric, so the function calculates only the ``P = M (M + 1) / 2`` different pairs of inducing
        inputs. The two exponents are linear functions of ``F`` features of a pair. Thus, products of ``(B, N, F)`` and
        ``(F, P)`` matrices calculate them. On a CPU, the function does some latent points at a time. See
        :data:`PSI_2_ELEMENTS`.
        """
        num_inducing, centre = inducing_input.shape[0], inducing_input.detach().mean(dim=0)
        inducing_input, latent_mean = inducing_input - centre, latent_mean - centre
        first, second = torch.triu_indices(num_inducing, num_inducing, device=inducing_input.device)
        z_0, z_1 = inducing_input[first].T, inducing_input[second].T  # (Q, P)
        linear = torch.cat([torch.ones_like(z_0[:1]), z_0 + z_1])
        product_features = torch.cat([linear, z_0**2 + z_1**2])
        delta_features = torch.cat([linear, z_0 * z_1, (z_0 - z_1) ** 2])
        gamma = self.ard_weights.unsqueeze(1)  # (B, 1, Q)
        log_scale = 2.0 * torch.log(self.signal_variance).unsqueeze(-1)
        limit = -2.5 * math.log(torch.finfo(gamma.dtype).eps)
        rows = latent_mean.shape[0]
        if latent_mean.device.type == "cpu":
            rows = max(1, PSI_2_ELEMENTS // (gamma.shape[0] * len(first)))
        total = torch.zeros_like(log_scale[:, 0])
        for mean, variance in zip(latent_mean.split(rows), latent_variance.split(rows), strict=True):
            u = gamma * variance  # (B, N, Q)
            weight = gamma / (1.0 + u)
            ratio = weight * u / (1.0 + 2.0 * u)
            constant = log_scale - (torch.log1p(u) + weight * mean**2).sum(dim=-1, keepdim=True)
            product = torch.cat([constant, weight * mean, -0.5 * weight], dim=-1) @ product_features  # (B, N, P)
            constant = (0.5 * torch.log1p(u**2 / (1.0 + 2.0 * u)) + ratio * mean**2).sum(dim=-1, keepdim=True)
            delta = torch.cat([constant, -ratio * mean, ratio, -0.5 * ratio * u], dim=-1) @ delta_features
            if delta.detach().max() > limit:  # E[k(z, x) k(z', x)] is then less than σ⁴ e^-δ, which is negligible.
                delta = delta.clamp_max(limit)
            total = total + (torch.exp(product) * torch.expm1(delta)).sum(dim=1)
        pair_of = torch.empty((num_inducing, num_inducing), dtype=torch.long, device=inducing_input.device)
        pair_of[first, second] = pair_of[second, first] = torch.arange(len(first), device=inducing_input.device)
        return total[:, pair_of]

    def psi_1_times_input(
        self, inducing_input: torch.Tensor, latent_mean: torch.Tensor, latent_variance: torch.Tensor
    ) -> torch.Tensor:
        r"""Return the expected product of the cross-covariance and the latent input, summed over the data.

        The collapsed lower bound with a linear mean function needs this statistic.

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
            The statistic ``Σ_n E[k(X_u, x_n) x_nᵀ]``, with the shape ``(B, M, Q)``.

        Notes
        -----
        The kernel times the Gaussian q(x_n) is an unnormalised Gaussian. Its integral is the Psi-1 statistic, and its
        mean is a weighted average of the mean :math:`\mu_{nq}` and the inducing input :math:`z_{mq}`:

        .. math::

            E[k(z_m, x_n) x_{nq}] = \Psi_{1,nm} \, \frac{\mu_{nq} + \gamma_q s_{nq} z_{mq}}{1 + \gamma_q s_{nq}}
        """
        psi_1_bmn = transpose(self.psi_1(inducing_input, latent_mean, latent_variance))
        gamma_s = self.ard_weights.unsqueeze(1) * latent_variance  # (B, N, Q)
        denominator = gamma_s + 1.0
        return psi_1_bmn @ (latent_mean / denominator) + (psi_1_bmn @ (gamma_s / denominator)) * inducing_input
