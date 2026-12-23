"""The exponentiated quadratic (RBF) kernel with its psi statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch

from dp_gp_lvm._numerics import JITTER, transpose
from dp_gp_lvm.kernels._base import ElementaryKernel, _add_jitter, _centred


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
    def covariance_matrix(
        self, input_0: torch.Tensor, input_1: torch.Tensor | None = None, *, include_jitter: bool = False
    ) -> torch.Tensor:
        input_0, input_1 = _centred(input_0, input_1)
        sqrt_gamma = torch.sqrt(self.ard_weights.unsqueeze(1))
        x_gamma = sqrt_gamma * input_0.unsqueeze(0)
        z_gamma = x_gamma if input_1 is None else sqrt_gamma * input_1.unsqueeze(0)
        xx = -0.5 * (x_gamma**2).sum(dim=-1, keepdim=True)
        zz = xx if input_1 is None else -0.5 * (z_gamma**2).sum(dim=-1, keepdim=True)
        k = self.signal_variance.unsqueeze(-1) * torch.exp(xx + transpose(zz) + x_gamma @ transpose(z_gamma))
        return _add_jitter(k) if input_1 is None and include_jitter else k

    @override
    def covariance_diag(self, input_0: torch.Tensor, *, include_jitter: bool = False) -> torch.Tensor:
        ones = torch.ones((1, input_0.shape[0]), dtype=input_0.dtype, device=input_0.device)
        k = self.signal_variance * ones
        return k + JITTER if include_jitter else k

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
            The statistic, with the shape ``(B, M, M)``.

        Notes
        -----
        The function puts the pairs of inducing inputs on one axis of length ``M * M``. A batched matrix product then
        calculates the sum over the latent dimensions. The squared distances ``(N, Q, M * M)`` do not depend on the
        kernel batch. Thus, the intermediate tensors have the shapes ``(N, B, Q)``, ``(N, Q, M * M)``, and
        ``(N, B, M * M)``. The legacy code made a ``(B, N, M, M, Q)`` tensor. Each term is the same. Only the order
        of the operations is different.
        """
        gamma = self.ard_weights
        num_kernels, num_latent_dims = gamma.shape
        num_inducing = inducing_input.shape[0]
        gamma_1bq = gamma.unsqueeze(0)
        denominator = 2.0 * gamma_1bq * latent_variance.unsqueeze(1) + 1.0  # (N, B, Q)
        x_u_m1q, x_u_1mq = inducing_input.unsqueeze(1), inducing_input.unsqueeze(0)
        pair_distance = (0.25 * (x_u_m1q - x_u_1mq) ** 2).reshape(-1, num_latent_dims).T  # (Q, M * M)
        x_u_bar = (0.5 * (x_u_m1q + x_u_1mq)).reshape(-1, num_latent_dims).T  # (Q, M * M)
        mean_distance = (latent_mean.unsqueeze(-1) - x_u_bar) ** 2  # (N, Q, M * M)
        log_scale = 2.0 * torch.log(self.signal_variance.T) - 0.5 * torch.log(denominator).sum(dim=-1)  # (N, B)
        log_psi_2 = torch.baddbmm(-(gamma @ pair_distance), gamma_1bq / denominator, mean_distance, alpha=-1.0)
        # The in-place addition keeps only one (N, B, M * M) tensor in memory before the exponential.
        log_psi_2 += log_scale.unsqueeze(-1)
        return torch.exp(log_psi_2).sum(dim=0).reshape(num_kernels, num_inducing, num_inducing)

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
