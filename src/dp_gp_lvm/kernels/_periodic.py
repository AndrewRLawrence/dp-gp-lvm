"""The periodic kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import torch

from dp_gp_lvm._numerics import JITTER, transpose
from dp_gp_lvm.kernels._base import ElementaryKernel, _add_jitter


@dataclass(frozen=True, eq=False)
class ARDPeriodicKernel(ElementaryKernel):
    r"""A batch of periodic kernels with ARD weights.

    .. math::

        k_b(x_i, x_j) = \sigma_b^2 \exp\Big(-2 \sum_q \gamma_{b,q} \sin^2\big(\pi d_q / p_{b,q}\big)\Big),
        \quad d_q = x_{i,q} - x_{j,q}

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights (inverse squared length scales), with the shape ``(B, Q)``.
    signal_variance : torch.Tensor
        The signal variance, with the shape ``(B, 1)``.
    period : torch.Tensor
        The period of each input dimension, with the shape ``(B, Q)``.
    """

    ard_weights: torch.Tensor
    signal_variance: torch.Tensor
    period: torch.Tensor

    @classmethod
    @override
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        return {"ard_weights": (num_input_dims,), "signal_variance": (1,), "period": (num_input_dims,)}

    @override
    def covariance_matrix(
        self, input_0: torch.Tensor, input_1: torch.Tensor | None = None, *, include_jitter: bool = False
    ) -> torch.Tensor:
        """Return the covariance matrix without a ``(B, N0, N1, Q)`` tensor.

        The identity ``-2 sin²(θ) = cos(2θ) - 1`` and the cosine of a difference give the exponent as two matrix
        products.
        """
        gamma = self.ard_weights.unsqueeze(1)
        frequency = 2.0 * math.pi / self.period.unsqueeze(1)
        angle_0 = frequency * input_0
        angle_1 = angle_0 if input_1 is None else frequency * input_1
        exponent = (
            (gamma * torch.cos(angle_0)) @ transpose(torch.cos(angle_1))
            + (gamma * torch.sin(angle_0)) @ transpose(torch.sin(angle_1))
            - self.ard_weights.sum(dim=-1, keepdim=True).unsqueeze(-1)
        )
        k = self.signal_variance.unsqueeze(-1) * torch.exp(exponent)
        return _add_jitter(k) if input_1 is None and include_jitter else k

    @override
    def covariance_diag(self, input_0: torch.Tensor, *, include_jitter: bool = False) -> torch.Tensor:
        ones = torch.ones((1, input_0.shape[0]), dtype=input_0.dtype, device=input_0.device)
        k = self.signal_variance * ones
        return k + JITTER if include_jitter else k
