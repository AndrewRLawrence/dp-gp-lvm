"""The linear kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch

from dp_gp_lvm.kernels._base import ElementaryKernel


@dataclass(frozen=True, eq=False)
class ARDLinearKernel(ElementaryKernel):
    r"""A batch of linear kernels with ARD weights: :math:`k_b(x_i, x_j) = \sum_q \gamma_{b,q} x_{i,q} x_{j,q}`.

    The functions of this kernel are linear in the inputs. The ARD weights are the variances of the slopes.

    The covariance matrix of the inducing inputs has a rank of not more than ``Q``. With more than ``Q`` inducing
    points, only the jitter makes it positive definite. This works with float64. With float32, the Cholesky
    factorisation fails. Then use not more than ``Q`` inducing points, or add a second kernel with
    :class:`SumKernel`.

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights, with the shape ``(B, Q)``.
    """

    ard_weights: torch.Tensor

    @classmethod
    @override
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        return {"ard_weights": (num_input_dims,)}

    @override
    def covariance_matrix(self, input_0: torch.Tensor, input_1: torch.Tensor | None = None) -> torch.Tensor:
        return (self.ard_weights.unsqueeze(1) * input_0) @ (input_0 if input_1 is None else input_1).T

    @override
    def covariance_diag(self, input_0: torch.Tensor) -> torch.Tensor:
        return self.ard_weights @ (input_0**2).T
