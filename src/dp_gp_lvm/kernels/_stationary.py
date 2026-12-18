"""The stationary kernels without psi statistics: the Matérn kernels and the rational quadratic kernel."""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import override

import torch

from dp_gp_lvm._numerics import JITTER
from dp_gp_lvm.kernels._base import ElementaryKernel, _add_jitter, _safe_sqrt, _scaled_squared_distance


@dataclass(frozen=True, eq=False)
class StationaryKernel(ElementaryKernel):
    r"""The base class for a batch of stationary kernels with ARD weights.

    The kernel is :math:`k_b(x_i, x_j) = \sigma_b^2 \rho(r_b^2)`, with the scaled squared distance
    :math:`r_b^2 = \sum_q \gamma_{b,q} (x_{i,q} - x_{j,q})^2`. A subclass gives the correlation function
    :math:`\rho`, with :math:`\rho(0) = 1`.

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

    @abstractmethod
    def correlation(self, squared_distance: torch.Tensor) -> torch.Tensor:
        """Return the correlation for each scaled squared distance, with the shape ``(B, N0, N1)``."""

    @override
    def covariance_matrix(
        self, input_0: torch.Tensor, input_1: torch.Tensor | None = None, *, include_jitter: bool = False
    ) -> torch.Tensor:
        squared_distance = _scaled_squared_distance(self.ard_weights, input_0, input_1)
        k = self.signal_variance.unsqueeze(-1) * self.correlation(squared_distance)
        return _add_jitter(k) if input_1 is None and include_jitter else k

    @override
    def covariance_diag(self, input_0: torch.Tensor, *, include_jitter: bool = False) -> torch.Tensor:
        ones = torch.ones((1, input_0.shape[0]), dtype=input_0.dtype, device=input_0.device)
        k = self.signal_variance * ones
        return k + JITTER if include_jitter else k


@dataclass(frozen=True, eq=False)
class ARDMatern12Kernel(StationaryKernel):
    r"""A batch of Matérn 1/2 (exponential, Ornstein-Uhlenbeck) kernels with ARD weights: :math:`\rho = e^{-r}`.

    The functions of this kernel are continuous, but not differentiable.

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights (inverse squared length scales), with the shape ``(B, Q)``.
    signal_variance : torch.Tensor
        The signal variance, with the shape ``(B, 1)``.
    """

    @override
    def correlation(self, squared_distance: torch.Tensor) -> torch.Tensor:
        """Return ``exp(-r)`` for each scaled squared distance ``r²``."""
        return torch.exp(-_safe_sqrt(squared_distance))


@dataclass(frozen=True, eq=False)
class ARDMatern32Kernel(StationaryKernel):
    r"""A batch of Matérn 3/2 kernels with ARD weights: :math:`\rho = (1 + \sqrt{3} r) e^{-\sqrt{3} r}`.

    The functions of this kernel are differentiable one time.

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights (inverse squared length scales), with the shape ``(B, Q)``.
    signal_variance : torch.Tensor
        The signal variance, with the shape ``(B, 1)``.
    """

    @override
    def correlation(self, squared_distance: torch.Tensor) -> torch.Tensor:
        """Return ``(1 + √3 r) exp(-√3 r)`` for each scaled squared distance ``r²``."""
        scaled = math.sqrt(3.0) * _safe_sqrt(squared_distance)
        return (1.0 + scaled) * torch.exp(-scaled)


@dataclass(frozen=True, eq=False)
class ARDMatern52Kernel(StationaryKernel):
    r"""A batch of Matérn 5/2 kernels with ARD weights.

    The correlation is :math:`\rho = (1 + \sqrt{5} r + \tfrac{5}{3} r^2) e^{-\sqrt{5} r}`. The functions of this
    kernel are differentiable two times.

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights (inverse squared length scales), with the shape ``(B, Q)``.
    signal_variance : torch.Tensor
        The signal variance, with the shape ``(B, 1)``.
    """

    @override
    def correlation(self, squared_distance: torch.Tensor) -> torch.Tensor:
        """Return ``(1 + √5 r + 5 r² / 3) exp(-√5 r)`` for each scaled squared distance ``r²``."""
        scaled = math.sqrt(5.0) * _safe_sqrt(squared_distance)
        return (1.0 + scaled + (5.0 / 3.0) * squared_distance) * torch.exp(-scaled)


@dataclass(frozen=True, eq=False)
class ARDRationalQuadraticKernel(StationaryKernel):
    r"""A batch of rational quadratic kernels with ARD weights.

    The correlation is :math:`\rho = (1 + r^2 / (2 a))^{-a}`, with the scale mixture parameter :math:`a`. The kernel
    is a mixture of RBF kernels with different length scales. A large :math:`a` gives the RBF kernel.

    Parameters
    ----------
    ard_weights : torch.Tensor
        The ARD weights (inverse squared length scales), with the shape ``(B, Q)``.
    signal_variance : torch.Tensor
        The signal variance, with the shape ``(B, 1)``.
    scale_mixture : torch.Tensor
        The scale mixture parameter, with the shape ``(B, 1)``.
    """

    scale_mixture: torch.Tensor

    @classmethod
    @override
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        return {"ard_weights": (num_input_dims,), "signal_variance": (1,), "scale_mixture": (1,)}

    @override
    def correlation(self, squared_distance: torch.Tensor) -> torch.Tensor:
        """Return ``(1 + r² / (2 a))^(-a)`` for each scaled squared distance ``r²``."""
        scale_mixture = self.scale_mixture.unsqueeze(-1)
        return torch.exp(-scale_mixture * torch.log1p(squared_distance / (2.0 * scale_mixture)))
