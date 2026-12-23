"""The base classes of the kernels, and the helpers that more than one kernel uses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Self, override

import torch

from dp_gp_lvm._numerics import JITTER, batch_eye, transpose
from dp_gp_lvm.distributions import log_normal_log_pdf


class Kernel(ABC):
    """The base class for a batch of ``B`` kernels with ARD weights.

    A kernel holds tensors, not parameters. The models make a new kernel for each objective evaluation.
    Each hyperparameter is positive and has the shape ``(B, K)``.
    """

    if TYPE_CHECKING:
        # Each kernel class gives the ARD weights as a dataclass field or as a property. A property here at run time
        # would become the default value of the dataclass field.
        @property
        def ard_weights(self) -> torch.Tensor:
            """The ARD weights, with the shape ``(B, Q)``. A large weight means that the kernel uses that dimension."""
            ...

    @property
    @abstractmethod
    def hyperparameters(self) -> dict[str, torch.Tensor]:
        """The value of each hyperparameter, with the shape ``(B, K)``."""

    @abstractmethod
    def select(self, index: slice | torch.Tensor) -> Self:
        """Return the kernels of some batch entries."""

    @property
    def batch_size(self) -> int:
        """The number of kernels in the batch (``B``)."""
        return self.ard_weights.shape[0]

    @property
    def prior_log_likelihood(self) -> torch.Tensor:
        """The sum of the standard log-normal log densities of all hyperparameters."""
        return torch.stack([log_normal_log_pdf(value).sum() for value in self.hyperparameters.values()]).sum()

    @abstractmethod
    def covariance_matrix(
        self, input_0: torch.Tensor, input_1: torch.Tensor | None = None, *, include_jitter: bool = False
    ) -> torch.Tensor:
        """Return the covariance matrix between two sets of inputs.

        Parameters
        ----------
        input_0 : torch.Tensor
            The first inputs, with the shape ``(N0, Q)``.
        input_1 : torch.Tensor, optional
            The second inputs, with the shape ``(N1, Q)``. If you do not give them, the kernel uses ``input_0``.
        include_jitter : bool, default False
            If true, add a small jitter to the diagonal. This applies only when ``input_1`` is not given.

        Returns
        -------
        torch.Tensor
            The covariance matrices, with the shape ``(B, N0, N1)``.
        """

    @abstractmethod
    def covariance_diag(self, input_0: torch.Tensor, *, include_jitter: bool = False) -> torch.Tensor:
        """Return the diagonal of the covariance matrix of one set of inputs.

        Parameters
        ----------
        input_0 : torch.Tensor
            The inputs, with the shape ``(N, Q)``.
        include_jitter : bool, default False
            If true, add a small jitter.

        Returns
        -------
        torch.Tensor
            The diagonals, with the shape ``(B, N)``.
        """


class ElementaryKernel(Kernel):
    """The base class for a kernel that is not a combination of other kernels.

    Make each subclass a frozen dataclass. Its fields are the hyperparameters, each with the shape ``(B, K)``.
    The class is then a kernel family: a model reads :meth:`hyperparameter_shapes` to make the parameters, and calls
    :meth:`build` with their values.
    """

    @classmethod
    @abstractmethod
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shape of each hyperparameter of one kernel of the batch, for ``Q`` input dimensions.

        The shapes do not have the batch dimension, for example ``{"ard_weights": (Q,)}``.
        """

    @classmethod
    def build(cls, values: Mapping[str, torch.Tensor]) -> Self:
        """Return a kernel batch from the value of each hyperparameter of :meth:`hyperparameter_shapes`.

        Each value has the shape ``(B, K)``.
        """
        return cls(**values)

    @property
    @override
    def hyperparameters(self) -> dict[str, torch.Tensor]:
        """The value of each hyperparameter, with the shape ``(B, K)``."""
        return {name: getattr(self, name) for name in self.hyperparameter_shapes(1)}

    @override
    def select(self, index: slice | torch.Tensor) -> Self:
        return self.build({name: value[index] for name, value in self.hyperparameters.items()})


def _add_jitter(k: torch.Tensor) -> torch.Tensor:
    """Add the jitter to the diagonal of each matrix in a batch with the shape ``(B, N, N)``."""
    return k + JITTER * batch_eye(k.shape[1], k.shape[0], k)


def _centred(input_0: torch.Tensor, input_1: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Subtract the mean of ``input_0`` from ``input_0`` and ``input_1``, for a stationary kernel.

    A stationary kernel uses only the differences between the inputs, so a common offset does not change it. But the
    expanded form ``|x|² + |z|² - 2 x·z`` of a squared distance subtracts large numbers if the inputs are far from
    zero, for example Unix times. Its rounding error can then be larger than the distance. The mean is a constant for
    the gradient, because the derivative of the kernel with respect to a common offset is zero.
    """
    centre = input_0.detach().mean(dim=0)
    return input_0 - centre, None if input_1 is None else input_1 - centre


def _scaled_squared_distance(
    ard_weights: torch.Tensor, input_0: torch.Tensor, input_1: torch.Tensor | None
) -> torch.Tensor:
    """Return ``Σ_q γ_q (x_q - z_q)²`` for each pair of inputs, with the shape ``(B, N0, N1)``.

    If ``input_1`` is not given, the function uses ``input_0`` and computes each distance from the differences of the
    inputs. The result is then symmetric, and the distance between equal points is zero. The expanded form
    ``|x|² + |z|² - 2 x·z`` is faster, but its rounding error is large in the square root of a small distance. That
    error can make the Cholesky factorisation of a covariance matrix fail. With ``input_1``, the function uses the
    expanded form. For both cases, it first subtracts a common centre from the inputs.
    """
    gamma = ard_weights.unsqueeze(1)
    input_0, input_1 = _centred(input_0, input_1)
    if input_1 is None:
        scaled = torch.sqrt(gamma) * input_0
        return torch.cdist(scaled, scaled, compute_mode="donot_use_mm_for_euclid_dist") ** 2
    x_gamma = gamma * input_0
    xx = (x_gamma * input_0).sum(dim=-1, keepdim=True)
    zz = ((gamma * input_1) * input_1).sum(dim=-1, keepdim=True)
    return (xx + transpose(zz) - 2.0 * (x_gamma @ input_1.T)).clamp_min(0.0)


def _safe_sqrt(value: torch.Tensor) -> torch.Tensor:
    """Return the square root. At zero, the gradient is zero, not infinite."""
    positive = value > 0.0
    return torch.where(positive, torch.sqrt(torch.where(positive, value, torch.ones_like(value))), 0.0)
