r"""Mean functions for the Gaussian processes of the models.

A mean function is a weighted sum of ``K`` basis functions. Each function of the GP has its own weights, with a
Gaussian prior. The models integrate the weights out:

.. math::

    f(x) = g(x) + h(x)^\top w, \qquad g \sim GP(0, k), \qquad w \sim N(0, \operatorname{diag}(v))

This is the stochastic mean function of Rasmussen and Williams (2006), section 2.7. The result is a GP with a zero mean
and the kernel :math:`k(x, x') + h(x)^\top \operatorname{diag}(v) h(x')` (their eq. 2.40). A model learns only the
variances ``v`` of the weights. A variance of zero removes a basis function.

Each mean function is batched, as the kernels are. Each of the ``B`` batch entries has its own variances.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, override

import torch
from torch import nn
from torch.nn import functional

from dp_gp_lvm._numerics import raw_parameters, transpose
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel

__all__ = ["ConstantMean", "LinearMean", "MeanFunction", "PsiMeanFunction"]


class MeanFunction(ABC):
    """The base class for a batch of ``B`` mean functions with Gaussian weights.

    Make each subclass a frozen dataclass. Its fields are the prior variances of the weights, each with the shape
    ``(B, K)``. The class is then a mean function family: a model reads :meth:`hyperparameter_shapes` to make the
    parameters, and calls :meth:`build` with their values.

    A subclass gives :meth:`hyperparameter_shapes`, :meth:`basis`, and :attr:`ard_weights`. This is sufficient for
    :class:`~dp_gp_lvm.GPPrior` and for the SVI models. The models with the collapsed lower bound need a
    :class:`PsiMeanFunction`.

    An SVI model with a mean function does not learn its bias. Thus, include a constant basis function, unless the
    function has no offset.
    """

    @classmethod
    @abstractmethod
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shape of the weight variances of each group of basis functions, for one batch entry.

        Parameters
        ----------
        num_input_dims : int
            The number of input dimensions ``Q``.

        Returns
        -------
        dict of str to tuple of int
            The shape of each hyperparameter without the batch dimension. The order is the order of the basis
            functions in :meth:`basis`.
        """

    @classmethod
    def build(cls, values: Mapping[str, torch.Tensor]) -> Self:
        """Return a batch of mean functions from the hyperparameter values.

        Parameters
        ----------
        values : mapping of str to torch.Tensor
            The value of each hyperparameter of :meth:`hyperparameter_shapes`, with the shape ``(B, K)``.

        Returns
        -------
        MeanFunction
            The batch of mean functions.
        """
        return cls(**values)

    @property
    def hyperparameters(self) -> dict[str, torch.Tensor]:
        """The value of each hyperparameter, with the shape ``(B, K)``."""
        return {name: getattr(self, name) for name in self.hyperparameter_shapes(1)}

    @property
    def weight_variances(self) -> torch.Tensor:
        """The prior variances ``v`` of all weights, with the shape ``(B, K)``."""
        return torch.cat(list(self.hyperparameters.values()), dim=-1)

    @property
    def batch_size(self) -> int:
        """The number of mean functions in the batch (``B``)."""
        return self.weight_variances.shape[0]

    @property
    def num_weights(self) -> int:
        """The number of basis functions ``K``."""
        return self.weight_variances.shape[-1]

    @property
    @abstractmethod
    def ard_weights(self) -> torch.Tensor:
        """The weight of each input dimension in the mean function, with the shape ``(B, Q)`` or ``(B, 1)``.

        The weight is zero only if the mean function does not depend on that input dimension. The models add these
        weights to the ARD weights of the kernel.
        """

    def select(self, index: slice | torch.Tensor) -> Self:
        """Return the mean functions of some batch entries.

        Parameters
        ----------
        index : slice or torch.Tensor
            The batch entries to keep.

        Returns
        -------
        MeanFunction
            A batch of mean functions with the selected entries.
        """
        return self.build({name: value[index] for name, value in self.hyperparameters.items()})

    @abstractmethod
    def basis(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the values ``h(x)`` of the basis functions.

        Parameters
        ----------
        inputs : torch.Tensor
            The inputs, with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The values, with the shape ``(N, K)``. They do not depend on the batch entry.
        """

    def scaled_basis(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the basis functions, each multiplied by the prior standard deviation of its weight.

        With these basis functions, the prior of each weight is a standard normal distribution.

        Parameters
        ----------
        inputs : torch.Tensor
            The inputs, with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The scaled values, with the shape ``(B, K, N)``.
        """
        return torch.sqrt(self.weight_variances).unsqueeze(-1) * self.basis(inputs).T

    def covariance_matrix(self, input_0: torch.Tensor, input_1: torch.Tensor | None = None) -> torch.Tensor:
        """Return the covariance ``h(x)ᵀ diag(v) h(x')`` that the mean function adds to the kernel.

        Parameters
        ----------
        input_0 : torch.Tensor
            The first inputs, with the shape ``(N0, Q)``.
        input_1 : torch.Tensor, optional
            The second inputs, with the shape ``(N1, Q)``. If you do not give them, the function uses ``input_0``.

        Returns
        -------
        torch.Tensor
            The covariance matrices, with the shape ``(B, N0, N1)``.
        """
        basis_0 = self.basis(input_0)
        basis_1 = basis_0 if input_1 is None else self.basis(input_1)
        return (self.weight_variances.unsqueeze(1) * basis_0) @ basis_1.T

    def covariance_diag(self, input_0: torch.Tensor) -> torch.Tensor:
        """Return the diagonal of the covariance matrix of one set of inputs.

        Parameters
        ----------
        input_0 : torch.Tensor
            The inputs, with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The diagonals, with the shape ``(B, N)``.
        """
        return self.weight_variances @ (self.basis(input_0) ** 2).T


class PsiMeanFunction(MeanFunction):
    """The base class for a mean function with psi statistics.

    The models with the collapsed lower bound need the expectations of the basis functions under a factorised
    Gaussian q(X). A subclass gives these expectations in closed form, for the RBF kernel.
    """

    @abstractmethod
    def expected_basis(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the expected basis functions ``E[h(x_n)]`` of each latent point.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The expectations, with the shape ``(N, K)``.
        """

    @abstractmethod
    def basis_covariance(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the covariances ``Σ_n Cov[h(x_n)]`` of the basis functions under q(X), summed over the data.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The covariances, with the shape ``(K, K)``.
        """

    @abstractmethod
    def kernel_covariance(
        self,
        kernel: ARDRBFKernel,
        inducing_input: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return the covariances ``Σ_n Cov[k(X_u, x_n), h(x_n)]`` with the kernel under q(X), summed over the data.

        Parameters
        ----------
        kernel : ARDRBFKernel
            The kernel batch, with the batch size ``B``.
        inducing_input : torch.Tensor
            The inducing inputs, with the shape ``(M, Q)``.
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The covariances, with the shape ``(B, M, K)``.
        """


@dataclass(frozen=True, eq=False)
class ConstantMean(PsiMeanFunction):
    """A batch of constant mean functions: ``m(x) = w_0``, with ``w_0 ~ N(0, offset_variance)``.

    Parameters
    ----------
    offset_variance : torch.Tensor
        The prior variance of the offset, with the shape ``(B, 1)``.
    """

    offset_variance: torch.Tensor

    @classmethod
    @override
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shape ``(1,)`` of the offset variance."""
        del num_input_dims
        return {"offset_variance": (1,)}

    @property
    @override
    def ard_weights(self) -> torch.Tensor:
        """Zeros with the shape ``(B, 1)``: the function does not depend on the input."""
        return torch.zeros_like(self.offset_variance)

    @override
    def basis(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ones: the basis function is ``h(x) = 1``."""
        return torch.ones_like(inputs[:, :1])

    @override
    def expected_basis(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the expected basis functions ``E[h(x_n)]`` of each latent point."""
        del latent_variance
        return self.basis(latent_mean)

    @override
    def basis_covariance(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return zero: the basis function does not depend on the latent point."""
        del latent_variance
        return latent_mean.new_zeros(1, 1)

    @override
    def kernel_covariance(
        self,
        kernel: ARDRBFKernel,
        inducing_input: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return zeros: the basis function does not depend on the latent point."""
        del latent_variance
        return latent_mean.new_zeros(kernel.batch_size, inducing_input.shape[0], 1)


@dataclass(frozen=True, eq=False)
class LinearMean(PsiMeanFunction):
    r"""A batch of linear mean functions: :math:`m(x) = w_0 + \sum_q w_q x_q`.

    The weights have the priors ``w_0 ~ N(0, offset_variance)`` and ``w_q ~ N(0, slope_variance_q)``. A slope variance
    of zero removes the input dimension from the mean function, as an ARD weight of zero does for a kernel.

    Parameters
    ----------
    offset_variance : torch.Tensor
        The prior variance of the offset, with the shape ``(B, 1)``.
    slope_variance : torch.Tensor
        The prior variance of the slope of each input dimension, with the shape ``(B, Q)``.
    """

    offset_variance: torch.Tensor
    slope_variance: torch.Tensor

    @classmethod
    @override
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shapes of the offset variance ``(1,)`` and of the slope variances ``(Q,)``."""
        return {"offset_variance": (1,), "slope_variance": (num_input_dims,)}

    @property
    @override
    def ard_weights(self) -> torch.Tensor:
        """The slope variances, with the shape ``(B, Q)``."""
        return self.slope_variance

    @override
    def basis(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the basis functions ``h(x) = (1, x)``."""
        return torch.cat([torch.ones_like(inputs[:, :1]), inputs], dim=-1)

    @override
    def expected_basis(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the expected basis functions ``E[h(x_n)] = (1, μ_n)`` of each latent point."""
        del latent_variance
        return self.basis(latent_mean)

    @override
    def basis_covariance(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return ``Σ_n Cov[(1, x_n)]``: a diagonal matrix with a zero and the sums of the variances."""
        del latent_mean
        return torch.diag(functional.pad(latent_variance.sum(dim=0), (1, 0)))

    @override
    def kernel_covariance(
        self,
        kernel: ARDRBFKernel,
        inducing_input: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``Σ_n Cov[k(X_u, x_n), (1, x_n)]``.

        The kernel times the Gaussian q(x_n) is an unnormalised Gaussian. Its integral is the Psi-1 statistic. Its
        mean is ``μ + u (z - μ) / (1 + u)`` for the inducing input ``z``, with ``u = γ s``. Thus, the covariance is the
        Psi-1 statistic times the second term.
        """
        centre = inducing_input.detach().mean(dim=0)
        psi_1 = transpose(kernel.psi_1(inducing_input, latent_mean, latent_variance))
        u = kernel.ard_weights.unsqueeze(1) * latent_variance  # (B, N, Q)
        ratio = u / (1.0 + u)
        slopes = (psi_1 @ ratio) * (inducing_input - centre) - psi_1 @ (ratio * (latent_mean - centre))
        return functional.pad(slopes, (1, 0))


def total_ard_weights(kernel: Kernel, mean_function: MeanFunction | None) -> torch.Tensor:
    """Return the ARD weights of a kernel plus those of a mean function, with the shape ``(B, Q)``.

    A weight is zero only if the function does not depend on that input dimension. This is the rule of
    :class:`~dp_gp_lvm.SumKernel`, because a mean function adds its covariance to the kernel.
    """
    return kernel.ard_weights if mean_function is None else kernel.ard_weights + mean_function.ard_weights


def check_mean_function[T: MeanFunction](mean_function: T | None) -> T:
    """Return the mean function of a model. Raise a ``ValueError`` if the model has a zero mean."""
    if mean_function is None:
        msg = "The model has a zero mean. To get the weights, give it a mean function, for example LinearMean."
        raise ValueError(msg)
    return mean_function


def count_weights(family: type[MeanFunction] | None, num_input_dims: int) -> int:
    """Return the number of weights ``K`` of a mean function family for ``Q`` input dimensions. ``None`` has zero."""
    if family is None:
        return 0
    return sum(math.prod(shape) for shape in family.hyperparameter_shapes(num_input_dims).values())


def raw_mean_parameters(
    family: type[MeanFunction] | None,
    num_input_dims: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> nn.ParameterDict:
    """Return the raw weight variances of a mean function of ``Q`` latent dimensions. The result is empty for ``None``.

    Each variance starts at ``1 / Q``. With the N(0, 1) prior on the latent space, the sum of the slopes then has a
    first variance of 1, as the kernel has.
    """
    shapes = {} if family is None else family.hyperparameter_shapes(num_input_dims)
    return raw_parameters(shapes, batch, 1.0 / num_input_dims, dtype=dtype, device=device)


def weight_moments(
    mean_function: MeanFunction, whitened_mean: torch.Tensor, whitened_variance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the posterior means and variances of the weights from the whitened inducing variables, each ``(D, K)``.

    The scaled basis functions are the last ``K`` inducing variables, and their prior is a standard normal distribution.
    ``whitened_mean`` has the shape ``(D, M + K)``, and ``whitened_variance`` has the same shape or ``(1, M + K)``. The
    batch size of the mean functions is ``D``, or one if all observed dimensions share the mean function.
    """
    prior, size = mean_function.weight_variances, mean_function.num_weights
    mean = torch.sqrt(prior) * whitened_mean[:, -size:]
    return mean, (prior * whitened_variance[:, -size:]).expand_as(mean)
