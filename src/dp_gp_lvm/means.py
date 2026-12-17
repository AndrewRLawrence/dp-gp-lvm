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
from typing import Self

import torch
from torch import nn

from dp_gp_lvm._numerics import as_tensor, inverse_softplus, positive
from dp_gp_lvm.distributions import log_normal_log_pdf
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel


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

    @property
    def prior_log_likelihood(self) -> torch.Tensor:
        """The sum of the standard log-normal log densities of all hyperparameters."""
        return log_normal_log_pdf(self.weight_variances).sum()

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
    def expected_basis_product(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the expected products ``Σ_n E[h(x_n) h(x_n)ᵀ]`` of the basis functions, summed over the data.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The expectations, with the shape ``(K, K)``.
        """

    @abstractmethod
    def expected_kernel_product(
        self,
        kernel: ARDRBFKernel,
        inducing_input: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return the expected products ``Σ_n E[k(X_u, x_n) h(x_n)ᵀ]`` with the kernel, summed over the data.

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
            The expectations, with the shape ``(B, M, K)``.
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
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shape ``(1,)`` of the offset variance.

        Parameters
        ----------
        num_input_dims : int
            The number of input dimensions ``Q``. The mean function does not depend on them.

        Returns
        -------
        dict of str to tuple of int
            The shape of each hyperparameter without the batch dimension.
        """
        del num_input_dims
        return {"offset_variance": (1,)}

    @property
    def ard_weights(self) -> torch.Tensor:
        """Zeros with the shape ``(B, 1)``: the function does not depend on the input."""
        return torch.zeros_like(self.offset_variance)

    def basis(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ones: the basis function is ``h(x) = 1``.

        Parameters
        ----------
        inputs : torch.Tensor
            The inputs, with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            Ones, with the shape ``(N, 1)``.
        """
        return torch.ones_like(inputs[:, :1])

    def expected_basis(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the expected basis functions ``E[h(x_n)]`` of each latent point.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``. The function does not use them.

        Returns
        -------
        torch.Tensor
            Ones, with the shape ``(N, 1)``.
        """
        del latent_variance
        return self.basis(latent_mean)

    def expected_basis_product(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the number of latent points: the sum of ``E[h(x_n) h(x_n)ᵀ]`` over the data.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``. The function does not use them.

        Returns
        -------
        torch.Tensor
            The number ``N``, with the shape ``(1, 1)``.
        """
        basis = self.expected_basis(latent_mean, latent_variance)
        return basis.T @ basis

    def expected_kernel_product(
        self,
        kernel: ARDRBFKernel,
        inducing_input: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``Σ_n E[k(X_u, x_n)]``: the sum of the Psi-1 statistic over the data.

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
            The expectations, with the shape ``(B, M, 1)``.
        """
        return kernel.psi_1(inducing_input, latent_mean, latent_variance).sum(dim=1).unsqueeze(-1)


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
    def hyperparameter_shapes(cls, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shapes of the offset variance ``(1,)`` and of the slope variances ``(Q,)``.

        Parameters
        ----------
        num_input_dims : int
            The number of input dimensions ``Q``.

        Returns
        -------
        dict of str to tuple of int
            The shape of each hyperparameter without the batch dimension.
        """
        return {"offset_variance": (1,), "slope_variance": (num_input_dims,)}

    @property
    def ard_weights(self) -> torch.Tensor:
        """The slope variances, with the shape ``(B, Q)``."""
        return self.slope_variance

    def basis(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the basis functions ``h(x) = (1, x)``.

        Parameters
        ----------
        inputs : torch.Tensor
            The inputs, with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            A column of ones and the inputs, with the shape ``(N, 1 + Q)``.
        """
        return torch.cat([torch.ones_like(inputs[:, :1]), inputs], dim=-1)

    def expected_basis(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return the expected basis functions ``E[h(x_n)] = (1, μ_n)`` of each latent point.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``. The function does not use them.

        Returns
        -------
        torch.Tensor
            The expectations, with the shape ``(N, 1 + Q)``.
        """
        del latent_variance
        return self.basis(latent_mean)

    def expected_basis_product(self, latent_mean: torch.Tensor, latent_variance: torch.Tensor) -> torch.Tensor:
        """Return ``Σ_n E[h(x_n) h(x_n)ᵀ]``, with ``E[x_n x_nᵀ] = μ_n μ_nᵀ + diag(s_n)``.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The means of q(X), with the shape ``(N, Q)``.
        latent_variance : torch.Tensor
            The diagonal variances of q(X), with the shape ``(N, Q)``.

        Returns
        -------
        torch.Tensor
            The expectations, with the shape ``(1 + Q, 1 + Q)``.
        """
        basis = self.expected_basis(latent_mean, latent_variance)
        variance = latent_variance.sum(dim=0)
        return basis.T @ basis + torch.diag(torch.cat([torch.zeros_like(variance[:1]), variance]))

    def expected_kernel_product(
        self,
        kernel: ARDRBFKernel,
        inducing_input: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``Σ_n E[k(X_u, x_n) h(x_n)ᵀ]``.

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
            The expectations, with the shape ``(B, M, 1 + Q)``.
        """
        offset = kernel.psi_1(inducing_input, latent_mean, latent_variance).sum(dim=1).unsqueeze(-1)
        return torch.cat([offset, kernel.psi_1_times_input(inducing_input, latent_mean, latent_variance)], dim=-1)


def total_ard_weights(kernel: Kernel, mean_function: MeanFunction | None) -> torch.Tensor:
    """Return the ARD weights of a kernel plus the weights of a mean function.

    A weight is zero only if the function does not depend on that input dimension. This is the rule of
    :class:`~dp_gp_lvm.SumKernel`, because a mean function adds its covariance to the kernel.

    Parameters
    ----------
    kernel : Kernel
        The kernel batch.
    mean_function : MeanFunction or None
        The mean function batch, or ``None`` for a zero mean.

    Returns
    -------
    torch.Tensor
        The ARD weights, with the shape ``(B, Q)``.
    """
    return kernel.ard_weights if mean_function is None else kernel.ard_weights + mean_function.ard_weights


def check_mean_function[T: MeanFunction](mean_function: T | None) -> T:
    """Return a mean function, or raise an error for a zero mean.

    Parameters
    ----------
    mean_function : MeanFunction or None
        The mean function of a model.

    Returns
    -------
    MeanFunction
        The same mean function.

    Raises
    ------
    ValueError
        If the model has a zero mean.
    """
    if mean_function is None:
        msg = "The model has a zero mean. To get the weights, give it a mean function, for example LinearMean."
        raise ValueError(msg)
    return mean_function


def count_weights(family: type[MeanFunction] | None, num_input_dims: int) -> int:
    """Return the number of weights ``K`` of a mean function family.

    Parameters
    ----------
    family : type of MeanFunction or None
        The mean function family, or ``None`` for a zero mean.
    num_input_dims : int
        The number of input dimensions ``Q``.

    Returns
    -------
    int
        The number of weights. It is zero for a zero mean.
    """
    if family is None:
        return 0
    return sum(math.prod(shape) for shape in family.hyperparameter_shapes(num_input_dims).values())


def raw_mean_parameters(
    family: type[MeanFunction] | None,
    num_input_dims: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> nn.ParameterDict | None:
    """Return the raw weight variances of the mean function of the mapping from the latent space to the data.

    Each variance starts at ``1 / Q``. With the N(0, 1) prior on the latent space, the sum of the slopes then has a
    first variance of 1, as the kernel has.

    Parameters
    ----------
    family : type of MeanFunction or None
        The mean function family, or ``None`` for a zero mean.
    num_input_dims : int
        The number of latent dimensions ``Q``.
    batch : int
        The size of the batch dimension.
    dtype : torch.dtype
        The floating point type of the parameters.
    device : torch.device or str, optional
        The device of the parameters.

    Returns
    -------
    torch.nn.ParameterDict or None
        One raw parameter with the shape ``(batch, K)`` for each hyperparameter, or ``None`` for a zero mean.
    """
    if family is None:
        return None
    parameters = nn.ParameterDict()
    for name, shape in family.hyperparameter_shapes(num_input_dims).items():
        raw = inverse_softplus(1.0 / num_input_dims, (batch, *shape))
        parameters[name] = nn.Parameter(as_tensor(raw, dtype=dtype, device=device))
    return parameters


def positive_mean_parameters(raw: nn.ParameterDict | None) -> dict[str, torch.Tensor]:
    """Return the weight variances from the raw parameters of a mean function.

    Parameters
    ----------
    raw : torch.nn.ParameterDict or None
        The raw parameters, or ``None`` for a zero mean.

    Returns
    -------
    dict of str to torch.Tensor
        The positive value of each hyperparameter. It is empty for a zero mean.
    """
    return {} if raw is None else {name: positive(value) for name, value in raw.items()}


def weight_moments(
    mean_function: MeanFunction, whitened_mean: torch.Tensor, whitened_variance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the posterior means and variances of the weights from the whitened inducing variables.

    The scaled basis functions are the last ``K`` inducing variables of a model with a mean function. Their prior is a
    standard normal distribution.

    Parameters
    ----------
    mean_function : MeanFunction
        The batch of mean functions. The batch size is ``D``, or 1 if all observed dimensions share it.
    whitened_mean : torch.Tensor
        The means of the whitened inducing variables, with the shape ``(D, M + K)``.
    whitened_variance : torch.Tensor
        The variances of the whitened inducing variables, with the shape ``(D, M + K)`` or ``(1, M + K)``.

    Returns
    -------
    tuple of torch.Tensor
        The means and the variances of the weights, each with the shape ``(D, K)``.
    """
    prior, size = mean_function.weight_variances, mean_function.num_weights
    mean = torch.sqrt(prior) * whitened_mean[:, -size:]
    return mean, (prior * whitened_variance[:, -size:]).expand_as(mean)
