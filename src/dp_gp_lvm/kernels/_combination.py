"""The sum and the product of kernels, and the kernel family type."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self, override

import torch

from dp_gp_lvm._numerics import JITTER
from dp_gp_lvm.kernels._base import ElementaryKernel, Kernel, _add_jitter


class CombinationKernel(Kernel):
    """The base class for a kernel that combines other kernels, for example their sum.

    To use a combination in a model, give the kernel family that :meth:`of` returns, for example
    ``SumKernel.of(ARDRBFKernel, ARDLinearKernel)``.

    Parameters
    ----------
    kernels : sequence of Kernel
        The kernels to combine. All kernels must have the same batch size and the same number of input dimensions.
    """

    def __init__(self, kernels: Sequence[Kernel]) -> None:
        if not kernels:
            msg = "A combination needs at least one kernel."
            raise ValueError(msg)
        self.kernels = tuple(kernels)

    @classmethod
    def of(cls, *families: KernelFamily) -> KernelCombination:
        """Return the kernel family of a combination of kernel families.

        The arguments are kernel classes, or the results of other calls of this method. Give the result to a model as
        the ``kernel`` argument.
        """
        return KernelCombination(cls, families)

    @property
    def ard_weights(self) -> torch.Tensor:
        """The sum of the ARD weights of the combined kernels, with the shape ``(B, Q)``.

        The ARD weights of different kernels have different units: an inverse squared length scale (RBF, Matérn,
        rational quadratic), the variance of a slope (linear), and the weight of a sine (periodic). Thus, the sum
        only shows which latent dimensions the kernel uses. A weight of zero means that no kernel uses that
        dimension.
        """
        return torch.stack([kernel.ard_weights for kernel in self.kernels]).sum(dim=0)

    @property
    @override
    def hyperparameters(self) -> dict[str, torch.Tensor]:
        """The value of each hyperparameter. The name of each one starts with the position of its kernel."""
        return {
            f"k{position}_{name}": value
            for position, kernel in enumerate(self.kernels)
            for name, value in kernel.hyperparameters.items()
        }

    @override
    def select(self, index: slice | torch.Tensor) -> Self:
        return type(self)([kernel.select(index) for kernel in self.kernels])

    @staticmethod
    @abstractmethod
    def combine(terms: torch.Tensor) -> torch.Tensor:
        """Combine the values of the kernels, which are stacked along the first dimension."""

    @override
    def covariance_matrix(
        self, input_0: torch.Tensor, input_1: torch.Tensor | None = None, *, include_jitter: bool = False
    ) -> torch.Tensor:
        k = self.combine(torch.stack([kernel.covariance_matrix(input_0, input_1) for kernel in self.kernels]))
        return _add_jitter(k) if input_1 is None and include_jitter else k

    @override
    def covariance_diag(self, input_0: torch.Tensor, *, include_jitter: bool = False) -> torch.Tensor:
        k = self.combine(torch.stack([kernel.covariance_diag(input_0) for kernel in self.kernels]))
        return k + JITTER if include_jitter else k


class SumKernel(CombinationKernel):
    """The sum of kernels. A function of this kernel is a sum of independent functions, one for each kernel.

    Parameters
    ----------
    kernels : sequence of Kernel
        The kernels to add. All kernels must have the same batch size and the same number of input dimensions.
    """

    @staticmethod
    @override
    def combine(terms: torch.Tensor) -> torch.Tensor:
        return terms.sum(dim=0)


class ProductKernel(CombinationKernel):
    """The product of kernels.

    Parameters
    ----------
    kernels : sequence of Kernel
        The kernels to multiply. All kernels must have the same batch size and the same number of input dimensions.
    """

    @staticmethod
    @override
    def combine(terms: torch.Tensor) -> torch.Tensor:
        return terms.prod(dim=0)


@dataclass(frozen=True)
class KernelCombination:
    """The kernel family of a combination of kernel families. :meth:`CombinationKernel.of` makes it.

    Attributes
    ----------
    combination : type of CombinationKernel
        The combination, for example :class:`SumKernel`.
    families : tuple of KernelFamily
        The kernel families to combine.
    """

    combination: type[CombinationKernel]
    families: tuple[KernelFamily, ...]

    def hyperparameter_shapes(self, num_input_dims: int) -> dict[str, tuple[int, ...]]:
        """Return the shape of each hyperparameter, as :meth:`ElementaryKernel.hyperparameter_shapes`.

        The name of each hyperparameter starts with the position of its kernel, for example ``"k0_ard_weights"``.
        """
        return {
            f"k{position}_{name}": shape
            for position, family in enumerate(self.families)
            for name, shape in family.hyperparameter_shapes(num_input_dims).items()
        }

    def build(self, values: Mapping[str, torch.Tensor]) -> CombinationKernel:
        """Return a kernel batch from the hyperparameter values, as :meth:`ElementaryKernel.build`."""
        kernels = []
        for position, family in enumerate(self.families):
            prefix = f"k{position}_"
            kernels.append(
                family.build({name.removeprefix(prefix): v for name, v in values.items() if name.startswith(prefix)})
            )
        return self.combination(kernels)


#: A kernel family: a class of :class:`ElementaryKernel`, or a combination from :meth:`CombinationKernel.of`.
#: ``hyperparameter_shapes(Q)`` gives the shape of each hyperparameter. ``build(values)`` makes the kernel batch.
type KernelFamily = type[ElementaryKernel] | KernelCombination
