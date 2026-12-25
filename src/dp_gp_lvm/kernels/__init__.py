r"""Kernels with ARD weights. The exponentiated quadratic (RBF) kernel also has psi statistics.

Each kernel is batched. Each of the ``B`` batch entries has its own hyperparameters. For example, the RBF kernel is:

.. math::

    k_b(x_i, x_j) = \sigma_b^2 \exp\Big(-\tfrac{1}{2} \sum_q \gamma_{b,q} (x_{i,q} - x_{j,q})^2\Big)

The ARD weights :math:`\gamma` scale the input dimensions. A weight of zero removes the dimension from the kernel. A
small weight of the RBF kernel has two possible meanings. The dimension has almost no effect, or it has a linear effect,
because the signal variance is large. The prior variance of the slope is :math:`\sigma_b^2 \gamma_{b,q}`.

The psi statistics are the expectations of the kernel under a factorised Gaussian q(X).
Section C of the supplemental material of the ICML 2019 paper gives the formulas.
"""

from dp_gp_lvm.kernels._base import ElementaryKernel, Kernel
from dp_gp_lvm.kernels._combination import CombinationKernel, KernelCombination, KernelFamily, ProductKernel, SumKernel
from dp_gp_lvm.kernels._linear import ARDLinearKernel
from dp_gp_lvm.kernels._periodic import ARDPeriodicKernel
from dp_gp_lvm.kernels._rbf import ARDRBFKernel
from dp_gp_lvm.kernels._stationary import (
    ARDMatern12Kernel,
    ARDMatern32Kernel,
    ARDMatern52Kernel,
    ARDRationalQuadraticKernel,
    StationaryKernel,
)

__all__ = [
    "ARDLinearKernel",
    "ARDMatern12Kernel",
    "ARDMatern32Kernel",
    "ARDMatern52Kernel",
    "ARDPeriodicKernel",
    "ARDRBFKernel",
    "ARDRationalQuadraticKernel",
    "CombinationKernel",
    "ElementaryKernel",
    "Kernel",
    "KernelCombination",
    "KernelFamily",
    "ProductKernel",
    "StationaryKernel",
    "SumKernel",
]
