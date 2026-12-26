r"""Latent variable models with stochastic variational inference (SVI).

The models here have the same structure as the models with the collapsed lower bound, but a different lower bound.
The collapsed bound needs the psi statistics of the kernel and a Gaussian likelihood. The SVI bound needs neither:

.. math::

    L = \sum_{n, d} E_{q(x_n)} E_{q(f_{nd} \mid x_n)} [\log p(y_{nd} \mid f_{nd})]
        - \sum_d KL(q(u_d) \| p(u_d)) - KL(q(X) \| p(X)) + \ldots

The models estimate the expectation over ``q(x_n)`` with samples (the reparameterisation trick). The expectation over
``q(f)`` uses the likelihood: a closed form or a quadrature. The other terms are the terms of the collapsed models.
This is the bound of Lalchand, Ravuri, and Lawrence, "Generalised GPLVM with Stochastic Variational Inference"
(AISTATS 2022). Thus, the SVI models work with each kernel, each likelihood, mini-batches, and missing values.
"""

from dp_gp_lvm.svi._base import (
    DEFAULT_SAMPLES,
    EVALUATION_SAMPLES,
    MIN_FIXED_SAMPLES,
    TEST_FIT_SAMPLES,
    SingleViewSVIModel,
    SVIModel,
)
from dp_gp_lvm.svi._bgplvm import SVIBayesianGPLVM
from dp_gp_lvm.svi._bound import View
from dp_gp_lvm.svi._dp_gp_lvm import SVIDPGPLVM
from dp_gp_lvm.svi._mrd import SVIMRD

__all__ = [
    "DEFAULT_SAMPLES",
    "EVALUATION_SAMPLES",
    "MIN_FIXED_SAMPLES",
    "SVIDPGPLVM",
    "SVIMRD",
    "TEST_FIT_SAMPLES",
    "SVIBayesianGPLVM",
    "SVIModel",
    "SingleViewSVIModel",
    "View",
]
