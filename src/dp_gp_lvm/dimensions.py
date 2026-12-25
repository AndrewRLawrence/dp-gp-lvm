"""The latent dimensions that a trained model uses."""

from __future__ import annotations

import numpy as np
import torch

from dp_gp_lvm._numerics import as_numpy
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.gplvm import MRD, BayesianGPLVM
from dp_gp_lvm.svi import SVIDPGPLVM, SVIMRD, SVIBayesianGPLVM

#: The default of the ``threshold`` of :func:`used_latent_dims`.
USED_THRESHOLD = 0.001

#: The data must determine more than this part of the variance of a latent dimension that a model uses.
MIN_DETERMINED = 0.5


def used_latent_dims(
    model: BayesianGPLVM | MRD | DPGPLVM | SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM, threshold: float = USED_THRESHOLD
) -> np.ndarray:
    r"""Return the latent dimensions that a trained model uses. The length of the result is their number.

    The relevance of the latent dimension ``q`` is its largest ARD weight times the variance of its means:

    .. math:: r_q = \max_b \gamma_{bq} \, \mathrm{Var}_n(\mu_{nq})

    The model uses the dimension if these two conditions are true:

    1. :math:`r_q` is more than ``threshold`` times the largest relevance.
    2. The data determine more than half of the variance of the dimension. This part is
       :math:`\mathrm{Var}_n(\mu_{nq}) / (\mathrm{Var}_n(\mu_{nq}) + \frac{1}{N} \sum_n s_{nq})`.

    The first condition is necessary for a :class:`~dp_gp_lvm.GPPrior`. The means of an unused dimension can then be a
    smooth curve. The second condition is necessary if the data have no structure. No dimension is then relevant, so a
    comparison with the largest relevance is not sufficient.

    The result describes the model, not the data. A model in a local optimum can use too few or too many dimensions.
    Before training, the result has no meaning, because it depends only on the initial values.

    With an :class:`~dp_gp_lvm.ARDPeriodicKernel`, a model can use many dimensions a little. The data then determine
    only a small part of their variance, and the result does not have these dimensions.

    Parameters
    ----------
    model : BayesianGPLVM, MRD, DPGPLVM, SVIBayesianGPLVM, SVIMRD, or SVIDPGPLVM
        A trained model.
    threshold : float
        The smallest relevance of a used dimension, as a part of the largest relevance. It must be zero or more, and
        less than one. A lower value also counts dimensions with a smaller effect.

    Returns
    -------
    numpy.ndarray
        The indices of the used latent dimensions, with the shape ``(K,)``. The most relevant dimension is first. For
        MRD, a dimension is in the result if one or more views use it.
    """
    if not 0.0 <= threshold < 1.0:
        msg = f"The threshold must be zero or more, and less than one. The value is {threshold}."
        raise ValueError(msg)
    with torch.no_grad():
        weights = model.ard_weights
        if isinstance(weights, list):
            weights = torch.cat(weights)
        elif isinstance(model, DPGPLVM) and model.expectation == "mixture":
            weights = model.assignments @ weights  # Ignore the DP components that have no observed dimensions.
        posterior = model._posterior()
        variance = posterior.mean.var(dim=0, correction=0)
        relevance = as_numpy(weights.max(dim=0).values * variance)
        determined = as_numpy(variance / (variance + posterior.variance.mean(dim=0)))
    order = np.argsort(-relevance, kind="stable")
    used = (relevance > threshold * relevance.max()) & (determined > MIN_DETERMINED)
    return order[used[order]]
