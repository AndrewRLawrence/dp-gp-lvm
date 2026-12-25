"""The latent dimensions that a trained model uses."""

from __future__ import annotations

import numpy as np
import torch

from dp_gp_lvm._numerics import as_numpy
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.gplvm import MRD, BayesianGPLVM
from dp_gp_lvm.svi import SVIDPGPLVM, SVIMRD, SVIBayesianGPLVM
from dp_gp_lvm.svi._base import SVIModel


def used_latent_dims(
    model: BayesianGPLVM | MRD | DPGPLVM | SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM, threshold: float = 0.01
) -> np.ndarray:
    r"""Return the latent dimensions that a trained model uses. The length of the result is their number.

    The relevance of the latent dimension ``q`` is its largest effect on the predictions of one observed dimension, as a
    part of the variance of that observed dimension:

    .. math:: r_q = \max_d \frac{\frac{1}{N} \sum_n (f_{nd} - f^{(q)}_{nd})^2}
        {\mathrm{Var}_n(f_{nd}) + \frac{1}{N} \sum_n v_{nd}}

    :math:`f_{nd}` and :math:`v_{nd}` are the predictive mean and variance of the observed dimension ``d`` at the latent
    mean of the training point ``n``. For :math:`f^{(q)}_{nd}`, the latent dimension ``q`` has the same value at each
    point: the mean of its values. The model uses the dimension if its relevance is more than ``threshold``.

    The ARD weights are not sufficient for this decision. If the ARD weight of an RBF kernel is small, the latent
    dimension has no effect, or it has a linear effect because the signal variance is large.

    The result describes the model, not the data. A model in a local optimum can use too few or too many dimensions. If
    the data are only noise, a model with a linear kernel can still use some dimensions a little. In our tests, their
    relevance was not more than 0.15. Before training, the result has no meaning, because it depends only on the initial
    values.

    Parameters
    ----------
    model : BayesianGPLVM, MRD, DPGPLVM, SVIBayesianGPLVM, SVIMRD, or SVIDPGPLVM
        A trained model.
    threshold : float, default 0.01
        The relevance of a used dimension is more than this value. The value must be zero or more, and less than one. A
        lower value also counts dimensions with a smaller effect.

    Returns
    -------
    numpy.ndarray
        The indices of the used latent dimensions, with the shape ``(K,)``. The most relevant dimension is first. For
        MRD, a dimension is in the result if one or more views use it.
    """
    if not 0.0 <= threshold < 1.0:
        msg = f"The threshold must be zero or more, and less than one. The value is {threshold}."
        raise ValueError(msg)

    def predict(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive means and variances at latent points without uncertainty."""
        if isinstance(model, SVIModel):
            return model.predict_observations(points, torch.zeros_like(points), num_samples=1)
        return model.predict_observations(points, torch.zeros_like(points))

    with torch.no_grad():
        points = model.latent_mean
        mean, variance = predict(points)
        total_variance = mean.var(dim=0, correction=0) + variance.mean(dim=0)
        effects = []
        for q in range(points.shape[1]):
            constant = points.clone()
            constant[:, q] = points[:, q].mean()
            change = mean - predict(constant)[0]
            effects.append(((change**2).mean(dim=0) / total_variance).max())
    relevance = as_numpy(torch.stack(effects))
    order = np.argsort(-relevance, kind="stable")
    return order[relevance[order] > threshold]
