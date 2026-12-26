"""The latent dimensions that a trained model uses, and the groups of observed dimensions with similar ARD weights."""

from __future__ import annotations

import numpy as np
import torch

from dp_gp_lvm._numerics import as_numpy
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.gplvm import MRD, BayesianGPLVM
from dp_gp_lvm.svi import SVIDPGPLVM, SVIMRD, SVIBayesianGPLVM
from dp_gp_lvm.svi._base import SVIModel

type Model = BayesianGPLVM | MRD | DPGPLVM | SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM


def used_latent_dims(model: Model, threshold: float = 0.01) -> np.ndarray:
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


def dimension_groups(model: Model, max_distance: float = 0.2) -> np.ndarray:
    """Return the groups of observed dimensions with similar ARD weights in a trained model.

    Observed dimensions with similar ARD weights usually depend on the same latent dimensions. But the ARD weights only
    describe the kernel, and the functions of a group can be different. For example, all observed dimensions of a
    Bayesian GP-LVM have the same ARD weights, so they are always one group.

    The distance between two observed dimensions is one minus the cosine of the angle between the square roots of their
    ARD weights. For an RBF kernel, the square root of an ARD weight is the inverse of a length scale. Only the relative
    size of the weights is important. The function starts with one group for each observed dimension. Each step joins
    the two groups with the smallest mean distance between their members (average linkage). It stops if this distance is
    more than ``max_distance``.

    For a DP-GP-LVM, these groups can be different from the DP components with the highest probability. The function
    uses the mean of the ARD weights over the DP components, weighted by their probabilities. Thus, observed dimensions
    with the same most probable component can have different ARD weights, and observed dimensions with different
    components can have the same weights.

    The function can join two groups that share a latent dimension but also have latent dimensions of their own. With
    the default limit, this occurs if the shared weight is more than approximately two times the sum of the other
    weights of the two groups. A lower shared weight is sufficient if the groups also have small weights for the own
    latent dimensions of each other. For example, if these are 5% of the own weights and the two groups have equal own
    weights, the factor is approximately one. In these cases, a lower ``max_distance`` can separate the groups.

    The function does not use the signal variance, so a small weight with a linear effect does not separate groups (see
    :func:`used_latent_dims`). With a combination of kernels or with a mean function, the groups can also depend on the
    scale of the observed dimensions.

    Parameters
    ----------
    model : BayesianGPLVM, MRD, DPGPLVM, SVIBayesianGPLVM, SVIMRD, or SVIDPGPLVM
        A trained model.
    max_distance : float, default 0.2
        The largest mean distance between two groups that the function joins. The value must be more than zero and less
        than one. A lower value gives more groups.

    Returns
    -------
    numpy.ndarray
        The group of each observed dimension, with the shape ``(D,)``. The groups have the numbers 0, 1, and so on, in
        the order of their first observed dimensions.
    """
    if not 0.0 < max_distance < 1.0:
        msg = f"The maximum distance must be more than zero and less than one. The value is {max_distance}."
        raise ValueError(msg)
    weights = as_numpy(model._dimension_weights())
    return _clusters(np.sqrt(weights / weights.sum(axis=1, keepdims=True)), max_distance)


def _clusters(rows: np.ndarray, max_distance: float) -> np.ndarray:
    """Return the cluster ``(D,)`` of each row of ``rows`` ``(D, Q)``. Each row has the length 1.

    The mean distance between two clusters is one minus the product of the means of their rows. A chain goes from
    each cluster to its nearest neighbour. If two clusters are the nearest neighbours of each other, they join. This
    gives the same clusters as a search for the smallest distance in each step, but it needs less time.
    """
    means = rows.copy()
    sizes = np.ones(len(rows))
    labels = np.arange(len(rows))
    unfinished = np.ones(len(rows), dtype=bool)
    chain: list[int] = []
    while unfinished.any():
        chain = chain or [int(unfinished.argmax())]
        last = chain[-1]
        distances = np.where(unfinished, 1.0 - means @ means[last], np.inf)
        # A cluster is the nearest one to itself. The earlier clusters of the chain are only nearer by a rounding error.
        distances[[last, *chain[:-2]]] = np.inf
        nearest = int(distances.argmin())
        if not distances[nearest] <= max_distance:  # A union of other clusters is not nearer than its parts.
            unfinished[chain.pop()] = False
        elif nearest not in chain:
            chain.append(nearest)
        else:
            del chain[-2:]
            total = sizes[nearest] + sizes[last]
            means[nearest] = (sizes[nearest] * means[nearest] + sizes[last] * means[last]) / total
            sizes[nearest] = total
            unfinished[last] = False
            labels[labels == last] = nearest
    _, first, clusters = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[clusters]
