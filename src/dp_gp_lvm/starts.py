r"""First values of a DP-GP-LVM that come from the data.

A new model has random group assignments, and all DP components have the same hyperparameters. The optimiser then
finds the latent space and the groups together. :func:`cluster_start` finds the first groups in a different way. It
first trains the latent space with separate hyperparameters for each observed dimension, so no group has an effect on
the latent space. It then puts the observed dimensions with similar ARD weights into one group.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from dp_gp_lvm._base import check_positive_int
from dp_gp_lvm._numerics import positive
from dp_gp_lvm.distributions import log_normal_log_pdf
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.optim import minimise
from dp_gp_lvm.refinement import (
    SPLIT_ARD_OFFSET,
    _ard_weights,
    _atoms,
    _DimensionBounds,
    _inverse_positive,
    ward_clusters,
)

#: The default number of steps of :func:`cluster_start`.
START_ITERATIONS = 500

#: The default maximum number of groups that :func:`cluster_start` makes.
START_GROUPS = 4

#: :func:`cluster_start` adds this value to the logit of the group of each assignment.
START_LOGIT = 4.0

#: :func:`cluster_start` multiplies the random first logits by this value before it adds :data:`START_LOGIT`.
START_LOGIT_SCALE = 0.1


def cluster_start(
    model: DPGPLVM,
    iterations: int = START_ITERATIONS,
    learning_rate: float = 0.05,
    *,
    max_groups: int = START_GROUPS,
    callback: Callable[[int, float], None] | None = None,
) -> DPGPLVM:
    r"""Train the latent space without groups, then set the first groups of a new model from clusters.

    The function has two parts:

    1. It minimises :math:`KL(q(X) \| p(X)) - \sum_d [F_d(\theta_d) + \log p(\theta_d)]`, where each observed
       dimension ``d`` has its own hyperparameters :math:`\theta_d`. This is the objective of a DP-GP-LVM in which each
       observed dimension is a group. The steps change q(X), the inducing inputs, and the :math:`\theta_d`. They do not
       change the Dirichlet process or the DP atoms.
    2. It divides the observed dimensions into clusters by the logarithm of their ARD weights (Ward's method). Each
       cluster becomes one group: its DP atom gets the mean of the hyperparameters of the cluster, and the assignment
       probabilities of its observed dimensions get most of their mass there. The largest cluster is the first DP
       component, as the stick-breaking prior expects.

    Train the model after this function, for example with :func:`~dp_gp_lvm.fit`. The training can join groups, so
    ``max_groups`` can be more than the number of groups in the data.

    The cost of one step is the cost of one step of :func:`~dp_gp_lvm.fit`.

    Parameters
    ----------
    model : DPGPLVM
        A new model. The function changes it. With ``mask_size`` more than 1, each block of observed dimensions has
        one set of hyperparameters in the first part.
    iterations : int, default 500
        The number of optimiser steps of the first part: Adam steps and then L-BFGS steps, as in
        :func:`~dp_gp_lvm.fit`.
    learning_rate : float, default 0.05
        The Adam learning rate.
    max_groups : int, default 4
        The maximum number of groups. The function makes this number of groups, or fewer if the model has fewer DP
        components or fewer assignments.
    callback : callable, optional
        A function that the loop calls after each step with the step index and the objective of the first part.

    Returns
    -------
    DPGPLVM
        The same model, so that a ``build`` function for :func:`~dp_gp_lvm.fit_restarts` can return the result.

    Raises
    ------
    TypeError
        If the model is not a :class:`~dp_gp_lvm.DPGPLVM`.
    ValueError
        If ``iterations`` or ``max_groups`` is not a positive integer.

    Examples
    --------
    >>> from dp_gp_lvm import DPGPLVM, cluster_start, fit
    >>> model = cluster_start(DPGPLVM(y, 10, 25, 8, seed=0))
    >>> history = fit(model, 1000)
    """
    if not isinstance(model, DPGPLVM):
        msg = f"cluster_start needs a DPGPLVM. The model is a {type(model).__name__}."
        raise TypeError(msg)
    check_positive_int("iterations", iterations)
    check_positive_int("max_groups", max_groups)
    dp = model.dp
    atoms = _atoms(model)
    with torch.no_grad():
        phi = torch.softmax(dp.phi_logits, dim=-1)
        raw = [_inverse_positive(phi @ positive(value)).clone() for value in atoms]
    for value in raw:
        value.requires_grad_(True)
    bounds = _DimensionBounds(model, held=False)
    held = {id(parameter) for parameter in [*atoms, *dp.parameters()]}
    others = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in held]
    minimise(
        lambda: _separate_objective(model, bounds, raw), [*raw, *others], iterations, learning_rate, callback=callback
    )

    with torch.no_grad():
        features = torch.log(_ard_weights(model, [positive(value) for value in raw]) + SPLIT_ARD_OFFSET).cpu().numpy()
        clusters = ward_clusters(features, min(max_groups, dp.truncation_level))
        by_size = np.argsort(-np.bincount(clusters), kind="stable")
        groups = torch.as_tensor(np.argsort(by_size)[clusters], device=dp.phi_logits.device)
        for atom, value in zip(atoms, raw, strict=True):
            for group in range(len(by_size)):
                atom[group] = value[groups == group].mean(dim=0)
        dp.phi_logits.mul_(START_LOGIT_SCALE)
        dp.phi_logits[torch.arange(len(groups), device=groups.device), groups] += START_LOGIT
    return model


def _separate_objective(model: DPGPLVM, bounds: _DimensionBounds, raw: list[torch.Tensor]) -> torch.Tensor:
    """Return the objective of the first part of :func:`cluster_start`.

    Parameters
    ----------
    model : DPGPLVM
        The model.
    bounds : _DimensionBounds
        The lower bounds of the observed dimensions, with q(X) and the inducing inputs of the model at each call.
    raw : list of torch.Tensor
        The raw hyperparameters of each assignment: ARD weights ``(B, Q)``, signal variances ``(B, 1)``, and noise
        precisions ``(B, 1)``. With a mean function, the raw weight variances follow. ``B`` is ``D`` divided by the
        mask size.

    Returns
    -------
    torch.Tensor
        The objective as a scalar. It is the objective of a DP-GP-LVM with ``B`` DP components and one assignment in
        each component, without the terms of the Dirichlet process.
    """
    values = [positive(value) for value in raw]
    prior = torch.stack([log_normal_log_pdf(value).sum() for value in values]).sum()
    per_dimension = [value.repeat_interleave(model.dp.mask_size, dim=0) for value in values]
    dims = torch.arange(bounds.y.shape[1], device=bounds.y.device)
    return model.kl_divergence() - bounds.pairs(per_dimension, dims).sum() - prior
