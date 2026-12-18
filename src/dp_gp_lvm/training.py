"""The training loop: Adam and then L-BFGS on the model objective, or Adam only for a stochastic objective."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Protocol

import torch
from torch import nn

from dp_gp_lvm.optim import OptimiserName, minimise
from dp_gp_lvm.prediction import frozen


class Trainable(Protocol):
    """A model that has parameters and a scalar objective to minimise."""

    def parameters(self) -> Iterator[nn.Parameter]:
        """Return the parameters of the model."""
        ...

    def objective(self) -> torch.Tensor:
        """Return the objective as a scalar."""
        ...


def fit(
    model: Trainable,
    iterations: int,
    learning_rate: float = 0.05,
    *,
    optimiser: OptimiserName | None = None,
    warm_up: int = 0,
    callback: Callable[[int, float], None] | None = None,
) -> list[float]:
    """Minimise the objective of a model.

    The default optimiser does Adam steps for the first fifth of the iterations, and then L-BFGS steps until the
    objective converges. See :func:`~dp_gp_lvm.optim.minimise`. The Adam settings are the same as in the legacy
    TensorFlow experiments: ``betas=(0.9, 0.999)`` and ``eps=1e-8``.

    A model with the attribute ``stochastic`` set to true has an objective that changes between evaluations, for
    example an SVI model with new samples for each evaluation. The line search of L-BFGS cannot use such an
    objective. Thus, the default optimiser for a stochastic model is ``"adam"``.

    The warm-up is for the models with a Dirichlet process. In the warm-up, Adam steps change all parameters but not
    the parameters of the DP. Use it if many seeds put all observed dimensions in one group early in the training. A
    warm-up of approximately one quarter of the iterations prevented this in the tests of the package, and a short
    warm-up made it more frequent. The warm-up does not replace restarts (:func:`~dp_gp_lvm.fit_restarts`), because
    the groups continue to depend on the seed.

    Parameters
    ----------
    model : Trainable
        The model, for example :class:`~dp_gp_lvm.DPGPLVM`.
    iterations : int
        The maximum number of optimiser steps.
    learning_rate : float, default 0.05
        The Adam learning rate.
    optimiser : {"adam-lbfgs", "adam", "legacy"}, optional
        ``"adam"`` does Adam steps only. ``"legacy"`` does Adam steps with the numerics of TensorFlow 1.15. Use it to
        reproduce legacy runs exactly. The default is ``"adam-lbfgs"``, or ``"adam"`` for a stochastic model.
    warm_up : int, default 0
        The number of steps at the start that do not change the Dirichlet process. ``iterations`` includes these
        steps. A model without a Dirichlet process does not have a warm-up.
    callback : callable, optional
        A function that the loop calls after each step with the step index and the objective before the step.

    Returns
    -------
    list of float
        The objective before each step. If L-BFGS stops early, the list is shorter than ``iterations``.

    Raises
    ------
    ValueError
        If the model is stochastic and the optimiser is ``"adam-lbfgs"``, or if ``warm_up`` is negative or more than
        ``iterations``.
    """
    stochastic = bool(getattr(model, "stochastic", False))
    if optimiser is None:
        optimiser = "adam" if stochastic else "adam-lbfgs"
    elif stochastic and optimiser == "adam-lbfgs":
        msg = (
            "L-BFGS cannot minimise a stochastic objective. Use optimiser='adam', or make the model with "
            "sampling='fixed'."
        )
        raise ValueError(msg)
    if not 0 <= warm_up <= iterations:
        msg = f"The warm-up must have 0 to {iterations} steps. The value is {warm_up}."
        raise ValueError(msg)
    parameters = [p for p in model.parameters() if p.requires_grad]
    dp = getattr(model, "dp", None)
    history: list[float] = []
    if dp is not None and warm_up > 0:
        held = {id(p) for p in dp.parameters()}
        first = [p for p in parameters if id(p) not in held]
        adam: OptimiserName = "legacy" if optimiser == "legacy" else "adam"
        with frozen(dp):
            history = minimise(model.objective, first, warm_up, learning_rate, optimiser=adam, callback=callback)
    steps = len(history)
    shifted = None if callback is None else lambda step, value: callback(steps + step, value)
    return history + minimise(
        model.objective, parameters, iterations - steps, learning_rate, optimiser=optimiser, callback=shifted
    )
