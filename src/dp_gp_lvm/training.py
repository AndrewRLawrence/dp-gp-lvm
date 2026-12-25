"""The training loop: Adam and then L-BFGS on the model objective, or Adam only for a stochastic objective."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Literal, Protocol, get_args

import torch
from torch import nn

from dp_gp_lvm._collapsed import CollapsedModel
from dp_gp_lvm.optim import ADAM_FRACTION, OptimiserName, _adam_steps, _lbfgs_steps, check_optimiser
from dp_gp_lvm.prediction import frozen
from dp_gp_lvm.svi import SVIModel

#: How :func:`fit` trains q(U) of an SVI model. See the parameter ``inducing`` of that function.
type InducingName = Literal["optimal", "after-adam", "gradient"]


class Trainable(Protocol):
    """A model that has parameters and a scalar objective to minimise."""

    def parameters(self) -> Iterator[nn.Parameter]:
        """Return the parameters of the model."""
        ...

    def objective(self) -> torch.Tensor:
        """Return the objective as a scalar."""
        ...


def final_objective(model: Trainable) -> float:
    """Return the objective of a trained model: the result of the method ``evaluate`` if the model has it."""
    with torch.no_grad():
        return float(getattr(model, "evaluate", model.objective)())


@contextmanager
def training_objective(model: Trainable, *, optimal: bool) -> Generator[Callable[[], torch.Tensor]]:
    """Yield the objective of a model for an optimiser.

    With ``optimal``, the objective of an SVI model is the value at the optimum of q(U)
    (:meth:`~dp_gp_lvm.svi.SVIModel.optimal_objective`). In the context, q(U) does not track gradients. Set q(U) to its
    optimum after the last step, because an evaluation does not always change it, and because the last evaluation of an
    optimiser can be at a point that its line search rejected.
    """
    if isinstance(model, CollapsedModel):
        with model.constant_data():
            yield model.objective
    elif optimal and isinstance(model, SVIModel):
        with frozen([model.u_mean, model.u_tril_raw]):
            yield model.optimal_objective
    else:
        yield model.objective


def fit(
    model: Trainable,
    iterations: int,
    learning_rate: float = 0.05,
    *,
    optimiser: OptimiserName | None = None,
    warm_up: int = 0,
    inducing: InducingName | None = None,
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

    An SVI model has the distribution q(U) of the inducing variables as parameters: a mean vector and a covariance
    matrix for each observed dimension. Gradient steps change them slowly. For given values of all other parameters
    and fixed samples, the best q(U) has a closed form for a Gaussian likelihood, and some Newton steps find it for
    each other likelihood (:meth:`~dp_gp_lvm.svi.SVIModel.optimise_inducing_distribution`). The training can use the
    objective at this optimum. ``docs/training-methods.md`` gives the results of a test.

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
    inducing : {"optimal", "after-adam", "gradient"}, optional
        How to train q(U) of an SVI model. With ``"gradient"``, the optimiser changes q(U) as it changes each other
        parameter. With ``"after-adam"``, the Adam steps do the same, but the L-BFGS steps minimise the objective at
        the optimum of q(U). With ``"optimal"``, all steps do that. The default is ``"after-adam"`` if the model has
        fixed samples, the optimiser is ``"adam-lbfgs"``, and q(U) and at least one other parameter track gradients.
        If not, the default is ``"gradient"``. If you set ``"after-adam"`` or ``"optimal"``, the training also changes
        a q(U) that does not track gradients. For a likelihood that is not Gaussian, the Newton steps make one
        evaluation 2 to 4 times as expensive.
    callback : callable, optional
        A function that the loop calls after each step with the step index and the objective before the step.

    Returns
    -------
    list of float
        The objective before each step. If L-BFGS stops early, the list is shorter than ``iterations``.

    Raises
    ------
    ValueError
        If the model is stochastic and the optimiser is ``"adam-lbfgs"``, if ``warm_up`` is negative or more than
        ``iterations``, if ``inducing`` is ``"optimal"`` or ``"after-adam"`` and the model is not an SVI model with
        fixed samples, or if ``inducing`` is ``"after-adam"`` and the optimiser is not ``"adam-lbfgs"``.
    """
    stochastic = bool(getattr(model, "stochastic", False))
    if optimiser is None:
        optimiser = "adam" if stochastic else "adam-lbfgs"
    check_optimiser(optimiser)
    if stochastic and optimiser == "adam-lbfgs":
        msg = (
            "L-BFGS cannot minimise a stochastic objective. Use optimiser='adam', or make the model with "
            "sampling='fixed'."
        )
        raise ValueError(msg)
    if not 0 <= warm_up <= iterations:
        msg = f"The warm-up must have 0 to {iterations} steps. The value is {warm_up}."
        raise ValueError(msg)
    inducing = _inducing_name(model, inducing, optimiser, stochastic=stochastic)
    history: list[float] = []

    def record(value: float, *, optimal: bool) -> None:
        history.append(value)
        if callback is not None:
            if optimal and isinstance(model, SVIModel):
                model.optimise_inducing_distribution()
            callback(len(history) - 1, value)

    def trainable() -> list[nn.Parameter]:
        return [parameter for parameter in model.parameters() if parameter.requires_grad]

    dp = getattr(model, "dp", None)
    optimal = inducing == "optimal"
    with training_objective(model, optimal=optimal) as objective:
        if dp is not None and warm_up > 0:
            with frozen(dp.parameters()):
                _adam_steps(objective, trainable(), warm_up, learning_rate, optimiser, partial(record, optimal=optimal))
        steps = iterations - len(history)
        if optimiser == "adam-lbfgs":
            steps = round(ADAM_FRACTION * steps)
        _adam_steps(objective, trainable(), steps, learning_rate, optimiser, partial(record, optimal=optimal))
    if optimiser == "adam-lbfgs":
        optimal = inducing != "gradient"
        with training_objective(model, optimal=optimal) as objective:
            _lbfgs_steps(objective, trainable(), iterations - len(history), partial(record, optimal=optimal))
    if inducing != "gradient" and isinstance(model, SVIModel):
        model.optimise_inducing_distribution()
    return history


def _inducing_name(
    model: Trainable, inducing: InducingName | None, optimiser: OptimiserName, *, stochastic: bool
) -> InducingName:
    """Check the ``inducing`` option of :func:`fit`. If it is not set, return the default."""
    if inducing is None:
        if not isinstance(model, SVIModel) or stochastic or optimiser != "adam-lbfgs":
            return "gradient"
        held = (model.u_mean, model.u_tril_raw)
        # The optimum would change a frozen q(U). L-BFGS needs a parameter that is not a parameter of q(U).
        q_u_trains = all(parameter.requires_grad for parameter in held)
        others_train = any(p.requires_grad for p in model.parameters() if all(p is not q for q in held))
        return "after-adam" if q_u_trains and others_train else "gradient"
    if inducing not in get_args(InducingName.__value__):
        msg = f"The value of inducing must be 'optimal', 'after-adam', or 'gradient'. The value is {inducing!r}."
        raise ValueError(msg)
    if inducing != "gradient" and (not isinstance(model, SVIModel) or stochastic):
        msg = f"inducing={inducing!r} needs an SVI model with fixed samples."
        raise ValueError(msg)
    if inducing == "after-adam" and optimiser != "adam-lbfgs":
        msg = f"inducing='after-adam' needs the optimiser 'adam-lbfgs'. The optimiser is {optimiser!r}."
        raise ValueError(msg)
    return inducing
