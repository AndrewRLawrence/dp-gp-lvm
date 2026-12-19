r"""Moves that change a trained DP-GP-LVM, kept only if the objective becomes lower.

The optimiser changes the model in small steps. From a local optimum, it cannot move one observed dimension to a
different group, join two groups, or turn the latent space, because the objective becomes worse on the way.
:func:`refine` makes such changes in one step. After each change, it trains the model for some steps. If the objective
is then lower than before the change, the function keeps the new model. If not, it puts all parameters back.
Thus, the objective after :func:`refine` is never higher than before.

The moves are:

- ``"reassign"``: move each observed dimension to the group whose hyperparameters give it the best lower bound.
- ``"merge"``: join two groups.
- ``"split"``: divide one group into two groups. The move fits separate hyperparameters to each observed dimension of
  the group and puts the dimensions with similar ARD weights together.
- ``"rotate"``: turn two latent dimensions by a random angle.
- ``"reset"``: replace the latent dimension with the least relevance by a principal component of the residuals.

The first three moves use the lower bound of each observed dimension as a function of its hyperparameters, with q(X)
and the inducing inputs held: :math:`F_d(\theta)` of paper eq. 18.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import torch

from dp_gp_lvm._bound import collapsed_factors, inducing_cholesky, with_mean
from dp_gp_lvm._numerics import positive, transpose
from dp_gp_lvm.distributions import log_normal_log_pdf
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.kernels import ARDRBFKernel
from dp_gp_lvm.latent_priors import StandardNormalPrior
from dp_gp_lvm.means import PsiMeanFunction, total_ard_weights
from dp_gp_lvm.optim import _lbfgs_steps

#: The names of the moves of :func:`refine`.
type MoveName = Literal["reassign", "rotate", "reset", "merge", "split"]

#: The default moves of :func:`refine`, in the order of the trials.
DEFAULT_MOVES: tuple[MoveName, ...] = ("reassign", "rotate", "reset", "merge", "split")

#: The default maximum number of L-BFGS steps after one move.
TRIAL_ITERATIONS = 200

#: A move is kept only if it makes the objective lower by more than this value.
MIN_IMPROVEMENT = 1e-3

#: :func:`refine` stops when this number of consecutive rounds of all moves had no possible move.
IDLE_ROUNDS = 3

#: The logit of the group of an observed dimension after a move. All other logits are zero.
GROUP_LOGIT = 6.0

#: The number of Adam steps that fit separate hyperparameters to the observed dimensions of a group for a split.
SPLIT_FIT_STEPS = 20

#: The Adam learning rate of the fit for a split.
SPLIT_FIT_LEARNING_RATE = 0.15

#: The value that the split adds to the ARD weights before the logarithm. It keeps the weights near zero together.
SPLIT_ARD_OFFSET = 0.02

#: The scale of the choice of two groups to merge. The probability of a pair is proportional to
#: ``exp(-loss / MERGE_SCALE)``, where ``loss`` is the decrease of the lower bound from the merge, before training.
MERGE_SCALE = 50.0

#: The variance of q(X) and the ARD weights of a latent dimension after a reset.
RESET_VALUE = 0.3

#: The number of principal components of the residuals from which a reset selects one.
RESET_COMPONENTS = 3

#: The part of the largest relevance that the choice of the latent dimensions to rotate adds to each relevance.
ROTATE_FLOOR = 0.05

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class Move:
    """The record of one trial of :func:`refine`.

    Attributes
    ----------
    name : str
        The name of the move.
    accepted : bool
        True if the function kept the model after the move.
    objective : float
        The objective after the move and the training steps. It is NaN if the training failed.
    steps : int
        The number of training steps of the trial.
    """

    name: MoveName
    accepted: bool
    objective: float
    steps: int


@dataclass(frozen=True)
class Refinement:
    """The result of :func:`refine`.

    Attributes
    ----------
    initial_objective : float
        The objective of the model before the first move.
    objective : float
        The objective of the model after the last move. It is not higher than ``initial_objective``.
    moves : tuple of Move
        The record of each trial, in order.
    """

    initial_objective: float
    objective: float
    moves: tuple[Move, ...]


def ward_clusters(points: np.ndarray, num_clusters: int) -> np.ndarray:
    """Return the cluster of each point from agglomerative clustering with the criterion of Ward.

    The function starts with one cluster for each point. Each step joins the two clusters whose union increases the
    sum of the squared distances to the cluster centres the least.

    Parameters
    ----------
    points : numpy.ndarray
        The points, with the shape ``(P, K)``.
    num_clusters : int
        The number of clusters. If it is more than ``P``, each point is one cluster.

    Returns
    -------
    numpy.ndarray
        The cluster index of each point, with the shape ``(P,)``. The clusters have the numbers 0, 1, and so on, in
        the order of their first points.
    """
    centres = np.array(points, dtype=np.float64)
    count = len(centres)
    sizes = np.ones(count)
    labels = np.arange(count)
    cost = np.full((count, count), np.inf)
    upper = np.triu_indices(count, 1)
    cost[upper] = 0.5 * ((centres[upper[0]] - centres[upper[1]]) ** 2).sum(axis=-1)
    for _ in range(count - num_clusters):
        first, second = np.unravel_index(np.argmin(cost), cost.shape)
        total = sizes[first] + sizes[second]
        centres[first] = (sizes[first] * centres[first] + sizes[second] * centres[second]) / total
        sizes[first], sizes[second] = total, 0.0
        labels[labels == second] = first
        cost[second, :] = cost[:, second] = np.inf
        others = np.flatnonzero(sizes > 0)
        others = others[others != first]
        joined = sizes[first] * sizes[others] / (sizes[first] + sizes[others])
        new_cost = joined * ((centres[others] - centres[first]) ** 2).sum(axis=-1)
        cost[np.minimum(others, first), np.maximum(others, first)] = new_cost
    _, first_points, clusters = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first_points))[clusters]


def _inverse_positive(value: torch.Tensor) -> torch.Tensor:
    """Return the raw tensor that :func:`~dp_gp_lvm._numerics.positive` maps to ``value``."""
    return value + torch.log(-torch.expm1(-value))


def _snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a copy of all parameters and buffers of a model."""
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _restore(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Put the parameters and buffers of a model back to the values of a snapshot."""
    with torch.no_grad():
        for name, value in model.state_dict().items():
            value.copy_(state[name])


class _DimensionBounds:
    r"""The lower bound :math:`F_d(\theta)` of each observed dimension for given hyperparameters.

    Parameters
    ----------
    model : DPGPLVM
        The model.
    held : bool, default True
        If True, q(X) and the inducing inputs have the values of the model when the object is made. If False, they
        are the parameters of the model at each call, so the bounds have a gradient with respect to them.
    """

    def __init__(self, model: DPGPLVM, *, held: bool = True) -> None:
        self.model = model
        self.y = model.y_train
        self._held: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if held:
            with torch.no_grad():
                self._held = (model.latent_mean.clone(), model.latent_variance.clone(), model.x_u.detach().clone())

    def _latents(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the means and the variances of q(X), each ``(N, Q)``, and the inducing inputs ``(M, Q)``."""
        if self._held is not None:
            return self._held
        return self.model.latent_mean, self.model.latent_variance, self.model.x_u

    def factors(self, values: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the terms of the bound that do not depend on the data, the noise precisions, and ``C``.

        Parameters
        ----------
        values : sequence of torch.Tensor
            The ARD weights ``(B, Q)``, the signal variances ``(B, 1)``, and the noise precisions ``(B, 1)``. With a
            mean function, the weight variances follow, each with the shape ``(B, K)``.

        Returns
        -------
        tuple of torch.Tensor
            The terms without the data ``(B, 1)``, the noise precisions ``(B, 1)``, and ``C`` ``(B, M, N)`` of
            :func:`~dp_gp_lvm._bound.collapsed_factors`. With a mean function, ``C`` has ``K`` more rows.
        """
        beta = values[2]
        kernel = with_mean(_kernel(values), _mean_function(self.model, values))
        mean, variance, x_u = self._latents()
        l_uu = inducing_cholesky(kernel, x_u)
        psi_0 = kernel.psi_0(x_u, mean, variance)
        psi_1 = kernel.psi_1(x_u, mean, variance)
        psi_2 = kernel.psi_2(x_u, mean, variance)
        whitened, l_a, c = collapsed_factors(beta.unsqueeze(-1), l_uu, psi_1, psi_2)
        trace_whitened = torch.diagonal(whitened, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
        log_det_l_a = torch.log(torch.diagonal(l_a, dim1=-2, dim2=-1)).sum(dim=-1, keepdim=True)
        constant = (
            0.5 * self.y.shape[0] * (torch.log(beta) - _LOG_2PI) + 0.5 * beta * (trace_whitened - psi_0) - log_det_l_a
        )
        return constant, beta, c

    def matrix(self, values: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return the bound of each observed dimension with each row of hyperparameters, with the shape ``(B, D)``."""
        constant, beta, c = self.factors(values)
        return constant - 0.5 * beta * (self.y**2).sum(dim=0) + 0.5 * beta**2 * ((c @ self.y) ** 2).sum(dim=1)

    def pairs(self, values: Sequence[torch.Tensor], dims: torch.Tensor) -> torch.Tensor:
        """Return the bound of observed dimension ``dims[i]`` with row ``i`` of the hyperparameters, as ``(B,)``."""
        constant, beta, c = self.factors(values)
        y = self.y[:, dims].T.unsqueeze(-1)
        fit = ((c @ y) ** 2).sum(dim=(1, 2))
        return constant[:, 0] - 0.5 * beta[:, 0] * (y**2).sum(dim=(1, 2)) + 0.5 * beta[:, 0] ** 2 * fit

    def local_fit(self, dims: torch.Tensor) -> list[torch.Tensor]:
        """Fit separate hyperparameters to some observed dimensions, from their present values.

        Parameters
        ----------
        dims : torch.Tensor
            The indices of the observed dimensions, with the shape ``(B,)``.

        Returns
        -------
        list of torch.Tensor
            The raw ARD weights ``(B, Q)``, signal variances ``(B, 1)``, and noise precisions ``(B, 1)``. With a mean
            function, the raw weight variances follow.
        """
        with torch.no_grad():
            phi = self.model.assignments[dims]
            raw = [_inverse_positive(phi @ positive(atoms)).clone() for atoms in _atoms(self.model)]
        with torch.enable_grad():
            for value in raw:
                value.requires_grad_(True)
            adam = torch.optim.Adam(raw, lr=SPLIT_FIT_LEARNING_RATE)
            for _ in range(SPLIT_FIT_STEPS):
                adam.zero_grad()
                values = [positive(value) for value in raw]
                prior = torch.stack([log_normal_log_pdf(value).sum() for value in values]).sum()
                loss = -self.pairs(values, dims).sum() - prior
                loss.backward()
                adam.step()
        return [value.detach() for value in raw]


def _atoms(model: DPGPLVM) -> list[torch.nn.Parameter]:
    """Return the raw DP atoms: ARD weights ``(T, Q)``, signal variances ``(T, 1)``, noise precisions ``(T, 1)``.

    With a mean function, its raw weight variances follow, each with the shape ``(T, K)``.
    """
    atoms = [model.gamma_atoms_raw, model.sig_var_atoms_raw, model.beta_atoms_raw]
    return atoms if model.mean_atoms_raw is None else [*atoms, *model.mean_atoms_raw.values()]


def _kernel(values: Sequence[torch.Tensor]) -> ARDRBFKernel:
    """Return the kernel batch of hyperparameter values in the order of :func:`_atoms`."""
    return ARDRBFKernel(values[0], values[1])


def _mean_function(model: DPGPLVM, values: Sequence[torch.Tensor]) -> PsiMeanFunction | None:
    """Return the mean function batch of hyperparameter values in the order of :func:`_atoms`, or None."""
    family, raw = model.mean_function_family, model.mean_atoms_raw
    if family is None or raw is None:
        return None
    return family.build(dict(zip(raw, values[3:], strict=True)))


def _ard_weights(model: DPGPLVM, values: Sequence[torch.Tensor]) -> torch.Tensor:
    """Return the ARD weights ``(B, Q)`` of hyperparameter values. They include the weights of a mean function."""
    return total_ard_weights(_kernel(values), _mean_function(model, values))


def _block_matrix(model: DPGPLVM) -> torch.Tensor | None:
    """Return the matrix ``(D, B)`` that maps each observed dimension to its assignment, or None if ``D = B``."""
    return model.dp.phi_mask


def _groups(model: DPGPLVM) -> np.ndarray:
    """Return the most probable group of each assignment, with the shape ``(B,)``."""
    return model.dp.phi_logits.detach().argmax(dim=-1).cpu().numpy()


def _set_groups(model: DPGPLVM, groups: np.ndarray) -> None:
    """Set the assignment probabilities so that each assignment has nearly all its mass on one group."""
    logits = model.dp.phi_logits
    with torch.no_grad():
        logits.zero_()
        logits[torch.arange(len(groups), device=logits.device), torch.as_tensor(groups, device=logits.device)] = (
            GROUP_LOGIT
        )


def _per_assignment(model: DPGPLVM, bounds: torch.Tensor) -> torch.Tensor:
    """Sum a matrix ``(B', D)`` over the observed dimensions of each assignment. The result is ``(B', B)``."""
    blocks = _block_matrix(model)
    return bounds if blocks is None else bounds @ blocks


def _dims_of(model: DPGPLVM, selected: np.ndarray) -> np.ndarray:
    """Return the indices of the observed dimensions of the assignments that a boolean array ``(B,)`` selects."""
    return np.flatnonzero(np.repeat(selected, model.dp.mask_size))


def _stick_terms(model: DPGPLVM) -> torch.Tensor:
    """Return the expected log weight of each DP component under q(V), with the shape ``(T,)``."""
    gamma_1, gamma_2 = model.dp.q_v
    digamma = torch.special.digamma
    zero = torch.zeros(1, dtype=gamma_1.dtype, device=gamma_1.device)
    own = torch.cat([digamma(gamma_1) - digamma(gamma_1 + gamma_2), zero])
    before = torch.cat([zero, torch.cumsum(digamma(gamma_2) - digamma(gamma_1 + gamma_2), dim=0)])
    return own + before


def _relevance(model: DPGPLVM) -> np.ndarray:
    """Return the relevance of each latent dimension: its largest ARD weight times the variance of its means."""
    with torch.no_grad():
        ard_weights = model.assignments @ _ard_weights(model, [positive(atoms) for atoms in _atoms(model)])
        return (ard_weights.max(dim=0).values * model.latent_mean.var(dim=0)).cpu().numpy()


def _residuals(model: DPGPLVM, bounds: _DimensionBounds) -> np.ndarray:
    """Return the training data minus the mean of the GP prediction at the training points, as ``(N, D)``."""
    phi = model.assignments
    _, beta, c = bounds.factors([phi @ positive(atoms) for atoms in _atoms(model)])
    y = bounds.y.T.unsqueeze(-1)
    prediction = (beta.unsqueeze(-1) * transpose(c) @ (c @ y)).squeeze(-1)
    return (bounds.y.T - prediction).T.cpu().numpy()


def _reassign(model: DPGPLVM, groups: np.ndarray) -> bool:
    bounds = _DimensionBounds(model)
    matrix = _per_assignment(model, bounds.matrix([positive(atoms) for atoms in _atoms(model)]))
    new = (matrix + _stick_terms(model).unsqueeze(-1)).argmax(dim=0).cpu().numpy()
    if (new == groups).all():
        return False
    _set_groups(model, new)
    return True


def _merge(model: DPGPLVM, groups: np.ndarray, rng: np.random.Generator) -> bool:
    used = sorted(set(groups.tolist()))
    if len(used) < 2:
        return False
    bounds = _DimensionBounds(model)
    matrix = _per_assignment(model, bounds.matrix([positive(atoms) for atoms in _atoms(model)])).cpu().numpy()
    pairs = [(source, target) for source in used for target in used if source != target]
    loss = np.array([(matrix[source] - matrix[target])[groups == source].sum() for source, target in pairs])
    weights = np.exp(-(loss - loss.min()) / MERGE_SCALE)
    source, target = pairs[rng.choice(len(pairs), p=weights / weights.sum())]
    new = groups.copy()
    new[groups == source] = target
    _set_groups(model, new)
    return True


def _split(model: DPGPLVM, groups: np.ndarray, rng: np.random.Generator) -> bool:
    used = sorted(set(groups.tolist()))
    large = [group for group in used if (groups == group).sum() >= 2]
    num_components = model.dp.truncation_level
    if not large or len(used) == num_components:
        return False
    group = int(rng.choice(large))
    members = np.flatnonzero(groups == group)
    dims = _dims_of(model, groups == group)
    dims_tensor = torch.as_tensor(dims, device=model.x_u.device)
    bounds = _DimensionBounds(model)
    raw = bounds.local_fit(dims_tensor)
    mask_size = model.dp.mask_size
    features = torch.log(_ard_weights(model, [positive(value) for value in raw]) + SPLIT_ARD_OFFSET).cpu().numpy()
    parts = ward_clusters(features.reshape(len(members), mask_size, -1).mean(axis=1), 2)
    if len(set(parts.tolist())) < 2:
        return False
    with torch.no_grad():
        mass = model.dp.assignments.sum(dim=0).cpu().numpy()
    free = [component for component in range(num_components) if component not in used]
    new_group = free[int(np.argmin(mass[free]))]
    new = groups.copy()
    new[members[parts == 1]] = new_group
    part_of_dim = torch.as_tensor(np.repeat(parts, mask_size), device=model.x_u.device)
    with torch.no_grad():
        for atoms, value in zip(_atoms(model), raw, strict=True):
            atoms[group] = value[part_of_dim == 0].mean(dim=0)
            atoms[new_group] = value[part_of_dim == 1].mean(dim=0)
        both = [positive(atoms)[[group, new_group]] for atoms in _atoms(model)]
        matrix = bounds.matrix(both)[:, dims_tensor]
        best = matrix.reshape(2, len(members), mask_size).sum(dim=-1).argmax(dim=0).cpu().numpy()
    if len(set(best.tolist())) == 2:
        new[members] = np.where(best == 0, group, new_group)
    _set_groups(model, new)
    return True


def _reset(model: DPGPLVM, groups: np.ndarray, rng: np.random.Generator) -> bool:
    if not isinstance(model.latent_prior, StandardNormalPrior):
        return False
    used = sorted(set(groups.tolist()))
    with torch.no_grad():
        latent_dim = int(np.argmin(_relevance(model)))
        residuals = _residuals(model, _DimensionBounds(model))
        group = int(rng.choice([-1, *used]))
        if group >= 0:
            residuals = residuals[:, _dims_of(model, groups == group)]
        left, singular_values, _ = np.linalg.svd(residuals - residuals.mean(axis=0), full_matrices=False)
        component = int(rng.choice(min(RESET_COMPONENTS, len(singular_values))))
        new = torch.as_tensor(left[:, component] * math.sqrt(len(left)), dtype=model.x_mean.dtype)
        nearest = torch.cdist(model.x_u, model.x_mean).argmin(dim=1)
        raw_value = float(_inverse_positive(torch.tensor(RESET_VALUE, dtype=torch.float64)))
        model.x_mean[:, latent_dim] = new.to(model.x_mean.device)
        model.x_u[:, latent_dim] = model.x_mean[nearest, latent_dim]
        model.x_covar_raw[:, latent_dim] = raw_value
        model.gamma_atoms_raw[:, latent_dim] = raw_value
    return True


def _rotate(model: DPGPLVM, rng: np.random.Generator) -> bool:
    if not isinstance(model.latent_prior, StandardNormalPrior) or model.x_mean.shape[1] < 2:
        return False
    relevance = _relevance(model)
    weights = relevance + ROTATE_FLOOR * relevance.max()
    first, second = rng.choice(len(weights), 2, replace=False, p=weights / weights.sum())
    angle = rng.uniform(math.pi / 8.0, 3.0 * math.pi / 8.0)
    cos, sin = math.cos(angle), math.sin(angle)
    with torch.no_grad():
        for points in (model.x_mean, model.x_u):
            a, b = points[:, first].clone(), points[:, second].clone()
            points[:, first] = cos * a + sin * b
            points[:, second] = -sin * a + cos * b
        for raw in (model.x_covar_raw, model.gamma_atoms_raw):
            a, b = positive(raw[:, first]), positive(raw[:, second])
            raw[:, first] = _inverse_positive(cos * cos * a + sin * sin * b)
            raw[:, second] = _inverse_positive(sin * sin * a + cos * cos * b)
    return True


def _propose(model: DPGPLVM, name: MoveName, rng: np.random.Generator) -> bool:
    """Change the model with one move. Return False if the move is not possible."""
    groups = _groups(model)
    if name == "reassign":
        with torch.no_grad():
            return _reassign(model, groups)
    if name == "merge":
        with torch.no_grad():
            return _merge(model, groups, rng)
    if name == "split":
        return _split(model, groups, rng)
    if name == "reset":
        return _reset(model, groups, rng)
    return _rotate(model, rng)


def refine(
    model: DPGPLVM,
    iterations: int,
    *,
    moves: Sequence[MoveName] = DEFAULT_MOVES,
    trial_iterations: int = TRIAL_ITERATIONS,
    seed: int | None = None,
    callback: Callable[[Move], None] | None = None,
) -> Refinement:
    """Try moves on a trained model. Keep a move only if the objective is lower after some training steps.

    The function tries the moves in turn. A trial is one move and then not more than ``trial_iterations`` L-BFGS
    steps. If the objective after the trial is lower than the best objective so far, the model keeps its new values.
    If not, all parameters get their values from before the move again. Thus, the objective of the model after this
    function is never higher than before.

    The function stops when the trials used ``iterations`` training steps, or when no move was possible in
    :data:`IDLE_ROUNDS` consecutive rounds. Use it on the best model of :func:`~dp_gp_lvm.fit_restarts`.

    Parameters
    ----------
    model : DPGPLVM
        A trained model. The function changes it.
    iterations : int
        The maximum number of training steps of all trials together.
    moves : sequence of str, default ("reassign", "rotate", "reset", "merge", "split")
        The moves, in the order of the trials. ``"rotate"`` and ``"reset"`` are not possible with a latent prior that
        is not the standard normal prior. ``"rotate"`` is also not possible with one latent dimension.
    trial_iterations : int, default 200
        The maximum number of L-BFGS steps after one move.
    seed : int, optional
        The seed of the random choices of the moves.
    callback : callable, optional
        A function that the loop calls after each trial with its record.

    Returns
    -------
    Refinement
        The objective before and after, and the record of each trial.

    Raises
    ------
    TypeError
        If the model is not a :class:`~dp_gp_lvm.DPGPLVM`.
    ValueError
        If a move name is not known, or if ``moves`` is empty.

    Examples
    --------
    >>> from dp_gp_lvm import DPGPLVM, fit_restarts, refine
    >>> restarts = fit_restarts(lambda seed: DPGPLVM(y, 10, 25, 8, seed=seed), range(5), iterations=600)
    >>> result = refine(restarts.model, iterations=1500)
    >>> result.objective <= result.initial_objective
    True
    """
    if not isinstance(model, DPGPLVM):
        msg = f"refine needs a DPGPLVM. The model is a {type(model).__name__}."
        raise TypeError(msg)
    moves = tuple(moves)
    unknown = [name for name in moves if name not in get_args(MoveName.__value__)]
    if unknown or not moves:
        msg = f"Each move must be one of {get_args(MoveName.__value__)}, with at least one move. The moves are {moves}."
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def objective() -> float:
        with torch.no_grad():
            return float(model.objective())

    initial = best = objective()
    state = _snapshot(model)
    records: list[Move] = []
    remaining, index, idle = iterations, 0, 0
    while remaining > 0 and idle < IDLE_ROUNDS * len(moves):
        name = moves[index % len(moves)]
        index += 1
        try:
            possible = _propose(model, name, rng)
        except torch.linalg.LinAlgError:
            possible = False
        if not possible:
            _restore(model, state)
            idle += 1
            continue
        idle = 0
        history: list[float] = []
        try:
            _lbfgs_steps(model.objective, parameters, min(trial_iterations, remaining), history.append)
            new = objective()
        except torch.linalg.LinAlgError:
            new = math.nan
        remaining -= max(len(history), 1)
        accepted = new < best - MIN_IMPROVEMENT
        if accepted:
            best, state = new, _snapshot(model)
        else:
            _restore(model, state)
        records.append(Move(name, accepted, new, len(history)))
        if callback is not None:
            callback(records[-1])
    return Refinement(initial, best, tuple(records))
