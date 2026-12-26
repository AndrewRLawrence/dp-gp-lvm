"""Tests of the training loop, the optimisers, and model persistence."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
import torch
from synthetic import smooth_data, two_group_data

from dp_gp_lvm import DPGPLVM, BayesianGPLVM, DirichletProcess, dimension_groups, fit, fit_restarts
from dp_gp_lvm.optim import ADAM_FRACTION, STOP_STEPS, LegacyAdam, OptimiserName, minimise


def test_fit_reduces_the_objective(rng: np.random.Generator) -> None:
    model = BayesianGPLVM(smooth_data(rng), 2, 5, seed=0)
    calls: list[tuple[int, float]] = []
    history = fit(model, 30, callback=lambda step, value: calls.append((step, value)))
    assert 0 < len(history) <= 30
    assert history[-1] < history[0]
    assert [step for step, _ in calls] == list(range(len(history)))
    assert [value for _, value in calls] == history


def test_fit_rejects_an_unknown_optimiser(rng: np.random.Generator) -> None:
    with pytest.raises(ValueError, match="optimiser must be"):
        fit(BayesianGPLVM(smooth_data(rng), 2, 5, seed=0), 5, optimiser="sgd")  # ty: ignore[invalid-argument-type]


def test_fit_trains_a_dirichlet_process(rng: np.random.Generator) -> None:
    dp = DirichletProcess(6, 3, rng=rng)
    history = fit(dp, 20, learning_rate=0.1, optimiser="legacy")
    assert history[-1] < history[0]


@pytest.mark.parametrize("optimiser", ["adam-lbfgs", "adam", "legacy"])
def test_warm_up_holds_the_dirichlet_process(optimiser: OptimiserName, rng: np.random.Generator) -> None:
    y = rng.standard_normal((10, 4))
    model = DPGPLVM(y, 2, 4, 3, seed=0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    changed: list[set[str]] = []
    steps: list[int] = []

    def callback(step: int, value: float) -> None:
        # The loop calls this function after the update of the step.
        steps.append(step)
        changed.append({name for name, p in model.named_parameters() if not torch.equal(p, before[name])})

    history = fit(model, 12, 0.05, optimiser=optimiser, warm_up=5, callback=callback)
    assert steps == list(range(len(history)))
    held = {name for name in before if name.startswith("dp.")}
    assert len(held) > 0
    assert all(names == set(before) - held for names in changed[:5])
    assert all(names == set(before) for names in changed[5:])
    assert all(p.requires_grad for p in model.parameters())


def test_warm_up_does_not_calculate_the_gradients_of_the_dirichlet_process(rng: np.random.Generator) -> None:
    model = DPGPLVM(rng.standard_normal((10, 4)), 2, 4, 3, seed=0)
    model.dp.q_alpha_w1_raw.requires_grad_(False)  # The warm-up must not change this choice of the user.
    flags = [p.requires_grad for p in model.dp.parameters()]
    assert flags.count(False) == 1
    fit(model, 4, 0.05, optimiser="adam", warm_up=4)
    assert all(p.grad is None for p in model.dp.parameters())
    assert [p.requires_grad for p in model.dp.parameters()] == flags
    assert any(p.grad is not None for p in model.parameters())


def test_warm_up_changes_nothing_without_a_dirichlet_process(rng: np.random.Generator) -> None:
    y = rng.standard_normal((10, 3))
    histories = [fit(BayesianGPLVM(y, 2, 4, seed=0), 6, 0.05, warm_up=warm_up) for warm_up in (0, 3)]
    assert histories[0] == histories[1]


@pytest.mark.parametrize("warm_up", [-1, 7])
def test_warm_up_must_be_a_part_of_the_iterations(warm_up: int, rng: np.random.Generator) -> None:
    with pytest.raises(ValueError, match="0 to 6 steps"):
        fit(BayesianGPLVM(rng.standard_normal((10, 3)), 2, 4, seed=0), 6, warm_up=warm_up)


def test_fit_skips_frozen_parameters(rng: np.random.Generator) -> None:
    model = BayesianGPLVM(smooth_data(rng), 2, 5, seed=0)
    model.x_u.requires_grad_(False)
    before = model.x_u.detach().clone()
    fit(model, 5)
    torch.testing.assert_close(model.x_u, before)


def test_state_dict_round_trip(rng: np.random.Generator) -> None:
    y = smooth_data(rng)
    model = DPGPLVM(y, 2, 5, 3, seed=0)
    fit(model, 5)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = DPGPLVM(y, 2, 5, 3, seed=99)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    torch.testing.assert_close(restored.objective(), model.objective())


def test_legacy_adam_matches_torch_adam_closely() -> None:
    target = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    results = []
    for optimiser_class in (torch.optim.Adam, LegacyAdam):
        x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        optimiser = optimiser_class([x], lr=0.1)
        for _ in range(50):
            optimiser.zero_grad()
            ((x - target) ** 2).sum().backward()
            optimiser.step()
        results.append(x.detach())
    torch.testing.assert_close(results[0], results[1], rtol=1e-4, atol=1e-4)


def test_legacy_adam_closure_and_missing_gradients() -> None:
    used = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    unused = torch.ones(2, dtype=torch.float64, requires_grad=True)
    optimiser = LegacyAdam([used, unused], lr=0.1)

    def closure() -> float:
        optimiser.zero_grad()
        loss = ((used - 1.0) ** 2).sum()
        loss.backward()
        return loss.detach().item()

    assert optimiser.step(closure) == pytest.approx(2.0)
    assert used.detach().gt(0).all()
    torch.testing.assert_close(unused.detach(), torch.ones(2, dtype=torch.float64))
    assert optimiser.step() is None


def test_minimise_rejects_unknown_names() -> None:
    x = torch.zeros(1, requires_grad=True)
    with pytest.raises(ValueError, match="adam-lbfgs"):
        minimise(lambda: x.sum(), [x], 5, optimiser="sgd")  # ty: ignore[invalid-argument-type]


def test_minimise_accepts_a_parameter_with_the_layout_of_a_transposed_array() -> None:
    weights = torch.nn.Parameter(torch.arange(6, dtype=torch.float64).reshape(2, 3).T)
    assert minimise(lambda: ((weights - 1.0) ** 2).sum(), [weights], 20)[-1] < 1e-9


def test_minimise_finds_the_rosenbrock_minimum() -> None:
    """Adam and then L-BFGS must find the minimum at (1, 1), and stop before the last step."""
    x = torch.tensor([-1.2, 1.0], dtype=torch.float64, requires_grad=True)
    calls: list[int] = []
    history = minimise(
        lambda: 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2,
        [x],
        1000,
        callback=lambda step, _: calls.append(step),
    )
    torch.testing.assert_close(x.detach(), torch.ones(2, dtype=torch.float64), rtol=0.0, atol=1e-6)
    assert len(history) < 1000
    assert calls == list(range(len(history)))


def test_minimise_can_hold_parameters_in_the_adam_steps() -> None:
    first, second = (torch.ones(2, dtype=torch.float64, requires_grad=True) for _ in range(2))
    values: list[torch.Tensor] = []
    minimise(
        lambda: (first**2).sum() + (second**2).sum(),
        [first, second],
        50,
        0.05,
        adam_parameters=[first],
        callback=lambda step, _: values.append(second.detach().clone()),
    )
    adam_steps = round(ADAM_FRACTION * 50)
    assert all(torch.equal(value, torch.ones(2, dtype=torch.float64)) for value in values[:adam_steps])
    torch.testing.assert_close(second, torch.zeros(2, dtype=torch.float64), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(first, torch.zeros(2, dtype=torch.float64), atol=1e-6, rtol=0.0)


def test_minimise_stops_when_the_objective_does_not_change() -> None:
    """The objective is always 1, but its gradient is not zero. So each line search runs and L-BFGS must stop."""
    x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    history = minimise(lambda: 1.0 + (x - x.detach()).sum(), [x], 50)
    assert history == [1.0] * (round(ADAM_FRACTION * 50) + STOP_STEPS + 1)


def test_minimise_needs_consecutive_small_changes_to_stop() -> None:
    """The objective changes only at each third step, so there are never three small changes in sequence."""
    x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    level = [1.0]

    def callback(step: int, value: float) -> None:
        level[0] = 1.0 / (1 + step // 3)

    history = minimise(lambda: level[0] + (x - x.detach()).sum(), [x], 40, callback=callback)
    assert len(history) == 40


def test_minimise_compares_the_change_with_the_magnitude_of_the_objective() -> None:
    """The changes of the Rosenbrock function are large, but they are small in comparison with 1e12."""
    x = torch.tensor([-1.2, 1.0], dtype=torch.float64, requires_grad=True)
    history = minimise(lambda: 1e12 + 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2, [x], 50)
    assert len(history) == round(ADAM_FRACTION * 50) + STOP_STEPS + 1


def test_minimise_stops_without_a_descent_direction() -> None:
    """The gradient is zero. L-BFGS returns before the line search, so the first step makes no evaluation."""
    x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    history = minimise(lambda: (0.0 * x).sum() + 2.0, [x], 10)
    assert history == [2.0] * (round(ADAM_FRACTION * 10) + 1)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_minimise_stops_at_a_point_that_is_not_finite(value: float) -> None:
    """Adam goes on with a NaN or infinite objective, but L-BFGS must stop at the first such point."""
    x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    history = minimise(lambda: (x**2).sum() + value, [x], 10)
    assert len(history) == round(ADAM_FRACTION * 10) + 1
    assert all(item == value or math.isnan(item) for item in history)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_minimise_rejects_a_trial_point_that_is_not_finite(value: float) -> None:
    """A trial point with a NaN or infinite objective must make the line search take a shorter step."""
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)

    def objective() -> torch.Tensor:
        loss = ((x - 1.0) ** 2).sum()
        return loss + value if x.detach().max() > 0.5 else loss

    history = minimise(objective, [x], 3)
    assert all(math.isfinite(item) for item in history)
    assert history[-1] < history[0]
    assert x.detach().max() <= 0.5


def test_minimise_rejects_a_trial_point_with_a_gradient_that_is_not_finite() -> None:
    """The square root has a finite value and an infinite gradient at zero. The parameters must not become NaN."""
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)

    def objective() -> torch.Tensor:
        square_root = torch.sqrt((x + 1.0) * (x <= 0.5))  # This is zero if x is above 0.5.
        return ((x - 1.0) ** 2 + 0.0 * square_root).sum()

    history = minimise(objective, [x], 3)
    assert history[-1] < history[0]
    assert x.detach().max() <= 0.5


def test_minimise_shortens_a_step_after_a_cholesky_error() -> None:
    """A failed factorisation at a trial point gives a finite objective above all earlier values."""
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    calls = 0

    def objective() -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:  # The first trial point of the first line search.
            raise torch.linalg.LinAlgError("The matrix is not positive-definite.")
        return ((x - 1.0) ** 2).sum()

    history = minimise(objective, [x], 2)
    assert calls > 2
    assert len(history) == 2
    assert history[1] < history[0]


def test_minimise_raises_a_cholesky_error_at_the_first_point() -> None:
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)

    def objective() -> torch.Tensor:
        raise torch.linalg.LinAlgError("The matrix is not positive-definite.")

    with pytest.raises(torch.linalg.LinAlgError):
        minimise(objective, [x], 2)


@pytest.mark.slow
def test_dp_gp_lvm_recovers_two_groups() -> None:
    """Paper Fig. 3: the DP assignments must separate two groups of dimensions.

    The objective is not convex. Some random starts stop in a local optimum with one group, as in the legacy code.
    So the test uses the best of three restarts, by the final objective.
    """
    dims_per_group = 8
    y = two_group_data(np.random.default_rng(0), num_samples=60, dims_per_group=dims_per_group)
    restarts = fit_restarts(
        lambda seed: DPGPLVM(y, num_latent_dims=5, num_inducing_points=15, truncation_level=5, seed=seed),
        seeds=range(3),
        iterations=1000,
        learning_rate=0.05,
    )
    assert all(history[-1] < history[0] for history in restarts.histories)
    groups = restarts.model.assignments.argmax(dim=-1).tolist()
    first, second = groups[:dims_per_group], groups[dims_per_group:]
    assert len(set(first)) == 1, (groups, restarts.objectives)
    assert len(set(second)) == 1, (groups, restarts.objectives)
    assert first[0] != second[0], (groups, restarts.objectives)
    assert dimension_groups(restarts.model).tolist() == [0] * dims_per_group + [1] * dims_per_group
