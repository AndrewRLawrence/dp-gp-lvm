"""Tests of the moves on a trained DP-GP-LVM: the bound of each dimension, each move, and the trial loop."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from helpers import copy_, randomise
from scipy.cluster.hierarchy import fcluster, linkage
from synthetic import standardise

from dp_gp_lvm import DPGPLVM, SVIDPGPLVM, ConstantMean, GPPrior, LinearMean, Move, Refinement, fit, refine
from dp_gp_lvm import refinement as module
from dp_gp_lvm._numerics import inverse_softplus, positive
from dp_gp_lvm.means import PsiMeanFunction
from dp_gp_lvm.refinement import (
    GROUP_LOGIT,
    MoveName,
    _DimensionBounds,
    _groups,
    _propose,
    _set_groups,
    ward_clusters,
)

N, D, Q, M, T = 24, 8, 2, 6, 4
TRUE_GROUPS = np.repeat([0, 1], D // 2)
MEANS = [None, ConstantMean, LinearMean]


def same_partition(first: np.ndarray, second: np.ndarray) -> bool:
    pairs = set(zip(first.tolist(), second.tolist(), strict=True))
    return len(pairs) == len(set(first.tolist())) == len(set(second.tolist()))


def state_of(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def assert_same_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name


def value_of(model: DPGPLVM) -> float:
    with torch.no_grad():
        return float(model.objective())


def two_clear_groups(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return data in which each half of the dimensions depends on one latent dimension, and the latent points."""
    x = rng.standard_normal((N, Q))
    columns = []
    for q in range(Q):
        covariance = np.exp(-0.5 * (x[:, q, None] - x[None, :, q]) ** 2) + 0.01 * np.eye(N)
        columns.append(np.linalg.cholesky(covariance) @ rng.standard_normal((N, D // Q)))
    return standardise(np.hstack(columns)), x


@pytest.fixture
def data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return two_clear_groups(rng)


@pytest.fixture
def y(data: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return data[0]


@pytest.fixture
def trained(data: tuple[np.ndarray, np.ndarray]) -> DPGPLVM:
    """A model near an optimum with the true groups: it starts at the true latent points and trains for some steps."""
    y, x = data
    model = DPGPLVM(y, Q, M, T, seed=0)
    ard_weights = inverse_softplus(1.0) * np.eye(Q) + inverse_softplus(0.01) * (1.0 - np.eye(Q))
    with torch.no_grad():
        model.x_mean.copy_(torch.as_tensor(x))
        model.x_covar_raw.fill_(-4.0)
        model.x_u.copy_(torch.as_tensor(x[:M]))
        model.gamma_atoms_raw[:Q] = torch.as_tensor(ard_weights)
        model.beta_atoms_raw[:Q] = float(inverse_softplus(50.0))
    _set_groups(model, TRUE_GROUPS)
    fit(model, 40)
    return model


class TestWardClusters:
    @pytest.mark.parametrize("seed", range(20))
    def test_clusters_are_the_clusters_of_scipy(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        points = rng.standard_normal((int(rng.integers(2, 25)), int(rng.integers(1, 4))))
        num_clusters = int(rng.integers(1, 5))
        expected = fcluster(linkage(points, "ward"), num_clusters, "maxclust")
        assert same_partition(ward_clusters(points, num_clusters), expected)

    def test_cluster_numbers_follow_the_first_points(self) -> None:
        points = np.array([[5.0], [0.0], [5.1], [0.1], [9.0]])
        np.testing.assert_array_equal(ward_clusters(points, 3), [0, 1, 0, 1, 2])
        np.testing.assert_array_equal(ward_clusters(points, 1), [0, 0, 0, 0, 0])

    def test_more_clusters_than_points_gives_one_cluster_for_each_point(self) -> None:
        np.testing.assert_array_equal(ward_clusters(np.array([[1.0], [1.0], [3.0]]), 5), [0, 1, 2])


class TestDimensionBounds:
    @pytest.mark.parametrize("mask_size", [1, 2])
    @pytest.mark.parametrize("mean", MEANS)
    def test_bounds_with_the_model_hyperparameters_sum_to_the_free_energy(
        self, mask_size: int, mean: type[PsiMeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        model = DPGPLVM(y, Q, M, T, mask_size=mask_size, mean_function=mean, seed=0)
        randomise(model, rng)
        bounds = _DimensionBounds(model)
        with torch.no_grad():
            phi = model.assignments
            values = [phi @ positive(atoms) for atoms in module._atoms(model)]
            pairs = bounds.pairs(values, torch.arange(D))
            diagonal = torch.diagonal(bounds.matrix(values))
            expected = model.free_energy()
        torch.testing.assert_close(pairs.sum(), expected, rtol=1e-10, atol=1e-8)
        torch.testing.assert_close(diagonal, pairs, rtol=1e-10, atol=1e-8)

    @pytest.mark.parametrize("mean", MEANS)
    def test_expected_bounds_of_the_atoms_are_the_mixture_free_energy(
        self, mean: type[PsiMeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        model = DPGPLVM(y, Q, M, T, expectation="mixture", mean_function=mean, seed=0)
        randomise(model, rng)
        with torch.no_grad():
            matrix = _DimensionBounds(model).matrix([positive(atoms) for atoms in module._atoms(model)])
            expected = model.free_energy()
            torch.testing.assert_close((model.assignments.T * matrix).sum(), expected, rtol=1e-10, atol=1e-8)

    def test_local_fit_increases_the_bound_plus_the_prior(self, trained: DPGPLVM) -> None:
        bounds = _DimensionBounds(trained)
        dims = torch.arange(D)
        with torch.no_grad():
            phi = trained.assignments
            start = [phi @ positive(atoms) for atoms in module._atoms(trained)]
        fitted = [positive(raw) for raw in bounds.local_fit(dims)]

        def target(values: list[torch.Tensor]) -> float:
            prior = sum(float(module.log_normal_log_pdf(value).sum()) for value in values)
            with torch.no_grad():
                return float(bounds.pairs(values, dims).sum()) + prior

        assert [tuple(value.shape) for value in fitted] == [(D, Q), (D, 1), (D, 1)]
        assert target(fitted) > target(start)
        assert not any(value.requires_grad for value in fitted)


class TestMoves:
    def test_reassign_moves_a_dimension_to_its_best_group(self, trained: DPGPLVM) -> None:
        rng = np.random.default_rng(0)
        assert not _propose(trained, "reassign", rng)
        wrong = TRUE_GROUPS.copy()
        wrong[0] = 1
        _set_groups(trained, wrong)
        assert _propose(trained, "reassign", rng)
        np.testing.assert_array_equal(_groups(trained), TRUE_GROUPS)

    def test_merge_joins_two_groups(self, trained: DPGPLVM) -> None:
        rng = np.random.default_rng(0)
        assert _propose(trained, "merge", rng)
        assert len(set(_groups(trained).tolist())) == 1
        assert not _propose(trained, "merge", rng)

    def test_split_divides_one_group(self, trained: DPGPLVM) -> None:
        _set_groups(trained, np.zeros(D, dtype=np.int64))
        atoms = [value.detach().clone() for value in module._atoms(trained)]
        assert _propose(trained, "split", np.random.default_rng(0))
        groups = _groups(trained)
        assert sorted(np.bincount(groups)[np.unique(groups)].tolist()) == [D // 2, D // 2]
        assert same_partition(groups, TRUE_GROUPS)
        changed = [not torch.equal(new, old) for new, old in zip(module._atoms(trained), atoms, strict=True)]
        assert all(changed)

    def test_split_needs_a_group_with_two_dimensions_and_a_free_component(self, y: np.ndarray) -> None:
        rng = np.random.default_rng(0)
        model = DPGPLVM(y, Q, M, D, seed=0)
        _set_groups(model, np.arange(D))
        assert not _propose(model, "split", rng)
        model = DPGPLVM(y, Q, M, 2, seed=0)
        _set_groups(model, TRUE_GROUPS)
        assert not _propose(model, "split", rng)

    def test_split_needs_two_different_parts(self, y: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
        model = DPGPLVM(y, Q, M, T, seed=0)
        _set_groups(model, np.zeros(D, dtype=np.int64))
        monkeypatch.setattr(module, "ward_clusters", lambda points, num_clusters: np.zeros(len(points), dtype=np.int64))
        assert not _propose(model, "split", np.random.default_rng(0))

    def test_split_keeps_the_parts_of_the_clusters_if_the_bounds_put_all_dimensions_together(
        self, trained: DPGPLVM, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_groups(trained, np.zeros(D, dtype=np.int64))
        parts = np.array([0, 1] * (D // 2))
        monkeypatch.setattr(module, "ward_clusters", lambda points, num_clusters: parts)
        matrix = _DimensionBounds.matrix

        def one_sided(self: _DimensionBounds, values: list[torch.Tensor]) -> torch.Tensor:
            result = matrix(self, values)
            return torch.stack([result[0] + 1e6, result[1]])

        monkeypatch.setattr(_DimensionBounds, "matrix", one_sided)
        assert _propose(trained, "split", np.random.default_rng(0))
        assert same_partition(_groups(trained), parts)

    def test_rotate_turns_two_latent_dimensions(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, 3, M, T, seed=0)
        before = model.x_mean.detach().clone(), model.x_u.detach().clone()
        assert _propose(model, "rotate", np.random.default_rng(0))
        changed = [bool((model.x_mean[:, q] != before[0][:, q]).any()) for q in range(3)]
        assert sum(changed) == 2
        for new, old in zip((model.x_mean, model.x_u), before, strict=True):
            torch.testing.assert_close(torch.cdist(new, new), torch.cdist(old, old), rtol=1e-10, atol=1e-10)

    def test_rotate_needs_two_latent_dimensions(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, 1, M, T, seed=0)
        before = state_of(model)
        assert not _propose(model, "rotate", np.random.default_rng(0))
        assert_same_state(model, before)

    def test_reset_replaces_the_latent_dimension_with_the_least_relevance(self, trained: DPGPLVM) -> None:
        with torch.no_grad():
            trained.gamma_atoms_raw[:, 1] = -8.0
        before = state_of(trained)
        assert _propose(trained, "reset", np.random.default_rng(1))
        assert torch.equal(trained.x_mean[:, 0], before["x_mean"][:, 0])
        assert not torch.equal(trained.x_mean[:, 1], before["x_mean"][:, 1])
        assert float(trained.x_mean.detach()[:, 1].pow(2).mean()) == pytest.approx(1.0)
        torch.testing.assert_close(
            positive(trained.gamma_atoms_raw.detach()[:, 1]), torch.full((T,), 0.3, dtype=torch.float64)
        )
        torch.testing.assert_close(
            positive(trained.x_covar_raw.detach()[:, 1]), torch.full((N,), 0.3, dtype=torch.float64)
        )

    @pytest.mark.parametrize("name", ["rotate", "reset"])
    def test_latent_moves_need_the_standard_normal_prior(self, name: MoveName, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, latent_prior=GPPrior(np.arange(N, dtype=np.float64)), seed=0)
        before = state_of(model)
        assert not _propose(model, name, np.random.default_rng(0))
        assert_same_state(model, before)

    @pytest.mark.parametrize("name", ["reassign", "merge", "split", "reset"])
    def test_moves_work_with_shared_assignments(self, name: MoveName, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, mask_size=2, seed=0)
        fit(model, 40)
        _set_groups(model, np.array([0, 1, 1, 1]) if name == "reassign" else np.array([0, 0, 1, 1]))
        assert _propose(model, name, np.random.default_rng(0))
        groups = _groups(model)
        assert groups.shape == (D // 2,)
        if name == "merge":
            assert len(set(groups.tolist())) == 1
        logits = model.dp.phi_logits.detach()
        assert name == "reset" or sorted(set(logits.flatten().tolist())) == [0.0, GROUP_LOGIT]

    @pytest.mark.parametrize("name", ["reassign", "merge", "split", "rotate", "reset"])
    def test_moves_work_with_a_mean_function(self, name: MoveName, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, mean_function=LinearMean, seed=0)
        fit(model, 40)
        _set_groups(model, np.repeat([0, 1], [1, D - 1]) if name == "reassign" else TRUE_GROUPS)
        before = state_of(model)
        assert _propose(model, name, np.random.default_rng(0))
        after = state_of(model)
        assert any(not torch.equal(after[key], before[key]) for key in before)
        assert all(bool(torch.isfinite(value).all()) for value in after.values())
        assert math.isfinite(value_of(model))
        if name == "split":
            # The new group has its own weight variances of the mean function.
            groups = sorted(set(_groups(model).tolist()))
            assert len(groups) == 3
            assert module._atoms(model)[-1].shape == (T, Q)


class TestRefine:
    @pytest.mark.parametrize("name", ["merge", "split", "reassign", "rotate", "reset"])
    def test_rejected_move_leaves_the_model_unchanged(
        self, name: MoveName, trained: DPGPLVM, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if name == "reassign":
            wrong = TRUE_GROUPS.copy()
            wrong[0] = 1
            _set_groups(trained, wrong)
        monkeypatch.setattr(module, "MIN_IMPROVEMENT", math.inf)
        before = state_of(trained)
        objective = value_of(trained)
        result = refine(trained, 30, moves=[name], trial_iterations=10, seed=0)
        assert len(result.moves) == 3
        assert all(move.name == name and not move.accepted and move.steps > 0 for move in result.moves)
        assert_same_state(trained, before)
        assert value_of(trained) == objective == result.objective == result.initial_objective
        assert all(parameter.requires_grad for parameter in trained.parameters())

    def test_objective_is_never_higher_after_the_moves(self, trained: DPGPLVM) -> None:
        records: list[Move] = []
        start = value_of(trained)
        result = refine(trained, 120, trial_iterations=20, seed=0, callback=records.append)
        assert isinstance(result, Refinement)
        assert result.initial_objective == start
        assert result.objective <= start
        assert value_of(trained) == result.objective
        assert tuple(records) == result.moves
        assert sum(move.steps for move in records) <= 120
        best = start
        for move in records:
            assert move.accepted == (move.objective < best - module.MIN_IMPROVEMENT)
            best = move.objective if move.accepted else best
        assert best == result.objective

    def test_accepted_move_makes_the_objective_lower(self, trained: DPGPLVM) -> None:
        wrong = TRUE_GROUPS.copy()
        wrong[:2] = 1
        _set_groups(trained, wrong)
        start = value_of(trained)
        result = refine(trained, 20, moves=["reassign"], trial_iterations=20, seed=0)
        assert result.moves[0].accepted
        assert result.objective < start
        np.testing.assert_array_equal(_groups(trained), TRUE_GROUPS)

    def test_failed_training_is_a_rejected_move(self, trained: DPGPLVM, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(*args: object) -> None:
            copy_(trained.x_u, torch.zeros_like(trained.x_u))
            raise torch.linalg.LinAlgError

        monkeypatch.setattr(module, "_lbfgs_steps", fail)
        before = state_of(trained)
        result = refine(trained, 2, moves=["merge"], seed=0)
        assert [(move.accepted, move.steps) for move in result.moves] == [(False, 0), (False, 0)]
        assert all(math.isnan(move.objective) for move in result.moves)
        assert_same_state(trained, before)

    def test_objective_that_is_not_finite_is_a_rejected_move(
        self, trained: DPGPLVM, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def spoil(*args: object) -> None:
            copy_(trained.x_mean, torch.full_like(trained.x_mean, math.nan))

        monkeypatch.setattr(module, "_lbfgs_steps", spoil)
        before = state_of(trained)
        result = refine(trained, 1, moves=["merge"], seed=0)
        assert not result.moves[0].accepted
        assert math.isnan(result.moves[0].objective)
        assert_same_state(trained, before)

    def test_failed_move_counts_as_not_possible(self, trained: DPGPLVM, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(*args: object) -> bool:
            copy_(trained.x_u, torch.zeros_like(trained.x_u))
            raise torch.linalg.LinAlgError

        monkeypatch.setattr(module, "_propose", fail)
        before = state_of(trained)
        result = refine(trained, 50, seed=0)
        assert result.moves == ()
        assert_same_state(trained, before)

    def test_refine_stops_if_no_move_is_possible(self, trained: DPGPLVM) -> None:
        result = refine(trained, 50, moves=["reassign"], seed=0)
        assert result.moves == ()
        assert result.objective == result.initial_objective

    def test_same_seed_gives_the_same_result(self, y: np.ndarray) -> None:
        results = []
        for _ in range(2):
            model = DPGPLVM(y, Q, M, T, seed=0)
            fit(model, 30)
            results.append(refine(model, 40, trial_iterations=10, seed=3))
        assert results[0] == results[1]

    def test_mixture_model_can_use_the_moves(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, expectation="mixture", seed=0)
        fit(model, 30)
        result = refine(model, 50, trial_iterations=10, seed=0)
        assert len(result.moves) > 0
        assert result.objective <= result.initial_objective

    def test_model_with_one_latent_dimension_can_use_the_other_moves(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, 1, M, T, seed=0)
        fit(model, 30)
        result = refine(model, 50, trial_iterations=10, seed=0)
        assert len(result.moves) > 0
        assert "rotate" not in {move.name for move in result.moves}
        assert result.objective <= result.initial_objective

    def test_model_with_a_mean_function_can_use_the_moves(self, y: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
        model = DPGPLVM(y, Q, M, T, mean_function=LinearMean, seed=0)
        fit(model, 30)
        start = value_of(model)
        result = refine(model, 60, trial_iterations=10, seed=0)
        assert len(result.moves) > 0
        assert result.objective <= result.initial_objective == start
        assert value_of(model) == result.objective
        # A rejected move also puts the weight variances of the mean function back.
        monkeypatch.setattr(module, "MIN_IMPROVEMENT", math.inf)
        before = state_of(model)
        rejected = refine(model, 50, trial_iterations=10, seed=1)
        assert len(rejected.moves) == 5
        assert not any(move.accepted for move in rejected.moves)
        assert_same_state(model, before)

    @pytest.mark.parametrize("moves", [[], ["reassign", "swap"]])
    def test_unknown_or_missing_moves_are_an_error(self, moves: list[MoveName], trained: DPGPLVM) -> None:
        with pytest.raises(ValueError, match="Each move must be one of"):
            refine(trained, 10, moves=moves)

    def test_refine_needs_a_dp_gp_lvm(self, y: np.ndarray) -> None:
        with pytest.raises(TypeError, match="refine needs a DPGPLVM"):
            refine(SVIDPGPLVM(y, Q, M, T, seed=0), 10)  # ty: ignore[invalid-argument-type]
