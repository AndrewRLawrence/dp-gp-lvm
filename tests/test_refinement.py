"""Tests of the moves on a trained DP-GP-LVM: the bound of each dimension, each move, and the trial loop."""

from __future__ import annotations

import copy
import functools
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from helpers import copy_, randomise, same_partition
from scipy.cluster.hierarchy import fcluster, linkage
from synthetic import TRUE_GROUPS, two_clear_groups

from dp_gp_lvm import (
    DPGPLVM,
    SVIDPGPLVM,
    ARDLinearKernel,
    ARDRBFKernel,
    BayesianGPLVM,
    ConstantMean,
    GaussianLikelihood,
    GPPrior,
    LinearMean,
    Move,
    PoissonLikelihood,
    Refinement,
    SumKernel,
    fit,
    refine,
)
from dp_gp_lvm import refinement as module
from dp_gp_lvm._numerics import inverse_softplus, positive
from dp_gp_lvm.distributions import log_normal_prior
from dp_gp_lvm.means import MeanFunction, PsiMeanFunction
from dp_gp_lvm.refinement import (
    GROUP_LOGIT,
    MoveName,
    RefinableModel,
    _ard_atoms,
    _bounds,
    _DimensionBounds,
    _groups,
    _propose,
    _set_groups,
    _SVIDimensionBounds,
    ward_clusters,
)
from dp_gp_lvm.svi._bound import sample_points

N, D, Q, M, T = 24, 8, 2, 6, 4
MEANS = [None, ConstantMean, LinearMean]


def state_of(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def assert_same_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name


def value_of(model: RefinableModel) -> float:
    """Return the objective that decides a trial: ``evaluate()`` for an SVI model."""
    with torch.no_grad():
        return float(model.evaluate() if isinstance(model, SVIDPGPLVM) else model.objective())


def svi(y: np.ndarray, q: int = Q, **kwargs: object) -> SVIDPGPLVM:
    return SVIDPGPLVM(y, q, M, T, seed=0, num_samples=4, **kwargs)  # ty: ignore[invalid-argument-type]


def make(kind: str, y: np.ndarray, q: int = Q, **kwargs: object) -> RefinableModel:
    """Return an untrained model of one of the two kinds that ``refine`` can change."""
    if kind == "svi":
        return svi(y, q, **kwargs)
    return DPGPLVM(y, q, M, T, seed=0, **kwargs)  # ty: ignore[invalid-argument-type]


def train(model: RefinableModel, steps: int) -> None:
    fit(model, steps, inducing="after-adam" if isinstance(model, SVIDPGPLVM) else None)


each_kind = pytest.mark.parametrize("kind", ["collapsed", "svi"])
collapsed_only = pytest.mark.parametrize("trained", ["collapsed"], indirect=True)
svi_only = pytest.mark.parametrize("trained", ["svi"], indirect=True)


def inducing_gradient(model: SVIDPGPLVM) -> float:
    """Return the largest absolute gradient of the objective with respect to the parameters of q(U)."""
    gradients = torch.autograd.grad(model.objective(), (model.u_mean, model.u_tril_raw))
    return max(float(gradient.abs().max()) for gradient in gradients)


class BiasedGaussian(GaussianLikelihood):
    """A Gaussian likelihood for data that do not have zero mean: the model adds a bias to the function values."""

    def initial_bias(self, y: np.ndarray) -> np.ndarray:
        return np.nanmean(y, axis=0)


@pytest.fixture
def data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return two_clear_groups(rng)


@pytest.fixture
def y(data: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return data[0]


@functools.cache
def trained_model(kind: str) -> RefinableModel:
    """A model near an optimum with the true groups: it starts at the true latent points and trains for some steps."""
    y, x = two_clear_groups(np.random.default_rng(1234))
    model = make(kind, y)
    ard_weights = inverse_softplus(1.0) * np.eye(Q) + inverse_softplus(0.01) * (1.0 - np.eye(Q))
    with torch.no_grad():
        model.x_mean.copy_(torch.as_tensor(x))
        model.x_covar_raw.fill_(-4.0)
        model.x_u.copy_(torch.as_tensor(x[:M]))
        _ard_atoms(model)[0][:Q] = torch.as_tensor(ard_weights)
        model._raw_hyperparameters()[2][:Q] = float(inverse_softplus(50.0))  # The noise precision.
    _set_groups(model, TRUE_GROUPS)
    train(model, 40)
    return model


@pytest.fixture(params=["collapsed", "svi"])
def trained(request: pytest.FixtureRequest) -> RefinableModel:
    return copy.deepcopy(trained_model(request.param))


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
        bounds = _bounds(model)
        with torch.no_grad():
            phi = model.assignments
            values = [phi @ atoms for atoms in model._hyperparameters()]
            pairs = bounds.pairs(values, torch.arange(D))
            diagonal = torch.diagonal(bounds.matrix(values))
            expected = model.free_energy()
            residuals = model.y_train - model.predict_observations(model.latent_mean, model.latent_variance)[0]
            np.testing.assert_allclose(bounds.residuals(), residuals.numpy(), rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(pairs.sum(), expected, rtol=1e-10, atol=1e-8)
        torch.testing.assert_close(diagonal, pairs, rtol=1e-10, atol=1e-8)

    @pytest.mark.parametrize("mean", MEANS)
    def test_expected_bounds_of_the_atoms_are_the_mixture_free_energy(
        self, mean: type[PsiMeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        model = DPGPLVM(y, Q, M, T, expectation="mixture", mean_function=mean, seed=0)
        randomise(model, rng)
        with torch.no_grad():
            matrix = _bounds(model).matrix(model._hyperparameters())
            expected = model.free_energy()
            torch.testing.assert_close((model.assignments.T * matrix).sum(), expected, rtol=1e-10, atol=1e-8)


class TestSVIDimensionBounds:
    @pytest.mark.parametrize("mask_size", [1, 2])
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize("mean", MEANS)
    def test_bounds_with_the_model_hyperparameters_sum_to_the_bound_at_the_optimum(
        self, mask_size: int, missing: bool, mean: type[MeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = svi(y, mask_size=mask_size, mean_function=mean)
        randomise(model, rng)
        bounds = _SVIDimensionBounds(model)
        with torch.no_grad():
            phi = model.assignments
            values = [phi @ atoms for atoms in model._hyperparameters()]
            pairs = bounds.pairs(values, torch.arange(D))
            diagonal = torch.diagonal(bounds.matrix(values))
            model.optimise_inducing_distribution()
            expected = model.elbo() + model.kl_divergence() - model.prior_terms()
        torch.testing.assert_close(pairs.sum(), expected, rtol=1e-10, atol=1e-8)
        torch.testing.assert_close(diagonal, pairs, rtol=1e-10, atol=1e-8)

    def test_bounds_use_the_bias_of_the_model(self, y: np.ndarray, rng: np.random.Generator) -> None:
        model = svi(y + 3.0, likelihood=BiasedGaussian())
        randomise(model, rng)
        assert model.bias is not None
        with torch.no_grad():
            values = [model.assignments @ atoms for atoms in model._hyperparameters()]
            pairs = _SVIDimensionBounds(model).pairs(values, torch.arange(D))
            model.optimise_inducing_distribution()
            expected = model.elbo() + model.kl_divergence() - model.prior_terms()
        torch.testing.assert_close(pairs.sum(), expected, rtol=1e-10, atol=1e-8)

    def test_bounds_hold_the_latent_points_and_the_samples(self, y: np.ndarray, rng: np.random.Generator) -> None:
        model = svi(y)
        bounds = _SVIDimensionBounds(model)
        with torch.no_grad():
            values = model._hyperparameters()
            expected = bounds.matrix(values)
            randomise(model, rng)
            assert torch.equal(bounds.matrix(values), expected)
        assert expected.shape == (T, D)

    @pytest.mark.parametrize("likelihood", [None, BiasedGaussian()])
    @pytest.mark.parametrize("missing", [False, True])
    def test_residuals_are_the_data_minus_the_mean_prediction(
        self, likelihood: GaussianLikelihood | None, missing: bool, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = svi(y, likelihood=likelihood)
        randomise(model, rng)
        with torch.no_grad():
            residuals = _SVIDimensionBounds(model).residuals()
            model.optimise_inducing_distribution()
            samples = model.base_samples
            assert samples is not None
            points = sample_points(model.latent_mean, model.latent_variance, samples)
            prediction = model._biased_function_moments(points)[0].reshape(D, -1, N).mean(dim=1).T
            expected = torch.nan_to_num(model.y_train - prediction, nan=0.0)
        np.testing.assert_allclose(residuals, expected.numpy(), rtol=1e-9, atol=1e-9)


def test_local_fit_increases_the_bound_plus_the_prior(trained: RefinableModel) -> None:
    bounds, dims = _bounds(trained), torch.arange(D)
    with torch.no_grad():
        phi = trained.assignments
        start = [phi @ atoms for atoms in trained._hyperparameters()]
    fitted = [positive(raw) for raw in bounds.local_fit(dims)]

    def target(values: list[torch.Tensor]) -> float:
        prior = float(log_normal_prior(values))
        with torch.no_grad():
            return float(bounds.pairs(values, dims).sum()) + prior

    assert [tuple(value.shape) for value in fitted] == [(D, Q), (D, 1), (D, 1)]
    assert target(fitted) > target(start)
    assert not any(value.requires_grad for value in fitted)


class TestMoves:
    def test_reassign_moves_a_dimension_to_its_best_group(self, trained: RefinableModel) -> None:
        rng, before = np.random.default_rng(0), state_of(trained)
        assert not _propose(trained, "reassign", rng)
        assert_same_state(trained, before)
        wrong = TRUE_GROUPS.copy()
        wrong[0] = 1
        _set_groups(trained, wrong, np.arange(D) == 0)
        assert _propose(trained, "reassign", rng)
        np.testing.assert_array_equal(_groups(trained), TRUE_GROUPS)
        if isinstance(trained, SVIDPGPLVM):
            # Only the assignment that moves changes: the others can be mixed.
            logits = trained.dp.phi_logits.detach()
            assert torch.equal(logits[1:], before["dp.phi_logits"][1:])
            assert logits[0].tolist() == [GROUP_LOGIT, 0.0, 0.0, 0.0]

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("expectation", ["plug_in", "mixture"])
    def test_reassign_finds_the_best_group_of_each_dimension(
        self, expectation: str, seed: int, y: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No other group of one dimension gives a lower objective. The terms of the DP are a part of it."""
        monkeypatch.setattr(module, "GROUP_LOGIT", 60.0)  # A group then has the probability 1.
        model = make("collapsed", y, expectation=expectation)
        randomise(model, np.random.default_rng(seed))
        with torch.no_grad():
            for atoms in model._raw_hyperparameters():  # The components are almost equal, so the DP terms are large.
                atoms.copy_(atoms[:1] + 0.02 * (atoms - atoms[:1]))
        _set_groups(model, np.arange(D) % T)
        assert _propose(model, "reassign", np.random.default_rng(0))
        best, objective = _groups(model), value_of(model)
        for dim, group in itertools.product(range(D), range(T)):
            _set_groups(model, np.where(np.arange(D) == dim, group, best))
            assert value_of(model) >= objective - 1e-9

    def test_terms_of_an_assignment_are_its_part_of_the_lower_bound(
        self, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        """The change of one mixed assignment changes the objective by the change of its terms."""
        model = svi(y)
        randomise(model, rng)
        objectives, terms = [], []
        for logits in ([1.0, 0.0, 0.5, -1.0], [-1.0, 2.0, 0.0, 0.5]):
            with torch.no_grad():
                model.dp.phi_logits[3] = torch.tensor(logits)
                model.optimise_inducing_distribution()
                objectives.append(float(model.objective()))
                terms.append(float(module._present_terms(model, _bounds(model)).sum()))
        assert objectives[0] - objectives[1] == pytest.approx(terms[1] - terms[0], rel=1e-6)

    @svi_only
    def test_reassign_keeps_a_mixed_assignment_that_is_better_than_each_group(
        self, trained: SVIDPGPLVM, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Components 0 and 2 get the same hyperparameters. An assignment with half of its mass on each has the bound
        # of one of them, and the entropy of the assignment in addition. Component 2 has a small penalty, so rounding
        # does not decide between the two components.
        penalty = torch.tensor([0.0, 0.0, -1e-6, 0.0], dtype=torch.float64)
        monkeypatch.setattr(module, "_stick_terms", lambda model: penalty)
        with torch.no_grad():
            for atoms in trained._raw_hyperparameters():
                atoms[2] = atoms[0]
            trained.dp.phi_logits[0] = torch.tensor([12.0, 0.0, 12.1, 0.0], dtype=torch.float64)
        before = state_of(trained)
        np.testing.assert_array_equal(_groups(trained), [2, 0, 0, 0, 1, 1, 1, 1])
        assert not _propose(trained, "reassign", np.random.default_rng(0))
        assert_same_state(trained, before)

    def test_merge_joins_two_groups(self, trained: RefinableModel) -> None:
        rng = np.random.default_rng(0)
        before = trained.dp.phi_logits.detach().clone()
        assert _propose(trained, "merge", rng)
        groups = _groups(trained)
        assert len(set(groups.tolist())) == 1
        if isinstance(trained, SVIDPGPLVM):
            logits, kept = trained.dp.phi_logits.detach(), np.equal(TRUE_GROUPS, groups[0])
            assert torch.equal(logits[kept], before[kept])
            assert sorted(set(logits[~kept].flatten().tolist())) == [0.0, GROUP_LOGIT]
        assert not _propose(trained, "merge", rng)

    def test_merge_prefers_groups_with_the_same_hyperparameters(
        self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "MERGE_SCALE", 1.0)
        with torch.no_grad():
            for atoms in trained._raw_hyperparameters():
                atoms[2] = atoms[0]
        for seed in range(5):
            _set_groups(trained, np.array([0, 0, 2, 2, 1, 1, 1, 1]))
            assert _propose(trained, "merge", np.random.default_rng(seed))
            assert same_partition(_groups(trained), TRUE_GROUPS)

    def test_split_divides_one_group(self, trained: RefinableModel) -> None:
        _set_groups(trained, np.zeros(D, dtype=np.int64))
        with torch.no_grad():
            trained.dp.phi_logits[:, [1, 3]] = 1.0  # The new group is the free component with the least probability.
        assert _propose(trained, "split", np.random.default_rng(0))
        groups = _groups(trained)
        assert same_partition(groups, TRUE_GROUPS)
        assert set(groups.tolist()) == {0, 2}

    def test_split_gives_each_part_the_mean_of_its_own_fits(
        self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_groups(trained, np.zeros(D, dtype=np.int64))
        fits = [torch.arange(D).double()[:, None].expand_as(atoms[[0] * D]) for atoms in trained._raw_hyperparameters()]
        monkeypatch.setattr(module._Bounds, "local_fit", lambda self, dims: fits)
        monkeypatch.setattr(module, "ward_clusters", lambda points, num_clusters: TRUE_GROUPS)
        assert _propose(trained, "split", np.random.default_rng(0))
        for atoms in trained._raw_hyperparameters():
            assert {1.5, 5.5} <= set(atoms[:, 0].tolist())  # The dimensions 0 to 3, and 4 to 7.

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

    def test_split_puts_each_dimension_in_the_part_with_the_higher_bound(
        self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_groups(trained, np.zeros(D, dtype=np.int64))
        parts = np.array([1, *TRUE_GROUPS[1:]])  # The clusters put dimension 0 in the wrong part.
        monkeypatch.setattr(module, "ward_clusters", lambda points, num_clusters: parts)
        assert _propose(trained, "split", np.random.default_rng(0))
        groups = _groups(trained)
        assert same_partition(groups, TRUE_GROUPS)
        with torch.no_grad():
            bounds = _bounds(trained).matrix(trained._hyperparameters())
        used = np.unique(groups)
        np.testing.assert_array_equal(used[bounds[used].argmax(dim=0)], groups)

    @collapsed_only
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

    def test_split_moves_only_the_assignments_of_one_group(self, y: np.ndarray) -> None:
        model = svi(y)
        train(model, 20)
        # Only group 0 has two observed dimensions or more, so the move divides it.
        _set_groups(model, np.array([0, 0, 0, 0, 0, 0, 0, 1]))
        with torch.no_grad():
            model.dp.phi_logits[7] += 0.5
        before = model.dp.phi_logits.detach().clone()
        assert _propose(model, "split", np.random.default_rng(0))
        logits = model.dp.phi_logits.detach()
        assert torch.equal(logits[7], before[7])
        assert sorted(set(logits[:7].flatten().tolist())) == [0.0, GROUP_LOGIT]
        assert len(set(_groups(model)[:7].tolist())) == 2

    @each_kind
    def test_rotate_turns_two_latent_dimensions(self, kind: str, y: np.ndarray, rng: np.random.Generator) -> None:
        model = make(kind, y, 3)
        values = [model.x_mean, model.x_u, model.x_covar_raw, *_ard_atoms(model)]
        for value in values[2:]:
            copy_(value, torch.as_tensor(rng.standard_normal(value.shape)))
        before = [value.detach().clone() for value in values]
        assert _propose(model, "rotate", np.random.default_rng(0))
        turn = torch.linalg.lstsq(before[0], model.x_mean.detach()).solution
        torch.testing.assert_close(turn.T @ turn, torch.eye(3, dtype=torch.float64))
        assert sorted(turn.diagonal().tolist())[1] < 0.99 < sorted(turn.diagonal().tolist())[2]
        torch.testing.assert_close(model.x_u.detach(), before[1] @ turn)
        for new, old in zip(values[2:], before[2:], strict=True):  # The variances and the ARD weights.
            torch.testing.assert_close(positive(new.detach()), positive(old) @ turn.square())

    @each_kind
    def test_rotate_needs_two_latent_dimensions(self, kind: str, y: np.ndarray) -> None:
        model = make(kind, y, 1)
        before = state_of(model)
        assert not _propose(model, "rotate", np.random.default_rng(0))
        assert_same_state(model, before)

    @pytest.mark.parametrize("ard_weight", [1e-3, 10.0])
    @pytest.mark.parametrize(("kind", "missing"), [("collapsed", False), ("svi", False), ("svi", True)])
    def test_reset_replaces_the_latent_dimension_with_the_least_relevance(
        self, kind: str, missing: bool, ard_weight: float, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        """A latent dimension with a small ARD weight is not relevant, or one with a small variance."""
        model = make(kind, np.where(rng.random(y.shape) < 0.2, np.nan, y) if missing else y)
        train(model, 20)
        with torch.no_grad():
            _ard_atoms(model)[0][:, 1] = float(inverse_softplus(ard_weight))
            if ard_weight > 1.0:
                model.x_mean[:, 1] *= 1e-3
        before = state_of(model)
        assert _propose(model, "reset", np.random.default_rng(1))
        assert torch.equal(model.x_mean[:, 0], before["x_mean"][:, 0])
        assert not torch.equal(model.x_mean[:, 1], before["x_mean"][:, 1])
        assert float(model.x_mean.detach()[:, 1].pow(2).mean()) == pytest.approx(1.0)
        assert float(model.x_mean.detach()[:, 1].mean()) == pytest.approx(0.0, abs=1e-12)
        nearest = torch.cdist(before["x_u"], before["x_mean"]).argmin(dim=1)
        assert torch.equal(model.x_u[:, 1], model.x_mean[nearest, 1])
        for raw in (_ard_atoms(model)[0], model.x_covar_raw):
            value = positive(raw.detach()[:, 1])
            torch.testing.assert_close(value, torch.full_like(value, 0.3))

    @pytest.mark.parametrize("name", ["rotate", "reset"])
    def test_latent_moves_change_the_ard_weights_of_each_kernel_of_a_combination(
        self, name: MoveName, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        model = svi(y, kernel=SumKernel.of(ARDRBFKernel, ARDLinearKernel))
        assert [tuple(atoms.shape) for atoms in _ard_atoms(model)] == [(T, Q), (T, Q)]
        for atoms in _ard_atoms(model):
            copy_(atoms, torch.as_tensor(rng.standard_normal((T, Q))))
        before = [atoms.detach().clone() for atoms in _ard_atoms(model)]
        assert _propose(model, name, np.random.default_rng(0))
        assert not any(torch.equal(new, old) for new, old in zip(_ard_atoms(model), before, strict=True))
        assert math.isfinite(value_of(model))

    @each_kind
    @pytest.mark.parametrize("name", ["rotate", "reset"])
    def test_latent_moves_need_the_standard_normal_prior(self, kind: str, name: MoveName, y: np.ndarray) -> None:
        model = make(kind, y, latent_prior=GPPrior(np.arange(N, dtype=np.float64)))
        before = state_of(model)
        assert not _propose(model, name, np.random.default_rng(0))
        assert_same_state(model, before)

    @each_kind
    @pytest.mark.parametrize("name", ["reassign", "merge", "split", "reset"])
    def test_moves_work_with_shared_assignments(self, kind: str, name: MoveName, y: np.ndarray) -> None:
        model = make(kind, y, mask_size=2)
        train(model, 20)
        _set_groups(model, np.array([0, 1, 1, 1]) if name == "reassign" else np.array([0, 0, 1, 1]))
        assert _propose(model, name, np.random.default_rng(0))
        groups = _groups(model)
        assert groups.shape == (D // 2,)
        if name == "merge":
            assert len(set(groups.tolist())) == 1
        assert name == "reset" or sorted(set(model.dp.phi_logits.flatten().tolist())) == [0.0, GROUP_LOGIT]
        assert math.isfinite(value_of(model))

    @each_kind
    @pytest.mark.parametrize("name", ["reassign", "merge", "split", "rotate", "reset"])
    def test_moves_work_with_a_mean_function(self, kind: str, name: MoveName, y: np.ndarray) -> None:
        model = make(kind, y, mean_function=LinearMean)
        train(model, 20)
        _set_groups(model, np.repeat([0, 1], [1, D - 1]) if name == "reassign" else TRUE_GROUPS)
        before = state_of(model)
        assert _propose(model, name, np.random.default_rng(0))
        after = state_of(model)
        assert any(not torch.equal(after[key], before[key]) for key in before)
        assert all(bool(torch.isfinite(value).all()) for value in after.values())
        assert name != "split" or len(set(_groups(model).tolist())) == 3
        if isinstance(model, SVIDPGPLVM):
            model.optimise_inducing_distribution()
        assert math.isfinite(value_of(model))


class TestRefine:
    @pytest.mark.parametrize("name", ["merge", "split", "reassign", "rotate", "reset"])
    def test_rejected_move_leaves_the_model_unchanged(
        self, name: MoveName, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if name == "reassign":
            wrong = TRUE_GROUPS.copy()
            wrong[0] = 1
            _set_groups(trained, wrong)
        monkeypatch.setattr(module, "MIN_IMPROVEMENT", math.inf)
        before, objective = state_of(trained), value_of(trained)
        generator = trained._generator.get_state() if isinstance(trained, SVIDPGPLVM) else None
        result = refine(trained, 30, moves=[name], trial_iterations=10, seed=0)
        assert len(result.moves) == 3
        assert all(move.name == name and not move.accepted and move.steps > 0 for move in result.moves)
        assert_same_state(trained, before)
        assert value_of(trained) == objective == result.objective == result.initial_objective
        assert all(parameter.requires_grad for parameter in trained.parameters())
        if isinstance(trained, SVIDPGPLVM):
            # The state has all parameters and all buffers: also q(U), which each training step of a trial changes.
            assert set(before) == {name for name, _ in (*trained.named_parameters(), *trained.named_buffers())}
            assert generator is not None
            assert torch.equal(trained._generator.get_state(), generator)

    @pytest.mark.parametrize(
        ("kind", "options"),
        [
            ("collapsed", {}),
            ("collapsed", {"expectation": "mixture"}),
            ("collapsed", {"mean_function": LinearMean}),
            ("collapsed", {"q": 1}),
            ("svi", {}),
            ("svi", {"mean_function": LinearMean}),
            ("svi", {"mask_size": 2}),
            ("svi", {"kernel": SumKernel.of(ARDRBFKernel, ARDLinearKernel)}),
        ],
    )
    def test_objective_is_never_higher_after_the_moves(
        self, kind: str, options: dict[str, Any], y: np.ndarray, rng: np.random.Generator
    ) -> None:
        if kind == "svi" and not options:  # Only the SVI models can have missing values in the training data.
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = make(kind, y, **options)
        train(model, 20)
        records: list[Move] = []
        start = value_of(model)
        result = refine(model, 60, trial_iterations=10, seed=0, callback=records.append)
        assert isinstance(result, Refinement)
        assert result.initial_objective == start
        assert value_of(model) == result.objective <= start
        assert tuple(records) == result.moves
        assert 0 < sum(move.steps for move in records) <= 60
        best = start
        for move in records:
            assert move.accepted == (move.objective < best - module.MIN_IMPROVEMENT)
            best = move.objective if move.accepted else best
        assert best == result.objective
        assert all(parameter.requires_grad for parameter in model.parameters())

    def test_accepted_move_makes_the_objective_lower(self, trained: RefinableModel) -> None:
        wrong = TRUE_GROUPS.copy()
        wrong[:2] = 1
        _set_groups(trained, wrong)
        if isinstance(trained, SVIDPGPLVM):
            trained.optimise_inducing_distribution()
        start = value_of(trained)
        result = refine(trained, 40, moves=["reassign", "train"], trial_iterations=20, seed=0)
        assert [(move.name, move.accepted) for move in result.moves] == [("reassign", True), ("train", True)]
        assert result.moves[1].objective < result.moves[0].objective < start
        assert value_of(trained) == result.objective
        np.testing.assert_array_equal(_groups(trained), TRUE_GROUPS)

    def test_failed_training_is_a_rejected_move(self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch) -> None:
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
        self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def spoil(*args: object) -> None:
            copy_(trained.x_mean, torch.full_like(trained.x_mean, math.nan))

        monkeypatch.setattr(module, "_lbfgs_steps", spoil)
        before = state_of(trained)
        result = refine(trained, 1, moves=["merge"], seed=0)
        assert not result.moves[0].accepted
        assert math.isnan(result.moves[0].objective)
        assert_same_state(trained, before)

    def test_failed_move_counts_as_not_possible(self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(*args: object) -> bool:
            copy_(trained.x_u, torch.zeros_like(trained.x_u))
            raise torch.linalg.LinAlgError

        monkeypatch.setattr(module, "_propose", fail)
        before = state_of(trained)
        result = refine(trained, 50, seed=0)
        assert result.moves == ()
        assert_same_state(trained, before)

    def test_refine_stops_if_no_move_is_possible(self, trained: RefinableModel) -> None:
        result = refine(trained, 50, moves=["reassign"], seed=0)
        assert result.moves == ()
        assert result.objective == result.initial_objective

    @each_kind
    def test_same_seed_gives_the_same_result(self, kind: str, y: np.ndarray) -> None:
        results = []
        for _ in range(2):
            model = make(kind, y)
            train(model, 20)
            results.append(refine(model, 40, trial_iterations=10, seed=3))
        assert results[0] == results[1]
        assert len(results[0].moves) > 0

    def test_train_continues_the_training_after_a_kept_move(
        self, y: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A move that changes nothing: each trial is only training, and the model is not at an optimum.
        monkeypatch.setattr(module, "_propose", lambda *args: True)
        model = DPGPLVM(y, Q, M, T, seed=0)
        fit(model, 10)
        start = value_of(model)
        result = refine(model, 40, moves=["rotate", "train", "train"], trial_iterations=10, seed=0)
        # The second "train" of each round is not possible: no move was kept after the first one.
        assert [(move.name, move.accepted, move.steps) for move in result.moves] == [
            ("rotate", True, 10),
            ("train", True, 10),
            ("rotate", True, 10),
            ("train", True, 10),
        ]
        assert value_of(model) == result.objective < start

    def test_train_is_not_possible_without_a_kept_move(
        self, trained: RefinableModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert refine(trained, 50, moves=["train"], seed=0).moves == ()
        monkeypatch.setattr(module, "MIN_IMPROVEMENT", math.inf)
        result = refine(trained, 30, moves=["merge", "train"], trial_iterations=10, seed=0)
        assert [move.name for move in result.moves] == ["merge"] * 3

    @collapsed_only
    @pytest.mark.parametrize("moves", [[], ["reassign", "swap"]])
    def test_unknown_or_missing_moves_are_an_error(self, moves: list[MoveName], trained: DPGPLVM) -> None:
        with pytest.raises(ValueError, match="Each move must be one of"):
            refine(trained, 10, moves=moves)

    def test_refine_needs_a_dp_gp_lvm(self, y: np.ndarray) -> None:
        with pytest.raises(TypeError, match="needs a DPGPLVM or an SVIDPGPLVM"):
            refine(BayesianGPLVM(y, Q, M, seed=0), 10)  # ty: ignore[invalid-argument-type]


class TestSVIRefine:
    """The behaviour that only the SVI model has: q(U), the samples of ``evaluate()``, and the likelihood."""

    def test_default_moves_have_train_after_each_other_move(self, trained: RefinableModel) -> None:
        assert module.SVI_DEFAULT_MOVES[::2] == module.DEFAULT_MOVES
        assert set(module.SVI_DEFAULT_MOVES[1::2]) == {"train"}
        result = refine(trained, 300, trial_iterations=20, seed=0)
        names = [move.name for move in result.moves]
        if isinstance(trained, DPGPLVM):
            assert set(names) <= set(module.DEFAULT_MOVES)
            return
        assert "train" in names
        assert set(names) <= set(module.SVI_DEFAULT_MOVES)
        # A trial of "train" is there only if a different move was kept after the last one.
        kept = False
        for move in result.moves:
            if move.name == "train":
                assert kept
                kept = False
            else:
                kept = kept or move.accepted

    def test_training_steps_of_a_trial_hold_q_u_at_its_optimum(
        self, y: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = svi(y)
        fit(model, 10, inducing="gradient")
        assert inducing_gradient(model) > 1e-3
        calls: list[bool] = []
        objective = model.optimal_objective

        def counted() -> torch.Tensor:
            calls.append(model.u_mean.requires_grad)
            return objective()

        monkeypatch.setattr(model, "optimal_objective", counted)
        # A move that changes nothing: the trial is only training.
        monkeypatch.setattr(module, "_propose", lambda *args: True)
        result = refine(model, 10, moves=["rotate"], seed=0)
        assert result.moves[0].accepted
        assert inducing_gradient(model) < 1e-9
        # Each evaluation of a training step is at the optimum of q(U), and the optimiser does not change q(U).
        assert len(calls) > result.moves[0].steps
        assert not any(calls)
        assert model.u_mean.requires_grad
        assert model.u_tril_raw.requires_grad

    def test_evaluate_decides_and_not_the_training_objective(
        self, y: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = svi(y)
        train(model, 10)
        before = state_of(model)
        with torch.no_grad():
            start = float(model.objective())
        # The training steps make the training objective lower. With a constant result of evaluate(), no trial stays.
        monkeypatch.setattr(SVIDPGPLVM, "evaluate", lambda self: torch.tensor(1.0, dtype=torch.float64))
        history: list[float] = []
        steps = module._lbfgs_steps

        def recorded(objective: object, parameters: object, count: object, record: Callable[[float], None]) -> None:
            steps(objective, parameters, count, lambda value: (history.append(value), record(value))[1])  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(module, "_lbfgs_steps", recorded)
        monkeypatch.setattr(module, "_propose", lambda *args: True)
        result = refine(model, 10, moves=["rotate"], seed=0)
        assert min(history) < start - 1.0
        assert result.moves == (Move("rotate", accepted=False, objective=1.0, steps=10),)
        assert_same_state(model, before)

    @svi_only
    def test_frozen_q_u_stays_frozen(self, trained: SVIDPGPLVM) -> None:
        trained.u_mean.requires_grad_(False)
        result = refine(trained, 10, moves=["rotate"], seed=0)
        assert len(result.moves) == 1
        assert not trained.u_mean.requires_grad
        assert trained.u_tril_raw.requires_grad

    @svi_only
    def test_q_u_takes_gradients_again_after_an_error(self, trained: SVIDPGPLVM) -> None:
        def fail(move: Move) -> None:
            raise RuntimeError(move.name)

        with pytest.raises(RuntimeError, match="rotate"):
            refine(trained, 10, moves=["rotate"], seed=0, callback=fail)
        assert trained.u_mean.requires_grad
        assert trained.u_tril_raw.requires_grad

    def test_other_likelihood_is_an_error(self, y: np.ndarray) -> None:
        model = svi(np.round(np.exp(y)), likelihood=PoissonLikelihood())
        with pytest.raises(ValueError, match="needs an SVIDPGPLVM with the Gaussian likelihood"):
            refine(model, 10)

    def test_new_samples_for_each_evaluation_are_an_error(self, y: np.ndarray) -> None:
        with pytest.raises(ValueError, match="needs an SVIDPGPLVM with fixed samples"):
            refine(svi(y, sampling="fresh"), 10)
