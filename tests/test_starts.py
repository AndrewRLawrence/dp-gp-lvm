"""Tests of the first values of a DP-GP-LVM that come from the data."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import randomise, same_partition
from synthetic import TRUE_GROUPS, two_clear_groups

from dp_gp_lvm import DPGPLVM, BayesianGPLVM, GPPrior, LinearMean, cluster_start, fit
from dp_gp_lvm import starts as module
from dp_gp_lvm._numerics import inverse_positive, positive
from dp_gp_lvm.refinement import _groups
from dp_gp_lvm.starts import START_LOGIT, START_LOGIT_SCALE, _separate_objective

N, D, Q, M, T = 24, 8, 2, 6, 4


@pytest.fixture
def y(rng: np.random.Generator) -> np.ndarray:
    return two_clear_groups(rng)[0]


@pytest.mark.parametrize("mean", [None, LinearMean])
def test_first_part_has_the_objective_of_a_model_with_one_group_for_each_dimension(
    mean: type[LinearMean] | None, y: np.ndarray, rng: np.random.Generator
) -> None:
    twin = DPGPLVM(y, Q, M, D, mean_function=mean, seed=0)
    randomise(twin, rng)
    with torch.no_grad():
        twin.dp.phi_logits.copy_(60.0 * torch.eye(D, dtype=torch.float64))
        expected = twin.objective() - twin.dp.objective()
    model = DPGPLVM(y, Q, M, T, mean_function=mean, seed=0)
    with torch.no_grad():
        for name in ("x_mean", "x_covar_raw", "x_u"):
            getattr(model, name).copy_(getattr(twin, name))
        raw = [value.detach().clone() for value in twin._raw_hyperparameters()]
        result = _separate_objective(model, raw)
    torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-8)


def test_cluster_start_finds_two_clear_groups(y: np.ndarray) -> None:
    model = DPGPLVM(y, Q, M, T, seed=0)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    history: list[float] = []
    result = cluster_start(model, 60, max_groups=2, callback=lambda step, value: history.append(value))
    assert result is model
    assert len(history) == 60
    assert history[-1] < history[0]
    assert same_partition(_groups(model), TRUE_GROUPS)
    assert set(_groups(model).tolist()) == {0, 1}
    after = model.state_dict()
    for name in ("x_mean", "x_covar_raw", "x_u"):
        assert not torch.equal(after[name], before[name])
    for name in ("dp.q_v_a_raw", "dp.q_v_b_raw", "dp.q_alpha_w1_raw", "dp.q_alpha_w2_raw"):
        assert torch.equal(after[name], before[name])
    for name in ("gamma_atoms_raw", "sig_var_atoms_raw", "beta_atoms_raw"):
        assert torch.equal(after[name][2:], before[name][2:])
        assert not torch.equal(after[name][:2], before[name][:2])
    logits, groups = after["dp.phi_logits"], torch.as_tensor(_groups(model))
    expected = START_LOGIT_SCALE * before["dp.phi_logits"]
    expected[torch.arange(D), groups] += START_LOGIT
    torch.testing.assert_close(logits, expected)
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert fit(model, 5)[-1] < np.inf


def test_cluster_start_uses_the_learning_rate(y: np.ndarray) -> None:
    histories: list[list[float]] = [[], []]
    for rate, history in zip((0.01, 0.05), histories, strict=True):
        cluster_start(DPGPLVM(y, Q, M, T, seed=0), 5, rate, callback=lambda _, value, h=history: h.append(value))
    assert histories[0][0] == histories[1][0]
    assert histories[0][1] != histories[1][1]


def test_atoms_are_the_means_of_the_clusters_and_the_largest_cluster_is_first(
    y: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    clusters = np.array([0, 1, 1, 2, 1, 2, 1, 1])
    monkeypatch.setattr(module, "ward_clusters", lambda points, num_clusters: clusters)
    fitted: list[list[torch.Tensor]] = []
    minimise = module.minimise

    def record(objective, parameters, *args, **kwargs):
        parameters = list(parameters)
        fitted.append(parameters[:3])
        return minimise(objective, parameters, *args, **kwargs)

    monkeypatch.setattr(module, "minimise", record)
    model = cluster_start(DPGPLVM(y, Q, M, T, seed=0), 10)
    np.testing.assert_array_equal(_groups(model), [2, 0, 0, 1, 0, 1, 0, 0])
    for atom, value in zip(model._raw_hyperparameters(), fitted[0], strict=True):
        for group, cluster in enumerate((1, 2, 0)):
            torch.testing.assert_close(
                atom[group].detach(), value.detach()[torch.as_tensor(clusters == cluster)].mean(0)
            )


def test_first_hyperparameters_are_the_expected_values_of_the_assignments(
    y: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = DPGPLVM(y, Q, M, T, seed=0)
    randomise(model, np.random.default_rng(3))
    with torch.no_grad():
        phi = torch.softmax(model.dp.phi_logits, dim=-1)
        expected = [phi @ atoms for atoms in model._hyperparameters()]
    first: list[torch.Tensor] = []

    def no_steps(objective, parameters, *args, **kwargs):
        first.extend(value.detach().clone() for value in list(parameters)[:3])
        return []

    monkeypatch.setattr(module, "minimise", no_steps)
    cluster_start(model, 10)
    for value, target in zip(first, expected, strict=True):
        torch.testing.assert_close(positive(value), target)
        torch.testing.assert_close(inverse_positive(target), value)


@pytest.mark.parametrize(("truncation_level", "max_groups", "num_groups"), [(2, 4, 2), (6, 3, 3), (6, 9, 4)])
def test_number_of_groups_has_three_limits(
    y: np.ndarray, truncation_level: int, max_groups: int, num_groups: int
) -> None:
    model = cluster_start(DPGPLVM(y, Q, M, truncation_level, mask_size=2, seed=0), 10, max_groups=max_groups)
    groups = _groups(model)
    assert groups.shape == (D // 2,)
    assert sorted(set(groups.tolist())) == list(range(num_groups))
    assert np.all(np.diff(np.bincount(groups)) <= 0)


def test_cluster_start_works_with_a_time_prior(y: np.ndarray) -> None:
    model = DPGPLVM(y, Q, M, T, latent_prior=GPPrior(np.arange(N, dtype=np.float64)), seed=0)
    before = [parameter.detach().clone() for parameter in model.latent_prior.parameters()]
    history: list[float] = []
    cluster_start(model, 20, callback=lambda step, value: history.append(value))
    assert history[-1] < history[0]
    assert len(before) > 0
    assert any(not torch.equal(new, old) for new, old in zip(model.latent_prior.parameters(), before, strict=True))


def test_cluster_start_works_with_a_mean_function(y: np.ndarray) -> None:
    model = DPGPLVM(y, Q, M, T, mean_function=LinearMean, seed=0)
    assert model.mean_atoms_raw is not None
    before = {name: value.detach().clone() for name, value in model.mean_atoms_raw.items()}
    history: list[float] = []
    cluster_start(model, 20, callback=lambda step, value: history.append(value))
    assert history[-1] < history[0]
    groups = sorted(set(_groups(model).tolist()))
    assert len(model._raw_hyperparameters()) == 5
    for name, value in model.mean_atoms_raw.items():
        # Each group has the mean of the fitted weight variances of its cluster. The other DP atoms do not change.
        assert not torch.equal(value.detach()[groups], before[name][groups])
        torch.testing.assert_close(value.detach()[len(groups) :], before[name][len(groups) :])
    assert fit(model, 5)[-1] < np.inf


def test_cluster_start_needs_a_dp_gp_lvm_and_positive_integers(y: np.ndarray) -> None:
    with pytest.raises(TypeError, match="cluster_start needs a DPGPLVM"):
        cluster_start(BayesianGPLVM(y, Q, M, seed=0))  # ty: ignore[invalid-argument-type]
    model = DPGPLVM(y, Q, M, T, seed=0)
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        cluster_start(model, 0)
    with pytest.raises(ValueError, match="max_groups must be a positive integer"):
        cluster_start(model, 10, max_groups=0)
