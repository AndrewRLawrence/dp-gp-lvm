"""Tests of the model bounds: oracles, identities from the paper, gradients, and input checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import oracles
import pytest
import torch
from helpers import copy_, gradcheck_module, kernel_columns, randomise
from synthetic import smooth_data

from dp_gp_lvm import DPGPLVM, MRD, SVIDPGPLVM, SVIMRD, ARDRBFKernel, BayesianGPLVM, SVIBayesianGPLVM, fit
from dp_gp_lvm._bound import View
from dp_gp_lvm._numerics import inverse_softplus, positive
from dp_gp_lvm.distributions import log_normal_prior
from dp_gp_lvm.dp_gp_lvm import Expectation

N, D, M, Q, T = 20, 6, 5, 3, 4


@pytest.fixture
def y(rng: np.random.Generator) -> np.ndarray:
    return smooth_data(rng, N, D)


class TestBayesianGPLVM:
    def test_free_energy_matches_oracle(self, y: np.ndarray, rng: np.random.Generator) -> None:
        model = BayesianGPLVM(y, Q, M, seed=0)
        randomise(model, rng)
        kernel = model.kernel
        expected = oracles.free_energy(
            y,
            model.latent_mean.detach().numpy(),
            model.latent_variance.detach().numpy(),
            model.x_u.detach().numpy(),
            kernel.ard_weights[0].detach().numpy(),
            kernel.signal_variance.detach().item(),
            model.noise_precision.detach().item(),
        )
        np.testing.assert_allclose(model.free_energy().detach().item(), expected, rtol=1e-9)

    def test_objective_is_negative_elbo_plus_hyperprior(self, y: np.ndarray) -> None:
        model = BayesianGPLVM(y, Q, M, seed=0)
        expected = -(model.elbo() + model.hyperprior_log_likelihood())
        torch.testing.assert_close(model.objective(), expected)
        torch.testing.assert_close(model(), expected)

    def test_bound_is_tight_for_exact_inducing_points(self, y: np.ndarray, rng: np.random.Generator) -> None:
        """With M = N, X_u = μ, and Σ → 0, the collapsed bound is the exact GP log marginal likelihood."""
        mean = torch.as_tensor(rng.standard_normal((N, Q)), dtype=torch.float64)
        var = torch.full((N, Q), 1e-12, dtype=torch.float64)
        gamma, alpha, beta = np.array([[0.8, 0.5, 1.2]]), np.array([[1.3]]), np.array([[20.0]])
        kernel = ARDRBFKernel(*(torch.as_tensor(v, dtype=torch.float64) for v in (gamma, alpha)))
        view = View.build(kernel, torch.as_tensor(beta), mean)
        f_hat = view.bounds(view.statistics(mean, var, torch.as_tensor(y))).sum()
        expected = oracles.gp_log_marginal_likelihood(y, mean.numpy(), gamma[0], 1.3, 20.0)
        np.testing.assert_allclose(float(f_hat), expected, rtol=1e-6)

    def test_bound_is_below_the_exact_likelihood(self, y: np.ndarray, rng: np.random.Generator) -> None:
        mean = torch.as_tensor(rng.standard_normal((N, Q)), dtype=torch.float64)
        var = torch.full((N, Q), 1e-12, dtype=torch.float64)
        kernel = ARDRBFKernel(*(torch.ones(1, k, dtype=torch.float64) for k in (Q, 1)))
        beta = torch.ones(1, 1, dtype=torch.float64)
        view = View.build(kernel, beta, mean[:M])
        f_hat = view.bounds(view.statistics(mean, var, torch.as_tensor(y))).sum()
        exact = oracles.gp_log_marginal_likelihood(y, mean.numpy(), np.ones(Q), 1.0, 1.0)
        assert float(f_hat) < exact

    @pytest.mark.parametrize(("noise", "variance"), [(1e-3, 1e-3), (1e-4, 1e-6)])
    def test_bound_is_exact_for_data_with_little_noise(
        self, noise: float, variance: float, rng: np.random.Generator
    ) -> None:
        """The rounding errors must not grow with the condition number of K_uu, which is about 1e9 here."""
        x, x_u = np.linspace(-1.5, 1.5, 15)[:, None], np.linspace(-1.6, 1.6, 12)[:, None]
        y = np.concatenate([np.sin(2.0 * x), np.cos(2.0 * x)], axis=1) + noise * rng.standard_normal((15, 2))
        model = BayesianGPLVM(y, 1, 12, seed=0)
        with torch.no_grad():
            values = (variance, 2.0, 1.0, noise**-2)
            for parameter, value in zip((model.x_covar_raw, *model.kernel_raw), values, strict=True):
                parameter.fill_(float(inverse_softplus(value)))
            copy_(model.x_mean, torch.tensor(x))
            copy_(model.x_u, torch.tensor(x_u))
            variances, gamma, alpha, beta = (positive(p).numpy() for p in (model.x_covar_raw, *model.kernel_raw))
            expected = oracles.exact_free_energy(y, x, variances, x_u, gamma[0], alpha.item(), beta.item())
            assert model.free_energy().item() == pytest.approx(expected, rel=1e-6)

    def test_gradients_match_finite_differences(self, y: np.ndarray) -> None:
        model = BayesianGPLVM(y[:8], 2, 3, seed=0)
        gradcheck_module(model)

    def test_initial_values(self, y: np.ndarray) -> None:
        model = BayesianGPLVM(y, Q, M, seed=0)
        torch.testing.assert_close(model.latent_variance, torch.full((N, Q), 0.5, dtype=torch.float64))
        for value in (model.ard_weights, model.signal_variance, model.noise_precision):
            torch.testing.assert_close(value, torch.ones_like(value))
        assert model.inducing_input.shape == (M, Q)

    def test_seed_gives_repeatable_initial_values(self, y: np.ndarray) -> None:
        a, b = BayesianGPLVM(y, Q, M, seed=3), BayesianGPLVM(y, Q, M, seed=3)
        torch.testing.assert_close(a.x_u, b.x_u)

    @pytest.mark.parametrize(
        ("q", "m", "match"),
        [(D, M, "latent"), (Q, N + 1, "inducing"), (0, M, "positive"), (Q, 2.0, "positive"), (True, M, "positive")],
    )
    def test_invalid_arguments_raise(self, y: np.ndarray, q: int, m: int, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            BayesianGPLVM(y, q, m)


class TestMRD:
    def test_objective_sums_the_views(self, y: np.ndarray) -> None:
        mrd = MRD([y[:, :2], y[:, 2:]], Q, M, seed=0)
        assert mrd.number_of_views == 2
        assert [v.shape[1] for v in mrd.views_train] == [2, 4]
        priors = log_normal_prior([*(v for k in mrd.kernels for v in k.hyperparameters.values()), *mrd.noise_precision])
        torch.testing.assert_close(mrd.hyperprior_log_likelihood(), priors)
        torch.testing.assert_close(mrd.objective(), -(mrd.elbo() + priors))
        assert len(mrd.ard_weights) == len(mrd.signal_variance) == len(mrd.noise_precision) == 2
        assert len(mrd.inducing_input) == 2

    @pytest.mark.parametrize(
        ("views", "q", "m", "match"),
        [
            ([], Q, M, "at least one view"),
            ("unequal", Q, M, "same number of observations"),
            ("split", D, M, "latent"),
            ("split", Q, N + 1, "inducing"),
        ],
    )
    def test_invalid_arguments_raise(self, y: np.ndarray, views: object, q: int, m: int, match: str) -> None:
        if views == "unequal":
            views = [y[:, :2], y[:-1, 2:]]
        elif views == "split":
            views = [y[:, :2], y[:, 2:]]
        with pytest.raises(ValueError, match=match):
            MRD(views, q, m)  # ty: ignore[invalid-argument-type]


class TestDPGPLVM:
    @pytest.mark.parametrize("num_dims", [D, 2 * N])
    def test_free_energy_matches_oracle(self, num_dims: int, rng: np.random.Generator) -> None:
        """Paper eq. 18: each observed dimension has its own kernel and its own noise precision."""
        y = smooth_data(rng, N, num_dims)
        model = DPGPLVM(y, Q, M, T, seed=0)
        randomise(model, rng)
        latents = model.latent_mean.detach().numpy(), model.latent_variance.detach().numpy()
        expected = sum(
            oracles.free_energy(y[:, d : d + 1], *latents, *values) for d, values in enumerate(kernel_columns(model))
        )
        np.testing.assert_allclose(model.free_energy().detach().item(), expected, rtol=1e-9)

    def test_mixture_equals_plug_in_for_hard_assignments(self, y: np.ndarray, rng: np.random.Generator) -> None:
        plug_in = DPGPLVM(y, Q, M, T, seed=0)
        randomise(plug_in, rng)
        mixture = DPGPLVM(y, Q, M, T, expectation="mixture", seed=0)
        mixture.load_state_dict(plug_in.state_dict())
        hard = torch.full((D, T), -60.0, dtype=torch.float64)
        hard[torch.arange(D), torch.arange(D) % T] = 60.0
        for model in (plug_in, mixture):
            copy_(model.dp.phi_logits, hard)
        torch.testing.assert_close(mixture.free_energy(), plug_in.free_energy(), rtol=1e-10, atol=1e-8)

    @pytest.mark.parametrize("expectation", ["plug_in", "mixture"])
    def test_objective_is_finite_for_an_assignment_probability_of_zero(
        self, y: np.ndarray, expectation: Expectation
    ) -> None:
        """A difference of 746 or more between two logits gives a probability of zero in float64."""
        model = DPGPLVM(y, Q, M, T, expectation=expectation, seed=0)
        values = []
        for gap in (700.0, 800.0):
            logits = torch.zeros((D, T), dtype=torch.float64)
            logits[:, 1:] = -gap
            copy_(model.dp.phi_logits, logits)
            model.zero_grad()
            objective = model.objective()
            objective.backward()
            values.append(objective.detach())
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert torch.all(model.assignments[:, 1:] == 0.0)
        torch.testing.assert_close(values[1], values[0], rtol=1e-14, atol=0.0)

    @pytest.mark.parametrize("expectation", ["mixture", "plug_in"])
    def test_only_the_mixture_is_always_a_lower_bound(self, expectation: Expectation) -> None:
        """A small model with an exact log evidence: two observations, two observed dimensions, and two components.

        The components differ only in the noise precision, 0.01 and 100. The plug-in value uses a precision between the
        two values. No component has this precision, so the value can be above the evidence.
        """
        y = np.array([[1.0, -1.0], [-1.0, 1.0]])
        variance, precisions = 0.1, (0.01, 100.0)
        model = DPGPLVM(y, 1, 1, 2, expectation=expectation, seed=0)
        for raw, values in (
            (model.gamma_atoms_raw, [1.0, 1.0]),
            (model.sig_var_atoms_raw, [variance, variance]),
            (model.beta_atoms_raw, precisions),
        ):
            copy_(raw, torch.log(torch.expm1(torch.tensor(values, dtype=torch.float64))).unsqueeze(-1))
            raw.requires_grad_(False)
        copy_(model.dp.phi_logits, torch.tensor([[2.0, -2.0], [2.0, -2.0]], dtype=torch.float64))
        fit(model, 300)
        bound = (model.elbo() - model.hyperprior_log_likelihood()).item()
        evidence = oracles.two_by_two_log_evidence(y, 1.0, variance, precisions)
        assert bound < evidence if expectation == "mixture" else bound > evidence + 1.0

    def test_plug_in_kernel_uses_expected_hyperparameters(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, seed=0)
        phi = model.assignments
        gamma_atoms, sig_var_atoms, beta_atoms = model.dp_atoms
        torch.testing.assert_close(model.ard_weights, phi @ gamma_atoms)
        torch.testing.assert_close(model.signal_variance, phi @ sig_var_atoms)
        torch.testing.assert_close(model.noise_precision, phi @ beta_atoms)
        assert model.inducing_input.shape == (M, Q)

    def test_mixture_kernel_uses_the_atoms(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, expectation="mixture", seed=0)
        assert model.ard_weights.shape == (T, Q)
        assert model.signal_variance.shape == model.noise_precision.shape == (T, 1)

    def test_objective_parts(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, seed=0)
        gp_elbo = model.free_energy() - model.kl_divergence()
        expected = model.dp.objective() - gp_elbo - model.hyperprior_log_likelihood()
        torch.testing.assert_close(model.objective(), expected)
        torch.testing.assert_close(model.elbo(), -expected)

    def test_mask_ties_dimensions(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, mask_size=2, seed=0)
        phi = model.assignments
        torch.testing.assert_close(phi[0::2], phi[1::2])

    @pytest.mark.parametrize("expectation", ["plug_in", "mixture"])
    def test_gradients_match_finite_differences(self, y: np.ndarray, expectation: str) -> None:
        model = DPGPLVM(y[:8, :4], 2, 3, 2, expectation=expectation, seed=0)  # ty: ignore[invalid-argument-type]
        gradcheck_module(model)

    def test_initial_values(self, y: np.ndarray) -> None:
        model = DPGPLVM(y, Q, M, T, seed=0)
        torch.testing.assert_close(model.latent_variance, torch.ones(N, Q, dtype=torch.float64))
        for atom in model.dp_atoms:
            torch.testing.assert_close(atom, torch.ones_like(atom))
        torch.testing.assert_close(positive(model.x_covar_raw), model.latent_variance)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"num_inducing_points": N + 1}, "inducing"),
            ({"truncation_level": D + 1}, "truncation"),
            ({"truncation_level": 0}, "positive"),
            ({"expectation": "bad"}, "expectation"),
            ({"num_latent_dims": D}, "latent"),
        ],
    )
    def test_invalid_arguments_raise(self, y: np.ndarray, kwargs: dict[str, Any], match: str) -> None:
        arguments: dict[str, Any] = {"num_latent_dims": Q, "num_inducing_points": M, "truncation_level": T, **kwargs}
        with pytest.raises(ValueError, match=match):
            DPGPLVM(y, **arguments)


def test_type_other_than_float64_gives_a_warning(y: np.ndarray) -> None:
    with pytest.warns(UserWarning, match="Use float64") as record:
        model = BayesianGPLVM(y, Q, M, dtype=torch.float32, seed=0)
    assert model.objective().dtype == torch.float32
    assert [warning.filename for warning in record] == [__file__]


# The names in the state dicts of version 0.1.0a0. The DP-GP-LVM has a mask only if the mask size is more than 1.
LATENT_NAMES = {"x_mean", "x_covar_raw"}
DP_NAMES = {"phi_logits", "phi_mask", "q_v_a_raw", "q_v_b_raw", "q_alpha_w1_raw", "q_alpha_w2_raw", "alpha_prior"}
VIEW_NAMES = {"view_train_{0}", "x_us.{0}", *(f"kernels_raw.{{0}}.{i}" for i in range(3))}
STATE_NAMES = {
    "bgplvm": {"x_u", "y_train", *(f"kernel_raw.{i}" for i in range(3))},
    "mrd": {name.format(v) for v in range(2) for name in VIEW_NAMES},
    "dp_gp_lvm": {"x_u", "y_train", *(f"{name}_atoms_raw" for name in ("gamma", "sig_var", "beta"))}
    | {f"dp.{name}" for name in DP_NAMES},
}
STATE_NAMES["dp_gp_lvm_without_mask"] = STATE_NAMES["dp_gp_lvm"] - {"dp.phi_mask"}


@pytest.mark.parametrize("name", STATE_NAMES)
def test_state_dict_has_the_names_of_the_first_release(name: str, y: np.ndarray) -> None:
    """A state dict of version 0.1.0a0 must load with ``strict=True``."""
    model = {
        "bgplvm": lambda: BayesianGPLVM(y, Q, M, seed=0),
        "mrd": lambda: MRD([y[:, :1], y[:, 1:]], Q, M, seed=0),
        "dp_gp_lvm": lambda: DPGPLVM(y, Q, M, T, mask_size=2, seed=0),
        "dp_gp_lvm_without_mask": lambda: DPGPLVM(y, Q, M, T, seed=0),
    }[name]()
    assert set(model.state_dict()) == LATENT_NAMES | STATE_NAMES[name]


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_training_data_without_finite_values_raise(y: np.ndarray, value: float) -> None:
    y[1, 2] = value
    builders = [lambda: BayesianGPLVM(y, Q, M), lambda: MRD([y[:, :2], y[:, 2:]], Q, M), lambda: DPGPLVM(y, Q, M, T)]
    if np.isinf(value):  # The SVI models use NaN for a missing value.
        builders.append(lambda: SVIBayesianGPLVM(y, Q, M))
    for build in builders:
        with pytest.raises(ValueError, match=r"training data must have finite values\. Only the SVI models"):
            build()


@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm", "dp_gp_lvm_mixture"])
def test_objective_does_not_save_a_tensor_for_each_pair_of_observations(name: str, rng: np.random.Generator) -> None:
    """Autograd must not keep an (N, N) tensor. With these sizes, all other tensors are smaller than (N, N)."""
    n, d, m, q = 60, 3, 2, 1
    y = smooth_data(rng, n, d)
    models = {
        "bgplvm": lambda: BayesianGPLVM(y, q, m, seed=0),
        "mrd": lambda: MRD([y[:, :2], y[:, 2:]], q, m, seed=0),
        "dp_gp_lvm": lambda: DPGPLVM(y, q, m, 2, seed=0),
        "dp_gp_lvm_mixture": lambda: DPGPLVM(y, q, m, 2, expectation="mixture", seed=0),
    }
    model, sizes = models[name](), []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        sizes.append(tensor.numel())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        model.objective()
    assert sizes
    assert max(sizes) < n * n


ALL_MODELS: dict[str, Callable[[np.ndarray], torch.nn.Module]] = {
    "BayesianGPLVM": lambda y: BayesianGPLVM(y, Q, M, seed=0),
    "MRD": lambda y: MRD([y[:, :2], y[:, 2:]], Q, M, seed=0),
    "DPGPLVM": lambda y: DPGPLVM(y, Q, M, T, seed=0),
    "mixture": lambda y: DPGPLVM(y, Q, M, T, expectation="mixture", seed=0),
    "SVIBayesianGPLVM": lambda y: SVIBayesianGPLVM(y, Q, M, seed=0),
    "SVIMRD": lambda y: SVIMRD([y[:, :2], y[:, 2:]], Q, M, seed=0),
    "SVIDPGPLVM": lambda y: SVIDPGPLVM(y, Q, M, T, seed=0),
}


@pytest.mark.parametrize("name", ALL_MODELS)
class TestAllModels:
    def test_a_later_change_of_the_data_does_not_change_the_model(self, name: str, y: np.ndarray) -> None:
        model = ALL_MODELS[name](y)
        before, x_init = model().item(), np.array(model.x_init)
        y[:] = 0.0
        assert model().item() == before
        model.get_parameter("x_mean").data += 1.0
        np.testing.assert_array_equal(model.x_init, x_init)

    def test_the_gradient_works_with_vmap(self, name: str, y: np.ndarray) -> None:
        model = ALL_MODELS[name](y)
        gradient = torch.func.grad(lambda x_mean: torch.func.functional_call(model, {"x_mean": x_mean}, ()))
        batch = torch.stack([model.get_parameter("x_mean").detach() + shift for shift in (0.0, 0.1, -0.2)])
        torch.testing.assert_close(torch.func.vmap(gradient)(batch), torch.stack([gradient(x) for x in batch]))

    @pytest.mark.slow
    @pytest.mark.filterwarnings("ignore")  # PyTorch gives warnings about its own code here.
    def test_the_objective_compiles_to_one_graph(self, name: str, y: np.ndarray) -> None:
        model = ALL_MODELS[name](y)
        torch.testing.assert_close(torch.compile(model, backend="aot_eager", fullgraph=True)(), model())
