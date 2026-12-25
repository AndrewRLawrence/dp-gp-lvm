"""Tests of the optimum of q(U) of the SVI models, and of training with it."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from helpers import copy_, matching_svi_bgplvm, randomise
from helpers import optimal_inducing_distribution as collapsed_optimum
from synthetic import smooth_data

from dp_gp_lvm import (
    DPGPLVM,
    SVIDPGPLVM,
    SVIMRD,
    BayesianGPLVM,
    BernoulliLikelihood,
    ConstantMean,
    LinearMean,
    PoissonLikelihood,
    StudentTLikelihood,
    SVIBayesianGPLVM,
    fit,
    fit_restarts,
)
from dp_gp_lvm._bound import with_mean
from dp_gp_lvm.likelihoods import Likelihood
from dp_gp_lvm.means import MeanFunction
from dp_gp_lvm.optim import OptimiserName, minimise
from dp_gp_lvm.svi import SVIModel
from dp_gp_lvm.svi import _inducing as inducing_module
from dp_gp_lvm.svi._bound import sample_points
from dp_gp_lvm.svi._inducing import gaussian_optimum_bound
from dp_gp_lvm.training import InducingName

N, D, Q, M = 14, 5, 2, 6
KINDS = ["bgplvm", "mrd", "dp"]
MEANS = [None, ConstantMean, LinearMean]


def make(kind: str, y: np.ndarray, **kwargs: object) -> SVIModel:
    if kind == "bgplvm":
        return SVIBayesianGPLVM(y, Q, M, seed=0, num_samples=4, **kwargs)  # ty: ignore[invalid-argument-type]
    if kind == "mrd":
        return SVIMRD([y[:, :2], y[:, 2:]], Q, M, seed=0, num_samples=4, **kwargs)  # ty: ignore[invalid-argument-type]
    return SVIDPGPLVM(y, Q, M, 3, seed=0, num_samples=4, **kwargs)  # ty: ignore[invalid-argument-type]


def counts(rng: np.random.Generator) -> np.ndarray:
    return rng.poisson(np.exp(1.0 + smooth_data(rng, N, D))).astype(np.float64)


def objective(model: SVIModel) -> float:
    with torch.no_grad():
        return float(model.objective())


def inducing_gradient(model: SVIModel) -> float:
    """Return the largest absolute gradient of the objective with respect to the parameters of q(U)."""
    gradients = torch.autograd.grad(model.objective(), (model.u_mean, model.u_tril_raw))
    return max(float(gradient.abs().max()) for gradient in gradients)


def optimum_terms(
    model: SVIModel,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Return the arguments of ``gaussian_optimum_bound`` for one set of hyperparameters for each observed dimension.

    The results are the noise precisions ``(D, 1)``, the targets ``(D, 1, P)``, the marks of the observed values or
    ``None``, the features ``(D, M, P)``, and the residual variances ``(D, P)``.
    """
    samples = model.base_samples
    assert samples is not None
    with torch.no_grad():
        features, residual = model.inducing_features(sample_points(model.latent_mean, model.latent_variance, samples))
        values = model.y_train.T.repeat(1, samples.shape[0]).unsqueeze(1)
        missing = torch.isnan(values)
        observed = (~missing).to(values.dtype) if bool(missing.any()) else None
        beta = model.likelihood_hyperparameters["noise_precision"].expand(D, 1)
        return beta, torch.where(missing, 0.0, values), observed, features.expand(D, -1, -1), residual.expand(D, -1)


@pytest.fixture
def y(rng: np.random.Generator) -> np.ndarray:
    return smooth_data(rng, N, D)


class TestOptimum:
    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("mean", MEANS)
    def test_features_give_the_function_moments(
        self, kind: str, mean: type[MeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        model = make(kind, y, mean_function=mean)
        randomise(model, rng)
        x = torch.as_tensor(rng.standard_normal((7, Q)))
        with torch.no_grad():
            a, c = model.inducing_features(x)
            f_mean, f_variance = model.function_moments(x)
            from_features = (model.u_mean.unsqueeze(1) @ a).squeeze(1), c + ((model.u_tril.mT @ a) ** 2).sum(dim=1)
        assert a.shape[1] == model.u_mean.shape[1]
        torch.testing.assert_close(from_features[0], f_mean, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(from_features[1], f_variance, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize("mean", MEANS)
    def test_gaussian_optimum_has_a_zero_gradient(
        self, kind: str, missing: bool, mean: type[MeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        # With a mean function, q(U) also has the weights of the mean function, and the optimum includes them.
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = make(kind, y, mean_function=mean)
        randomise(model, rng)
        before = objective(model)
        assert inducing_gradient(model) > 1e-2
        model.optimise_inducing_distribution()
        assert objective(model) < before
        assert inducing_gradient(model) < 1e-9

    def test_gaussian_optimum_is_better_than_each_random_change(self, y: np.ndarray, rng: np.random.Generator) -> None:
        model = make("dp", y)
        randomise(model, rng)
        model.optimise_inducing_distribution()
        best = objective(model)
        state = {name: value.clone() for name, value in model.state_dict().items()}
        for _ in range(5):
            copy_(model.u_mean, model.u_mean + torch.as_tensor(0.05 * rng.standard_normal((D, M))))
            copy_(model.u_tril_raw, model.u_tril_raw + torch.as_tensor(0.05 * rng.standard_normal((D, M, M))))
            assert objective(model) > best
            model.load_state_dict(state)

    @pytest.mark.parametrize("mean", MEANS)
    def test_gaussian_optimum_is_the_collapsed_optimum_for_exact_latent_points(
        self, mean: type[MeanFunction] | None, y: np.ndarray
    ) -> None:
        # Without a variance of the latent points, the psi statistics are the kernel values at the means, and each
        # sample is the mean.
        collapsed = BayesianGPLVM(y, Q, M, mean_function=mean, seed=0)  # ty: ignore[invalid-argument-type]
        copy_(collapsed.x_covar_raw, torch.full_like(collapsed.x_covar_raw, -60.0))
        model = matching_svi_bgplvm(collapsed, y)
        model.optimise_inducing_distribution()
        with torch.no_grad():
            u_mean, covariance = collapsed_optimum(
                with_mean(collapsed.kernel, collapsed.mean_function),
                collapsed.noise_precision,
                collapsed.x_u,
                collapsed.latent_mean,
                collapsed.latent_variance,
                collapsed.y_train,
            )
            tril = model.u_tril
        torch.testing.assert_close(model.u_mean, u_mean, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(tril @ tril.mT, covariance, rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize("likelihood", [PoissonLikelihood(), BernoulliLikelihood()])
    @pytest.mark.parametrize("kind", ["bgplvm", "dp"])
    @pytest.mark.parametrize("mean", [None, LinearMean])
    def test_newton_steps_find_the_optimum(
        self,
        kind: str,
        likelihood: Likelihood,
        mean: type[MeanFunction] | None,
        y: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        data = counts(rng) if isinstance(likelihood, PoissonLikelihood) else (y > 0).astype(np.float64)
        model = make(kind, data, likelihood=likelihood, mean_function=mean)
        randomise(model, rng, 0.1)
        before = objective(model)
        model.optimise_inducing_distribution()
        after = objective(model)
        assert after < before
        if mean is not None:
            # With a linear mean, the random start is far from the optimum, and one call has not more than 20 Newton
            # steps. The next call continues from the result.
            model.optimise_inducing_distribution()
            assert objective(model) <= after
            after = objective(model)
        assert inducing_gradient(model) < 1e-3 * max(abs(after), 1.0)
        model.optimise_inducing_distribution()
        assert objective(model) == pytest.approx(after, rel=1e-6)

    @pytest.mark.parametrize("shorter_steps", [6, 0])
    def test_newton_step_that_is_too_long_becomes_shorter(
        self, shorter_steps: int, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # From function values far below the data, the full Newton step for the Poisson likelihood goes too far.
        monkeypatch.setattr(inducing_module, "MAX_SHORTER_STEPS", shorter_steps)
        model = make("dp", 50.0 + counts(rng), likelihood=PoissonLikelihood())
        assert model.bias is not None
        with torch.no_grad():
            model.bias.sub_(6.0)
        before = objective(model)
        calls = []
        from_natural = inducing_module._from_natural
        monkeypatch.setattr(inducing_module, "_from_natural", lambda *args: calls.append(1) or from_natural(*args))
        monkeypatch.setattr(inducing_module, "MAX_NEWTON_STEPS", 1)
        model.optimise_inducing_distribution()
        after = objective(model)
        if shorter_steps:
            assert 1 < len(calls) <= 1 + shorter_steps
            assert after < before
        else:
            assert len(calls) == 1
            assert after == before

    @pytest.mark.parametrize("always_indefinite", [False, True])
    def test_newton_steps_find_the_optimum_for_heavy_tails(
        self, always_indefinite: bool, y: np.ndarray, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The Student-t likelihood is not log-concave, so the curvature of some points is negative. The steps use these
        # curvatures if the precision of the step is positive definite. If not, they use zero, and the bound increases.
        if always_indefinite:
            cholesky = torch.linalg.cholesky_ex
            monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda a: cholesky(-a))
        outliers = np.where(rng.random(y.shape) < 0.1, y + 8.0, y)
        model = make("bgplvm", outliers, likelihood=StudentTLikelihood())
        randomise(model, rng, 0.1)
        values = [objective(model)]
        for _ in range(3):
            model.optimise_inducing_distribution()
            values.append(objective(model))
        assert values[1] < values[0]
        assert all(new <= old + 1e-8 * abs(old) for old, new in itertools.pairwise(values))
        # Without the negative curvatures, the steps stop at a point that is not the optimum.
        assert (inducing_gradient(model) < 1e-3) != always_indefinite

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize("likelihood", [None, StudentTLikelihood()])
    def test_optimal_objective_is_the_objective_at_the_optimum(
        self, kind: str, missing: bool, likelihood: Likelihood | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        """The value and the gradients agree. The gradient of q(U) is zero at the optimum, so it adds nothing."""
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = make(kind, y, likelihood=likelihood)
        randomise(model, rng, 0.1)
        before = model.u_mean.clone()
        others = [value for value in model.parameters() if value is not model.u_mean and value is not model.u_tril_raw]
        value = model.optimal_objective()
        gradients = torch.autograd.grad(value, others)
        assert torch.equal(model.u_mean, before) == (likelihood is None)  # The closed form does not change q(U).
        model.optimise_inducing_distribution()
        expected = model.objective()
        # The Newton steps for the Student-t likelihood stop at a relative change of 1e-7.
        torch.testing.assert_close(value, expected, rtol=1e-10 if likelihood is None else 1e-8, atol=0.0)
        for gradient, other in zip(gradients, torch.autograd.grad(expected, others), strict=True):
            torch.testing.assert_close(gradient, other, rtol=1e-6, atol=1e-8 if likelihood is None else 1e-3)

    def test_optimum_needs_fixed_samples(self, y: np.ndarray) -> None:
        model = make("bgplvm", y, sampling="fresh")
        with pytest.raises(ValueError, match="fixed samples"):
            model.optimise_inducing_distribution()


class TestOptimumBound:
    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize("mean", MEANS)
    def test_bounds_sum_to_the_bound_of_the_model_at_the_optimum(
        self, kind: str, missing: bool, mean: type[MeanFunction] | None, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = make(kind, y, mean_function=mean)
        randomise(model, rng)
        bounds = gaussian_optimum_bound(*optimum_terms(model), 0.25)
        with torch.no_grad():
            other = model.prior_terms() - model.kl_divergence()
            # The bound of each other q(U) is lower.
            assert float(bounds.sum()) > float(model.elbo() - other)
            model.optimise_inducing_distribution()
            expected = model.elbo() - other
        assert bounds.shape == (D, 1)
        torch.testing.assert_close(bounds.sum(), expected, rtol=1e-10, atol=1e-8)

    def test_marks_of_all_values_as_observed_give_the_same_bound(self, y: np.ndarray, rng: np.random.Generator) -> None:
        model = make("dp", y)
        randomise(model, rng)
        beta, target, observed, features, residual = optimum_terms(model)
        assert observed is None
        expected = gaussian_optimum_bound(beta, target, None, features, residual, 0.25)
        bounds = gaussian_optimum_bound(beta, target, torch.ones_like(target), features, residual, 0.25)
        torch.testing.assert_close(bounds, expected, rtol=1e-12, atol=1e-10)

    @pytest.mark.parametrize("missing", [False, True])
    def test_each_set_of_hyperparameters_gives_the_bound_of_each_dimension(
        self, missing: bool, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        model = make("dp", y)
        randomise(model, rng)
        beta, target, observed, features, residual = optimum_terms(model)
        expected = gaussian_optimum_bound(beta, target, observed, features, residual, 0.25)
        # Row b has the hyperparameters of observed dimension b. Column j has the data of observed dimension j.
        data = target.transpose(0, 1)
        marks = None if observed is None else observed.transpose(0, 1)
        matrix = gaussian_optimum_bound(beta, data, marks, features, residual, 0.25)
        assert matrix.shape == (D, D)
        torch.testing.assert_close(torch.diagonal(matrix), expected[:, 0], rtol=1e-12, atol=1e-10)
        columns = [1, 3]
        two = gaussian_optimum_bound(
            beta, data[:, columns], None if marks is None else marks[:, columns], features, residual, 0.25
        )
        torch.testing.assert_close(two, matrix[:, columns], rtol=1e-12, atol=1e-10)


class TestFit:
    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("mean", [None, LinearMean])
    def test_after_adam_keeps_q_u_at_its_optimum(
        self, kind: str, mean: type[MeanFunction] | None, y: np.ndarray
    ) -> None:
        model = make(kind, y, mean_function=mean)
        history = fit(model, 12, inducing="after-adam")
        assert history[-1] < history[0]
        assert inducing_gradient(model) < 1e-9
        assert model.u_mean.requires_grad
        assert model.u_tril_raw.requires_grad

    @pytest.mark.parametrize("inducing", ["after-adam", "optimal"])
    def test_optimum_is_better_than_gradient_steps_for_q_u(self, inducing: InducingName, y: np.ndarray) -> None:
        model, twin = make("dp", y), make("dp", y)
        fit(model, 40, inducing=inducing)
        fit(twin, 40, inducing="gradient")
        assert objective(model) < objective(twin)

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("warm_up", [0, 5])
    @pytest.mark.parametrize("missing", [False, True])
    def test_default_is_the_optimum_after_adam(
        self, kind: str, warm_up: int, missing: bool, y: np.ndarray, rng: np.random.Generator
    ) -> None:
        if missing:
            y = np.where(rng.random(y.shape) < 0.2, np.nan, y)
        histories = [
            fit(make(kind, y), 30, warm_up=warm_up, inducing=inducing) for inducing in (None, "after-adam", "gradient")
        ]
        assert histories[0] == histories[1]
        assert histories[0] != histories[2]

    @pytest.mark.parametrize("optimiser", ["adam", "legacy"])
    def test_default_without_l_bfgs_is_the_gradient_option(self, optimiser: OptimiserName, y: np.ndarray) -> None:
        histories = [fit(make("dp", y), 10, optimiser=optimiser, inducing=inducing) for inducing in (None, "gradient")]
        assert histories[0] == histories[1]

    @pytest.mark.parametrize("name", ["u_mean", "u_tril_raw"])
    def test_default_does_not_change_a_frozen_q_u(self, name: str, y: np.ndarray) -> None:
        models = [make("bgplvm", y) for _ in range(2)]
        for model in models:
            randomise(model, np.random.default_rng(1))
            model.get_parameter(name).requires_grad_(False)
        before = models[0].get_parameter(name).clone()
        histories = [
            fit(model, 10, inducing=inducing) for model, inducing in zip(models, (None, "gradient"), strict=True)
        ]
        assert histories[0] == histories[1]
        assert torch.equal(models[0].get_parameter(name), before)

    def test_default_can_train_only_q_u(self, y: np.ndarray) -> None:
        # After the Adam steps, L-BFGS would have no parameter to change. Thus, the default is the gradient option.
        model = make("bgplvm", y)
        for parameter in model.parameters():
            parameter.requires_grad_(parameter is model.u_mean or parameter is model.u_tril_raw)
        history = fit(model, 20)
        assert len(history) > 4
        assert history[-1] < history[0]

    @pytest.mark.parametrize(
        ("kind", "warm_up", "first"), [("bgplvm", 0, 6), ("mrd", 5, 6), ("dp", 0, 6), ("dp", 5, 10)]
    )
    def test_after_adam_starts_with_the_steps_of_the_gradient_option(
        self, kind: str, warm_up: int, first: int, y: np.ndarray
    ) -> None:
        # The warm-up applies to a model with a Dirichlet process only. One fifth of the other steps are Adam steps.
        steps: list[int] = []
        history = fit(
            make(kind, y), 30, warm_up=warm_up, inducing="after-adam", callback=lambda step, _: steps.append(step)
        )
        expected = fit(make(kind, y), 30, warm_up=warm_up, inducing="gradient")
        assert history[:first] == expected[:first]
        # The first L-BFGS step starts at the optimum of q(U), so its objective is lower than with gradient steps.
        assert history[first] < expected[first]
        assert steps == list(range(len(history)))

    def test_after_adam_holds_q_u_only_in_the_l_bfgs_steps(self, y: np.ndarray) -> None:
        model = make("dp", y)
        flags: list[bool] = []
        optimal: list[bool] = []

        def callback(*_: object) -> None:
            flags.append(model.u_mean.requires_grad)
            # The objective at the optimum does not depend on q(U), so the two values are equal only at the optimum.
            with torch.no_grad():
                optimal.append(objective(model) == pytest.approx(float(model.optimal_objective()), rel=1e-10))

        fit(model, 10, inducing="after-adam", callback=callback)
        assert flags == [True, True] + [False] * (len(flags) - 2)
        assert optimal == [not flag for flag in flags]
        assert len(flags) > 2
        assert model.u_mean.requires_grad
        assert model.u_tril_raw.requires_grad
        assert inducing_gradient(model) < 1e-9

    def test_after_adam_sets_a_frozen_q_u_in_the_l_bfgs_steps(self, y: np.ndarray, rng: np.random.Generator) -> None:
        model = make("bgplvm", y)
        randomise(model, rng)
        model.u_mean.requires_grad_(False)
        before = model.u_mean.clone()
        frozen: list[bool] = []
        fit(model, 10, inducing="after-adam", callback=lambda *_: frozen.append(torch.equal(model.u_mean, before)))
        # The first L-BFGS step is step 2. Its evaluation sets q(U) before the callback.
        assert frozen[:3] == [True, True, False]
        assert not torch.equal(model.u_mean, before)
        assert not model.u_mean.requires_grad
        assert model.u_tril_raw.requires_grad

    @pytest.mark.parametrize("optimiser", ["adam", "legacy"])
    def test_after_adam_needs_l_bfgs_steps(self, optimiser: OptimiserName, y: np.ndarray) -> None:
        with pytest.raises(ValueError, match="needs the optimiser 'adam-lbfgs'"):
            fit(make("bgplvm", y), 5, optimiser=optimiser, inducing="after-adam")

    def test_gradient_option_trains_all_parameters_together(self, y: np.ndarray) -> None:
        model, twin = make("dp", y), make("dp", y)
        history = fit(model, 10, inducing="gradient")
        expected = minimise(twin.objective, list(twin.parameters()), 10)
        assert history == expected
        torch.testing.assert_close(model.u_mean, twin.u_mean, rtol=0.0, atol=0.0)

    def test_warm_up_with_the_optimum_holds_the_dirichlet_process(self, y: np.ndarray) -> None:
        model = make("dp", y)
        assert isinstance(model, SVIDPGPLVM)
        before = {name: value.detach().clone() for name, value in model.dp.named_parameters()}
        fit(model, 4, warm_up=4, inducing="after-adam")
        assert all(torch.equal(value, before[name]) for name, value in model.dp.named_parameters())
        assert inducing_gradient(model) < 1e-9

    def test_optimal_option_changes_a_frozen_q_u(self, y: np.ndarray) -> None:
        model = make("bgplvm", y)
        model.u_mean.requires_grad_(False)
        before = model.u_mean.clone()
        fit(model, 6, inducing="optimal")
        assert not torch.equal(model.u_mean, before)
        assert not model.u_mean.requires_grad
        assert model.u_tril_raw.requires_grad

    def test_newton_steps_start_with_the_step_that_the_option_gives(self, rng: np.random.Generator) -> None:
        data = counts(rng)
        histories = {}
        for inducing in (None, "gradient", "after-adam", "optimal"):
            model = make("dp", data, likelihood=PoissonLikelihood())
            histories[inducing] = fit(model, 10, inducing=inducing)
        assert histories[None] == histories["after-adam"]
        # The Newton steps start with the first L-BFGS step, or with the first step.
        assert histories["after-adam"][:2] == histories["gradient"][:2]
        assert histories["after-adam"][2] < histories["gradient"][2]
        assert histories["optimal"][0] < histories["gradient"][0]
        assert histories["optimal"][-1] < histories["optimal"][0]

    def test_fresh_samples_use_gradient_steps(self, y: np.ndarray) -> None:
        model = make("bgplvm", y, sampling="fresh")
        history = fit(model, 5)
        assert history == fit(make("bgplvm", y, sampling="fresh"), 5, inducing="gradient")
        assert len(history) == 5
        for inducing in ("optimal", "after-adam"):
            with pytest.raises(ValueError, match="fixed samples"):
                fit(model, 5, inducing=inducing)

    @pytest.mark.parametrize("inducing", ["optimal", "after-adam"])
    def test_optimum_needs_an_svi_model(self, inducing: InducingName, y: np.ndarray) -> None:
        with pytest.raises(ValueError, match="needs an SVI model"):
            fit(DPGPLVM(y, Q, M, 3, seed=0), 5, inducing=inducing)

    def test_unknown_option_is_an_error(self, y: np.ndarray) -> None:
        with pytest.raises(ValueError, match="'optimal', 'after-adam', or 'gradient'"):
            fit(make("bgplvm", y), 5, inducing="newton")  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize("inducing", ["optimal", "after-adam", "gradient"])
    def test_restarts_pass_the_option(self, inducing: InducingName, y: np.ndarray) -> None:
        restarts = fit_restarts(lambda seed: make("dp", y), [0], 8, inducing=inducing)
        assert restarts.history == fit(make("dp", y), 8, inducing=inducing)
