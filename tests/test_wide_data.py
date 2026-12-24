"""Tests of the bounds for data with many more observed dimensions than observations.

For such data, `BayesianGPLVM` and `MRD` replace the data Y in the bound with an N x N factor R of Y Yᵀ. A bound with R
must be equal to the bound with Y. It must use the number of columns of Y, and it must follow each change of Y.
"""

from __future__ import annotations

import copy
import io
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import oracles
import pytest
import torch
from helpers import heap_changes, kernel_columns, randomise
from synthetic import smooth_data, standardise
from torch.autograd import forward_ad

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    ARDRBFKernel,
    BayesianGPLVM,
    ConstantMean,
    GPPrior,
    LatentPrediction,
    LinearMean,
    MissingDataPrediction,
    fit,
    gplvm,
)
from dp_gp_lvm.gplvm import _data_factor
from dp_gp_lvm.means import PsiMeanFunction

N, N_TEST, M, Q = 12, 4, 4, 2
WIDE = 120

#: The number of columns of the first view of the MRD. For the missing data, it is the number of observed columns. The
#: two parts of the wide data are also wide.
NUM_OBSERVED = {3: 1, 7: 3, N: 5, 20: 9, 4 * N: 20, WIDE: 70}

VIEW_NAMES = ("view_train_0", "view_train_1")

type Model = BayesianGPLVM | MRD
type MeanFamily = type[PsiMeanFunction] | None
#: The value of each bound and its gradients.
type Bounds = dict[str, tuple[torch.Tensor, list[torch.Tensor]]]


def make_data(rng: np.random.Generator, num_dims: int, rank: int | None = None) -> np.ndarray:
    """Standardised data for N + N_TEST points. With ``rank``, the columns are combinations of a few columns."""
    if rank is None:
        return smooth_data(rng, N + N_TEST, num_dims)
    return standardise(rng.standard_normal((N + N_TEST, rank)) @ rng.standard_normal((rank, num_dims)))


def split(y: np.ndarray) -> list[np.ndarray]:
    size = NUM_OBSERVED[y.shape[1]]
    return [y[:, :size], y[:, size:]]


def make_model(name: str, y: np.ndarray, mean_function: MeanFamily = None, *, time_prior: bool = False) -> Model:
    prior = GPPrior(np.linspace(0.0, 1.0, N), ARDRBFKernel) if time_prior else None
    if name == "mrd":
        return MRD(split(y), Q, M, mean_function=mean_function, latent_prior=prior, seed=0)
    return BayesianGPLVM(y, Q, M, mean_function=mean_function, latent_prior=prior, seed=0)


def predict_new(model: Model, y_test: np.ndarray, **kwargs: Any) -> LatentPrediction:
    if isinstance(model, MRD):
        return model.predict_new_latent_variables(split(y_test), **kwargs)
    return model.predict_new_latent_variables(y_test, **kwargs)


def predict_missing(
    model: Model, y_test: np.ndarray, **kwargs: Any
) -> tuple[LatentPrediction | MissingDataPrediction, torch.Tensor, torch.Tensor]:
    """Return the prediction from the first part of the columns, and the mean and the covariance of the others."""
    observed = split(y_test)[:1]
    if isinstance(model, MRD):
        result = model.predict_missing_data(observed, **kwargs)
        return result, result.bound.means[0], result.bound.covariances[0]
    single = model.predict_missing_data(observed[0], **kwargs)
    return single, single.bound.mean, single.bound.covariance


def set_data(model: Model, y: np.ndarray) -> dict[str, torch.Tensor]:
    """Return the state dict of a model with other training data. It does not share memory with the model."""
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    parts = {"y_train": y} if isinstance(model, BayesianGPLVM) else dict(zip(VIEW_NAMES, split(y), strict=True))
    return state | {name: torch.tensor(part) for name, part in parts.items()}


@pytest.fixture
def test_latents(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(rng.standard_normal((N_TEST, Q)), requires_grad=True)
    variance = torch.tensor(rng.uniform(0.05, 0.5, (N_TEST, Q)), requires_grad=True)
    return mean, variance


@pytest.fixture
def decompositions(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """The number of rows of each matrix that ``torch.linalg.eigh`` decomposes in the test."""
    sizes: list[int] = []
    eigh = torch.linalg.eigh

    def record(matrix: torch.Tensor) -> object:
        sizes.append(matrix.shape[0])
        return eigh(matrix)

    monkeypatch.setattr(torch.linalg, "eigh", record)
    yield sizes
    monkeypatch.undo()


def bounds(model: Model, y_test: np.ndarray, latents: tuple[torch.Tensor, torch.Tensor], *, time_prior: bool) -> Bounds:
    """The training objective and the bounds that the fits of q(X*) maximise, each with its gradients."""
    captured: list[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = []
    inputs = {"test_inputs": np.linspace(1.1, 1.4, N_TEST)} if time_prior else {}
    fit_test_latents = model.fit_test_latents

    def capture(lower_bound, *args, **kwargs):
        captured.append(lower_bound)
        return fit_test_latents(lower_bound, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, "fit_test_latents", capture)
        predict_new(model, y_test, iterations=1, **inputs)
        predict_missing(model, y_test, iterations=1, **inputs)
    new, missing = captured
    variables = [*model.parameters(), *latents]
    values = {"training": model.objective(), "new": new(*latents), "missing": missing(*latents)}
    return {
        name: (value.detach(), list(torch.autograd.grad(value, variables, allow_unused=True, materialize_grads=True)))
        for name, value in values.items()
    }


@pytest.mark.parametrize("time_prior", [False, True], ids=["normal", "gp"])
@pytest.mark.parametrize("mean_function", [None, ConstantMean, LinearMean], ids=["zero", "constant", "linear"])
@pytest.mark.parametrize(("num_dims", "rank"), [(7, None), (N, None), (20, None), (WIDE, None), (WIDE, 3)], ids=str)
@pytest.mark.parametrize("name", ["bgplvm", "mrd"])
def test_the_factor_does_not_change_the_bounds(
    name: str,
    num_dims: int,
    rank: int | None,
    mean_function: MeanFamily,
    time_prior: bool,
    rng: np.random.Generator,
    test_latents: tuple[torch.Tensor, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The values and the gradients are equal with the factor for all shapes and with the factor for no shape."""
    y = make_data(rng, num_dims, rank)
    model = make_model(name, y[:N], mean_function, time_prior=time_prior)
    randomise(model, rng)
    results = []
    for ratio in (0, np.inf):
        monkeypatch.setattr(gplvm, "WIDE_DATA_RATIO", ratio)
        results.append(bounds(model, y[N:], test_latents, time_prior=time_prior))
    for bound, (expected, expected_gradients) in results[1].items():
        actual, gradients = results[0][bound]
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=0.0, msg=lambda m, b=bound: f"{b}: {m}")
        scale = max(float(g.abs().max()) for g in expected_gradients)
        for gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
            torch.testing.assert_close(gradient, expected_gradient, rtol=0.0, atol=1e-10 * scale)


@pytest.mark.parametrize("rank", [None, 3])
@pytest.mark.parametrize("name", ["bgplvm", "mrd"])
def test_bounds_of_wide_data_match_the_oracle(
    name: str, rank: int | None, rng: np.random.Generator, test_latents: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """The oracle uses all columns of the data. Thus, the bound must use the number of columns of the data."""
    y = make_data(rng, WIDE, rank)
    model = make_model(name, y[:N])
    randomise(model, rng)
    x_mean, x_var = model.latent_mean.detach().numpy(), model.latent_variance.detach().numpy()
    kernels = kernel_columns(model)
    size = NUM_OBSERVED[WIDE]
    result = bounds(model, y[N:], test_latents, time_prior=False)
    test_mean, test_var = (value.detach().numpy() for value in test_latents)
    training = oracles.training_bound(y[:N], x_mean, x_var, kernels)
    np.testing.assert_allclose(model.elbo().item(), training, rtol=1e-9)
    for bound, y_test in (("new", y[N:]), ("missing", y[N:, :size])):
        expected = oracles.augmented_bound(y[:N], x_mean, x_var, y_test, test_mean, test_var, kernels)
        np.testing.assert_allclose(result[bound][0].item(), expected, rtol=1e-9)


@pytest.mark.parametrize("name", ["bgplvm", "mrd"])
def test_prediction_from_wide_data_uses_all_columns(name: str, rng: np.random.Generator) -> None:
    """The predictive mean needs the data. The factor has the same Y Yᵀ, but not the same columns."""
    y = make_data(rng, WIDE)
    model = make_model(name, y[:N])
    randomise(model, rng)
    result, mean, covariance = predict_missing(model, y[N:], iterations=3)
    expected_mean, expected_variance = oracles.predictive_moments(
        split(y[:N])[1],
        model.latent_mean.detach().numpy(),
        model.latent_variance.detach().numpy(),
        *kernel_columns(model)[-1],
        result.latent_mean.numpy(),
        result.latent_variance.numpy(),
    )
    np.testing.assert_allclose(mean.numpy(), expected_mean, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(torch.diagonal(covariance, dim1=1, dim2=2).T.numpy(), expected_variance, rtol=1e-8)


def load(model: Model, y: np.ndarray) -> Model:
    model.load_state_dict(set_data(model, y))
    return model


def load_and_assign(model: Model, y: np.ndarray) -> Model:
    model.load_state_dict(set_data(model, y), assign=True)
    return model


def set_buffers(model: Model, y: np.ndarray) -> Model:
    for name, value in set_data(model, y).items():
        if name in ("y_train", *VIEW_NAMES):
            setattr(model, name, value)
    return model


def buffers(model: Model, y: np.ndarray) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Return each training buffer of the model with its new values."""
    values = set_data(model, y)
    return ((buffer, values[name]) for name, buffer in model.named_buffers())


def swap_tensors(model: Model, y: np.ndarray) -> Model:
    """PyTorch can do this in ``load_state_dict``. The buffer stays the same Python object."""
    for buffer, value in buffers(model, y):
        while value._version != buffer._version:
            value.copy_(value.clone())  # Now the version does not show the difference.
        torch.utils.swap_tensors(buffer, value)
    return model


def replace_memory(model: Model, y: np.ndarray) -> Model:
    """This does not change the version of the buffer."""
    for buffer, value in buffers(model, y):
        buffer.data = value
    return model


def set_second_tensors(model: Model, y: np.ndarray) -> Model:
    """The new tensors have the memory of the old ones, and a version that does not show the difference."""
    for (name, buffer), (_, value) in zip(list(model.named_buffers()), buffers(model, y), strict=True):
        second = buffer.data
        while second._version != buffer._version:
            second.copy_(value)
        setattr(model, name, second)
    return model


def load_and_copy(model: Model, y: np.ndarray) -> Model:
    """Copy a model that has the factor of the old data. The versions of the tensors do not show the difference."""
    return copy.deepcopy(load(model, y))


def load_and_save(model: Model, y: np.ndarray) -> Model:
    buffer = io.BytesIO()
    torch.save(load(model, y), buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@pytest.mark.parametrize(
    "change",
    [
        load,
        load_and_assign,
        set_buffers,
        swap_tensors,
        replace_memory,
        set_second_tensors,
        load_and_copy,
        load_and_save,
    ],
)
@pytest.mark.parametrize("name", ["bgplvm", "mrd"])
def test_the_bound_follows_a_change_of_the_data(
    name: str, change: Callable[[Model, np.ndarray], Model], rng: np.random.Generator
) -> None:
    first, second, third = (make_data(rng, WIDE)[:N] for _ in range(3))
    model = make_model(name, first)
    model.objective()  # The model now has the factor of the first data.
    model = load(model, second)
    model.objective()
    model = change(model, third)
    with torch.no_grad():
        # A new model has no factor from before. With the old data, the objective is clearly different.
        expected, stale = (load(make_model(name, y), y) for y in (third, second))
        for other in (expected, stale):
            for target, source in zip(other.parameters(), model.parameters(), strict=True):
                target.copy_(source)
        torch.testing.assert_close(model.objective(), expected.objective(), rtol=1e-12, atol=0.0)
        assert abs(expected.objective() - stale.objective()) > 1e-3


@pytest.mark.parametrize("name", ["bgplvm", "mrd", "dp_gp_lvm"])
def test_a_later_change_of_the_input_does_not_change_the_model(name: str, rng: np.random.Generator) -> None:
    """If a model shares the memory of an input tensor, a change of the input changes the data but not the factor."""
    y = torch.tensor(make_data(rng, WIDE)[:N])
    models = {
        "bgplvm": lambda: BayesianGPLVM(y, Q, M, seed=0),
        "mrd": lambda: MRD([y], Q, M, seed=0),
        "dp_gp_lvm": lambda: DPGPLVM(y, Q, M, 2, seed=0),
    }
    model = models[name]()
    before = [buffer.clone() for buffer in model.buffers()]
    y.zero_()
    assert before
    assert all(torch.equal(a, b) for a, b in zip(model.buffers(), before, strict=True))


def test_state_dict_does_not_contain_the_factor(rng: np.random.Generator) -> None:
    """A state dict from a version without the factor must load with ``strict=True``."""
    y = make_data(rng, WIDE)[:N]
    for name, expected in (("bgplvm", {"y_train"}), ("mrd", set(VIEW_NAMES))):
        model = make_model(name, y)
        model.objective()
        assert {key for key, _ in model.named_buffers()} == expected
        assert set(model.state_dict()) == expected | {key for key, _ in model.named_parameters()}


@pytest.mark.parametrize("name", ["bgplvm", "mrd"])
def test_a_fit_computes_each_factor_one_time(name: str, rng: np.random.Generator, decompositions: list[int]) -> None:
    """The parts have 70 and 50 columns. With the test data, only the first one is wide for its number of rows."""
    y = make_data(rng, WIDE)
    model = make_model(name, y[:N])
    decompositions.clear()  # The PCA start also uses a decomposition.
    fit(model, 10)
    assert decompositions == ([N, N] if name == "mrd" else [N])
    decompositions.clear()
    predict_new(model, y[N:], iterations=10)
    assert decompositions == [N + N_TEST]
    decompositions.clear()
    predict_missing(model, y[N:], iterations=10)
    # The MRD already has the factor of the second view.
    assert decompositions == ([N + N_TEST] if name == "mrd" else [N + N_TEST, N])


@pytest.mark.parametrize("num_dims", [3, 7, N, 4 * N])
def test_data_that_are_not_wide_have_no_factor(
    num_dims: int, rng: np.random.Generator, decompositions: list[int]
) -> None:
    y = make_data(rng, num_dims)
    for name in ("bgplvm", "mrd"):
        model = make_model(name, y[:N])
        decompositions.clear()
        fit(model, 3)
        predict_new(model, y[N:], iterations=3)
        predict_missing(model, y[N:], iterations=3)
        assert decompositions == []
        values = model.y_train if isinstance(model, BayesianGPLVM) else model.views_train[0]
        assert _data_factor(values).values is values


def test_training_after_a_first_evaluation_in_the_inference_mode(rng: np.random.Generator) -> None:
    """Autograd cannot use a tensor from the inference mode, so the factor must not be one."""
    model = make_model("bgplvm", make_data(rng, WIDE)[:N])
    with torch.inference_mode():
        value = model.objective()
    model.objective().backward()
    assert model.x_mean.grad is not None
    # A model from the inference mode has data without a version. The bound then uses the data.
    with torch.inference_mode():
        other = make_model("bgplvm", make_data(np.random.default_rng(1234), WIDE)[:N])
        torch.testing.assert_close(other.objective(), value, rtol=1e-12, atol=0.0)


def test_the_bounds_have_gradients_with_respect_to_wide_data(
    rng: np.random.Generator, test_latents: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """The factor has no gradient with respect to the data, so data that need a gradient do not use it."""
    y = torch.tensor(make_data(rng, WIDE))
    model = BayesianGPLVM(y[:N], Q, M, seed=0)

    def elbo(y_train: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(model, {"y_train": y_train}, ())

    def new_data(y_test: torch.Tensor) -> torch.Tensor:
        return model.new_data_bound(y_test, *(value.detach() for value in test_latents)).lower_bound

    for function, values in ((elbo, y[:N]), (new_data, y[N:])):
        values = values.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(function(values), values)
        direction = torch.tensor(rng.standard_normal(values.shape))
        with torch.no_grad():
            difference = (function(values + 1e-5 * direction) - function(values - 1e-5 * direction)) / 2e-5
        torch.testing.assert_close((gradient * direction).sum(), difference, rtol=1e-6, atol=1e-6)


def test_vmap_keeps_the_gradient_with_respect_to_wide_data(rng: np.random.Generator) -> None:
    """In ``vmap``, a tensor does not show that it needs a gradient."""
    model = make_model("bgplvm", make_data(rng, WIDE)[:N])
    data = torch.stack([torch.tensor(make_data(rng, WIDE)[:N]) for _ in range(3)])

    def elbo(y_train: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(model, {"y_train": y_train}, ())

    actual = torch.func.grad(lambda batch: torch.func.vmap(elbo)(batch).sum())(data)
    expected = torch.stack([torch.func.grad(elbo)(y_train) for y_train in data])
    assert expected.abs().max() > 1e-3
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.filterwarnings("ignore::FutureWarning")  # PyTorch 2.15 gives a warning about its own code here.
def test_forward_mode_derivative_with_respect_to_wide_data(rng: np.random.Generator) -> None:
    """The derivative of ``eigh`` is not finite for equal eigenvalues, for example the zeros of data with a low rank."""
    y = torch.tensor(make_data(rng, WIDE, rank=3)[:N])
    direction = torch.tensor(rng.standard_normal(y.shape))
    model = make_model("bgplvm", y.numpy())

    def elbo(y_train: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(model, {"y_train": y_train}, ())

    expected = (torch.func.grad(elbo)(y) * direction).sum()
    actual = torch.func.jvp(elbo, (y,), (direction,))[1]
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)
    with forward_ad.dual_level():
        dual = elbo(forward_ad.make_dual(y, direction))
        torch.testing.assert_close(forward_ad.unpack_dual(dual).tangent, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.filterwarnings("ignore")  # PyTorch gives warnings about its own code here.
@pytest.mark.parametrize("name", ["bgplvm", "mrd"])
def test_a_compiled_model_follows_a_change_of_the_data(name: str, rng: np.random.Generator) -> None:
    """Compiled code does not look at the version of the buffer again, so it must not contain the factor."""
    first, second = (make_data(rng, WIDE)[:N] for _ in range(2))
    for evaluate_first in (False, True):
        torch.compiler.reset()
        model = make_model(name, first)
        if evaluate_first:
            model.objective()
        compiled = torch.compile(model, backend="aot_eager")
        torch.testing.assert_close(compiled(), model.objective(), rtol=1e-12, atol=0.0)
        old_value = model.objective().detach()
        load(model, second)
        torch.testing.assert_close(compiled(), model.objective(), rtol=1e-12, atol=0.0)
        assert abs(model.objective() - old_value) > 1e-3


def test_the_factor_has_the_same_bits_in_each_call(rng: np.random.Generator) -> None:
    y = make_data(rng, WIDE)[:N]
    factors = {_data_factor(torch.tensor(y)).values.numpy().tobytes() for _ in heap_changes(rng, 50)}
    assert len(factors) == 1


def test_same_seed_gives_the_same_result_for_wide_data(rng: np.random.Generator) -> None:
    y = make_data(rng, WIDE)
    results = []
    for _ in range(2):
        model = BayesianGPLVM(y[:N], Q, M, seed=0)
        history = fit(model, 20)
        results.append((history, model.predict_new_latent_variables(y[N:], iterations=10).history))
    assert results[0] == results[1]


def test_the_factor_keeps_the_type_of_the_data(rng: np.random.Generator) -> None:
    y = torch.tensor(make_data(rng, WIDE)[:N])
    factor = _data_factor(y.to(torch.float32))
    assert factor.values.dtype == torch.float32
    assert factor.values.shape == (N, N)
    assert factor.num_dims == WIDE
    torch.testing.assert_close(factor.values @ factor.values.T, (y @ y.T).to(torch.float32), rtol=1e-4, atol=1e-4)
