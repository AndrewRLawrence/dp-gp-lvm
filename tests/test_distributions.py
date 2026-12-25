"""Tests of the distributions against scipy.stats."""

from __future__ import annotations

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from dp_gp_lvm.distributions import (
    beta_entropy,
    gamma_entropy,
    kl_standard_normal,
    log_normal_log_pdf,
    multinomial_entropy,
)

positive = st.floats(min_value=0.05, max_value=50.0, allow_nan=False, allow_infinity=False)


def t(x: np.ndarray | float) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


@settings(deadline=None, max_examples=50)
@given(a=positive, b=positive)
def test_beta_entropy_matches_scipy(a: float, b: float) -> None:
    np.testing.assert_allclose(
        (beta_entropy(t(a), t(b)).detach().item()), stats.beta(a, b).entropy(), rtol=1e-8, atol=1e-10
    )


@settings(deadline=None, max_examples=50)
@given(shape=positive, rate=positive)
def test_gamma_entropy_matches_scipy(shape: float, rate: float) -> None:
    expected = stats.gamma(shape, scale=1.0 / rate).entropy()
    np.testing.assert_allclose((gamma_entropy(t(shape), t(rate)).detach().item()), expected, rtol=1e-8, atol=1e-10)


def test_multinomial_entropy_matches_scipy(rng: np.random.Generator) -> None:
    probs = rng.dirichlet(np.ones(5), size=4)
    np.testing.assert_allclose(multinomial_entropy(t(probs)).numpy(), stats.entropy(probs, axis=-1))


def test_multinomial_entropy_of_a_zero_probability(rng: np.random.Generator) -> None:
    """A class with a probability of zero does not change the entropy or the gradient of the other classes."""
    logits = t(rng.standard_normal((4, 3))).requires_grad_(True)
    entropy = multinomial_entropy(torch.softmax(logits, dim=-1))
    (expected,) = torch.autograd.grad(entropy.sum(), logits)
    more_logits = torch.cat([logits.detach(), t(np.full((4, 1), -800.0))], dim=-1).requires_grad_(True)
    probs = torch.softmax(more_logits, dim=-1)
    assert torch.all(probs[:, 3] == 0.0)
    more_entropy = multinomial_entropy(probs)
    (gradient,) = torch.autograd.grad(more_entropy.sum(), more_logits)
    torch.testing.assert_close(more_entropy, entropy, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(gradient, torch.cat([expected, torch.zeros_like(expected[:, :1])], dim=-1))


def test_log_normal_log_pdf_matches_scipy(rng: np.random.Generator) -> None:
    x = np.exp(rng.standard_normal(10))
    np.testing.assert_allclose(log_normal_log_pdf(t(x)).numpy(), stats.lognorm(s=1.0).logpdf(x), rtol=1e-12)


def test_kl_standard_normal_matches_univariate_sum(rng: np.random.Generator) -> None:
    mean = rng.standard_normal((5, 3))
    var = np.exp(rng.standard_normal((5, 3)))
    expected = np.sum(0.5 * (var + mean**2 - 1.0 - np.log(var)))
    np.testing.assert_allclose((kl_standard_normal(t(mean), t(var)).detach().item()), expected, rtol=1e-12)


def test_kl_standard_normal_is_zero_at_the_prior() -> None:
    assert (
        kl_standard_normal(torch.zeros(4, 2, dtype=torch.float64), torch.ones(4, 2, dtype=torch.float64))
        .detach()
        .item()
    ) == 0.0
