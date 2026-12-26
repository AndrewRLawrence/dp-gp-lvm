"""Entropies, log densities, and the KL divergence that the models use.

All functions operate element-wise on tensors, unless the docstring gives a different rule.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from dp_gp_lvm._numerics import LOG_2PI


def beta_entropy(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Return the entropy of beta distributions with the shape parameters ``alpha`` and ``beta``."""
    total = alpha + beta
    return (
        torch.lgamma(alpha)
        + torch.lgamma(beta)
        - torch.lgamma(total)
        - (alpha - 1.0) * torch.special.digamma(alpha)
        - (beta - 1.0) * torch.special.digamma(beta)
        + (total - 2.0) * torch.special.digamma(total)
    )


def gamma_entropy(shape: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """Return the entropy of gamma distributions with a shape and a rate."""
    return shape - torch.log(rate) + torch.lgamma(shape) + (1.0 - shape) * torch.special.digamma(shape)


def multinomial_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Return the entropy of categorical distributions. The last dimension of ``probs`` has the probabilities.

    A probability of zero adds zero to the entropy, because ``p log p`` goes to zero with ``p``. The gradient of this
    term is also zero. For a softmax, this is the limit of the gradient with respect to the logits.
    """
    return -(probs * torch.log(torch.where(probs > 0.0, probs, 1.0))).sum(dim=-1)


def log_normal_log_pdf(x: torch.Tensor) -> torch.Tensor:
    """Return the log density of the standard log-normal distribution at each point: ``log(x)`` is N(0, 1)."""
    log_x = torch.log(x)
    return -log_x - 0.5 * (LOG_2PI + log_x**2)


def log_normal_prior(values: Iterable[torch.Tensor]) -> torch.Tensor:
    """Return the sum of the standard log-normal log densities of all entries of some tensors, as a scalar."""
    return torch.stack([log_normal_log_pdf(value).sum() for value in values]).sum()


def kl_standard_normal(mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    """Return ``KL(N(mean, variance) || N(0, I))``, summed over all entries ``(N, Q)``, as a scalar."""
    num_samples, num_latent_dims = mean.shape
    return 0.5 * ((mean**2).sum() + (variance - torch.log(variance)).sum() - num_samples * num_latent_dims)
