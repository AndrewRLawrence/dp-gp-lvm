"""Result types and the optimiser for the variational posterior q(X*) of test data."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from dp_gp_lvm._numerics import inverse_softplus, positive
from dp_gp_lvm.optim import OptimiserName, minimise

#: The initial variance of q(X*). The legacy code uses this value for all models.
TEST_INITIAL_VARIANCE = 1.0


@dataclass(frozen=True)
class NewDataBound:
    """The lower bound terms for new, fully observed test data.

    Attributes
    ----------
    lower_bound : torch.Tensor
        The lower bound of the training data and the test data together.
    test_log_likelihood : torch.Tensor
        The approximate log-likelihood ``log p(Y*|Y) ≈ F(q(X, X*)) - F(q(X))`` of the test data, from Damianou et al.
        (2016), eq. (36). ``F(q(X, X*))`` is the lower bound above. ``F(q(X))`` is the lower bound of the training data.
    """

    lower_bound: torch.Tensor
    test_log_likelihood: torch.Tensor


@dataclass(frozen=True)
class MissingDataBound:
    """The lower bound and the predictive distribution for partly observed test data.

    Attributes
    ----------
    lower_bound : torch.Tensor
        The lower bound of the training data and the observed test data together.
    mean : torch.Tensor
        The predictive mean of each predicted dimension, with the shape ``(N*, Du)``.
    variance : torch.Tensor
        The predictive variance of each predicted dimension, with the shape ``(N*, Du)``.
    """

    lower_bound: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor

    @property
    def covariance(self) -> torch.Tensor:
        """The diagonal covariance matrix of each predicted dimension, with the shape ``(Du, N*, N*)``."""
        return torch.diag_embed(self.variance.T)


@dataclass(frozen=True)
class ViewsMissingDataBound:
    """The lower bound and the predictive distribution for unobserved views (MRD).

    Attributes
    ----------
    lower_bound : torch.Tensor
        The lower bound of the training data and the observed test views together.
    means : list of torch.Tensor
        The predictive mean of each predicted view, each with the shape ``(N*, Dv)``.
    variances : list of torch.Tensor
        The predictive variance of each predicted view, each with the shape ``(N*, Dv)``.
    """

    lower_bound: torch.Tensor
    means: list[torch.Tensor]
    variances: list[torch.Tensor]

    @property
    def covariances(self) -> list[torch.Tensor]:
        """The diagonal covariance matrices of each predicted view, each with the shape ``(Dv, N*, N*)``."""
        return [torch.diag_embed(variance.T) for variance in self.variances]


@dataclass(frozen=True)
class LatentPrediction:
    """The optimised q(X*) for new test data.

    Attributes
    ----------
    latent_mean : torch.Tensor
        The means of q(X*), with the shape ``(N*, Q)``.
    latent_variance : torch.Tensor
        The diagonal variances of q(X*), with the shape ``(N*, Q)``.
    bound : NewDataBound
        The lower bound terms at the optimised q(X*).
    history : list of float
        The lower bound before each optimiser step.
    """

    latent_mean: torch.Tensor
    latent_variance: torch.Tensor
    bound: NewDataBound
    history: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class MissingDataPrediction[BoundT: (MissingDataBound, ViewsMissingDataBound)]:
    """The optimised q(X*) and the predictive distribution for partly observed test data.

    The type parameter is :class:`MissingDataBound` for single-view models and :class:`ViewsMissingDataBound` for MRD.

    Attributes
    ----------
    latent_mean : torch.Tensor
        The means of q(X*), with the shape ``(N*, Q)``.
    latent_variance : torch.Tensor
        The diagonal variances of q(X*), with the shape ``(N*, Q)``.
    bound : MissingDataBound or ViewsMissingDataBound
        The lower bound and the predictive distribution at the optimised q(X*).
    history : list of float
        The lower bound before each optimiser step.
    """

    latent_mean: torch.Tensor
    latent_variance: torch.Tensor
    bound: BoundT
    history: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class InputPrediction:
    """The prediction at new inputs of a GP prior on the latent space, without test data.

    Attributes
    ----------
    latent_mean : torch.Tensor
        The marginal means of q(X*), with the shape ``(N*, Q)``.
    latent_variance : torch.Tensor
        The marginal variances of q(X*), with the shape ``(N*, Q)``.
    mean : torch.Tensor
        The predictive mean of each observed dimension, with the shape ``(N*, D)``.
    variance : torch.Tensor
        The predictive variance of each observed dimension, with the shape ``(N*, D)``.
    """

    latent_mean: torch.Tensor
    latent_variance: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor


@dataclass(frozen=True)
class ViewsInputPrediction:
    """The prediction of each view at new inputs of a GP prior on the latent space, without test data (MRD).

    Attributes
    ----------
    latent_mean : torch.Tensor
        The marginal means of q(X*), with the shape ``(N*, Q)``.
    latent_variance : torch.Tensor
        The marginal variances of q(X*), with the shape ``(N*, Q)``.
    means : list of torch.Tensor
        The predictive mean of each view, each with the shape ``(N*, Dv)``.
    variances : list of torch.Tensor
        The predictive variance of each view, each with the shape ``(N*, Dv)``.
    """

    latent_mean: torch.Tensor
    latent_variance: torch.Tensor
    means: list[torch.Tensor]
    variances: list[torch.Tensor]


class TestLatents(nn.Module):
    """The free parameters that a fit of test data changes.

    With the standard normal prior, they are the means and the variances of q(X*), each with the shape ``(N*, Q)``. A GP
    prior couples the training and the test points, so the fit also changes a copy of the free parameters of the
    training points. ``train_mean`` and ``train_variance_raw``, each with the shape ``(N, Q)``, are their initial
    values. The prior maps the free parameters to the marginals of q(X, X*).
    """

    __test__ = False  # This is not a pytest test class.

    train_mean: nn.Parameter | None
    train_variance_raw: nn.Parameter | None

    def __init__(
        self,
        initial_mean: torch.Tensor,
        train_mean: torch.Tensor | None = None,
        train_variance_raw: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.mean = nn.Parameter(initial_mean.detach().clone())
        raw = inverse_softplus(TEST_INITIAL_VARIANCE, tuple(initial_mean.shape))
        self.variance_raw = nn.Parameter(torch.as_tensor(raw, dtype=initial_mean.dtype, device=initial_mean.device))
        for name, value in (("train_mean", train_mean), ("train_variance_raw", train_variance_raw)):
            self.register_parameter(name, None if value is None else nn.Parameter(value.detach().clone()))

    @property
    def variance(self) -> torch.Tensor:
        """The free variances of the test points, with the shape ``(N*, Q)``."""
        return positive(self.variance_raw)

    @property
    def free_mean(self) -> torch.Tensor:
        """The free means of all points in the fit: ``(N*, Q)``, or ``(N + N*, Q)`` with the training points first."""
        return self.mean if self.train_mean is None else torch.cat([self.train_mean, self.mean])

    @property
    def free_variance(self) -> torch.Tensor:
        """The free variances of all points in the fit, with the shape of ``free_mean``."""
        if self.train_variance_raw is None:
            return self.variance
        return torch.cat([positive(self.train_variance_raw), self.variance])


@contextmanager
def frozen(parameters: Iterable[nn.Parameter]) -> Generator[None]:
    """Stop gradient tracking for some parameters in the context, and then restore it."""
    flags = [(parameter, parameter.requires_grad) for parameter in parameters]
    for parameter, _ in flags:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)


def optimise_test_latents(
    lower_bound: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    latents: TestLatents,
    *,
    iterations: int,
    learning_rate: float,
    optimiser: OptimiserName = "adam-lbfgs",
) -> list[float]:
    """Maximise a lower bound with respect to the free parameters of q(X*), or of q(X, X*), in place.

    ``lower_bound`` is a function of the free means and the free variances. The caller must freeze the model parameters.
    If ``latents`` has free parameters of the training points, they start at the optimum of the training. Adam steps can
    move them away from it. Thus, with ``"adam-lbfgs"``, the Adam steps change only the test points, and the L-BFGS
    steps change all points.

    The result is the lower bound before each step of :func:`~dp_gp_lvm.optim.minimise`.
    """

    def objective() -> torch.Tensor:
        return -lower_bound(latents.free_mean, latents.free_variance)

    history = minimise(
        objective,
        latents.parameters(),
        iterations,
        learning_rate,
        optimiser=optimiser,
        adam_parameters=[latents.mean, latents.variance_raw],
    )
    return [-value for value in history]
