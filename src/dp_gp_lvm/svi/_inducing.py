r"""The optimum of q(U) of an SVI model for given values of all other parameters.

With fixed samples of the latent points, the lower bound depends on the whitened distribution
:math:`q(v_d) = N(m_d, S_d)` of observed dimension ``d`` only through the moments of its function values at the
sample points ``p``, and through the KL divergence to the standard normal prior:

.. math::

    \mu_p = a_p^\top m_d, \qquad \sigma^2_p = c_p + a_p^\top S_d a_p, \qquad
    L_d = \sum_p E_p(\mu_p, \sigma^2_p) - KL(N(m_d, S_d) \| N(0, I))

Here :math:`a_p` and :math:`c_p` are the results of :func:`~dp_gp_lvm.svi._bound.inducing_features`, and
:math:`E_p` is the expected log-likelihood of the observed value at point ``p``. With a mean function, its ``K``
weights are more entries of :math:`v_d`, and ``M`` in the shapes of this module is ``M + K``. At the optimum:

.. math::

    S_d^{-1} = I + A W A^\top, \qquad S_d^{-1} m_d = A (g + W \mu), \qquad
    g_p = \frac{\partial E_p}{\partial \mu_p}, \qquad W_{pp} = -2 \frac{\partial E_p}{\partial \sigma^2_p}

For a Gaussian likelihood, :math:`W` and :math:`g + W \mu` do not depend on q(U). Then the two equations give the
optimum in one step. It is the q(U) of Titsias (2009), with sums over the samples in place of the psi statistics.
For each other likelihood, the two equations are one step of Newton's method. It is the same as a natural-gradient
step with a step size of 1 (Khan and Lin 2017; Salimbeni, Eleftheriadis, and Hensman 2018). The function repeats the
step until the bound does not increase more. A step that makes the bound of an observed dimension smaller is made
shorter for that dimension.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from dp_gp_lvm._numerics import solve_lower, transpose
from dp_gp_lvm.likelihoods import GaussianLikelihood, Likelihood

_LOG_2PI = math.log(2.0 * math.pi)

#: The maximum number of Newton steps for a likelihood that is not Gaussian.
MAX_NEWTON_STEPS = 20

#: The Newton steps stop when one step increases the bound by less than this fraction of its magnitude. If the
#: magnitude is less than 1, the limit is this value.
NEWTON_RELATIVE_CHANGE = 1e-7

#: The number of times that a Newton step can become shorter. Each time, the step size is divided by
#: :data:`STEP_DIVISOR`.
MAX_SHORTER_STEPS = 6

#: The divisor of the step size of a Newton step that made the bound smaller.
STEP_DIVISOR = 4.0

#: A Newton step is accepted if it does not make the bound of an observed dimension smaller by more than this fraction
#: of its magnitude. If the magnitude is less than 1, the limit is this value. The limit is the rounding error of the
#: bound, so that a step at the optimum is not made shorter without a reason.
ROUNDING = 1e-10


def _from_natural(precision: torch.Tensor, linear: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the means and the Cholesky factors of Gaussians with the given precisions and linear terms.

    Parameters
    ----------
    precision : torch.Tensor
        The precision matrices, with the shape ``(D, M, M)``.
    linear : torch.Tensor
        The product of each precision matrix and its mean, with the shape ``(D, M, 1)``.

    Returns
    -------
    tuple of torch.Tensor
        The means, with the shape ``(D, M)``, and the lower Cholesky factors of the covariances, with the shape
        ``(D, M, M)``.
    """
    factor = torch.linalg.cholesky(precision)
    covariance = torch.cholesky_inverse(factor)
    mean = torch.cholesky_solve(linear, factor).squeeze(-1)
    return mean, torch.linalg.cholesky(0.5 * (covariance + transpose(covariance)))


class _Bound:
    """The lower bound of each observed dimension as a function of q(U), for given features.

    Parameters
    ----------
    likelihood : Likelihood
        The likelihood of the observed values.
    hyperparameters : mapping of str to torch.Tensor
        The hyperparameters of the likelihood, each with the shape ``(D, K)`` or ``(1, K)``.
    y : torch.Tensor
        The observed value at each sample point, with the shape ``(D, P)``. ``NaN`` marks a missing value.
    features : torch.Tensor
        The vectors ``a`` of the sample points, with the shape ``(D, M, P)`` or ``(1, M, P)``.
    residual : torch.Tensor
        The variances ``c`` of the sample points, with the shape ``(D, P)`` or ``(1, P)``.
    offset : torch.Tensor or None
        The bias of each observed dimension, with the shape ``(D, 1)``.
    weight : float
        The weight of each sample point in the bound: the reciprocal of the number of samples.
    """

    def __init__(
        self,
        likelihood: Likelihood,
        hyperparameters: Mapping[str, torch.Tensor],
        y: torch.Tensor,
        features: torch.Tensor,
        residual: torch.Tensor,
        offset: torch.Tensor | None,
        weight: float,
    ) -> None:
        self.likelihood = likelihood
        self.hyperparameters = {name: value.detach() for name, value in hyperparameters.items()}
        self.y = y
        self.features = features.detach()
        self.residual = residual.detach()
        self.offset = None if offset is None else offset.detach()
        self.weight = weight

    def moments(self, mean: torch.Tensor, tril: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the means and the variances of the function values, each with the shape ``(D, P)``."""
        f_mean = (mean.unsqueeze(1) @ self.features).squeeze(1)
        f_variance = self.residual + ((transpose(tril) @ self.features) ** 2).sum(dim=1)
        return f_mean, f_variance

    def data_terms(
        self, f_mean: torch.Tensor, f_variance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the expected log-likelihood of each observed dimension, and its gradients.

        Parameters
        ----------
        f_mean : torch.Tensor
            The means of the function values without the bias, with the shape ``(D, P)``.
        f_variance : torch.Tensor
            The variances of the function values, with the shape ``(D, P)``.

        Returns
        -------
        tuple of torch.Tensor
            The weighted sum over the sample points, with the shape ``(D,)``, and its gradients with respect to the
            means and the variances, each with the shape ``(D, P)``.
        """
        with torch.enable_grad():
            f_mean = f_mean.detach().requires_grad_(True)
            f_variance = f_variance.detach().requires_grad_(True)
            biased = f_mean if self.offset is None else f_mean + self.offset
            values = self.likelihood.expected_log_prob(self.y, biased, f_variance, self.hyperparameters)
            expected = self.weight * values.sum(dim=-1)
            gradient_mean, gradient_variance = torch.autograd.grad(expected.sum(), (f_mean, f_variance))
        return expected.detach(), gradient_mean, gradient_variance

    @staticmethod
    def kl(mean: torch.Tensor, tril: torch.Tensor) -> torch.Tensor:
        """Return ``KL(N(m_d, S_d) || N(0, I))`` of each observed dimension, with the shape ``(D,)``."""
        log_det = 2.0 * torch.log(torch.diagonal(tril, dim1=-2, dim2=-1)).sum(dim=-1)
        return 0.5 * ((tril**2).sum(dim=(-2, -1)) + (mean**2).sum(dim=-1) - mean.shape[-1] - log_det)

    def natural(
        self, f_mean: torch.Tensor, gradient_mean: torch.Tensor, gradient_variance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the precision and the linear term of the Newton step, with the shapes ``(D, M, M)``, ``(D, M, 1)``."""
        curvature = (-2.0 * gradient_variance).clamp_min(0.0)
        identity = torch.eye(self.features.shape[1], dtype=f_mean.dtype, device=f_mean.device)
        precision = identity + (self.features * curvature.unsqueeze(1)) @ transpose(self.features)
        linear = self.features @ (gradient_mean + curvature * f_mean).unsqueeze(-1)
        return precision, linear


def optimal_inducing_distribution(
    likelihood: Likelihood,
    hyperparameters: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    features: torch.Tensor,
    residual: torch.Tensor,
    offset: torch.Tensor | None,
    u_mean: torch.Tensor,
    u_tril: torch.Tensor,
    weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the whitened q(U) that maximises the lower bound for given sample points.

    Parameters
    ----------
    likelihood : Likelihood
        The likelihood of the observed values.
    hyperparameters : mapping of str to torch.Tensor
        The hyperparameters of the likelihood, each with the shape ``(D, K)`` or ``(1, K)``.
    y : torch.Tensor
        The observed value at each sample point, with the shape ``(D, P)``. ``NaN`` marks a missing value.
    features : torch.Tensor
        The vectors ``a`` of the sample points, with the shape ``(D, M, P)`` or ``(1, M, P)``.
    residual : torch.Tensor
        The variances ``c`` of the sample points, with the shape ``(D, P)`` or ``(1, P)``.
    offset : torch.Tensor or None
        The bias of each observed dimension, with the shape ``(D, 1)``.
    u_mean : torch.Tensor
        The present means ``m_d``, with the shape ``(D, M)``. The Newton steps start here. A Gaussian likelihood
        does not use them.
    u_tril : torch.Tensor
        The present Cholesky factors of the covariances ``S_d``, with the shape ``(D, M, M)``.
    weight : float
        The weight of each sample point in the bound: the reciprocal of the number of samples.

    Returns
    -------
    tuple of torch.Tensor
        The means ``m_d``, with the shape ``(D, M)``, and the lower Cholesky factors of the covariances ``S_d``, with
        the shape ``(D, M, M)``. For a likelihood that is not Gaussian, the bound of each observed dimension is not
        smaller than with the present q(U), apart from the rounding error.
    """
    bound = _Bound(likelihood, hyperparameters, y, features, residual, offset, weight)
    with torch.no_grad():
        mean, tril = u_mean.detach(), u_tril.detach()
        if isinstance(likelihood, GaussianLikelihood):
            # The Newton step does not depend on the point of the expansion. A zero mean and no covariance are the
            # values with the least work.
            f_mean = torch.zeros_like(y)
            _, gradient_mean, gradient_variance = bound.data_terms(f_mean, bound.residual.expand_as(y))
            return _from_natural(*bound.natural(f_mean, gradient_mean, gradient_variance))
        f_mean, f_variance = bound.moments(mean, tril)
        expected, gradient_mean, gradient_variance = bound.data_terms(f_mean, f_variance)
        value = expected - bound.kl(mean, tril)
        for _ in range(MAX_NEWTON_STEPS):
            precision, linear = bound.natural(f_mean, gradient_mean, gradient_variance)
            old_precision = torch.cholesky_inverse(tril)
            old_linear = old_precision @ mean.unsqueeze(-1)
            step = torch.ones_like(value).reshape(-1, 1, 1)
            accepted = torch.zeros_like(value, dtype=torch.bool)
            new_mean, new_tril, new_value = mean, tril, value
            for _ in range(1 + MAX_SHORTER_STEPS):
                trial_mean, trial_tril = _from_natural(
                    (1.0 - step) * old_precision + step * precision, (1.0 - step) * old_linear + step * linear
                )
                f_mean, f_variance = bound.moments(trial_mean, trial_tril)
                expected, gradient_mean, gradient_variance = bound.data_terms(f_mean, f_variance)
                trial_value = expected - bound.kl(trial_mean, trial_tril)
                better = (trial_value >= value - ROUNDING * value.abs().clamp_min(1.0)) & ~accepted
                new_mean = torch.where(better.unsqueeze(-1), trial_mean, new_mean)
                new_tril = torch.where(better.reshape(-1, 1, 1), trial_tril, new_tril)
                new_value = torch.where(better, trial_value, new_value)
                accepted = accepted | better
                if bool(accepted.all()):
                    break
                step = torch.where(accepted.reshape(-1, 1, 1), step, step / STEP_DIVISOR)
            increase = float((new_value - value).sum())
            if not bool(better.all()):
                # The last trial is not the accepted point of each observed dimension.
                f_mean, f_variance = bound.moments(new_mean, new_tril)
                _, gradient_mean, gradient_variance = bound.data_terms(f_mean, f_variance)
            mean, tril, value = new_mean, new_tril, new_value
            if increase <= NEWTON_RELATIVE_CHANGE * max(abs(float(value.sum())), 1.0):
                break
    return mean, tril


def gaussian_optimum_bound(
    noise_precision: torch.Tensor,
    target: torch.Tensor,
    observed: torch.Tensor | None,
    features: torch.Tensor,
    residual: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    r"""Return the lower bound of observed dimensions at the optimum of q(U), for a Gaussian likelihood.

    For a Gaussian likelihood with the noise precision :math:`\beta`, the optimum of the bound :math:`L_d` of the
    module docstring has a closed form. With the weight ``w`` of each sample point, the target values ``t`` (the
    observed values minus the bias), :math:`\Lambda = I + w \beta A A^\top`, and ``n`` observed values:

    .. math::

        \max_{q(v_d)} L_d = \frac{n}{2} \log \frac{\beta}{2 \pi} - \frac{w \beta}{2} \sum_p (t_p^2 + c_p)
        + \frac{(w \beta)^2}{2} t^\top A^\top \Lambda^{-1} A t - \frac{1}{2} \log |\Lambda|

    This is the collapsed bound of Titsias (2009), with sums over the samples in place of the psi statistics. The
    sums use only the sample points with an observed value.

    Parameters
    ----------
    noise_precision : torch.Tensor
        The noise precisions, with the shape ``(B, 1)``: one for each set of hyperparameters.
    target : torch.Tensor
        The target values at the sample points, with the shape ``(B, J, P)`` or ``(1, J, P)``: ``J`` observed
        dimensions for each set of hyperparameters. A missing value must be zero.
    observed : torch.Tensor or None
        1 for an observed value and 0 for a missing value, with the shape of ``target``. ``None`` means that all
        values are observed.
    features : torch.Tensor
        The vectors ``a`` of the sample points, with the shape ``(B, M, P)``.
    residual : torch.Tensor
        The variances ``c`` of the sample points, with the shape ``(B, P)``.
    weight : float
        The weight of each sample point in the bound: the reciprocal of the number of samples.

    Returns
    -------
    torch.Tensor
        The bound of each observed dimension with each set of hyperparameters, with the shape ``(B, J)``.
    """
    scaled = weight * noise_precision
    identity = torch.eye(features.shape[1], dtype=features.dtype, device=features.device)
    projected = features @ transpose(target)
    if observed is None:
        factor = torch.linalg.cholesky(identity + scaled.unsqueeze(-1) * (features @ transpose(features)))
        fit = (solve_lower(factor, projected) ** 2).sum(dim=1)
        log_det = torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum(dim=-1, keepdim=True)
        count: float | torch.Tensor = weight * target.shape[-1]
        trace = residual.sum(dim=-1, keepdim=True)
    else:
        gram = (features.unsqueeze(1) * observed.unsqueeze(2)) @ transpose(features).unsqueeze(1)
        factor = torch.linalg.cholesky(identity + scaled.reshape(-1, 1, 1, 1) * gram)
        fit = (solve_lower(factor, transpose(projected).unsqueeze(-1)) ** 2).sum(dim=(-2, -1))
        log_det = torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum(dim=-1)
        count = weight * observed.sum(dim=-1)
        trace = (residual.unsqueeze(1) * observed).sum(dim=-1)
    squares = (target**2).sum(dim=-1)
    return (
        0.5 * count * (torch.log(noise_precision) - _LOG_2PI)
        - 0.5 * scaled * (squares + trace)
        + 0.5 * scaled**2 * fit
        - log_det
    )
