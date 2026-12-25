"""The legacy lower bound of the Dirichlet process with ``mask_size > 1``, for the golden values of the training.

``docs/legacy-quirks.md`` describes the difference (item 4).
"""

from __future__ import annotations

import torch

from dp_gp_lvm import DPGPLVM, DirichletProcess
from dp_gp_lvm.dirichlet_process import _exclusive_reverse_cumsum
from dp_gp_lvm.distributions import beta_entropy, gamma_entropy, multinomial_entropy


def dp_elbo(dp: DirichletProcess) -> torch.Tensor:
    """Return the legacy DP lower bound. With ``mask_size > 1``, it counts every row of Φ (item 4)."""
    phi = dp.assignments
    gamma_1, gamma_2 = dp.q_v
    w_1, w_2 = dp.q_alpha
    s_1, s_2 = dp.alpha_prior[0], dp.alpha_prior[1]
    digamma = torch.special.digamma
    digamma_sum = digamma(gamma_1 + gamma_2)
    ev_log_p_z_given_v = (
        phi[:, :-1] * (digamma(gamma_1) - digamma_sum)
        + _exclusive_reverse_cumsum(phi)[:, :-1] * (digamma(gamma_2) - digamma_sum)
    ).sum()
    ev_log_p_v_given_alpha = (dp.truncation_level - 1.0) * (digamma(w_1) - torch.log(w_2)) + ((w_1 / w_2) - 1.0) * (
        digamma(gamma_2) - digamma_sum
    ).sum()
    ev_log_p_alpha = (
        s_1 * torch.log(s_2) - torch.lgamma(s_1) + (s_1 - 1.0) * (digamma(w_1) - torch.log(w_2)) - s_2 * (w_1 / w_2)
    )
    entropy_q_z = multinomial_entropy(phi).sum()
    entropy_q_v = beta_entropy(gamma_1, gamma_2).sum()
    entropy_q_alpha = gamma_entropy(w_1, w_2)
    return ev_log_p_z_given_v + ev_log_p_v_given_alpha + ev_log_p_alpha + entropy_q_z + entropy_q_v + entropy_q_alpha


class LegacyDirichletProcess(DirichletProcess):
    """A Dirichlet process with the legacy lower bound (item 4)."""

    def elbo(self) -> torch.Tensor:
        return dp_elbo(self)


def use_legacy_dirichlet_process(model: DPGPLVM) -> None:
    """Replace the Dirichlet process of a model with one that has the legacy lower bound.

    Call this function before you set the parameters. The new process has new parameters.
    """
    dp = model.dp
    model.dp = LegacyDirichletProcess(
        dp.num_samples,
        dp.truncation_level,
        tuple(dp.alpha_prior.tolist()),
        dp.mask_size,
        dtype=dp.phi_logits.dtype,
        device=dp.phi_logits.device,
    )
