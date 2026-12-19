"""The base classes of the SVI models, their constants, and the helpers for the hyperparameters."""

from __future__ import annotations

import math
import warnings
from abc import abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, get_args, override

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._base import INIT_NOISE_SCALE, LatentVariableModel, check_positive_int
from dp_gp_lvm._init import nearest_observed_neighbour
from dp_gp_lvm._numerics import DTYPE, ArrayInput, inverse_softplus, positive
from dp_gp_lvm.distributions import log_normal_log_pdf
from dp_gp_lvm.latent_priors import JointLatents, LatentPrior
from dp_gp_lvm.likelihoods import GaussianLikelihood, Likelihood
from dp_gp_lvm.means import MeanFunction, check_mean_function, count_weights, weight_moments
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import (
    InputPrediction,
    LatentPrediction,
    MissingDataBound,
    MissingDataPrediction,
    NewDataBound,
    frozen,
    optimise_test_latents,
)
from dp_gp_lvm.svi._bound import (
    initial_tril_raw,
    lower_triangular,
    raw_from_lower_triangular,
    sample_points,
    whitened_kl,
)
from dp_gp_lvm.svi._inducing import optimal_inducing_distribution

#: How a model draws the samples of the latent points.
#:
#: - ``"fixed"``: the same samples for each evaluation. The objective is deterministic, so L-BFGS can minimise it.
#:   This is the default without a mini-batch.
#: - ``"fresh"``: new samples for each evaluation of the objective. The objective is stochastic and unbiased.
#:   A mini-batch needs it.
type Sampling = Literal["fresh", "fixed"]


#: The default number of samples of each latent point for one evaluation of the objective.
DEFAULT_SAMPLES = 8


#: A model with fixed samples gives a warning if it has fewer samples than this. With 1 to 3 fixed samples, the
#: optimiser fits the samples: in 6 tests, the lower bound for other samples was 0.4 to 211 nats lower for each
#: observed value.
MIN_FIXED_SAMPLES = 4


#: The default number of samples of each latent point in :meth:`SVIModel.evaluate`.
EVALUATION_SAMPLES = 64


#: The seed of the samples in :meth:`SVIModel.evaluate`.
EVALUATION_SEED = 20190609


#: The seed of the fixed samples and of the initial values in a fit of test data. It is not the evaluation seed,
#: because the values that the fit reports must not use the samples that the fit optimised.
TEST_FIT_SEED = EVALUATION_SEED + 1


#: The seed of the samples of the test points in the values that a fit of test data reports.
TEST_EVALUATION_SEED = EVALUATION_SEED + 2


#: The smallest default number of fixed samples of each latent point in a fit of test data. In 6 tests, the test
#: log-likelihood of a fit with 8 samples was 9 to 282 nats lower than that of a fit with 256 samples. With 32
#: samples, it was 1.1 to 1.8 nats lower.
TEST_FIT_SAMPLES = 32


#: The initial value of every kernel hyperparameter and every likelihood hyperparameter.
INITIAL_HYPERPARAMETER = 1.0


def raw_parameters(
    shapes: Mapping[str, tuple[int, ...]], batch: int, dtype: torch.dtype, device: torch.device | str | None
) -> nn.ParameterDict:
    """Return raw parameters for positive hyperparameters.

    Each name of ``shapes`` gets one parameter with the shape ``(batch, *shape)``. Each parameter starts at
    :data:`INITIAL_HYPERPARAMETER`.
    """
    parameters = nn.ParameterDict()
    for name, shape in shapes.items():
        raw = inverse_softplus(INITIAL_HYPERPARAMETER, (batch, *shape))
        parameters[name] = nn.Parameter(torch.as_tensor(raw, dtype=dtype, device=device))
    return parameters


def positive_values(raw: nn.ParameterDict) -> dict[str, torch.Tensor]:
    """Return the value of each raw parameter after the softplus function."""
    return {name: positive(value) for name, value in raw.items()}


def log_normal_prior(values: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return the sum of the standard log-normal log densities of some hyperparameters (paper eq. 9).

    The result is zero if there are no hyperparameters.
    """
    terms = [log_normal_log_pdf(value).sum() for value in values.values()]
    return torch.stack(terms).sum() if terms else torch.zeros(())


@dataclass(frozen=True)
class TestFit:
    """The result of the fit of q(X*) to test data with an SVI model.

    Attributes
    ----------
    latent_mean : torch.Tensor
        The marginal means of q(X*), with the shape ``(N*, Q)``.
    latent_variance : torch.Tensor
        The marginal variances of q(X*), with the shape ``(N*, Q)``.
    lower_bound : torch.Tensor
        The lower bound of the training data and the observed test data together, without the prior terms of the
        hyperparameters. It is an estimate with :data:`EVALUATION_SAMPLES` samples that the fit did not use.
    test_log_likelihood : torch.Tensor
        The lower bound above minus the lower bound of the training data. It approximates ``log p(Y* | Y)``. The two
        bounds use the same samples for the training points.
    history : list of float
        The objective of the fit before each optimiser step: the terms of the lower bound that depend on q(X*), with
        the fixed samples of the fit. The optimiser fits these samples, so the last values are too high. Do not
        compare them with ``lower_bound``.
    """

    __test__ = False  # This is not a pytest test class.

    latent_mean: torch.Tensor
    latent_variance: torch.Tensor
    lower_bound: torch.Tensor
    test_log_likelihood: torch.Tensor
    history: list[float]


class SVIModel(LatentVariableModel):
    """The base class for the latent variable models with the doubly stochastic lower bound.

    A subclass gives the kernel of each observed dimension, the hyperparameters of the likelihood, and the prior
    terms of its hyperparameters. For this, it implements :meth:`function_moments`,
    :attr:`likelihood_hyperparameters`, and :meth:`prior_terms`. The other steps of the lower bound and of the
    predictions are in this class.

    Parameters
    ----------
    y_train : numpy.ndarray
        The training data, with the shape ``(N, D)``. ``NaN`` marks a missing value.
    num_latent_dims : int
        The number of latent dimensions ``Q``. It must be less than ``min(N, D)``.
    num_inducing_points : int
        The number of inducing points ``M``. It must not be more than ``N``.
    likelihood : Likelihood, optional
        The likelihood of the observed values. The default is :class:`~dp_gp_lvm.GaussianLikelihood`.
    latent_prior : LatentPrior, optional
        The prior on the latent space. The default is the standard normal prior.
    mean_function : type of MeanFunction, optional
        The mean function of the mapping from the latent space to the data, for example
        :class:`~dp_gp_lvm.LinearMean`. The default is a zero mean. q(U) then also has the weights of the mean
        function. The bias of each observed dimension keeps its first value, because the offset of the mean function
        has the same effect.
    num_samples : int, default 8
        The number of samples of each latent point for one evaluation of the objective.
    batch_size : int, optional
        The number of training points in each mini-batch. The default uses all training points. A mini-batch needs
        ``sampling="fresh"``.
    sampling : {"fixed", "fresh"}, optional
        ``"fixed"`` keeps the samples, so the objective is deterministic. L-BFGS and the comparison of restarts then
        work as for the collapsed models. The optimiser fits the fixed samples, so the objective in the training
        history is too low: use :meth:`evaluate` to report or to compare models. With fewer than 4 fixed samples,
        the model is not useful with other samples, and the class gives a warning.
        ``"fresh"`` draws new samples for each evaluation of the objective. Use it with an Adam optimiser.
        The default is ``"fixed"``, or ``"fresh"`` with a mini-batch.
    seed : int, optional
        The seed of the random generators for the initial values and for the samples.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters.
    device : torch.device or str, optional
        The device of the parameters.
    """

    #: The initial variance of each entry of q(X).
    initial_latent_variance = 1.0

    y_train: torch.Tensor
    base_samples: torch.Tensor | None
    bias: torch.Tensor | None

    def __init__(
        self,
        y_train: np.ndarray,
        num_latent_dims: int,
        num_inducing_points: int,
        *,
        likelihood: Likelihood | None = None,
        latent_prior: LatentPrior | None = None,
        mean_function: type[MeanFunction] | None = None,
        num_samples: int = DEFAULT_SAMPLES,
        batch_size: int | None = None,
        sampling: Sampling | None = None,
        seed: int | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        num_data, num_dims = y_train.shape
        check_positive_int("num_latent_dims", num_latent_dims)
        check_positive_int("num_inducing_points", num_inducing_points)
        check_positive_int("num_samples", num_samples)
        if num_inducing_points > num_data:
            msg = "The number of inducing points must not be more than the number of observations."
            raise ValueError(msg)
        if sampling is None:
            sampling = "fixed" if batch_size is None or batch_size == num_data else "fresh"
        if sampling not in get_args(Sampling.__value__):
            msg = f"The sampling must be 'fresh' or 'fixed'. The value is {sampling!r}."
            raise ValueError(msg)
        if batch_size is not None:
            check_positive_int("batch_size", batch_size)
            if batch_size > num_data:
                msg = "The batch size must not be more than the number of observations."
                raise ValueError(msg)
            if sampling == "fixed" and batch_size < num_data:
                msg = "A mini-batch needs sampling='fresh'. Fixed samples use all observations."
                raise ValueError(msg)
        if np.isnan(y_train).all(axis=0).any():
            msg = "Each observed dimension must have at least one observed value."
            raise ValueError(msg)
        if sampling == "fixed" and num_samples < MIN_FIXED_SAMPLES:
            msg = (
                f"With fewer than {MIN_FIXED_SAMPLES} fixed samples, the optimiser fits the samples, and the model "
                "is not useful with other samples. Use more samples, or sampling='fresh'."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        likelihood = GaussianLikelihood() if likelihood is None else likelihood
        rng = np.random.default_rng(seed)
        super().__init__(
            likelihood.start_values(y_train),
            num_latent_dims,
            self.initial_latent_variance,
            rng=rng,
            latent_prior=latent_prior,
            dtype=dtype,
            device=device,
        )
        self.likelihood = likelihood
        self.num_data, self.num_dims = num_data, num_dims
        self.num_samples = num_samples
        self.batch_size = None if batch_size == num_data else batch_size
        self.sampling: Sampling = sampling
        self.register_buffer("y_train", self._tensor(y_train))
        self.mean_function_family = mean_function
        bias = likelihood.initial_bias(y_train)
        if bias is not None and mean_function is not None:
            self.register_buffer("bias", self._tensor(bias))
        else:
            self.bias = None if bias is None else nn.Parameter(self._tensor(bias))
        # The weights of the mean function are the last inducing variables.
        num_variables = num_inducing_points + count_weights(mean_function, num_latent_dims)
        self.u_mean = nn.Parameter(self._tensor(np.zeros((num_dims, num_variables))))
        self.u_tril_raw = nn.Parameter(self._tensor(initial_tril_raw(num_dims, num_variables)))
        self._generator = torch.Generator()
        self._generator.manual_seed(int(rng.integers(2**31)) if seed is None else seed)
        if sampling == "fixed":
            self.register_buffer("base_samples", self._standard_normal(num_samples, num_data, self._generator))
        else:
            self.register_buffer("base_samples", None)

    def _standard_normal(self, num_samples: int, num_points: int, generator: torch.Generator) -> torch.Tensor:
        """Return standard normal samples with the shape ``(S, N, Q)``."""
        shape = (num_samples, num_points, self.num_latent_dims)
        return torch.randn(shape, generator=generator, dtype=self._dtype).to(self._device)

    @property
    def stochastic(self) -> bool:
        """True if each evaluation of the objective draws new samples. L-BFGS cannot minimise such an objective."""
        return self.sampling == "fresh"

    @property
    def u_tril(self) -> torch.Tensor:
        """The Cholesky factors of the covariances of the whitened q(U), with the shape ``(D, M, M)``.

        With a mean function, its ``K`` weights are more inducing variables, and the shape is ``(D, M + K, M + K)``.
        """
        return lower_triangular(self.u_tril_raw)

    def _weight_moments(
        self, mean_function: MeanFunction | None, dims: slice = slice(None)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the moments of q(w) of the weights of some observed dimensions, each with the shape ``(D, K)``."""
        mean_function = check_mean_function(mean_function)
        with torch.no_grad():
            return weight_moments(mean_function, self.u_mean[dims], (self.u_tril[dims] ** 2).sum(dim=-1))

    @property
    @abstractmethod
    def likelihood_hyperparameters(self) -> dict[str, torch.Tensor]:
        """The hyperparameters of the likelihood. Each one has the shape ``(D, K)``, or ``(1, K)`` if it is shared."""

    @abstractmethod
    def function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and the variance of the function value of each observed dimension at some latent points.

        ``x`` has the shape ``(P, Q)``. The moments of ``q(f | x)`` each have the shape ``(D, P)``. They do not include
        the bias.
        """

    @abstractmethod
    def inducing_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return the two quantities that give the function moments at some latent points for each q(U).

        Parameters
        ----------
        x : torch.Tensor
            The latent points, with the shape ``(P, Q)``.

        Returns
        -------
        tuple of torch.Tensor
            The vectors ``a``, with the shape ``(D, M, P)`` or ``(1, M, P)``, and the variances ``c``, with the shape
            ``(D, P)`` or ``(1, P)``. The function value of observed dimension ``d`` has the mean
            :math:`a^\top m_d` and the variance :math:`c + a^\top S_d a`, as :meth:`function_moments` gives them.
            With a mean function, the vectors also have its ``K`` scaled basis functions.
        """

    @abstractmethod
    def prior_terms(self) -> torch.Tensor:
        """Return the terms of the lower bound that do not depend on the data or on q(X) and q(U).

        The result is the log density of the hyperparameters, plus the lower bound of each other prior, as a scalar.
        """

    def set_inducing_distribution(self, mean: torch.Tensor, covariance: torch.Tensor) -> None:
        """Set the whitened q(U) to given means and covariances.

        Use it to start q(U) at known values, for example at the best q(U) for Gaussian noise. The parameter of the
        covariance is a Cholesky factor without constraints, so do not write to it directly.

        Parameters
        ----------
        mean : torch.Tensor
            The means ``m_d``, with the shape ``(D, M)``, or ``(D, M + K)`` with a mean function.
        covariance : torch.Tensor
            The covariances ``S_d``, with the shape ``(D, M, M)``, or ``(D, M + K, M + K)`` with a mean function. Each
            one must be positive definite.
        """
        with torch.no_grad():
            self.u_mean.copy_(mean)
            self.u_tril_raw.copy_(raw_from_lower_triangular(torch.linalg.cholesky(covariance)))

    def optimise_inducing_distribution(self) -> None:
        """Set q(U) to the optimum of the lower bound for the present values of all other parameters.

        For a Gaussian likelihood, the optimum has a closed form. For each other likelihood, Newton steps find it,
        and the lower bound is not smaller than before. With a mean function, q(U) includes its weights.
        :func:`~dp_gp_lvm.fit` calls this method before an evaluation of the objective if its option ``inducing`` is
        ``"after-adam"`` or ``"optimal"``.

        Raises
        ------
        ValueError
            If the model does not have fixed samples. With new samples for each evaluation, the optimum for one
            set of samples is not the optimum of the lower bound.
        """
        if self.base_samples is None:
            msg = "The optimum of q(U) needs fixed samples. Make the model with sampling='fixed'."
            raise ValueError(msg)
        with torch.no_grad():
            num_samples = self.base_samples.shape[0]
            features, residual = self.inducing_features(
                sample_points(self.latent_mean, self.latent_variance, self.base_samples)
            )
            mean, tril = optimal_inducing_distribution(
                self.likelihood,
                self.likelihood_hyperparameters,
                self.y_train.T.repeat(1, num_samples),
                features,
                residual,
                None if self.bias is None else self.bias.unsqueeze(-1),
                self.u_mean,
                self.u_tril,
                1.0 / num_samples,
            )
            self.u_mean.copy_(mean)
            self.u_tril_raw.copy_(raw_from_lower_triangular(tril))

    def _draw(self) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return the points and the standard normal samples for one evaluation of the objective.

        The first result has the indices of a mini-batch, or ``None`` for all training points. The samples have the
        shape ``(S, n, Q)``.
        """
        if self.base_samples is not None:
            return None, self.base_samples
        if self.batch_size is None:
            return None, self._standard_normal(self.num_samples, self.num_data, self._generator)
        index = torch.randperm(self.num_data, generator=self._generator)[: self.batch_size].to(self._device)
        return index, self._standard_normal(self.num_samples, self.batch_size, self._generator)

    def _expected_log_likelihood(self, index: torch.Tensor | None, base_samples: torch.Tensor) -> torch.Tensor:
        """Return a Monte Carlo estimate of ``Σ_n Σ_d E[log p(y_nd | f_nd)]`` for all training data.

        ``index`` has the training points of a mini-batch, or ``None`` for all training points. ``base_samples`` has
        the shape ``(S, n, Q)``. The sum over a mini-batch is scaled by ``N / n``.
        """
        mean, variance, y = self.latent_mean, self.latent_variance, self.y_train
        if index is not None:
            mean, variance, y = mean[index], variance[index], y[index]
        return self._data_term(y, mean, variance, base_samples) * (self.num_data / base_samples.shape[1])

    def _biased_function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the moments of :meth:`function_moments`, with the bias of each observed dimension in the mean."""
        f_mean, f_variance = self.function_moments(x)
        return (f_mean if self.bias is None else f_mean + self.bias.unsqueeze(-1)), f_variance

    def _data_term(
        self, y: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor, base_samples: torch.Tensor
    ) -> torch.Tensor:
        """Return a Monte Carlo estimate of ``Σ_n Σ_d E[log p(y_nd | f_nd)]`` for some data at some latent points.

        ``y`` has the shape ``(n, D)``, and ``NaN`` marks a missing value. ``mean`` and ``variance`` have the shape
        ``(n, Q)``, and ``base_samples`` has the shape ``(S, n, Q)``.
        """
        num_samples = base_samples.shape[0]
        f_mean, f_variance = self._biased_function_moments(sample_points(mean, variance, base_samples))
        values = self.likelihood.expected_log_prob(
            y.T.repeat(1, num_samples), f_mean, f_variance, self.likelihood_hyperparameters
        )
        return values.sum() / num_samples

    def _bound(self, expected_log_likelihood: torch.Tensor) -> torch.Tensor:
        """Return the lower bound for a value of the expected log-likelihood."""
        return (
            expected_log_likelihood - whitened_kl(self.u_mean, self.u_tril) - self.kl_divergence() + self.prior_terms()
        )

    def elbo(self) -> torch.Tensor:
        """Return an estimate of the lower bound from one draw of the samples.

        The value includes the log density of the hyperparameters.
        """
        return self._bound(self._expected_log_likelihood(*self._draw()))

    @override
    def objective(self) -> torch.Tensor:
        """Return the negative lower bound, which training minimises.

        With ``sampling="fresh"``, each call gives a different value.
        """
        return -self.elbo()

    def evaluate(self, num_samples: int = EVALUATION_SAMPLES) -> torch.Tensor:
        """Return a deterministic estimate of the objective with many samples and all training points.

        The function always uses the same samples. Thus, the values of two models are comparable, and the value of
        one model does not change between calls. :func:`~dp_gp_lvm.fit_restarts` uses this function to select a
        restart.

        Parameters
        ----------
        num_samples : int, default 64
            The number of samples of each latent point.

        Returns
        -------
        torch.Tensor
            The negative lower bound as a scalar.
        """
        total = torch.zeros((), dtype=self._dtype, device=self._device)
        for samples in self._evaluation_samples(num_samples, self.num_data):
            total = total + samples.shape[0] * self._expected_log_likelihood(None, samples)
        return -self._bound(total / num_samples)

    def _evaluation_samples(
        self, num_samples: int, num_points: int, seed: int = EVALUATION_SEED
    ) -> Iterator[torch.Tensor]:
        """Yield the standard normal samples of an evaluation in chunks of not more than ``self.num_samples``.

        The samples are always the same. The chunks keep the memory use of an evaluation as in training.
        """
        generator = torch.Generator()
        generator.manual_seed(seed)
        remaining = num_samples
        while remaining > 0:
            size = min(self.num_samples, remaining)
            yield self._standard_normal(size, num_points, generator)
            remaining -= size

    def predict_observations(
        self, latent_mean: torch.Tensor, latent_variance: torch.Tensor, num_samples: int = EVALUATION_SAMPLES
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive mean and variance of each observed dimension at latent points with uncertainty.

        Each sample of a latent point gives a Gaussian function value, and the likelihood gives the moments of the
        observed value. The result has the moments of the mixture over the samples.

        Parameters
        ----------
        latent_mean : torch.Tensor
            The marginal means of the latent points, with the shape ``(N*, Q)``.
        latent_variance : torch.Tensor
            The marginal variances of the latent points, with the shape ``(N*, Q)``.
        num_samples : int, default 64
            The number of samples of each latent point.

        Returns
        -------
        tuple of torch.Tensor
            The predictive means and variances, each with the shape ``(N*, D)``.
        """
        num_points = latent_mean.shape[0]
        hyperparameters = self.likelihood_hyperparameters
        first = torch.zeros((self.num_dims, num_points), dtype=self._dtype, device=self._device)
        second = torch.zeros_like(first)
        for samples in self._evaluation_samples(num_samples, num_points):
            f_mean, f_variance = self._biased_function_moments(sample_points(latent_mean, latent_variance, samples))
            mean, variance = self.likelihood.predictive_moments(f_mean, f_variance, hyperparameters)
            shape = (self.num_dims, samples.shape[0], num_points)
            mean, variance = mean.expand(f_mean.shape).reshape(shape), variance.expand(f_mean.shape).reshape(shape)
            first = first + mean.sum(dim=1)
            second = second + (variance + mean**2).sum(dim=1)
        mean = first / num_samples
        return mean.T, (second / num_samples - mean**2).T

    def predictive_log_density(
        self,
        y: ArrayInput,
        latent_mean: torch.Tensor,
        latent_variance: torch.Tensor,
        num_samples: int = EVALUATION_SAMPLES,
    ) -> torch.Tensor:
        """Return the log predictive density of each value of some data at latent points with uncertainty.

        Use this function to score held-out values, for each likelihood.

        Parameters
        ----------
        y : array_like
            The data, with the shape ``(N*, D)``. ``NaN`` marks a value without a score.
        latent_mean : torch.Tensor
            The marginal means of the latent points, with the shape ``(N*, Q)``.
        latent_variance : torch.Tensor
            The marginal variances of the latent points, with the shape ``(N*, Q)``.
        num_samples : int, default 64
            The number of samples of each latent point.

        Returns
        -------
        torch.Tensor
            The log predictive density of each value, with the shape ``(N*, D)``. It is zero for a ``NaN``.
        """
        data = self._tensor(y)
        num_points = latent_mean.shape[0]
        hyperparameters = self.likelihood_hyperparameters
        parts = []
        for samples in self._evaluation_samples(num_samples, num_points):
            f_mean, f_variance = self._biased_function_moments(sample_points(latent_mean, latent_variance, samples))
            values = self.likelihood.predictive_log_prob(
                data.T.repeat(1, samples.shape[0]), f_mean, f_variance, hyperparameters
            )
            parts.append(values.reshape(self.num_dims, samples.shape[0], num_points))
        return (torch.logsumexp(torch.cat(parts, dim=1), dim=1) - math.log(num_samples)).T

    def _initial_test_free_mean(
        self,
        y_test: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> torch.Tensor:
        """Return initial free means for q(X*): the latent mean of the nearest training row, plus a little noise.

        The distance between two rows is the mean squared difference of the values that the two rows have. With a
        GP prior, the free means of a test point in a training sequence start at zero. The latent means are then the
        GP prediction at the test inputs. See :meth:`~dp_gp_lvm.GPPrior.initial_test_free_mean` for a sequence that
        is not in the training data. The noise has a fixed seed, so each call gives the same values.
        """
        train, test = self.y_train.detach().cpu().numpy(), y_test.detach().cpu().numpy()
        index = torch.as_tensor(nearest_observed_neighbour(train, test), device=self.x_mean.device)
        rng = np.random.default_rng(TEST_FIT_SEED)
        noise = rng.normal(scale=INIT_NOISE_SCALE, size=(test.shape[0], self.num_latent_dims))
        mean = self.latent_mean.detach()[index] + self._tensor(noise)
        return self.latent_prior.initial_test_free_mean(mean, test_inputs, test_sequence_ids)

    def _test_bound(
        self,
        y_test: torch.Tensor,
        test_mean: torch.Tensor,
        test_variance: torch.Tensor,
        test_samples: torch.Tensor,
        train_samples: torch.Tensor,
        test_inputs: ArrayInput | None,
        test_sequence_ids: ArrayInput | None,
    ) -> tuple[torch.Tensor, JointLatents]:
        """Return the terms of the lower bound that depend on q(X*), and q(X, X*).

        q(U) is fixed, so the test data adds only its own expected log-likelihood. With a prior that couples the
        training and the test points, the term of the training data changes too.
        """
        latents = self._joint_latents(test_mean, test_variance, test_inputs, test_sequence_ids)
        bound = self._data_term(y_test, latents.test_mean, latents.test_variance, test_samples) - latents.kl
        if latents.coupled:
            bound = bound + self._data_term(self.y_train, latents.train_mean, latents.train_variance, train_samples)
        return bound, latents

    def _fit_test_data(
        self,
        y_test: torch.Tensor,
        *,
        iterations: int,
        learning_rate: float,
        optimiser: OptimiserName,
        num_samples: int | None,
        test_inputs: ArrayInput | None,
        test_sequence_ids: ArrayInput | None,
    ) -> TestFit:
        """Fit q(X*) to test data. The model and the state of its random generators do not change.

        The fit uses fixed samples, so its objective is deterministic and ``"adam-lbfgs"`` works. The optimiser fits
        these samples, so the objective of the fit is too high. Thus, the result has the lower bounds for
        :data:`EVALUATION_SAMPLES` other samples, as in :meth:`evaluate`. The samples have fixed seeds, so a second
        call with the same arguments gives the same result.
        """
        if torch.isnan(y_test).all():
            msg = "The test data must have at least one observed value."
            raise ValueError(msg)
        num_samples = max(self.num_samples, TEST_FIT_SAMPLES) if num_samples is None else num_samples
        num_test = y_test.shape[0]
        generator = torch.Generator()
        generator.manual_seed(TEST_FIT_SEED)
        test_samples = self._standard_normal(num_samples, num_test, generator)
        train_samples = self._standard_normal(num_samples, self.num_data, generator)

        def bound(mean: torch.Tensor, variance: torch.Tensor) -> tuple[torch.Tensor, JointLatents]:
            return self._test_bound(y_test, mean, variance, test_samples, train_samples, test_inputs, test_sequence_ids)

        latents = self._initial_test_latents(self._initial_test_free_mean(y_test, test_inputs, test_sequence_ids))
        with frozen(self):
            history = optimise_test_latents(
                lambda mean, variance: bound(mean, variance)[0],
                latents,
                iterations=iterations,
                learning_rate=learning_rate,
                optimiser=optimiser,
            )
        with torch.no_grad():
            joint = self._joint_latents(latents.free_mean, latents.free_variance, test_inputs, test_sequence_ids)
            joint_term, training_term = self._test_fit_terms(y_test, joint)
            kl_u = whitened_kl(self.u_mean, self.u_tril)
            lower_bound = joint_term - joint.kl - kl_u
            training_bound = training_term - self.kl_divergence() - kl_u
        return TestFit(
            joint.test_mean.detach(), joint.test_variance.detach(), lower_bound, lower_bound - training_bound, history
        )

    def _test_fit_terms(self, y_test: torch.Tensor, joint: JointLatents) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the expected log-likelihood of all data with q(X, X*), and of the training data with q(X).

        The estimates use :data:`EVALUATION_SAMPLES` samples that the fit did not use. The two terms use the same
        samples of the training points. Thus, the noise of these samples is not in the difference of the two terms.
        """
        test_term = training_term = joint_training_term = torch.zeros((), dtype=self._dtype, device=self._device)
        train_mean, train_variance = self.latent_mean, self.latent_variance
        chunks = zip(
            self._evaluation_samples(EVALUATION_SAMPLES, self.num_data),
            self._evaluation_samples(EVALUATION_SAMPLES, y_test.shape[0], TEST_EVALUATION_SEED),
            strict=True,
        )
        for train_samples, test_samples in chunks:
            weight = train_samples.shape[0] / EVALUATION_SAMPLES
            test_term = test_term + weight * self._data_term(y_test, joint.test_mean, joint.test_variance, test_samples)
            training_term = training_term + weight * self._data_term(
                self.y_train, train_mean, train_variance, train_samples
            )
            if joint.coupled:
                joint_training_term = joint_training_term + weight * self._data_term(
                    self.y_train, joint.train_mean, joint.train_variance, train_samples
                )
        return test_term + (joint_training_term if joint.coupled else training_term), training_term


class SingleViewSVIModel(SVIModel):
    """The base class for the SVI models with one data array. It has the prediction methods of these models."""

    def _test_data(self, y: ArrayInput, *, partial: bool) -> tuple[torch.Tensor, slice]:
        """Return test data with ``D`` columns, and the columns that a prediction returns.

        Partial test data can have fewer columns. The function then adds columns of ``NaN``, and the prediction
        returns these columns. With ``D`` columns, the prediction returns all columns.
        """
        data = self._tensor(y)
        width = data.shape[-1]
        if data.ndim != 2 or width == 0 or width > self.num_dims or (not partial and width != self.num_dims):
            limit = f"not more than {self.num_dims}" if partial else str(self.num_dims)
            msg = f"The test data must have the shape (N*, K), with {limit} columns. The shape is {tuple(data.shape)}."
            raise ValueError(msg)
        if width == self.num_dims:
            return data, slice(None)
        missing = torch.full((data.shape[0], self.num_dims - width), math.nan, dtype=data.dtype, device=data.device)
        return torch.cat([data, missing], dim=1), slice(width, None)

    def predict_new_latent_variables(
        self,
        y_test: ArrayInput,
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        optimiser: OptimiserName = "adam-lbfgs",
        num_samples: int | None = None,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> LatentPrediction:
        """Fit q(X*) for test data. The model parameters do not change.

        Parameters
        ----------
        y_test : array_like
            The test data, with the shape ``(N*, D)``. ``NaN`` marks a missing value.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        num_samples : int, optional
            The number of fixed samples of each latent point in the fit. The default is the larger of the number of
            the model and 32. With fewer samples, the fit can stop far from the best q(X*).
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        LatentPrediction
            The optimised q(X*) and the lower bound terms.
        """
        data, _ = self._test_data(y_test, partial=False)
        fit = self._fit_test_data(
            data,
            iterations=iterations,
            learning_rate=learning_rate,
            optimiser=optimiser,
            num_samples=num_samples,
            test_inputs=test_inputs,
            test_sequence_ids=test_sequence_ids,
        )
        bound = NewDataBound(fit.lower_bound, fit.test_log_likelihood)
        return LatentPrediction(fit.latent_mean, fit.latent_variance, bound, fit.history)

    def predict_missing_data(
        self,
        y_observed: ArrayInput,
        *,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        optimiser: OptimiserName = "adam-lbfgs",
        num_samples: int | None = None,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> MissingDataPrediction[MissingDataBound]:
        """Fit q(X*) for partly observed test data, and predict the missing values.

        Parameters
        ----------
        y_observed : array_like
            The test data. Give the first ``Do`` dimensions with the shape ``(N*, Do)``: the model predicts the
            other ``D - Do`` dimensions. Or give all dimensions with the shape ``(N*, D)`` and ``NaN`` for each
            missing value: the model predicts all ``D`` dimensions.
        iterations : int, default 1000
            The maximum number of optimiser steps.
        learning_rate : float, default 0.05
            The Adam learning rate.
        optimiser : {"adam-lbfgs", "adam", "legacy"}, default "adam-lbfgs"
            The optimiser. See :func:`~dp_gp_lvm.optim.minimise`.
        num_samples : int, optional
            The number of fixed samples of each latent point in the fit. The default is the larger of the number of
            the model and 32. With fewer samples, the fit can stop far from the best q(X*).
        test_inputs, test_sequence_ids : array_like, optional
            The inputs and the sequences of the test points, only for a :class:`~dp_gp_lvm.GPPrior`. See that class.

        Returns
        -------
        MissingDataPrediction
            The optimised q(X*) and the predictive distribution. Each covariance matrix is diagonal. The diagonal
            holds the predictive variance of each test point.
        """
        data, predicted = self._test_data(y_observed, partial=True)
        fit = self._fit_test_data(
            data,
            iterations=iterations,
            learning_rate=learning_rate,
            optimiser=optimiser,
            num_samples=num_samples,
            test_inputs=test_inputs,
            test_sequence_ids=test_sequence_ids,
        )
        with torch.no_grad():
            mean, variance = self.predict_observations(fit.latent_mean, fit.latent_variance)
        bound = MissingDataBound(fit.lower_bound, mean[:, predicted], torch.diag_embed(variance[:, predicted].T))
        return MissingDataPrediction(fit.latent_mean, fit.latent_variance, bound, fit.history)

    def predict_from_inputs(
        self, test_inputs: ArrayInput, *, test_sequence_ids: ArrayInput | None = None
    ) -> InputPrediction:
        """Predict the observed dimensions at new inputs of the GP prior, without test data.

        The latent points come from the GP prediction at the test inputs (Damianou et al. 2016, section 4.2). Use
        this method to interpolate or to forecast a sequence.

        Parameters
        ----------
        test_inputs : array_like
            The inputs of the test points, with the shape ``(N*,)`` or ``(N*, P)``.
        test_sequence_ids : array_like, optional
            The sequence of each test point. Give it only if the prior has more than one sequence.

        Returns
        -------
        InputPrediction
            The marginals of q(X*) and the predictive mean and variance of each observed dimension.
        """
        with torch.no_grad():
            latent_mean, latent_variance = self._predict_latents_from_inputs(test_inputs, test_sequence_ids)
            mean, variance = self.predict_observations(latent_mean, latent_variance)
        return InputPrediction(latent_mean, latent_variance, mean, variance)
