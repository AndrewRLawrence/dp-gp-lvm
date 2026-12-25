"""The base classes of the SVI models and their constants."""

from __future__ import annotations

import math
import warnings
from abc import abstractmethod
from collections.abc import Mapping
from typing import Literal, get_args, override

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._base import LatentVariableModel, check_positive_int, expand_test_data
from dp_gp_lvm._numerics import DTYPE, ArrayInput, raw_parameters
from dp_gp_lvm.kernels import Kernel
from dp_gp_lvm.latent_priors import JointLatents, LatentPrior
from dp_gp_lvm.likelihoods import GaussianLikelihood, Likelihood
from dp_gp_lvm.means import MeanFunction, check_mean_function, count_weights, total_ard_weights, weight_moments
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.prediction import (
    InputPrediction,
    LatentPrediction,
    MissingDataBound,
    MissingDataPrediction,
    NewDataBound,
)
from dp_gp_lvm.svi._bound import (
    View,
    ViewFeatures,
    function_moments,
    initial_tril_raw,
    joined_features,
    lower_triangular,
    raw_from_lower_triangular,
    sample_points,
    whitened_kl,
)
from dp_gp_lvm.svi._inducing import gaussian_optimum_bound, optimal_inducing_distribution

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
#: optimiser fits the samples, and the model is not useful with other samples. The section "Samples and optimisers" of
#: docs/svi-bound.md gives the effect of this number.
MIN_FIXED_SAMPLES = 4


#: The default number of samples of each latent point in :meth:`SVIModel.evaluate`.
EVALUATION_SAMPLES = 64


#: The seed of the samples in a fit of test data. A second call with the same arguments thus gives the same result.
TEST_FIT_SEED = 20190610


#: The seed of the samples in :meth:`SVIModel.evaluate`. It is not :data:`TEST_FIT_SEED`, because the values that a fit
#: of test data reports must not use the samples that the fit optimised.
EVALUATION_SEED = 20190609


#: The seed of the samples of the test points in the values that a fit of test data reports.
TEST_EVALUATION_SEED = EVALUATION_SEED + 2


#: The smallest default number of fixed samples of each latent point in a fit of test data. The section "Prediction" of
#: docs/svi-bound.md gives the effect of this number.
TEST_FIT_SAMPLES = 32


#: The initial value of every kernel hyperparameter and every likelihood hyperparameter.
INITIAL_HYPERPARAMETER = 1.0


class SVIModel(LatentVariableModel):
    """The base class for the latent variable models with the doubly stochastic lower bound.

    A subclass implements :meth:`_views`, :meth:`_dimension_weights`, :meth:`_raw_hyperparameters`, and
    :attr:`likelihood_hyperparameters`. The other steps of the lower bound and of the predictions are in this class.
    For a model with one data array, use the base class :class:`SingleViewSVIModel`.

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
        history is too low: use :meth:`evaluate` to report a model or to compare its restarts. With fewer than 4 fixed
        samples, the model is not useful with other samples, and the class gives a warning.
        ``"fresh"`` draws new samples for each evaluation of the objective. Use it with an Adam optimiser.
        The default is ``"fixed"``, or ``"fresh"`` with a mini-batch.
    seed : int, optional
        The seed of the random generators for the initial values and for the samples.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters. A type other than float64 gives a warning.
    device : torch.device or str, optional
        The device of the parameters.
    """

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
        check_positive_int("num_samples", num_samples)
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
        super().__init__(
            likelihood.start_values(y_train),
            num_latent_dims,
            num_inducing_points,
            latent_prior=latent_prior,
            seed=seed,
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
        self._generator.manual_seed(int(self._rng.integers(2**31)) if seed is None else seed)
        if sampling == "fixed":
            self.register_buffer("base_samples", self._standard_normal(num_samples, num_data, self._generator))
        else:
            self.register_buffer("base_samples", None)

    def _initial_parameters(self, shapes: Mapping[str, tuple[int, ...]], batch: int = 1) -> nn.ParameterDict:
        """Return the raw hyperparameters of ``B`` kernels or likelihoods at :data:`INITIAL_HYPERPARAMETER`."""
        return raw_parameters(shapes, batch, INITIAL_HYPERPARAMETER, dtype=self.x_mean.dtype, device=self.x_mean.device)

    def _standard_normal(self, num_samples: int, num_points: int, generator: torch.Generator) -> torch.Tensor:
        """Return standard normal samples with the shape ``(S, N, Q)``."""
        shape = (num_samples, num_points, self.num_latent_dims)
        return torch.randn(shape, generator=generator, dtype=self.x_mean.dtype).to(self.x_mean.device)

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

    @property
    @abstractmethod
    def likelihood_hyperparameters(self) -> dict[str, torch.Tensor]:
        """The hyperparameters of the likelihood. Each one has the shape ``(D, K)``, or ``(1, K)`` if it is shared."""

    @abstractmethod
    def _views(self) -> list[View]:
        """Return the views of the model. Together, they have all observed dimensions, in order."""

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
        return joined_features(self._features(x))

    def _features(self, x: torch.Tensor) -> list[ViewFeatures]:
        """Return :meth:`inducing_features` of each view. The observed dimensions of a view can share its features."""
        return [ViewFeatures(view.dims, *view.features(x)) for view in self._views()]

    def function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and the variance of the function value of each observed dimension at some latent points.

        ``x`` has the shape ``(P, Q)``. The moments of ``q(f | x)`` each have the shape ``(D, P)``. They do not include
        the bias.
        """
        return self._function_moments(self._features(x))

    def _function_moments(self, features: list[ViewFeatures]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return :meth:`function_moments` for the features of each view."""
        u_tril = self.u_tril
        moments = [function_moments(a, c, self.u_mean[dims], u_tril[dims]) for dims, a, c in features]
        return torch.cat([mean for mean, _ in moments]), torch.cat([variance for _, variance in moments])

    def _mean_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return the moments of q(w) of the weights of the mean function of each view, with the shape ``(Dv, K)``."""
        with torch.no_grad():
            variance = (self.u_tril**2).sum(dim=-1)
            return [
                weight_moments(check_mean_function(view.mean_function), self.u_mean[view.dims], variance[view.dims])
                for view in self._views()
            ]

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
        :func:`~dp_gp_lvm.fit` calls this method after the last step if its option ``inducing`` is ``"after-adam"`` or
        ``"optimal"``.

        Raises
        ------
        ValueError
            If the model does not have fixed samples. With new samples for each evaluation, the optimum for one
            set of samples is not the optimum of the lower bound.
        """
        with torch.no_grad():
            self._optimise_inducing_distribution(*self._fixed_sample_features()[:2])

    def optimal_objective(self) -> torch.Tensor:
        """Return the objective at the optimum of q(U) for the present values of all other parameters.

        For a Gaussian likelihood, this value has a closed form, and q(U) does not change. For each other likelihood,
        the function does :meth:`optimise_inducing_distribution` first.
        """
        features, num_samples, kl = self._fixed_sample_features()
        if isinstance(self.likelihood, GaussianLikelihood):
            return kl - self._gaussian_optimum(features, num_samples) - self.prior_terms()
        self._optimise_inducing_distribution(features, num_samples)
        return -self._bound(self._features_data_term(self.y_train, features, num_samples), kl)

    def _fixed_sample_features(self) -> tuple[list[ViewFeatures], int, torch.Tensor]:
        """Return the features of each view at the fixed samples, the number of samples, and KL(q(X) || p(X))."""
        if self.base_samples is None:
            msg = "The optimum of q(U) needs fixed samples. Make the model with sampling='fixed'."
            raise ValueError(msg)
        mean, variance, kl = self._posterior()
        return self._features(sample_points(mean, variance, self.base_samples)), self.base_samples.shape[0], kl

    def _optimise_inducing_distribution(self, features: list[ViewFeatures], num_samples: int) -> None:
        """Do :meth:`optimise_inducing_distribution` for the features of each view."""
        with torch.no_grad():
            u_mean, u_tril = optimal_inducing_distribution(
                self.likelihood,
                self.likelihood_hyperparameters,
                self.y_train.T.repeat(1, num_samples),
                *joined_features(features),
                None if self.bias is None else self.bias.unsqueeze(-1),
                self.u_mean,
                self.u_tril,
                1.0 / num_samples,
            )
            self.u_mean.copy_(u_mean)
            self.u_tril_raw.copy_(raw_from_lower_triangular(u_tril))

    def _targets(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the training data minus the bias at the sample points, and the marks of the observed values.

        Each result has the shape ``(D, P)``. A mark is 1 for an observed value and 0 for a missing value. A missing
        value is zero in the data. Without missing values, the marks are ``None``.
        """
        target = self.y_train.T if self.bias is None else self.y_train.T - self.bias.unsqueeze(-1)
        missing = torch.isnan(target)
        observed = (~missing).to(target.dtype).repeat(1, num_samples) if bool(missing.any()) else None
        return torch.where(missing, 0.0, target).repeat(1, num_samples), observed

    def _gaussian_optimum(self, features: list[ViewFeatures], num_samples: int) -> torch.Tensor:
        """Return the data term minus KL(q(U) || p(U)) at the optimum of q(U), for a Gaussian likelihood."""
        target, observed = self._targets(num_samples)
        beta = self.likelihood_hyperparameters["noise_precision"].expand(self.num_dims, 1)
        total = self.x_mean.new_zeros(())
        for dims, a, c in features:
            # A view has one set of hyperparameters for all its observed dimensions, or one set for each of them.
            batch, position = a.shape[0], 0 if a.shape[0] == 1 else 1
            y = target[dims].unsqueeze(position)
            marks = None if observed is None else observed[dims].unsqueeze(position)
            total = total + gaussian_optimum_bound(beta[dims][:batch], y, marks, a, c, 1.0 / num_samples).sum()
        return total

    def _draw(self) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return the points and the standard normal samples for one evaluation of the objective.

        The first result has the indices of a mini-batch, or ``None`` for all training points. The samples have the
        shape ``(S, n, Q)``.
        """
        if self.base_samples is not None:
            return None, self.base_samples
        if self.batch_size is None:
            return None, self._standard_normal(self.num_samples, self.num_data, self._generator)
        index = torch.randperm(self.num_data, generator=self._generator)[: self.batch_size].to(self.x_mean.device)
        return index, self._standard_normal(self.num_samples, self.batch_size, self._generator)

    def _expected_log_likelihood(
        self, mean: torch.Tensor, variance: torch.Tensor, index: torch.Tensor | None, base_samples: torch.Tensor
    ) -> torch.Tensor:
        """Return a Monte Carlo estimate of ``Σ_n Σ_d E[log p(y_nd | f_nd)]`` for all training data.

        ``mean`` and ``variance`` are the marginals of q(X). ``index`` has the training points of a mini-batch, or
        ``None`` for all training points. ``base_samples`` has the shape ``(S, n, Q)``. The sum over a mini-batch is
        scaled by ``N / n``.
        """
        y = self.y_train
        if index is not None:
            mean, variance, y = mean[index], variance[index], y[index]
        return self._data_term(y, mean, variance, base_samples) * (self.num_data / base_samples.shape[1])

    def _biased_function_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the moments of :meth:`function_moments`, with the bias of each observed dimension in the mean."""
        return self._with_bias(*self.function_moments(x))

    def _with_bias(self, f_mean: torch.Tensor, f_variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the moments with the bias of each observed dimension in the mean."""
        return (f_mean if self.bias is None else f_mean + self.bias.unsqueeze(-1)), f_variance

    def _data_term(
        self, y: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor, base_samples: torch.Tensor
    ) -> torch.Tensor:
        """Return a Monte Carlo estimate of ``Σ_n Σ_d E[log p(y_nd | f_nd)]`` for some data at some latent points.

        ``y`` has the shape ``(n, D)``, and ``NaN`` marks a missing value. ``mean`` and ``variance`` have the shape
        ``(n, Q)``, and ``base_samples`` has the shape ``(S, n, Q)``.
        """
        features = self._features(sample_points(mean, variance, base_samples))
        return self._features_data_term(y, features, base_samples.shape[0])

    def _features_data_term(self, y: torch.Tensor, features: list[ViewFeatures], num_samples: int) -> torch.Tensor:
        """Return :meth:`_data_term` for the features of each view at the ``S * n`` samples of the latent points."""
        f_mean, f_variance = self._with_bias(*self._function_moments(features))
        values = self.likelihood.expected_log_prob(
            y.T.repeat(1, num_samples), f_mean, f_variance, self.likelihood_hyperparameters
        )
        return values.sum() / num_samples

    def _evaluated_data_term(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        variance: torch.Tensor,
        num_samples: int = EVALUATION_SAMPLES,
        seed: int = EVALUATION_SEED,
    ) -> torch.Tensor:
        """Return :meth:`_data_term` for many samples, which are the same in each call."""
        total = self.x_mean.new_zeros(())
        for samples in self._evaluation_samples(num_samples, y.shape[0], seed):
            total = total + samples.shape[0] * self._data_term(y, mean, variance, samples)
        return total / num_samples

    def _bound(self, expected_log_likelihood: torch.Tensor, kl: torch.Tensor) -> torch.Tensor:
        """Return the lower bound for an expected log-likelihood and the KL divergence of q(X)."""
        return expected_log_likelihood - whitened_kl(self.u_mean, self.u_tril).sum() - kl + self.prior_terms()

    def elbo(self) -> torch.Tensor:
        """Return an estimate of the lower bound from one draw of the samples, as a scalar.

        The value includes the log density of the hyperparameters.
        """
        mean, variance, kl = self._posterior()
        return self._bound(self._expected_log_likelihood(mean, variance, *self._draw()), kl)

    @override
    def objective(self) -> torch.Tensor:
        """Return the negative of :meth:`elbo`. With ``sampling="fresh"``, each call gives a different value."""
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
        mean, variance, kl = self._posterior()
        return -self._bound(self._evaluated_data_term(self.y_train, mean, variance, num_samples), kl)

    def _evaluation_samples(
        self, num_samples: int, num_points: int, seed: int = EVALUATION_SEED
    ) -> tuple[torch.Tensor, ...]:
        """Return the standard normal samples of an evaluation in chunks of not more than ``self.num_samples``.

        The samples are always the same, also for models with a different number of samples in training. The chunks
        keep the memory use of an evaluation as in training.
        """
        generator = torch.Generator()
        generator.manual_seed(seed)
        return self._standard_normal(num_samples, num_points, generator).split(self.num_samples)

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
        self._check_latent_points(latent_mean, latent_variance)
        num_points = latent_mean.shape[0]
        hyperparameters = self.likelihood_hyperparameters
        first = self.x_mean.new_zeros((self.num_dims, num_points))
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
        self._check_latent_points(latent_mean, latent_variance)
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

    def _fit_test_data(
        self,
        y_test: torch.Tensor,
        inputs: tuple[ArrayInput | None, ArrayInput | None],
        iterations: int,
        learning_rate: float,
        optimiser: OptimiserName,
        num_samples: int | None,
    ) -> LatentPrediction:
        """Fit q(X*) to test data. The model and the state of its random generators do not change.

        q(U) is fixed, so the test data adds only its own expected log-likelihood to the lower bound. With a prior that
        couples the training and the test points, the term of the training data changes too.

        The fit uses fixed samples, so its objective is deterministic and ``"adam-lbfgs"`` works. The optimiser fits
        these samples, so the objective of the fit, which is the history of the result, is too high. Thus, the bounds
        of the result use :data:`EVALUATION_SAMPLES` other samples, as in :meth:`evaluate`. The two bounds use the same
        samples of the training points, so the noise of these samples is not in the difference. All samples have fixed
        seeds, so a second call with the same arguments gives the same result.
        """
        num_samples = max(self.num_samples, TEST_FIT_SAMPLES) if num_samples is None else num_samples
        generator = torch.Generator()
        generator.manual_seed(TEST_FIT_SEED)
        test_samples = self._standard_normal(num_samples, y_test.shape[0], generator)
        train_samples = self._standard_normal(num_samples, self.num_data, generator)

        def lower_bound(latents: JointLatents) -> torch.Tensor:
            bound = self._data_term(y_test, latents.test_mean, latents.test_variance, test_samples) - latents.kl
            if latents.coupled:
                train = (self.y_train, latents.train_mean, latents.train_variance)
                bound = bound + self._data_term(*train, train_samples)
            return bound

        latents, history = self._fit_test_latents(
            lower_bound, self.y_train, y_test, inputs, iterations, learning_rate, optimiser
        )
        with torch.no_grad():
            mean, variance, kl = self._posterior()
            training_term = joint_term = self._evaluated_data_term(self.y_train, mean, variance)
            if latents.coupled:
                joint_term = self._evaluated_data_term(self.y_train, latents.train_mean, latents.train_variance)
            joint_term = joint_term + self._evaluated_data_term(
                y_test, latents.test_mean, latents.test_variance, seed=TEST_EVALUATION_SEED
            )
            kl_u = whitened_kl(self.u_mean, self.u_tril).sum()
            joint_bound = joint_term - latents.kl - kl_u
            bound = NewDataBound(joint_bound, joint_bound - (training_term - kl - kl_u))
        return LatentPrediction(latents.test_mean, latents.test_variance, bound, history)


class SingleViewSVIModel(SVIModel):
    """The base class for the SVI models with one data array. It has the prediction methods of these models.

    A subclass implements :attr:`kernel`, :attr:`mean_function`, :attr:`likelihood_hyperparameters`, and
    :meth:`_raw_hyperparameters`. It also makes the inducing inputs ``x_u`` with :meth:`_inducing_parameter`.
    """

    x_u: nn.Parameter

    @property
    @abstractmethod
    def kernel(self) -> Kernel:
        """The kernels with the current hyperparameters."""

    @property
    @abstractmethod
    def mean_function(self) -> MeanFunction | None:
        """The mean functions with the current weight variances, or ``None`` for a zero mean."""

    @property
    def ard_weights(self) -> torch.Tensor:
        """The ARD weights of each kernel, with the shape ``(B, Q)``. They include the weights of the mean function."""
        return total_ard_weights(self.kernel, self.mean_function)

    @override
    def _dimension_weights(self) -> torch.Tensor:
        return self.ard_weights.expand(self.num_dims, -1)

    @property
    def inducing_input(self) -> torch.Tensor:
        """The inducing inputs, with the shape ``(M, Q)``."""
        return self.x_u

    @override
    def _views(self) -> list[View]:
        return [View(slice(0, self.num_dims), self.kernel, self.x_u, self.mean_function)]

    def mean_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior means and variances of the weights of the mean function, each with the shape ``(D, K)``.

        The order of the weights is the order of the basis functions: for :class:`~dp_gp_lvm.LinearMean`, the offset
        and then the slopes. The offset does not include the bias.
        """
        return self._mean_weights()[0]

    def _test_data(self, y: ArrayInput, *, partial: bool) -> tuple[torch.Tensor, slice]:
        """Return test data with ``D`` columns, and the columns that a prediction returns."""
        return expand_test_data(self._tensor(y), self.num_dims, partial=partial)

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
            The maximum number of optimiser steps from each start.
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
        inputs = (test_inputs, test_sequence_ids)
        return self._fit_test_data(data, inputs, iterations, learning_rate, optimiser, num_samples)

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
            The maximum number of optimiser steps from each start.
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
            The optimised q(X*) and the predictive distribution.
        """
        data, predicted = self._test_data(y_observed, partial=True)
        inputs = (test_inputs, test_sequence_ids)
        fit = self._fit_test_data(data, inputs, iterations, learning_rate, optimiser, num_samples)
        with torch.no_grad():
            mean, variance = self.predict_observations(fit.latent_mean, fit.latent_variance)
        bound = MissingDataBound(fit.bound.lower_bound, mean[:, predicted], variance[:, predicted])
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
