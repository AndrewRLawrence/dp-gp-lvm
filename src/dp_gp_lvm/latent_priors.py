r"""Priors on the latent space: the standard normal prior and a Gaussian process (GP) prior on observed inputs.

The prior p(X) appears only in the KL term of the lower bound (supplemental section E of the ICML 2019 paper). The
other terms use only the marginal mean and variance of each latent point. Thus, a prior gives two things: the map
from the free parameters of q(X) to the marginals, and the KL divergence.

The GP prior is the dynamical prior of Damianou et al. (2016), section 3.3.2. Each latent dimension is a function of
an observed input, for example the time. The best Gaussian q(X) has the form of an exact GP regression: each latent
point has one pseudo-observation :math:`\tilde x_{nq}` with the noise variance :math:`r_{nq}`.

.. math::

    p(X \mid t) = \prod_q N(x_q \mid 0, K_t), \qquad
    q(x_q) \propto N(x_q \mid 0, K_t) \prod_n N(\tilde x_{nq} \mid x_{nq}, r_{nq})

The pseudo-observations and their noise variances are the free parameters, so their number is the same as for the
standard normal prior. Damianou et al. have the free parameters :math:`\Lambda_q = R_q^{-1}` and
:math:`\bar\mu_q = (K_t + R_q)^{-1} \tilde x_q`, with :math:`R_q = \mathrm{diag}(r_q)`. The two forms give the same
distributions. But the pseudo-observations have the scale of the latent points, and the training converges faster with
them.

By default, all latent dimensions have the same :math:`K_t`, as in the paper. They can also have one covariance matrix
:math:`K_{t,q}` each. The equations above do not change, because the latent dimensions are independent in the prior.

A mean function with Gaussian weights, for example a linear trend, adds its covariance to :math:`K_t`. The prior
integrates the weights out (Rasmussen and Williams 2006, eq. 2.40), so the equations above do not change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import ClassVar, NamedTuple, override

import numpy as np
import torch
from torch import nn

from dp_gp_lvm._numerics import (
    DTYPE,
    JITTER,
    ArrayInput,
    add_identity,
    as_tensor,
    check_dtype,
    check_positive_int,
    inverse_lower,
    inverse_softplus,
    positive,
    transpose,
)
from dp_gp_lvm.distributions import kl_standard_normal
from dp_gp_lvm.kernels import ARDRBFKernel, Kernel, KernelFamily
from dp_gp_lvm.means import MeanFunction

__all__ = ["GPPrior", "JointLatents", "LatentPrior", "Posterior", "StandardNormalPrior"]

#: The number of length scales of the time kernel in the range of the inputs, for the initial ARD weights.
INITIAL_LENGTH_SCALES = 10.0

#: The number of periods in the range of the inputs, for the initial period of a periodic time kernel. This is the
#: longest period that occurs two times in the data. A first value that is too short stays at a short period.
INITIAL_PERIODS = 2.0

#: The maximum number of points in a batch of sequences, if a batch has more than one sequence. The kernel has a value
#: for each pair of points in a batch, also for the pairs in different sequences, so a larger batch is slower.
SEQUENCE_BATCH = 128

#: The start of the name of each hyperparameter of the mean function, for example ``"mean_slope_variance"``.
MEAN_PREFIX = "mean_"


@dataclass(frozen=True)
class JointLatents:
    """The variational distribution q(X, X*) of the training and the test latent points.

    Attributes
    ----------
    train_mean : torch.Tensor
        The marginal means of the training points, with the shape ``(N, Q)``.
    train_variance : torch.Tensor
        The marginal variances of the training points, with the shape ``(N, Q)``.
    test_mean : torch.Tensor
        The marginal means of the test points, with the shape ``(N*, Q)``.
    test_variance : torch.Tensor
        The marginal variances of the test points, with the shape ``(N*, Q)``.
    kl : torch.Tensor
        The KL divergence from q(X, X*) to the prior p(X, X*), as a scalar.
    coupled : bool
        True if the prior couples the training and the test points. The test points then change the marginals of
        the training points.
    """

    train_mean: torch.Tensor
    train_variance: torch.Tensor
    test_mean: torch.Tensor
    test_variance: torch.Tensor
    kl: torch.Tensor
    coupled: bool


class Posterior(NamedTuple):
    """The marginal means and variances of q(X), each with the shape ``(N, Q)``, and the KL divergence to the prior."""

    mean: torch.Tensor
    variance: torch.Tensor
    kl: torch.Tensor


class LatentPrior(nn.Module, ABC):
    """The base class for a prior p(X) on the latent space with a Gaussian q(X).

    A model keeps two free parameters for q(X), each with the shape ``(N, Q)``: the free means and the positive free
    variances. The prior maps them to the marginal means and variances of q(X), and gives the KL divergence.

    In each method, ``free_mean`` and ``free_variance`` are the free parameters of the ``N`` training points.
    ``test_free_mean`` and ``test_free_variance`` are those of the ``N*`` test points, each with the shape
    ``(N*, Q)``. The marginal means and variances have the shapes of the free parameters. ``test_inputs`` and
    ``test_sequence_ids`` are for a prior that has inputs. See :class:`GPPrior`.

    Attributes
    ----------
    coupled : bool
        True if the prior couples the points. The fit of test data then changes q(X) of the training points too.
    initial_test_variances : tuple of float
        The first values of the free variances of the test points. A fit of test data starts one time from each value.
        It keeps the result with the highest lower bound.
    """

    coupled: ClassVar[bool] = False
    initial_test_variances: ClassVar[tuple[float, ...]] = (1.0, 0.01)

    @abstractmethod
    def check_num_points(self, num_points: int) -> None:
        """Raise an error if the prior does not fit the number of training points ``N``."""

    def check_num_latent_dims(self, num_latent_dims: int) -> None:
        """Raise an error if the prior does not fit the number of latent dimensions ``Q``. The default is no error."""
        del num_latent_dims

    def initial_test_free_mean(
        self,
        mean: torch.Tensor,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> torch.Tensor:
        """Return the initial free means of the test points, with the shape ``(N*, Q)``.

        ``mean`` has the values that the model proposes. The default is to use them.
        """
        del free_mean, free_variance, test_inputs, test_sequence_ids
        return mean

    @abstractmethod
    def posterior(self, free_mean: torch.Tensor, free_variance: torch.Tensor) -> Posterior:
        """Return the marginal means and variances of q(X), and KL(q(X) || p(X)) as a scalar."""

    @abstractmethod
    def joint(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_free_mean: torch.Tensor,
        test_free_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> JointLatents:
        """Return q(X, X*) for the training points and some test points.

        The result has the marginals of all points, and the KL divergence to the joint prior.
        """

    @abstractmethod
    def predict(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_inputs: ArrayInput,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the marginal means and variances of q(X*) at new inputs, without test data."""


class StandardNormalPrior(LatentPrior):
    """The standard normal prior of the paper, eq. (1): each entry of ``X`` is an independent ``N(0, 1)`` variable.

    The free parameters of q(X) are its marginal means and variances.
    """

    @override
    def check_num_points(self, num_points: int) -> None:
        """Do nothing. The prior fits each number of training points."""

    @override
    def posterior(self, free_mean: torch.Tensor, free_variance: torch.Tensor) -> Posterior:
        """Return the free means, the free variances, and KL(q(X) || p(X)) (supplemental eq. 32)."""
        return Posterior(free_mean, free_variance, kl_standard_normal(free_mean, free_variance))

    @override
    def joint(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_free_mean: torch.Tensor,
        test_free_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> JointLatents:
        """Return q(X, X*) = q(X) q(X*). The test points do not change the training points.

        Raises
        ------
        ValueError
            If you give test inputs or test sequences.
        """
        if test_inputs is not None or test_sequence_ids is not None:
            msg = "The standard normal prior has no inputs. Do not give test inputs or test sequences."
            raise ValueError(msg)
        kl = kl_standard_normal(free_mean, free_variance) + kl_standard_normal(test_free_mean, test_free_variance)
        return JointLatents(free_mean, free_variance, test_free_mean, test_free_variance, kl, coupled=False)

    @override
    def predict(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_inputs: ArrayInput,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raise an error. The standard normal prior has no inputs.

        Raises
        ------
        ValueError
            Always.
        """
        msg = "The standard normal prior has no inputs. Use a GPPrior to predict from inputs."
        raise ValueError(msg)


class GPPrior(LatentPrior):
    r"""A Gaussian process prior on the latent space: each latent dimension is a function of an observed input.

    For sequence data, the input is the time. The prior is :math:`p(X \mid t) = \prod_q N(x_q \mid 0, K_t)`, where
    :math:`K_t` is the covariance matrix of a kernel on the inputs. By default, all latent dimensions share the kernel.
    With ``num_latent_dims``, each one has its own hyperparameters. The model learns the hyperparameters of the kernel,
    so make a new prior for each model.

    Parameters
    ----------
    inputs : array_like
        The input of each training point, with the shape ``(N,)`` or ``(N, P)``. For sequence data, give the times.
    kernel : KernelFamily, default ARDRBFKernel
        The kernel on the inputs, for example :class:`~dp_gp_lvm.ARDMatern32Kernel` or
        ``SumKernel.of(ARDRBFKernel, ARDPeriodicKernel)``.
    mean_function : type of MeanFunction, optional
        The mean function of the inputs: :class:`~dp_gp_lvm.LinearMean` for a trend, or
        :class:`~dp_gp_lvm.ConstantMean` for an offset. The default is a zero mean. Far from the data, the forecast
        with a zero mean returns to zero. With a linear mean, it continues the trend. Each latent dimension and each
        sequence has its own weights. All of them share the prior variances of the weights, unless you give
        ``num_latent_dims``.
    sequence_ids : array_like, optional
        The sequence of each training point, as integers with the shape ``(N,)``. Points of different sequences are
        independent in the prior. If you do not give this argument, all points are in one sequence.
    num_latent_dims : int, optional
        The number of latent dimensions ``Q`` of the model, to give each latent dimension its own hyperparameters of the
        kernel and of the mean function. The latent dimensions can then change at different speeds. The default
        ``None`` gives one set of hyperparameters for all latent dimensions.
    initial : mapping of str to float or array_like, optional
        The initial value of some hyperparameters of the kernel. The default for the ARD weights gives a length
        scale of one tenth of the range of the inputs. The default period of a periodic kernel is one half of the
        range, with ARD weights of 1. If you know the period, give it: the bound has many local optima in the period.
        The default ARD weight of a linear kernel is ``1 / max(t²)``, so the prior variance is not more than 1.
        The default for the other hyperparameters is 1. The names of the hyperparameters of the mean function start
        with ``"mean_"``, for example ``"mean_slope_variance"``. With ``num_latent_dims``, you can give each latent
        dimension its own value, with the shape ``(Q, 1)``, or ``(Q, P)`` for the ARD weights and the periods.
    fixed : collection of str, optional
        The names of the hyperparameters that the model does not learn. They keep their initial values. The default
        is ``("signal_variance",)`` for a kernel that has this hyperparameter. With a fixed signal variance of 1, the
        prior has a unit variance, as the standard normal prior. The ARD weights of the kernel on the latent space
        then set the scale of each latent dimension. With a mean function, and for a sum or a product of kernels, the
        default is to learn all hyperparameters, because the prior has more than one variance. The names of a sum or a
        product start with the position of the kernel, for example ``"k0_signal_variance"``.
    dtype : torch.dtype, default torch.float64
        The floating point type of the parameters. A type other than float64 gives a warning.
    device : torch.device or str, optional
        The device of the parameters.

    Notes
    -----
    The prediction methods of a model with this prior have the arguments ``test_inputs`` and ``test_sequence_ids``.
    ``test_inputs`` has the input of each test point, with the shape ``(N*,)`` or ``(N*, P)``. ``test_sequence_ids``
    has the sequence of each test point, with the shape ``(N*,)``. Give it only if the prior has more than one
    sequence. A test point in a training sequence depends on the training points of that sequence. The points of a
    sequence that is not in the training data depend only on each other. Do not give these arguments to a model
    with the standard normal prior.

    With these arguments, ``test_mean`` and ``test_variance`` of the methods ``new_data_bound`` and
    ``missing_data_bound`` are the free parameters of the test points, not the marginals of q(X*). They can also
    have the free parameters of the ``N`` training points in their first rows. These rows then replace the values of
    the model.

    The cost of one evaluation is ``O(Q N³)`` for a sequence with ``N`` points. The prior does not need the inverse of
    ``K_t``. It uses the Cholesky factor of ``B_q = I + R_q^-½ K_t R_q^-½``, which has no eigenvalue less than one.

    The mean function gets the inputs on a scale where the training inputs are in the range from -1 to 1. Thus, the
    unit of the inputs does not change the prior of the weights. At the ends of the range, a linear mean function adds
    the variance ``offset_variance + slope_variance`` to the prior.

    Examples
    --------
    A seasonal sequence has a trend, a period, and a smooth remainder:

    >>> import numpy as np
    >>> from dp_gp_lvm import ARDPeriodicKernel, ARDRBFKernel, GPPrior, LinearMean, SumKernel
    >>> kernel = SumKernel.of(ARDRBFKernel, ARDPeriodicKernel)
    >>> prior = GPPrior(np.arange(48), kernel, mean_function=LinearMean, initial={"k1_period": 12.0})
    """

    coupled: ClassVar[bool] = True
    # The free variances are the noise of the pseudo-observations. The nearest training rows of a new sequence are not
    # values of a smooth function, so with less noise, the KL divergence is very large at the start.
    initial_test_variances: ClassVar[tuple[float, ...]] = (0.1,)
    inputs: torch.Tensor
    sequence_ids: torch.Tensor | None

    def __init__(
        self,
        inputs: ArrayInput,
        kernel: KernelFamily = ARDRBFKernel,
        *,
        mean_function: type[MeanFunction] | None = None,
        sequence_ids: ArrayInput | None = None,
        num_latent_dims: int | None = None,
        initial: Mapping[str, float | ArrayInput] | None = None,
        fixed: Collection[str] | None = None,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        check_dtype(dtype)
        self.register_buffer("inputs", self._as_inputs(inputs, dtype, device).clone())
        num_points, num_input_dims = self.inputs.shape
        if sequence_ids is None:
            self.register_buffer("sequence_ids", None)
        else:
            self.register_buffer("sequence_ids", self._as_ids(sequence_ids, num_points, device).clone())
        if num_latent_dims is not None:
            check_positive_int("num_latent_dims", num_latent_dims)
        self.num_latent_dims = num_latent_dims
        self.kernel_family = kernel
        self.mean_function_family = mean_function
        shapes = kernel.hyperparameter_shapes(num_input_dims)
        mean_shapes = {} if mean_function is None else mean_function.hyperparameter_shapes(num_input_dims)
        all_shapes = shapes | {MEAN_PREFIX + name: shape for name, shape in mean_shapes.items()}
        initial = dict(initial or {})
        unknown = sorted((set(initial) | set(fixed or ())) - set(all_shapes))
        if unknown:
            msg = f"The prior has no hyperparameters with the names {unknown}. The names are {sorted(all_shapes)}."
            raise ValueError(msg)
        if fixed is None:
            fixed = ("signal_variance",) if mean_function is None else ()
        self.kernel_raw = self._raw_parameters(shapes, "", initial, fixed)
        self.mean_raw = self._raw_parameters(mean_shapes, MEAN_PREFIX, initial, fixed)

    def _raw_parameters(
        self,
        shapes: Mapping[str, tuple[int, ...]],
        prefix: str,
        initial: Mapping[str, float | ArrayInput],
        fixed: Collection[str],
    ) -> nn.ParameterDict:
        """Return the raw hyperparameters to learn. The fixed hyperparameters become buffers of the prior.

        Each one has a first dimension with the size 1 for shared hyperparameters, or ``Q`` for separate ones.
        ``prefix`` is the start of each name in ``initial`` and ``fixed``, and in the names of the buffers.
        """
        parameters, batch_size = nn.ParameterDict(), self.num_latent_dims or 1
        for name, shape in shapes.items():
            value = initial[prefix + name] if prefix + name in initial else self._default_initial(name, shapes)
            values = np.broadcast_to(np.asarray(value, dtype=np.float64), (batch_size, *shape))
            raw = as_tensor(inverse_softplus(values), dtype=self.inputs.dtype, device=self.inputs.device)
            if prefix + name in fixed:
                self.register_buffer(f"fixed_{prefix}{name}", raw)
            else:
                parameters[name] = nn.Parameter(raw)
        return parameters

    def _positive_values(self, raw: nn.ParameterDict, names: Collection[str], prefix: str) -> dict[str, torch.Tensor]:
        """Return the value of each hyperparameter, learned or fixed."""
        return {name: positive(raw[name] if name in raw else getattr(self, f"fixed_{prefix}{name}")) for name in names}

    @staticmethod
    def _as_inputs(inputs: ArrayInput, dtype: torch.dtype, device: torch.device | str | None) -> torch.Tensor:
        """Return inputs with the shape ``(N, P)``."""
        tensor = as_tensor(inputs, dtype=dtype, device=device)
        tensor = tensor.unsqueeze(-1) if tensor.ndim == 1 else tensor
        if tensor.ndim != 2:
            msg = f"The inputs must have the shape (N,) or (N, P). The shape is {tuple(tensor.shape)}."
            raise ValueError(msg)
        if not torch.isfinite(tensor).all():
            msg = "The inputs must have finite values."
            raise ValueError(msg)
        return tensor

    @staticmethod
    def _as_ids(ids: ArrayInput, num_points: int, device: torch.device | str | None) -> torch.Tensor:
        """Return sequence ids as integers with the shape ``(N,)``."""
        values = np.asarray(ids.cpu() if isinstance(ids, torch.Tensor) else ids)
        numeric = values.dtype.kind in "biuf" and bool(np.isfinite(values).all())
        if values.shape != (num_points,) or not numeric or not np.array_equal(values, np.trunc(values)):
            msg = f"The sequence ids must be {num_points} integers. The ids are {values}."
            raise ValueError(msg)
        return torch.as_tensor(values, dtype=torch.int64, device=device)

    def _default_initial(self, name: str, names: Collection[str]) -> float | np.ndarray:
        """Return the default initial value of a hyperparameter.

        The ARD weights of a periodic kernel multiply a sine, which has no unit. They do not change with the range of
        the inputs. The first period must not be 1: for integer inputs, the sine is then zero for all pairs of points.
        A linear kernel is the only kernel with ARD weights and without a signal variance. Its variance at the input
        ``t`` is the ARD weight times ``t²``, so the default keeps this variance at not more than 1.
        """
        inputs = self.inputs.detach().cpu().numpy()
        span = inputs.max(axis=0) - inputs.min(axis=0)
        span[span == 0.0] = 1.0
        if name.endswith("period"):
            return span / INITIAL_PERIODS
        if not name.endswith("ard_weights") or name.replace("ard_weights", "period") in names:
            return 1.0
        if name.replace("ard_weights", "signal_variance") not in names:
            largest = np.square(inputs).max(axis=0)
            return 1.0 / np.where(largest == 0.0, 1.0, largest)
        return (INITIAL_LENGTH_SCALES / span) ** 2

    @property
    def kernel(self) -> Kernel:
        """The kernel on the inputs with the current hyperparameters. The batch size is 1 or ``Q``."""
        names = self.kernel_family.hyperparameter_shapes(self.inputs.shape[1])
        return self.kernel_family.build(self._positive_values(self.kernel_raw, names, ""))

    @property
    def mean_function(self) -> MeanFunction | None:
        """The mean function of the scaled inputs, or ``None`` for a zero mean. The batch size is 1 or ``Q``."""
        if self.mean_function_family is None:
            return None
        names = self.mean_function_family.hyperparameter_shapes(self.inputs.shape[1])
        return self.mean_function_family.build(self._positive_values(self.mean_raw, names, MEAN_PREFIX))

    def scaled_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return inputs on the scale of the mean function: the training inputs are in the range from -1 to 1.

        Parameters
        ----------
        inputs : torch.Tensor
            The inputs, with the shape ``(N, P)``.

        Returns
        -------
        torch.Tensor
            The scaled inputs, with the shape ``(N, P)``. An input dimension with one value is not scaled.
        """
        low, high = self.inputs.amin(dim=0), self.inputs.amax(dim=0)
        half_range = torch.where(high > low, 0.5 * (high - low), 1.0)
        return (inputs - 0.5 * (low + high)) / half_range

    def _test_inputs(
        self, test_inputs: ArrayInput | None, test_sequence_ids: ArrayInput | None, num_points: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the test inputs ``(N*, P)`` and the test sequence ids ``(N*,)``, after checks.

        ``num_points`` is the number of test points, if the function must check the number of inputs.
        """
        if test_inputs is None:
            msg = "The GP prior needs the inputs of the test points. Give the test inputs."
            raise ValueError(msg)
        inputs = self._as_inputs(test_inputs, self.inputs.dtype, self.inputs.device)
        if inputs.shape[1] != self.inputs.shape[1]:
            msg = (
                f"The test inputs must have {self.inputs.shape[1]} dimensions, as the training inputs. "
                f"They have {inputs.shape[1]}."
            )
            raise ValueError(msg)
        if num_points is not None and inputs.shape[0] != num_points:
            msg = f"There are {num_points} test points, but {inputs.shape[0]} test inputs. Give one for each point."
            raise ValueError(msg)
        if self.sequence_ids is None:
            if test_sequence_ids is not None:
                msg = "The prior has one sequence. Do not give test sequence ids."
                raise ValueError(msg)
            return inputs, None
        if test_sequence_ids is None:
            msg = "The prior has more than one sequence. Give the sequence of each test point."
            raise ValueError(msg)
        return inputs, self._as_ids(test_sequence_ids, inputs.shape[0], self.inputs.device)

    def _covariance(
        self,
        inputs_0: torch.Tensor,
        ids_0: torch.Tensor | None,
        inputs_1: torch.Tensor | None = None,
        ids_1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the prior covariance between two sets of inputs. Points of different sequences have zero.

        The shape is ``(B, N0, N1)``. The batch size ``B`` is 1 for a shared kernel, or ``Q`` for separate kernels.
        """
        k = self.kernel.covariance_matrix(inputs_0, inputs_1)
        mean_function = self.mean_function
        if mean_function is not None:
            scaled_1 = None if inputs_1 is None else self.scaled_inputs(inputs_1)
            k = k + mean_function.covariance_matrix(self.scaled_inputs(inputs_0), scaled_1)
        if ids_0 is None:
            return k
        same_sequence = ids_0.unsqueeze(-1) == (ids_0 if ids_1 is None else ids_1).unsqueeze(0)
        return k * same_sequence

    def _covariance_diag(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the prior variance of each input, with the shape ``(B, N)``."""
        mean_function, variance = self.mean_function, self.kernel.covariance_diag(inputs)
        if mean_function is None:
            return variance
        return variance + mean_function.covariance_diag(self.scaled_inputs(inputs))

    def _train_covariance(self) -> torch.Tensor:
        """Return ``K_t`` of the training inputs, with the shape ``(B, N, N)``."""
        return self._covariance(self.inputs, self.sequence_ids)

    @staticmethod
    def _regression(k: torch.Tensor, free_mean: torch.Tensor, noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``F_q`` with ``F_qᵀ F_q = (K + R_q)⁻¹``, and the weights ``(K + R_q)⁻¹ x̃_q``.

        ``k`` has the shape ``(B, ..., N, N)``, and ``F`` has the shape ``(Q, ..., N, N)``. ``free_mean``, ``noise``,
        and the weights have the shape ``(..., N, Q)``.
        """
        scale = torch.rsqrt(noise).movedim(-1, 0)
        l_b = torch.linalg.cholesky(add_identity(scale.unsqueeze(-1) * k * scale.unsqueeze(-2)))
        factor = inverse_lower(l_b) * scale.unsqueeze(-2)
        weights = transpose(factor) @ (factor @ free_mean.movedim(-1, 0).unsqueeze(-1))
        return factor, weights.squeeze(-1).movedim(0, -1)

    @staticmethod
    def _weighted_sums(k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Return ``K_q w_q`` for each latent dimension, with the shape ``(..., N0, Q)``.

        ``k`` has the shape ``(B, ..., N0, N)``, and ``weights`` has the shape ``(..., N, Q)``.
        """
        return (k @ weights.movedim(-1, 0).unsqueeze(-1)).squeeze(-1).movedim(0, -1)

    @staticmethod
    def _sequence_rows(ids: torch.Tensor) -> list[torch.Tensor]:
        """Return the rows of each sequence, in batches ``(S, L)`` of ``S`` sequences with the same length ``L``."""
        lengths = ids.unique(return_counts=True)[1].tolist()
        rows = torch.argsort(ids, stable=True).split(lengths)
        batches = []
        for length in sorted(set(lengths)):
            same_length = torch.stack([row for row in rows if len(row) == length])
            batches += same_length.split(max(1, SEQUENCE_BATCH // length))
        return batches

    def _posterior(
        self, inputs: torch.Tensor, ids: torch.Tensor | None, free_mean: torch.Tensor, free_variance: torch.Tensor
    ) -> Posterior:
        """Return :meth:`posterior` for points with some inputs and sequence ids.

        For each latent dimension, the mean is ``K w_q`` with the weights ``w_q = (K + R_q)⁻¹ x̃_q``. The variances are
        the diagonal of ``R_q - R_q (K + R_q)⁻¹ R_q``. With ``B_q = I + R_q^-½ K R_q^-½``, the KL divergence is
        ``½ [log|B_q| + w_qᵀ K w_q - tr(R_q⁻¹ S_q)]``, where ``S_q`` is the covariance matrix of q(x_q). The noise
        variances have an upper limit, because the variances have rounding errors in proportion to ``R_q``.
        """
        ids = inputs.new_zeros(len(inputs)) if ids is None else ids
        noise = free_variance.clamp_max(1.0 / JITTER) + JITTER
        mean, variance, weights = (torch.empty_like(free_mean) for _ in range(3))
        log_det = -torch.log(noise).sum()
        for rows in self._sequence_rows(ids):
            blocks = self._covariance(inputs[rows.flatten()], None).reshape(-1, *rows.shape, *rows.shape)
            k = torch.diagonal(blocks, dim1=1, dim2=3).movedim(-1, 1)  # (B, S, L, L)
            factor, weights[rows] = self._regression(k, free_mean[rows], noise[rows])
            mean[rows] = self._weighted_sums(k, weights[rows])
            variance[rows] = noise[rows] * (1.0 - noise[rows] * (factor**2).sum(dim=-2).movedim(0, -1))
            log_det = log_det - 2.0 * torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum()
        kl = 0.5 * (log_det + (weights * mean).sum() - (variance / noise).sum())
        return Posterior(mean, variance, kl)

    @override
    def check_num_points(self, num_points: int) -> None:
        """Raise an error if the number of inputs is not the number of training points.

        Raises
        ------
        ValueError
            If the prior has a different number of inputs.
        """
        if self.inputs.shape[0] != num_points:
            msg = (
                f"The GP prior has {self.inputs.shape[0]} inputs, but the model has {num_points} training points. "
                "Give one input for each training point."
            )
            raise ValueError(msg)

    @override
    def check_num_latent_dims(self, num_latent_dims: int) -> None:
        """Raise an error if the prior has separate hyperparameters for a different number of latent dimensions.

        Raises
        ------
        ValueError
            If ``num_latent_dims`` of the prior is not the number of latent dimensions of the model.
        """
        if self.num_latent_dims not in (None, num_latent_dims):
            msg = (
                f"The GP prior has num_latent_dims={self.num_latent_dims}, but the model has {num_latent_dims} latent "
                "dimensions. Give the same number to the prior and to the model."
            )
            raise ValueError(msg)

    @override
    def initial_test_free_mean(
        self,
        mean: torch.Tensor,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> torch.Tensor:
        """Return the initial pseudo-observations of the test points.

        In a sequence of the training data, they are the GP prediction from the training points. In a new sequence,
        this prediction is the prior mean for each point. Thus, a new sequence starts at ``mean``.
        """
        inputs, ids = self._test_inputs(test_inputs, test_sequence_ids, mean.shape[0])
        predicted, _ = self.predict(free_mean, free_variance, inputs, ids)
        if ids is None or self.sequence_ids is None:
            return predicted
        return torch.where(torch.isin(ids, self.sequence_ids).unsqueeze(-1), predicted, mean)

    @override
    def posterior(self, free_mean: torch.Tensor, free_variance: torch.Tensor) -> Posterior:
        """Return the marginals of q(X), and KL(q(X) || p(X | t)) (Damianou et al. 2016, section 3.3.2)."""
        return self._posterior(self.inputs, self.sequence_ids, free_mean, free_variance)

    @override
    def joint(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_free_mean: torch.Tensor,
        test_free_variance: torch.Tensor,
        test_inputs: ArrayInput | None = None,
        test_sequence_ids: ArrayInput | None = None,
    ) -> JointLatents:
        """Return q(X, X*) for the training points and some test points with inputs.

        The prior couples the training and the test points, so q(X, X*) does not factorise (Damianou et al. 2016,
        section 4.2). The free parameters of all points give one distribution with the prior of all inputs.
        """
        inputs, ids = self._test_inputs(test_inputs, test_sequence_ids, test_free_mean.shape[0])
        num_train = self.inputs.shape[0]
        all_ids = None if self.sequence_ids is None or ids is None else torch.cat([self.sequence_ids, ids])
        mean, variance, kl = self._posterior(
            torch.cat([self.inputs, inputs]),
            all_ids,
            torch.cat([free_mean, test_free_mean]),
            torch.cat([free_variance, test_free_variance]),
        )
        train, test = slice(None, num_train), slice(num_train, None)
        return JointLatents(mean[train], variance[train], mean[test], variance[test], kl, coupled=True)

    @override
    def predict(
        self,
        free_mean: torch.Tensor,
        free_variance: torch.Tensor,
        test_inputs: ArrayInput,
        test_sequence_ids: ArrayInput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the marginals of q(X*) at new inputs, without test data (Damianou et al. 2016, section 4.2).

        The result is the GP prediction ``μ* = K_*n (K_t + R)⁻¹ x̃`` and ``var* = K_** - K_*n (K_t + R)⁻¹ K_n*``.
        """
        inputs, ids = self._test_inputs(test_inputs, test_sequence_ids)
        k_test_train = self._covariance(inputs, ids, self.inputs, self.sequence_ids)
        factor, weights = self._regression(self._train_covariance(), free_mean, free_variance + JITTER)
        variance = self._covariance_diag(inputs) - ((factor @ transpose(k_test_train)) ** 2).sum(dim=1)
        return self._weighted_sums(k_test_train, weights), variance.T
