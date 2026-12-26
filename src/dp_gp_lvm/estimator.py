"""An interface in the style of scikit-learn: one object scales the data, trains a model, and makes predictions.

:class:`Estimator` only calls the other functions of the package. The trained model is its attribute ``model_``, so you
can also use each method of the model. The package does not need scikit-learn, but the estimator works with its tools,
for example ``clone``, ``Pipeline``, and ``GridSearchCV``. These tools do not give the ``inputs`` of new rows to the
estimator, so do not use them for a model with ``inputs``.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Self, overload

import numpy as np
import torch

from dp_gp_lvm._base import LatentVariableModel
from dp_gp_lvm._numerics import ArrayInput, as_numpy, column_scale
from dp_gp_lvm.dimensions import dimension_groups
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.gplvm import MRD
from dp_gp_lvm.latent_priors import GPPrior, LatentPrior
from dp_gp_lvm.likelihoods import Likelihood, MixedLikelihood
from dp_gp_lvm.prediction import LatentPrediction
from dp_gp_lvm.refinement import check_refinable, refine
from dp_gp_lvm.restarts import fit_restarts
from dp_gp_lvm.svi import SVIMRD
from dp_gp_lvm.training import final_objective

#: The default number of steps of ``refine`` for a :class:`~dp_gp_lvm.DPGPLVM`.
REFINE_ITERATIONS = 1500


class Estimator:
    """Scale the data, train a model with restarts, and make predictions, in the style of scikit-learn.

    All arrays have one row for each data point and one column for each observed dimension. ``NaN`` marks a missing
    value. The inputs and the outputs have the scale of your data, and the outputs are numpy arrays.

    Parameters
    ----------
    model : type, default DPGPLVM
        The class of the model: one of the six models of this package.
    iterations : int, default 600
        The maximum number of training steps of each restart.
    restarts : int, default 3
        The number of models to train, with the seeds ``seed``, ``seed + 1``, and so on. The estimator keeps the model
        with the lowest objective. See :func:`~dp_gp_lvm.fit_restarts`.
    fit_options : mapping, optional
        More arguments of :func:`~dp_gp_lvm.fit_restarts`, for example ``{"warm_up": 400}``.
    refine_iterations : int, optional
        The maximum number of steps of :func:`~dp_gp_lvm.refine` for the best model. The default is 1500 for a
        :class:`~dp_gp_lvm.DPGPLVM` and zero for all other models. For an :class:`~dp_gp_lvm.SVIDPGPLVM`, it is better
        to call :func:`~dp_gp_lvm.refine` after each restart. See docs/training-methods.md.
    test_iterations : int, default 1000
        The maximum number of steps of a fit of new data, from each of its starts.
    standardise : bool, default True
        If true, scale each column with real values to zero mean and unit variance. The estimator does not scale the
        counts, the binary values, and the proportions that a likelihood needs as they are.
    seed : int, default 0
        The first seed.
    prior : callable, default GPPrior
        A function that takes the inputs and ``sequence_ids`` of :meth:`fit` and returns the prior on the latent space.
        Use :func:`functools.partial` to change it, for example ``partial(GPPrior, kernel=ARDMatern32Kernel)``. Without
        inputs, the prior is the standard normal prior.
    view_sizes : sequence of int, optional
        The number of columns of each view. :class:`~dp_gp_lvm.MRD` and :class:`~dp_gp_lvm.SVIMRD` need it.
    **model_options
        The other arguments of the model, for example ``num_latent_dims``.

    Attributes
    ----------
    model_ : LatentVariableModel
        The trained model. Its data has the scale of the model.
    groups_ : numpy.ndarray
        The group of each column, with the shape ``(D,)``. Columns with similar ARD weights are one group
        (:func:`~dp_gp_lvm.dimension_groups`). For a model with ``view_sizes``, the groups are the views.
    embedding_ : numpy.ndarray
        The latent means of the training data, with the shape ``(N, Q)``.
    objective_ : float
        The final objective of the model. A lower value is better.
    restart_objectives_ : tuple of float
        The final objective of each restart, before :func:`~dp_gp_lvm.refine`.
    mean_, scale_ : numpy.ndarray
        The offset and the scale of each column, each with the shape ``(D,)``.
    n_features_in_ : int
        The number of columns ``D``.

    Examples
    --------
    >>> from dp_gp_lvm import DPGPLVM, Estimator
    >>> estimator = Estimator(DPGPLVM, num_latent_dims=5, num_inducing_points=15, truncation_level=5).fit(y)
    >>> estimator.groups_  # The group of each column.
    >>> estimator.transform(y_new)  # The latent means of new data.
    >>> estimator.impute(y_partial)  # The data with a prediction in place of each NaN.
    """

    model_: Any  # An instance of the class that the user gives.

    def __init__(
        self,
        model: Callable[..., LatentVariableModel] = DPGPLVM,
        *,
        iterations: int = 600,
        restarts: int = 3,
        fit_options: Mapping[str, Any] | None = None,
        refine_iterations: int | None = None,
        test_iterations: int = 1000,
        standardise: bool = True,
        seed: int = 0,
        prior: Callable[..., LatentPrior] = GPPrior,
        view_sizes: Sequence[int] | None = None,
        **model_options: Any,  # noqa: ANN401 - the arguments of the model have many types.
    ) -> None:
        self.model = model
        self.iterations = iterations
        self.restarts = restarts
        self.fit_options = fit_options
        self.refine_iterations = refine_iterations
        self.test_iterations = test_iterations
        self.standardise = standardise
        self.seed = seed
        self.prior = prior
        self.view_sizes = view_sizes
        self.model_options = model_options

    def __repr__(self) -> str:
        """Return the arguments of the estimator."""
        return f"{type(self).__name__}({', '.join(f'{name}={value!r}' for name, value in self.get_params().items())})"

    def _names(self) -> list[str]:
        """Return the names of the arguments of the estimator, and of those that a subclass adds."""
        parameters = inspect.signature(Estimator).parameters | inspect.signature(type(self)).parameters
        return [name for name, parameter in parameters.items() if parameter.kind is not parameter.VAR_KEYWORD]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the arguments of the estimator and of the model, by name. ``deep`` has no effect."""
        del deep
        return {name: getattr(self, name) for name in self._names()} | self.model_options

    def set_params(self, **params: Any) -> Self:  # noqa: ANN401
        """Change arguments of the estimator or of the model, and return the estimator."""
        for name, value in params.items():
            if name in self._names():
                setattr(self, name, value)
            else:
                self.model_options = self.model_options | {name: value}
        return self

    def fit(
        self,
        data: ArrayInput,
        y: object = None,
        *,
        inputs: ArrayInput | None = None,
        sequence_ids: ArrayInput | None = None,
    ) -> Self:
        """Train the model.

        Parameters
        ----------
        data : array_like
            The training data, with the shape ``(N, D)``. Only the SVI models allow ``NaN``.
        y : object, optional
            Not used. scikit-learn needs this argument.
        inputs : array_like, optional
            The input of each row, for example its time. The model then has a :class:`~dp_gp_lvm.GPPrior`.
        sequence_ids : array_like, optional
            The sequence of each row, if the data has more than one sequence. It needs ``inputs``.

        Returns
        -------
        Estimator
            The same object.
        """
        del y
        if isinstance(self.model, type) and issubclass(self.model, MRD | SVIMRD) != (self.view_sizes is not None):
            msg = "MRD and SVIMRD need view_sizes. The other models do not take it."
            raise ValueError(msg)
        if inputs is None and sequence_ids is not None:
            msg = "The sequence ids need the inputs of the rows. Give inputs too."
            raise ValueError(msg)
        if inputs is not None and "latent_prior" in self.model_options:
            msg = "Give inputs to fit, or a latent_prior to the model, but not both."
            raise ValueError(msg)
        for name in [name for name in vars(self) if name.endswith("_")]:
            delattr(self, name)  # If this fit fails, the old model must not make predictions with the new scale.
        sizes = np.shape(data)[-1:] if self.view_sizes is None else tuple(self.view_sizes)
        self.n_features_in_ = sum(sizes)
        values = self._checked(data)
        scaled_columns = self.standardise & _real_columns(self.model_options.get("likelihood"), self.n_features_in_)
        self.mean_ = np.where(scaled_columns, np.nanmean(values, axis=0), 0.0)
        self.scale_ = np.where(scaled_columns, column_scale(values), 1.0)
        scaled = self._scaled(values)

        def build(seed: int) -> LatentVariableModel:
            options = copy.deepcopy(self.model_options)  # The training changes a prior, so each model needs its own.
            if inputs is not None:
                options["latent_prior"] = self.prior(inputs, sequence_ids=sequence_ids)
            model = self.model(scaled, seed=seed, **options)
            if self.refine_iterations:
                check_refinable(model)
            return model

        seeds = range(self.seed, self.seed + self.restarts)
        restarts = fit_restarts(build, seeds, self.iterations, **(self.fit_options or {}))
        self.restart_objectives_ = restarts.objectives
        model: Any = restarts.model
        steps = self.refine_iterations
        if steps is None:
            steps = REFINE_ITERATIONS if isinstance(model, DPGPLVM) else 0
        if steps > 0:
            refine(model, steps, seed=self.seed)
        self.model_ = model
        self.objective_ = final_objective(model)
        self.embedding_ = _array(model.latent_mean)
        self.groups_ = dimension_groups(model) if self.view_sizes is None else np.repeat(np.arange(len(sizes)), sizes)
        return self

    def fit_transform(self, data: ArrayInput, y: object = None, **options: ArrayInput | None) -> np.ndarray:
        """Train the model with :meth:`fit`, and return the latent means of the training data, ``(N, Q)``."""
        return self.fit(data, y, **options).embedding_

    def transform(
        self, data: ArrayInput, *, inputs: ArrayInput | None = None, sequence_ids: ArrayInput | None = None
    ) -> np.ndarray:
        """Return the latent means of new data ``(N*, D)``, with the shape ``(N*, Q)``.

        ``inputs`` and ``sequence_ids`` are those of the new rows. Give them if you gave them to :meth:`fit`. The fit to
        the new data then also moves the latent points of the training data, but the model keeps its own points. Thus,
        the result can disagree with ``embedding_``, and the predictions of :meth:`inverse_transform` can have a larger
        error than those of the fit. In a test with walks of different people, the error was 1.1 to 2.1 times as large.
        """
        return _array(self._latents(self._checked(data), inputs, sequence_ids).latent_mean)

    def inverse_transform(self, latent_means: ArrayInput) -> np.ndarray:
        """Return the predicted data ``(N*, D)`` at latent points ``(N*, Q)``."""
        means = self.model_.x_mean.new_tensor(as_numpy(latent_means))
        with torch.no_grad():
            predicted, _ = self.model_.predict_observations(means, torch.zeros_like(means))
        return self.mean_ + self.scale_ * _array(predicted)

    @overload
    def impute(
        self,
        data: ArrayInput,
        *,
        inputs: ArrayInput | None = None,
        sequence_ids: ArrayInput | None = None,
        return_std: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def impute(
        self,
        data: ArrayInput,
        *,
        inputs: ArrayInput | None = None,
        sequence_ids: ArrayInput | None = None,
        return_std: Literal[True],
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def impute(
        self,
        data: ArrayInput,
        *,
        inputs: ArrayInput | None = None,
        sequence_ids: ArrayInput | None = None,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return new data ``(N*, D)`` with the predictive mean in place of each ``NaN``.

        ``inputs`` and ``sequence_ids`` are those of the new rows. With ``return_std``, the function also returns the
        predictive standard deviation of each value, which is zero for a value that is in ``data``.
        """
        values = self._checked(data)
        bound = self.model_.predict_missing_data(
            self._scaled(values), iterations=self.test_iterations, test_inputs=inputs, test_sequence_ids=sequence_ids
        ).bound
        mean, std = self._predicted(bound)
        missing = np.isnan(values)
        filled = np.where(missing, mean, values)
        return (filled, np.where(missing, std, 0.0)) if return_std else filled

    @overload
    def predict(
        self, inputs: ArrayInput, sequence_ids: ArrayInput | None = None, *, return_std: Literal[False] = False
    ) -> np.ndarray: ...

    @overload
    def predict(
        self, inputs: ArrayInput, sequence_ids: ArrayInput | None = None, *, return_std: Literal[True]
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def predict(
        self, inputs: ArrayInput, sequence_ids: ArrayInput | None = None, *, return_std: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return the predicted data ``(N*, D)`` at new inputs, for a model that has ``inputs`` in :meth:`fit`.

        With ``return_std``, the function also returns the predictive standard deviations.
        """
        prediction = self.model_.predict_from_inputs(inputs, test_sequence_ids=sequence_ids)
        mean, std = self._predicted(prediction)
        return (mean, std) if return_std else mean

    def score(
        self,
        data: ArrayInput,
        y: object = None,
        *,
        inputs: ArrayInput | None = None,
        sequence_ids: ArrayInput | None = None,
    ) -> float:
        """Return the approximate log-likelihood of new data ``(N*, D)`` for each row. A higher value is better.

        The value is ``test_log_likelihood`` of :class:`~dp_gp_lvm.NewDataBound`, for the scale of ``data``.
        ``GridSearchCV`` uses it to select the arguments.
        """
        del y
        values = self._checked(data)
        log_likelihood = float(self._latents(values, inputs, sequence_ids).bound.test_log_likelihood)
        log_scales = np.where(np.isnan(values), 0.0, np.log(self.scale_)).sum()
        return (log_likelihood - float(log_scales)) / values.shape[0]

    def _checked(self, data: ArrayInput) -> np.ndarray:
        """Return data as an array, after a check of its shape and its values."""
        values = as_numpy(data)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            msg = f"The data must have the shape (N, D) with D = {self.n_features_in_}. The shape is {values.shape}."
            raise ValueError(msg)
        if np.isinf(values).any():
            msg = "The data must have finite values, or NaN for a missing value."
            raise ValueError(msg)
        return values

    def _scaled(self, values: np.ndarray) -> np.ndarray | list[np.ndarray]:
        """Return data with the scale of the model: one array, or one array for each view."""
        scaled = (values - self.mean_) / self.scale_
        return scaled if self.view_sizes is None else np.split(scaled, np.cumsum(self.view_sizes)[:-1], axis=1)

    def _latents(
        self, values: np.ndarray, inputs: ArrayInput | None, sequence_ids: ArrayInput | None
    ) -> LatentPrediction:
        """Fit q(X*) to new data."""
        return self.model_.predict_new_latent_variables(
            self._scaled(values), iterations=self.test_iterations, test_inputs=inputs, test_sequence_ids=sequence_ids
        )

    def _predicted(self, moments: object) -> tuple[np.ndarray, np.ndarray]:
        """Return the predictive means and standard deviations of all columns, with the scale of the data."""
        mean, variance = (
            getattr(moments, name) if self.view_sizes is None else torch.hstack(getattr(moments, f"{name}s"))
            for name in ("mean", "variance")
        )
        return self.mean_ + self.scale_ * _array(mean), self.scale_ * _array(variance.sqrt())

    def __sklearn_tags__(self) -> Any:  # noqa: ANN401
        """Return the tags that scikit-learn needs from an estimator, for example in a ``Pipeline``."""
        from sklearn.utils import InputTags, Tags, TargetTags, TransformerTags

        return Tags(
            estimator_type=None,
            target_tags=TargetTags(required=False),
            transformer_tags=TransformerTags(),
            input_tags=InputTags(allow_nan=True),
        )


def _real_columns(likelihood: Likelihood | None, num_dims: int) -> np.ndarray:
    """Return a Boolean mask of the columns whose likelihood takes all real values."""
    if isinstance(likelihood, MixedLikelihood):
        real = np.zeros(num_dims, dtype=bool)
        for part, columns in zip(likelihood.likelihoods, likelihood.columns, strict=True):
            real[list(columns)] = _real_columns(part, len(columns))
        return real
    return np.full(num_dims, likelihood is None or likelihood.data_range == Likelihood.data_range)


def _array(values: torch.Tensor) -> np.ndarray:
    """Return a tensor as a numpy array."""
    return values.detach().cpu().numpy()
