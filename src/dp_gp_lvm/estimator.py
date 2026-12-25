"""An interface in the style of scikit-learn: one object scales the data, trains a model, and makes predictions.

:class:`Estimator` only calls the other functions of the package. The trained model is its attribute ``model_``, so you
can also use each method of the model. The package does not need scikit-learn, but the estimator works with its tools,
for example ``clone``, ``Pipeline``, and ``GridSearchCV``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any, Literal, Self, overload

import numpy as np
import torch

from dp_gp_lvm._base import LatentVariableModel
from dp_gp_lvm._numerics import ArrayInput, as_numpy, column_scale
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.latent_priors import GPPrior, LatentPrior
from dp_gp_lvm.prediction import LatentPrediction
from dp_gp_lvm.refinement import refine
from dp_gp_lvm.restarts import fit_restarts
from dp_gp_lvm.svi import SVIDPGPLVM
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
    learning_rate : float, default 0.05
        The Adam learning rate.
    restarts : int, default 3
        The number of models to train, with the seeds ``seed``, ``seed + 1``, and so on. The estimator keeps the model
        with the lowest objective. See :func:`~dp_gp_lvm.fit_restarts`.
    refine_iterations : int, optional
        The maximum number of steps of :func:`~dp_gp_lvm.refine` for the best model. The default is 1500 for a
        :class:`~dp_gp_lvm.DPGPLVM` and zero for all other models.
    test_iterations : int, default 1000
        The maximum number of steps of each fit of new data.
    standardise : bool, default True
        If true, scale each column to zero mean and unit variance. Use false for data that a likelihood needs as it is:
        counts, binary values, and proportions.
    seed : int, default 0
        The first seed.
    prior : callable, default GPPrior
        A function that takes the inputs and ``sequence_ids`` of :meth:`fit` and returns the prior on the latent space.
        Use :func:`functools.partial` to change it, for example ``partial(GPPrior, kernel=ARDMatern32Kernel)``.
    view_sizes : sequence of int, optional
        The number of columns of each view. :class:`~dp_gp_lvm.MRD` and :class:`~dp_gp_lvm.SVIMRD` need it.
    **model_options
        The other arguments of the model, for example ``num_latent_dims``.

    Attributes
    ----------
    model_ : LatentVariableModel
        The trained model. Its data has the scale of the model.
    groups_ : numpy.ndarray
        The group of each column, with the shape ``(D,)``: the DP group, or the view for a model with ``view_sizes``.
    embedding_ : numpy.ndarray
        The latent means of the training data, with the shape ``(N, Q)``.
    objective_ : float
        The final objective of the model. A lower value is better.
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
        learning_rate: float = 0.05,
        restarts: int = 3,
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
        self.learning_rate = learning_rate
        self.restarts = restarts
        self.refine_iterations = refine_iterations
        self.test_iterations = test_iterations
        self.standardise = standardise
        self.seed = seed
        self.prior = prior
        self.view_sizes = view_sizes
        self.model_options = model_options

    def __repr__(self) -> str:
        """Return the arguments of the estimator."""
        return f"Estimator({', '.join(f'{name}={value!r}' for name, value in self.get_params().items())})"

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the arguments of the estimator and of the model, by name. ``deep`` has no effect."""
        del deep
        names = [name for name in inspect.signature(Estimator).parameters if name != "model_options"]
        return {name: getattr(self, name) for name in names} | self.model_options

    def set_params(self, **params: Any) -> Self:  # noqa: ANN401
        """Change arguments of the estimator or of the model, and return the estimator."""
        for name, value in params.items():
            if name in inspect.signature(Estimator).parameters:
                setattr(self, name, value)
            else:
                self.model_options[name] = value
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
            The sequence of each row, if the data has more than one sequence.

        Returns
        -------
        Estimator
            The same object.
        """
        del y
        values = as_numpy(data)
        sizes = [values.shape[-1]] if self.view_sizes is None else list(self.view_sizes)
        if values.ndim != 2 or sum(sizes) != values.shape[1]:
            msg = f"The data must have the shape (N, D) with D = {sum(sizes)}, got {values.shape}."
            raise ValueError(msg)
        self.n_features_in_ = values.shape[1]
        self.mean_, self.scale_ = np.zeros(values.shape[1]), np.ones(values.shape[1])
        if self.standardise:
            self.mean_, self.scale_ = np.nanmean(values, axis=0), column_scale(values)
        scaled = self._scaled(values)

        def build(seed: int) -> LatentVariableModel:
            options = dict(self.model_options)
            if inputs is not None:
                options["latent_prior"] = self.prior(inputs, sequence_ids=sequence_ids)
            return self.model(scaled, seed=seed, **options)

        seeds = range(self.seed, self.seed + self.restarts)
        model: Any = fit_restarts(build, seeds, self.iterations, self.learning_rate).model
        steps = self.refine_iterations
        if steps is None:
            steps = REFINE_ITERATIONS if isinstance(model, DPGPLVM) else 0
        if steps > 0:
            refine(model, steps, seed=self.seed)
        self.model_ = model
        self.objective_ = final_objective(model)
        self.embedding_ = _array(model.latent_mean)
        if isinstance(model, DPGPLVM | SVIDPGPLVM):
            self.groups_ = _array(model.assignments).argmax(axis=-1)
        else:
            self.groups_ = np.repeat(np.arange(len(sizes)), sizes)
        return self

    def fit_transform(self, data: ArrayInput, y: object = None, **options: ArrayInput | None) -> np.ndarray:
        """Train the model with :meth:`fit`, and return the latent means of the training data, ``(N, Q)``."""
        return self.fit(data, y, **options).embedding_

    def transform(
        self, data: ArrayInput, *, inputs: ArrayInput | None = None, sequence_ids: ArrayInput | None = None
    ) -> np.ndarray:
        """Return the latent means of new data ``(N*, D)``, with the shape ``(N*, Q)``.

        ``inputs`` and ``sequence_ids`` are those of the new rows. Give them if you gave them to :meth:`fit`.
        """
        return _array(self._latents(as_numpy(data), inputs, sequence_ids).latent_mean)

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
        values = as_numpy(data)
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
        values = as_numpy(data)
        log_likelihood = float(self._latents(values, inputs, sequence_ids).bound.test_log_likelihood)
        log_scales = np.where(np.isnan(values), 0.0, np.log(self.scale_)).sum()
        return (log_likelihood - float(log_scales)) / values.shape[0]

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


def _array(values: torch.Tensor) -> np.ndarray:
    """Return a tensor as a numpy array."""
    return values.detach().cpu().numpy()
