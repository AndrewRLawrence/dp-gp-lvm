"""Shared code for the experiments: options, models, preprocessing, missing-data splits, metrics, and results."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    ARDLinearKernel,
    ARDMatern12Kernel,
    ARDMatern32Kernel,
    ARDMatern52Kernel,
    ARDPeriodicKernel,
    ARDRationalQuadraticKernel,
    ARDRBFKernel,
    BayesianGPLVM,
    BernoulliLikelihood,
    BetaLikelihood,
    ConstantMean,
    GaussianLikelihood,
    GPPrior,
    LaplaceLikelihood,
    LinearMean,
    PoissonLikelihood,
    Restarts,
    StudentTLikelihood,
    SumKernel,
    SVIBayesianGPLVM,
    fit_restarts,
    used_latent_dims,
)
from dp_gp_lvm._numerics import column_scale
from dp_gp_lvm.kernels import KernelFamily
from dp_gp_lvm.likelihoods import Likelihood
from dp_gp_lvm.means import PsiMeanFunction
from dp_gp_lvm.optim import OptimiserName
from dp_gp_lvm.plotting import plot_ard_weights, plot_assignments
from dp_gp_lvm.svi import SVIModel
from dp_gp_lvm.training import InducingName

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

#: The seed of the initial model values in most legacy experiments.
LEGACY_SEED = 1

type Model = BayesianGPLVM | MRD | DPGPLVM | SVIBayesianGPLVM | SVIMRD | SVIDPGPLVM

#: The models with one data array. Their prediction methods take arrays, not lists of views.
type SingleViewModel = BayesianGPLVM | DPGPLVM | SVIBayesianGPLVM | SVIDPGPLVM

#: The kind of a model. The ``--inference`` option selects the collapsed model or the SVI model of each kind.
type ModelKind = Literal["bgplvm", "mrd", "dp_gp_lvm"]

#: The kernel families of the ``--kernel`` option.
KERNELS: dict[str, KernelFamily] = {
    "rbf": ARDRBFKernel,
    "matern12": ARDMatern12Kernel,
    "matern32": ARDMatern32Kernel,
    "matern52": ARDMatern52Kernel,
    "rational-quadratic": ARDRationalQuadraticKernel,
    "periodic": ARDPeriodicKernel,
    "linear": ARDLinearKernel,
    "rbf+linear": SumKernel.of(ARDRBFKernel, ARDLinearKernel),
    "rbf+periodic": SumKernel.of(ARDRBFKernel, ARDPeriodicKernel),
}

#: The kernel families of the ``--time-kernel`` option: also a sum of two RBF kernels, for paths with two speeds.
TIME_KERNELS: dict[str, KernelFamily] = KERNELS | {"rbf+rbf": SumKernel.of(ARDRBFKernel, ARDRBFKernel)}

#: The initial length scales of ``rbf+rbf``, as numbers of length scales in the range of the times. They must be
#: different: from equal values, the two kernels get the same gradients and stay equal.
RBF_RBF_LENGTH_SCALES = (20.0, 5.0)

#: The likelihoods of the ``--likelihood`` option.
LIKELIHOODS: dict[str, Callable[[], Likelihood]] = {
    "gaussian": GaussianLikelihood,
    "student-t": StudentTLikelihood,
    "laplace": LaplaceLikelihood,
    "bernoulli": BernoulliLikelihood,
    "poisson": PoissonLikelihood,
    "beta": BetaLikelihood,
}

#: The mean functions of the ``--mean-function`` and ``--time-mean`` options.
MEAN_FUNCTIONS: dict[str, type[PsiMeanFunction] | None] = {
    "zero": None,
    "constant": ConstantMean,
    "linear": LinearMean,
}

#: The settings that do not change the result of a run.
OUTPUT_OPTIONS = frozenset({"output", "force", "log_every"})

#: The likelihoods for data that the experiments must not scale to zero mean and unit variance.
RAW_DATA_LIKELIHOODS = frozenset({"bernoulli", "poisson", "beta"})


@dataclass(frozen=True)
class Defaults:
    """The legacy hyperparameters of one experiment."""

    iterations: int
    learning_rate: float
    latent_dims: int
    inducing_points: int
    truncation_level: int = 8
    predict_iterations: int = 0


@dataclass(frozen=True)
class Settings:
    """The options of one experiment run, after the command line is parsed."""

    iterations: int
    predict_iterations: int
    learning_rate: float
    latent_dims: int
    inducing_points: int
    truncation_level: int
    optimiser: OptimiserName | None
    output: Path
    force: bool
    log_every: int
    restarts: int = 1
    model_seed: int | None = None
    inference: Literal["collapsed", "svi"] = "collapsed"
    kernel: str = "rbf"
    likelihood: str = "gaussian"
    latent_prior: Literal["standard", "time"] = "standard"
    time_kernel: str = "matern32"
    separate_time_kernels: bool = False
    mean_function: str = "zero"
    time_mean: str = "zero"
    sampling: Literal["fresh", "fixed"] | None = None
    samples: int = 8
    batch_size: int | None = None
    warm_up: int = 0
    inducing: InducingName | None = None

    @property
    def predict_optimiser(self) -> OptimiserName:
        """The optimiser for the fit of q(X*). Its objective is deterministic, so the default is ``"adam-lbfgs"``."""
        return "adam-lbfgs" if self.optimiser is None else self.optimiser

    @property
    def raw_data(self) -> bool:
        """True if the likelihood needs data that is not scaled, for example counts."""
        return self.likelihood in RAW_DATA_LIKELIHOODS

    @property
    def tag(self) -> str:
        """A short name of the settings that are not the defaults of the paper, for example ``"svi-matern52"``.

        The results of such a run go to a directory with this name, so they do not replace the default results.
        """
        parts = ["svi"] if self.inference == "svi" else []
        parts += [self.kernel] if self.kernel != "rbf" else []
        parts += [self.likelihood] if self.likelihood != "gaussian" else []
        parts += [f"mean-{self.mean_function}"] if self.mean_function != "zero" else []
        if self.latent_prior == "time":
            parts += ["time"] if self.time_kernel == "matern32" else ["time", self.time_kernel]
            parts += ["separate"] if self.separate_time_kernels else []
            parts += [f"timemean-{self.time_mean}"] if self.time_mean != "zero" else []
        parts += ["fresh"] if self.inference == "svi" and self.sampling == "fresh" else []
        parts += [f"warm{self.warm_up}"] if self.warm_up > 0 else []
        if self.inference == "svi" and self.inducing not in (None, "after-adam"):
            parts += [f"{self.inducing}-q-u"]
        return "-".join(parts)

    def model_seeds(self, default: int) -> list[int]:
        """Return the seed of each restart: ``restarts`` consecutive seeds from the first seed.

        The first seed is ``model_seed``. If ``model_seed`` is not set, the first seed is ``default``, the legacy seed.
        """
        first = default if self.model_seed is None else self.model_seed
        return list(range(first, first + self.restarts))


def positive_int(text: str) -> int:
    """Return the integer value of a command-line argument. Raise an error if the value is not positive."""
    value = int(text)
    if value <= 0:
        msg = f"The value must be a positive integer. The value is {text!r}."
        raise argparse.ArgumentTypeError(msg)
    return value


def parser(description: str, defaults: Defaults, name: str) -> argparse.ArgumentParser:
    """Return a command-line parser with the options that all experiments share.

    The defaults are the legacy hyperparameters. Use smaller values for a quick check.
    """
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--iterations", type=int, default=defaults.iterations, help="Maximum training steps.")
    p.add_argument(
        "--predict-iterations",
        type=int,
        default=defaults.predict_iterations,
        help="Maximum prediction steps for q(X*).",
    )
    p.add_argument("--learning-rate", type=float, default=defaults.learning_rate, help="The Adam learning rate.")
    p.add_argument("--latent-dims", type=int, default=defaults.latent_dims, help="Latent dimensions Q.")
    p.add_argument("--inducing-points", type=int, default=defaults.inducing_points, help="Inducing points M.")
    p.add_argument("--truncation-level", type=int, default=defaults.truncation_level, help="DP truncation level T.")
    p.add_argument(
        "--optimiser",
        choices=["adam-lbfgs", "adam", "legacy"],
        default=None,
        help=(
            "'adam-lbfgs' does Adam steps for the first fifth of the steps, then L-BFGS steps until convergence. "
            "'adam' does Adam steps only. 'legacy' copies the Adam numerics of TensorFlow 1.15. If not set: "
            "'adam-lbfgs', or 'adam' for an SVI model with --sampling fresh."
        ),
    )
    p.add_argument(
        "--inference",
        choices=["collapsed", "svi"],
        default="collapsed",
        help=(
            "'collapsed' uses the exact lower bound of the paper. It needs the RBF kernel and the Gaussian "
            "likelihood. 'svi' uses the doubly stochastic lower bound. It allows each kernel and each likelihood."
        ),
    )
    p.add_argument("--kernel", choices=sorted(KERNELS), default="rbf", help="The kernel on the latent space.")
    p.add_argument("--likelihood", choices=sorted(LIKELIHOODS), default="gaussian", help="The likelihood.")
    p.add_argument(
        "--latent-prior",
        choices=["standard", "time"],
        default="standard",
        help="'time' puts a GP prior on the latent space. The row number of the training data is the time.",
    )
    p.add_argument(
        "--time-kernel", choices=sorted(TIME_KERNELS), default="matern32", help="The kernel of the time prior."
    )
    p.add_argument(
        "--separate-time-kernels",
        action="store_true",
        help="Give each latent dimension its own hyperparameters of the time prior.",
    )
    p.add_argument(
        "--mean-function",
        choices=sorted(MEAN_FUNCTIONS),
        default="zero",
        help="The mean function of the mapping from the latent space to the data.",
    )
    p.add_argument(
        "--time-mean",
        choices=sorted(MEAN_FUNCTIONS),
        default="zero",
        help="The mean function of the time prior: each latent dimension has its own offset and slope.",
    )
    p.add_argument(
        "--sampling",
        choices=["fresh", "fixed"],
        default=None,
        help=(
            "For SVI: 'fixed' keeps the samples of the latent points, so L-BFGS works. 'fresh' draws new samples "
            "for each step. If not set: 'fixed', or 'fresh' with --batch-size."
        ),
    )
    p.add_argument("--samples", type=positive_int, default=8, help="For SVI: samples of each latent point.")
    p.add_argument("--batch-size", type=positive_int, default=None, help="For SVI: the size of each mini-batch.")
    p.add_argument(
        "--warm-up",
        type=int,
        default=0,
        help="For the DP-GP-LVM: the number of steps at the start that do not change the Dirichlet process.",
    )
    p.add_argument(
        "--inducing",
        choices=["optimal", "after-adam", "gradient"],
        default=None,
        help=(
            "For SVI: 'gradient' lets the optimiser change q(U). 'after-adam' does the same in the Adam steps, but the "
            "L-BFGS steps minimise the objective at the optimum of q(U). With 'optimal', all steps do that. If not "
            "set: 'after-adam' for fixed samples and the optimiser 'adam-lbfgs', and 'gradient' in all other cases."
        ),
    )
    p.add_argument("--output", type=Path, default=RESULTS_DIR / name, help="Directory for the results.")
    p.add_argument("--force", action="store_true", help="Run again, even if a result file exists.")
    p.add_argument("--log-every", type=int, default=100, help="Print the objective every this many steps.")
    p.add_argument(
        "--restarts",
        type=positive_int,
        default=1,
        help="Train this many models with consecutive seeds. Keep the model with the lowest final objective.",
    )
    p.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help="The seed of the initial model values of the first restart. If not set, the legacy seed.",
    )
    return p


def settings(args: argparse.Namespace) -> Settings:
    """Return the shared settings from parsed arguments."""
    return Settings(**{field.name: getattr(args, field.name) for field in fields(Settings)})


def scale_data(run: Settings, train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Scale each column to zero mean and unit variance, unless the likelihood needs the data as it is.

    The Bernoulli, Poisson, and beta likelihoods need binary values, counts, and proportions.
    """
    return (train, *others) if run.raw_data else standardise(train, *others)


def time_prior(
    inputs: np.ndarray,
    kernel: str,
    *,
    mean_function: str = "zero",
    num_latent_dims: int | None = None,
    sequence_ids: np.ndarray | None = None,
) -> GPPrior:
    """Return a GP prior on the latent space with a kernel of :data:`TIME_KERNELS`.

    Parameters
    ----------
    inputs : numpy.ndarray
        The time of each row, with the shape ``(N,)``.
    kernel : str
        The name of the kernel.
    mean_function : str, default "zero"
        The name of the mean function in :data:`MEAN_FUNCTIONS`.
    num_latent_dims : int, optional
        The number of latent dimensions, to give each one its own hyperparameters. The default is to share them.
    sequence_ids : numpy.ndarray, optional
        The sequence of each row, with the shape ``(N,)``. The default is one sequence.

    Returns
    -------
    GPPrior
        The prior. The two kernels of ``rbf+rbf`` start with different length scales and with the total variance 1.
    """
    initial = {}
    if kernel == "rbf+rbf":
        for position, number in enumerate(RBF_RBF_LENGTH_SCALES):
            initial[f"k{position}_ard_weights"] = (number / float(np.ptp(inputs))) ** 2
            initial[f"k{position}_signal_variance"] = 1.0 / len(RBF_RBF_LENGTH_SCALES)
    return GPPrior(
        inputs,
        TIME_KERNELS[kernel],
        mean_function=MEAN_FUNCTIONS[mean_function],
        sequence_ids=sequence_ids,
        num_latent_dims=num_latent_dims,
        initial=initial,
    )


@overload
def make_model(
    kind: Literal["bgplvm", "dp_gp_lvm"],
    data: np.ndarray | Sequence[np.ndarray],
    run: Settings,
    seed: int,
    *,
    mask_size: int = 1,
    times: np.ndarray | None = None,
    sequence_ids: np.ndarray | None = None,
) -> SingleViewModel: ...


@overload
def make_model(
    kind: Literal["mrd"],
    data: np.ndarray | Sequence[np.ndarray],
    run: Settings,
    seed: int,
    *,
    mask_size: int = 1,
    times: np.ndarray | None = None,
    sequence_ids: np.ndarray | None = None,
) -> MRD | SVIMRD: ...


def make_model(
    kind: ModelKind,
    data: np.ndarray | Sequence[np.ndarray],
    run: Settings,
    seed: int,
    *,
    mask_size: int = 1,
    times: np.ndarray | None = None,
    sequence_ids: np.ndarray | None = None,
) -> Model:
    """Return a new model of one kind, with the inference, kernel, mean function, likelihood, and prior of the run.

    Parameters
    ----------
    kind : {"bgplvm", "mrd", "dp_gp_lvm"}
        The kind of the model.
    data : numpy.ndarray or sequence of numpy.ndarray
        The training data, with the shape ``(N, D)``. For ``"mrd"``, give one array for each view.
    run : Settings
        The run settings.
    seed : int
        The seed of the initial model values.
    mask_size : int, default 1
        For ``"dp_gp_lvm"``: the number of adjacent observed dimensions that share one group assignment.
    times : numpy.ndarray, optional
        The time of each row, for ``--latent-prior time``. The default is the row number.
    sequence_ids : numpy.ndarray, optional
        The sequence of each row, for ``--latent-prior time``. The default is one sequence.

    Returns
    -------
    Model
        The collapsed model or the SVI model of this kind.
    """
    prior = None
    if run.latent_prior == "time":
        inputs = np.arange(len(data[0] if kind == "mrd" else data)) if times is None else times
        prior = time_prior(
            inputs,
            run.time_kernel,
            mean_function=run.time_mean,
            num_latent_dims=run.latent_dims if run.separate_time_kernels else None,
            sequence_ids=sequence_ids,
        )
    size = (run.latent_dims, run.inducing_points)
    options: dict[str, Any] = {
        "latent_prior": prior,
        "mean_function": MEAN_FUNCTIONS[run.mean_function],
        "seed": seed,
    }
    svi = run.inference == "svi"
    if svi:
        options |= {
            "kernel": KERNELS[run.kernel],
            "likelihood": LIKELIHOODS[run.likelihood](),
            "num_samples": run.samples,
            "batch_size": run.batch_size,
            "sampling": run.sampling,
        }
    elif run.kernel != "rbf" or run.likelihood != "gaussian":
        msg = "The collapsed models need the RBF kernel and the Gaussian likelihood. Use --inference svi."
        raise ValueError(msg)
    if kind == "mrd":
        return (SVIMRD if svi else MRD)([np.asarray(view) for view in data], *size, **options)
    if kind == "bgplvm":
        return (SVIBayesianGPLVM if svi else BayesianGPLVM)(np.asarray(data), *size, **options)
    model = SVIDPGPLVM if svi else DPGPLVM
    return model(np.asarray(data), *size, run.truncation_level, mask_size=mask_size, **options)


def standardise(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Scale each column to zero mean and unit variance with the training statistics.

    A column with zero variance keeps a scale of one, as in ``sklearn.preprocessing.StandardScaler``.
    """
    mean = train.mean(axis=0)
    scale = column_scale(train)
    return tuple((x - mean) / scale for x in (train, *others))


def min_max_scale(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Scale each column to the range [0, 1] with the training statistics, as ``MinMaxScaler``."""
    low = train.min(axis=0)
    span = train.max(axis=0) - low
    span[span == 0.0] = 1.0
    return tuple((x - low) / span for x in (train, *others))


def block_permute(data: np.ndarray, seed: int, mask_size: int = 1) -> np.ndarray:
    """Permute the rows, and the columns in blocks of ``mask_size``, with the legacy random stream.

    Blocks keep coordinates together, for example (x, y) pairs with ``mask_size=2``.
    """
    num_samples, num_dims = data.shape
    if num_dims % mask_size != 0:
        msg = "The mask size must divide the number of dimensions."
        raise ValueError(msg)
    rng = np.random.RandomState(seed)  # The legacy random stream.
    rows = rng.permutation(num_samples)
    blocks = np.arange(num_dims).reshape(num_dims // mask_size, mask_size)
    columns = blocks[rng.permutation(num_dims // mask_size)].flatten()
    return data[rows][:, columns]


def split_missing(
    data: np.ndarray, percent_samples_observed: float, percent_dims_observed: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split data into training rows, observed test columns, and unobserved test columns.

    See the missing-data configuration in section G of the supplemental material.
    """
    num_samples, num_dims = data.shape
    num_train = int(np.ceil(percent_samples_observed * num_samples))
    num_observed = int(np.ceil(percent_dims_observed * num_dims))
    test = data[num_train:]
    return data[:num_train], test[:, :num_observed], test[:, num_observed:]


@dataclass(frozen=True)
class Trained[M: Model]:
    """The best model of the restarts of one training run, and the record of each restart."""

    restarts: Restarts[M]
    seconds: float

    @property
    def model(self) -> M:
        """The model with the lowest final objective."""
        return self.restarts.model

    def arrays(self) -> dict[str, np.ndarray]:
        """Return the learned parameters, the training history, and the record of each restart, for the npz file."""
        return model_arrays(self.model) | {
            "train_history": np.asarray(self.restarts.history),
            "train_opt_time": np.asarray(self.seconds),
            "best_seed": np.asarray(self.restarts.seed),
            "restart_seeds": np.asarray(self.restarts.seeds),
            "restart_objectives": np.asarray(self.restarts.objectives),
        }

    def config(self) -> dict[str, object]:
        """Return the record of each restart, for the json file."""
        return {
            "best_seed": self.restarts.seed,
            "restart_seeds": list(self.restarts.seeds),
            "restart_objectives": list(self.restarts.objectives),
        }


def train[M: Model](
    build: Callable[[int], M], run: Settings, label: str, default_seed: int = LEGACY_SEED
) -> Trained[M]:
    """Train one model for each restart seed and keep the model with the lowest final objective.

    Parameters
    ----------
    build : callable
        A function that takes a seed and returns a new model.
    run : Settings
        The run settings. ``run.restarts`` and ``run.model_seed`` give the seeds.
    label : str
        The name of the model in the printed output.
    default_seed : int, default LEGACY_SEED
        The first seed if ``run.model_seed`` is not set.

    Returns
    -------
    Trained
        The best model and the record of each restart. The time is the total time of all restarts, in seconds.
    """
    seeds = run.model_seeds(default_seed)
    if len(seeds) == 1:
        print(f"Training {label} for up to {run.iterations} steps with seed {seeds[0]}.")
    else:
        names = ", ".join(str(seed) for seed in seeds)
        print(f"Training {label} for up to {run.iterations} steps with {len(seeds)} restarts: seeds {names}.")

    def log(seed: int, step: int, value: float) -> None:
        if run.log_every > 0 and step % run.log_every == 0:
            print(f"  {label} seed {seed} step {step:5d}: {value:.4f}")

    start = time.perf_counter()
    restarts = fit_restarts(
        build,
        seeds,
        run.iterations,
        run.learning_rate,
        optimiser=run.optimiser,
        warm_up=run.warm_up,
        inducing=run.inducing,
        callback=log,
    )
    seconds = time.perf_counter() - start
    if len(seeds) == 1:
        print(f"  {label} final objective: {restarts.objective:.4f} ({seconds:.1f} s)")
    else:
        for seed, objective in zip(restarts.seeds, restarts.objectives, strict=True):
            print(f"  {label} seed {seed} final objective: {objective:.4f}")
        print(f"  {label} keeps seed {restarts.seed}, the restart with the lowest final objective ({seconds:.1f} s).")
    return Trained(restarts, seconds)


def model_arrays(model: Model) -> dict[str, np.ndarray]:
    """Return the learned parameters of a model as numpy arrays, with the legacy result names.

    ``used_latent_dims`` gives the latent dimensions that the model uses, the most relevant first. The ARD weights do
    not give this order. See :func:`~dp_gp_lvm.used_latent_dims`.

    For an SVI model, ``final_cost`` is the result of ``evaluate()``, and the hyperparameters of the likelihood have
    names that start with ``likelihood_``.
    """

    def array(value: torch.Tensor | Sequence[torch.Tensor]) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.stack([v.detach().cpu().numpy() for v in value])

    arrays = {
        "ard_weights": array(model.ard_weights),
        "x_u": array(model.inducing_input),
        "x_mean": array(model.latent_mean),
        "x_covar": array(model.latent_variance),
        "used_latent_dims": used_latent_dims(model),
    }
    if isinstance(model, SVIModel):
        with torch.no_grad():
            arrays["final_cost"] = np.array(model.evaluate().item())
        arrays |= {f"likelihood_{name}": array(value) for name, value in model.likelihood_hyperparameters.items()}
        if isinstance(model, SVIDPGPLVM):
            w_1, w_2 = model.dp.q_alpha
            arrays |= {"assignments": array(model.assignments), "q_alpha_w1": array(w_1), "q_alpha_w2": array(w_2)}
            arrays |= {f"kernel_atom_{name}": array(value) for name, value in model.kernel_atoms.items()}
            arrays |= {f"likelihood_atom_{name}": array(value) for name, value in model.likelihood_atoms.items()}
        return arrays
    arrays |= {
        "signal_variance": array(model.signal_variance),
        "noise_precision": array(model.noise_precision),
        "final_cost": np.array(model.objective().detach().item()),
    }
    if isinstance(model, DPGPLVM):
        gamma_atoms, alpha_atoms, beta_atoms = model.dp_atoms
        w_1, w_2 = model.dp.q_alpha
        arrays |= {
            "assignments": array(model.assignments),
            "gamma_atoms": array(gamma_atoms),
            "alpha_atoms": array(alpha_atoms),
            "beta_atoms": array(beta_atoms),
            "q_alpha_w1": array(w_1),
            "q_alpha_w2": array(w_2),
        }
    return arrays


def to_json(config: Mapping[str, object]) -> str:
    """Return the text of the configuration file of a result."""
    return json.dumps(config, indent=2, sort_keys=True, default=str)


class ResultStore:
    """Save and find the result files of one experiment."""

    def __init__(self, run: Settings) -> None:
        self.directory = run.output / run.tag if run.tag else run.output
        self.force = run.force
        self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        """Return the path of a result file."""
        return self.directory / f"{name}.npz"

    def skip(self, name: str, config: Mapping[str, object]) -> bool:
        """Return true if a result with the same options exists, and the run must not repeat it.

        Parameters
        ----------
        name : str
            The name of the result.
        config : mapping of str to object
            The options of the run that change the result, as :meth:`save` gets them.

        Raises
        ------
        SystemExit
            If a result with different options exists. It must not appear as the result of these options.
        """
        path = self.path(name)
        if self.force or not path.exists():
            return False
        saved = json.loads(path.with_suffix(".json").read_text())
        different = [
            f"{key} = {saved.get(key, 'unknown')!r}, not {value!r}"
            for key, value in json.loads(to_json(config)).items()
            if key not in OUTPUT_OPTIONS and saved.get(key) != value
        ]
        if different:
            msg = f"{path} has other options: {'; '.join(different)}. Use --force to replace it, or --output."
            raise SystemExit(msg)
        print(f"Skip {name}: the result exists. Use --force to run it again.")
        return True

    def save(self, name: str, config: Mapping[str, object], **arrays: np.ndarray | float) -> Path:
        """Save arrays to ``<name>.npz`` and the configuration to ``<name>.json``."""
        path = self.path(name)
        contents = {key: np.asarray(value) for key, value in arrays.items()}
        np.savez(path, **contents)  # ty: ignore[invalid-argument-type] - numpy types **kwds loosely.
        path.with_suffix(".json").write_text(to_json(config) + "\n")
        print(f"Saved {path}.")
        return path

    def load(self, name: str) -> dict[str, np.ndarray]:
        """Load a result file."""
        with np.load(self.path(name)) as data:
            return {key: data[key] for key in data.files}


def summarise(values: Sequence[float]) -> str:
    """Return the mean and the standard error, as in Table 1 of the paper."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return "no results"
    error = array.std(ddof=1) / np.sqrt(array.size) if array.size > 1 else 0.0
    return f"{array.mean():.2f} ± {error:.2f} (n={array.size})"


def save_figure(path: Path, draw: Callable[[], object]) -> Path:
    """Draw a figure with matplotlib and save it as a PDF file."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    draw()
    plt.tight_layout()
    plt.savefig(path)
    plt.close("all")
    print(f"Saved {path}.")
    return path


def learn_structure(
    builders: Mapping[str, Callable[[int], Model]],
    run: Settings,
    store: ResultStore,
    name: str,
    config: Mapping[str, object],
    **data: np.ndarray,
) -> None:
    """Train each model on all data, save the results, and plot the ARD weights and the group assignments.

    Parameters
    ----------
    builders : mapping of str to callable
        The function that takes a seed and returns a new model, for the name of each model.
    run : Settings
        The run settings.
    store : ResultStore
        The place of the results. The name of each result is the name of the model and ``name``.
    name : str
        The name of the data.
    config : mapping of str to object
        The options of the experiment that are not in ``run``.
    **data : numpy.ndarray
        The arrays to save with each result.
    """
    config = {**config, **vars(run)}
    for label, build in builders.items():
        result = f"{label}_{name}"
        if not store.skip(result, config):
            trained = train(build, run, label)
            store.save(result, {**config, **trained.config()}, **data, **trained.arrays())
        arrays = store.load(result)
        weights = arrays["ard_weights"].reshape(-1, run.latent_dims)
        save_figure(store.directory / f"{result}_ard.pdf", partial(plot_ard_weights, weights))
        if "assignments" in arrays:
            save_figure(store.directory / f"{result}_assignments.pdf", partial(plot_assignments, arrays["assignments"]))


def predict_missing(
    builders: Mapping[str, Callable[[int], Model]],
    run: Settings,
    store: ResultStore,
    name: str,
    config: Mapping[str, object],
    y_train: np.ndarray,
    y_observed: np.ndarray,
    y_unobserved: np.ndarray,
    default_seed: int = LEGACY_SEED,
) -> dict[str, float]:
    """Train each model, fit q(X*) to the observed test columns, and score the unobserved test columns.

    The first arguments are those of :func:`learn_structure`. Only the best model of the restarts fits q(X*). For MRD,
    the observed columns are the first view and the unobserved columns are the second view.

    Returns
    -------
    dict of str to float
        The log density of the unobserved values, for the name of each model. It uses the predictive means and
        variances. For an SVI model, the result file also has the log predictive density with its likelihood.
    """
    config = {**config, **vars(run)}
    scores = {}
    for label, build in builders.items():
        result = f"{label}_{name}"
        if not store.skip(result, config):
            trained = train(build, run, label, default_seed)
            prediction = _predict_missing(trained.model, label, run, y_observed, y_unobserved)
            store.save(result, {**config, **trained.config()}, y_train=y_train, **trained.arrays(), **prediction)
        scores[label] = float(store.load(result)["gt_log_likelihood"])
    return scores


def _predict_missing(
    model: Model, label: str, run: Settings, y_observed: np.ndarray, y_unobserved: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Return the predictive distribution of the unobserved test columns and its scores, for the npz file."""
    print(f"Fitting q(X*) for {label} for up to {run.predict_iterations} steps.")
    steps, rate, optimiser = run.predict_iterations, run.learning_rate, run.predict_optimiser
    if isinstance(model, MRD | SVIMRD):
        fit = model.predict_missing_data([y_observed], iterations=steps, learning_rate=rate, optimiser=optimiser)
        mean, variance = fit.bound.means[0], fit.bound.variances[0]
    else:
        fit = model.predict_missing_data(y_observed, iterations=steps, learning_rate=rate, optimiser=optimiser)
        mean, variance = fit.bound.mean, fit.bound.variance
    truth = torch.as_tensor(y_unobserved, dtype=mean.dtype, device=mean.device)
    prediction = {
        "x_test_mean": fit.latent_mean.cpu().numpy(),
        "x_test_covar": fit.latent_variance.cpu().numpy(),
        "predicted_mean": mean.cpu().numpy(),
        "predicted_variance": variance.cpu().numpy(),
        "y_test_observed": y_observed,
        "y_test_unobserved": y_unobserved,
        "gt_log_likelihood": float(torch.distributions.Normal(mean, variance.sqrt()).log_prob(truth).sum()),
    }
    print(f"  {label} ground-truth log-likelihood: {prediction['gt_log_likelihood']:.4f}")
    if isinstance(model, SVIModel):
        # The Gaussian value above uses only the predictive mean and variance. This value uses the likelihood.
        held_out = np.hstack([np.full_like(y_observed, np.nan), y_unobserved])
        with torch.no_grad():
            density = float(model.predictive_log_density(held_out, fit.latent_mean, fit.latent_variance).sum())
        print(f"  {label} ground-truth log predictive density: {density:.4f}")
        prediction["gt_log_predictive_density"] = density
    return prediction
