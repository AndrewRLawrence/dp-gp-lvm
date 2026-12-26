"""Hidden groups of observed dimensions: the DP-GP-LVM against the Bayesian GP-LVM and MRD.

The observed dimensions come from some different sources, and their order is random. There are three types of data:

- ``synthetic``: samples of Gaussian processes. Each group is a function of one latent dimension that all groups share,
  and of one latent dimension of its own.
- ``synthetic-speeds``: the same, but each latent dimension has a different length scale in time.
- ``walkers``: joint angles of CMU subject 7 for three walkers side by side, as if three people walk at the same time.
  Each walker has four of the 12 walks.

The rows are independent points. With ``--dynamic``, they are short sequences, and all models have a Gaussian process
prior on the latent space. All latent dimensions share its kernel, or each one has its own
(``--separate-time-kernels``). The Bayesian GP-LVM has one kernel for all observed dimensions. MRD has one kernel for
each view, so it needs the groups: ``mrd_true`` has the true groups, and ``mrd_random`` has random groups of the same
size. The DP-GP-LVM must find the groups. Each model then predicts missing values of new rows: one half of the observed
dimensions and, with ``--dynamic``, one complete group in the middle of each sequence.

Run ``uv run python -m experiments.hidden_groups --help`` for the options. Examples::

    uv run python -m experiments.hidden_groups --data synthetic
    uv run python -m experiments.hidden_groups --data walkers --dynamic
    uv run python -m experiments.hidden_groups --data synthetic-speeds --dynamic --separate-time-kernels
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from dp_gp_lvm import DPGPLVM, MRD, BayesianGPLVM, Estimator
from experiments._common import RESULTS_DIR, TIME_KERNELS, positive_int, summarise, time_prior
from experiments._data import cmu_subject7

MODELS = ("bgplvm", "mrd_random", "mrd_true", "dp_gp_lvm")
NUM_TRAIN, NUM_TEST = 120, 40
NUM_LATENT_DIMS = 9

#: The length scales in time of the latent dimensions of the synthetic data, in rows. The first latent dimension is the
#: one that all groups share. Each other one belongs to one group.
EQUAL_LENGTH_SCALES = (4.0, 4.0, 4.0, 4.0, 4.0)
DIFFERENT_LENGTH_SCALES = (5.0, 1.5, 3.0, 8.0, 20.0)

#: The length of a sequence with ``--dynamic``, and the number of frames between two rows of a walk (0.05 s).
LENGTH, FRAME_STEP = 10, 6

#: The part of each walk for the training data. The test data comes from the other part.
TRAIN_PART = 0.7

#: The smallest standard deviation of a joint angle, in degrees. The first columns, the position and the angles of the
#: root, have no part.
MIN_STD, NUM_ROOT_COLUMNS = 2.0, 6


def rbf(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the RBF covariance matrix of some points, for one ARD weight for each input dimension."""
    scaled = x * np.sqrt(weights)
    return np.exp(-0.5 * ((scaled[:, None] - scaled) ** 2).sum(axis=-1)) + 1e-8 * np.eye(len(x))


def synthetic(
    rng: np.random.Generator, sequences: np.ndarray, times: np.ndarray, length_scales: Sequence[float]
) -> list[np.ndarray]:
    """Return four groups of ten smooth functions with noise. The latent points of a sequence are smooth in time.

    ``length_scales`` has the length scale of the shared latent dimension, and then that of each group.
    """
    num_groups, num_dims, noise = 4, 10, 0.1
    white = rng.standard_normal((len(times), 1 + num_groups))
    same_sequence = sequences[:, None] == sequences
    x = np.empty_like(white)
    for q, length_scale in enumerate(length_scales):
        k = np.where(same_sequence, rbf(times[:, None], np.array([length_scale**-2.0])), 0.0)
        x[:, q] = (np.linalg.cholesky(k) @ white)[:, q]
    groups = []
    for group in range(num_groups):
        weights = np.zeros(1 + num_groups)
        weights[0], weights[1 + group] = 0.5, 1.0
        functions = np.linalg.cholesky(rbf(x, weights)) @ rng.standard_normal((len(x), num_dims))
        groups.append(functions + noise * rng.standard_normal(functions.shape))
    return groups


def walkers(rng: np.random.Generator, sequences: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """Return twelve joint angles of each of three walkers. Each sequence starts at a random frame of a random walk."""
    num_groups, num_dims = 3, 12
    walks = [[cmu_subject7(walk) for walk in part] for part in rng.permutation(np.arange(1, 13)).reshape(num_groups, 4)]
    moves = np.all([np.vstack(part).std(axis=0) > MIN_STD for part in walks], axis=0)
    moves[:NUM_ROOT_COLUMNS] = False
    length = int(times.max()) + 1
    groups = []
    for part in walks:
        rows = []
        for sequence in np.unique(sequences):
            walk = part[rng.integers(len(part))]
            cut = int(TRAIN_PART * len(walk))
            walk = walk[:cut] if sequence < NUM_TRAIN // length else walk[cut:]
            start = rng.integers(len(walk) - (length - 1) * FRAME_STEP)
            rows.append(walk[start : start + length * FRAME_STEP : FRAME_STEP])
        groups.append(np.vstack(rows)[:, rng.choice(np.flatnonzero(moves), num_dims, replace=False)])
    return groups


DATA: dict[str, Callable[[np.random.Generator, np.ndarray, np.ndarray], list[np.ndarray]]] = {
    "synthetic": partial(synthetic, length_scales=EQUAL_LENGTH_SCALES),
    "synthetic-speeds": partial(synthetic, length_scales=DIFFERENT_LENGTH_SCALES),
    "walkers": walkers,
}


@dataclass(frozen=True)
class Problem:
    """One data set. The first ``NUM_TRAIN`` rows are the training data, and the others are the test data.

    ``y`` has the shape ``(N, D)``. ``truth`` and ``random`` have the true group and a random group of each column.
    ``hidden`` has a Boolean mask of the missing values of the test data for each part of the test.
    """

    y: np.ndarray
    truth: np.ndarray
    random: np.ndarray
    sequences: np.ndarray
    times: np.ndarray
    hidden: dict[str, np.ndarray]


def make_problem(data: str, dynamic: bool, seed: int) -> Problem:
    """Make the data set of a seed, with the columns in a random order."""
    rng = np.random.default_rng(seed)
    length = LENGTH if dynamic else 1
    sequences, times = np.divmod(np.arange(NUM_TRAIN + NUM_TEST), length)
    groups = DATA[data](rng, sequences, times.astype(np.float64))
    truth = np.repeat(np.arange(len(groups)), [group.shape[1] for group in groups])
    order = rng.permutation(len(truth))
    truth = truth[order]
    hidden = {"half": np.tile(rng.permutation(len(truth)) < len(truth) // 2, (NUM_TEST, 1))}
    if dynamic:  # Each sequence has a different hidden group.
        middle = (times >= length // 3) & (times < length - length // 3)
        hidden["gap"] = (middle[:, None] & (sequences[:, None] % len(groups) == truth))[NUM_TRAIN:]
    return Problem(np.hstack(groups)[:, order], truth, rng.permutation(truth), sequences, times, hidden)


def adjusted_rand_index(groups: np.ndarray, truth: np.ndarray) -> float:
    """Compare two divisions of the observed dimensions: 1 for equal divisions, and near 0 for a random division."""
    pairs = np.triu_indices(len(truth), 1)
    found, true = ((values[:, None] == values)[pairs] for values in (groups, truth))
    expected = found.sum() * true.sum() / true.size
    return float(((found & true).sum() - expected) / ((found.sum() + true.sum()) / 2 - expected))


def evaluate(name: str, problem: Problem, args: argparse.Namespace) -> dict[str, float]:
    """Train one model on the training rows, predict the missing values of the test rows, and return the scores."""
    views = {"mrd_true": problem.truth, "mrd_random": problem.random}.get(name)
    order = np.arange(problem.y.shape[1]) if views is None else np.argsort(views)  # The columns of a view are adjacent.
    y, train, test = problem.y[:, order], slice(NUM_TRAIN), slice(NUM_TRAIN, None)
    estimator = Estimator(
        {"bgplvm": BayesianGPLVM, "dp_gp_lvm": DPGPLVM}.get(name, MRD),
        iterations=args.iterations,
        restarts=args.restarts,
        refine_iterations=args.refine_iterations if name == "dp_gp_lvm" else 0,
        test_iterations=args.predict_iterations,
        prior=partial(
            time_prior,
            kernel=args.time_kernel,
            num_latent_dims=NUM_LATENT_DIMS if args.separate_time_kernels else None,
        ),
        view_sizes=None if views is None else np.bincount(views).tolist(),
        num_latent_dims=NUM_LATENT_DIMS,
        num_inducing_points=30,
    )

    def prior_inputs(rows: slice) -> dict[str, np.ndarray]:
        return {"inputs": problem.times[rows], "sequence_ids": problem.sequences[rows]} if args.dynamic else {}

    estimator.fit(y[train], **prior_inputs(train))
    rand_index = adjusted_rand_index(estimator.groups_, problem.truth[order])
    result = {"objective": estimator.objective_, "rand_index": rand_index}
    for part, hidden in problem.hidden.items():
        mask = hidden[:, order]
        mean, std = estimator.impute(np.where(mask, np.nan, y[test]), return_std=True, **prior_inputs(test))
        error, std = ((values / estimator.scale_)[mask] for values in (mean - y[test], std))
        result[f"{part}_rmse"] = float(np.sqrt(np.mean(error**2)))
        result[f"{part}_log_density"] = float(-0.5 * np.mean(np.log(2 * np.pi * std**2) + (error / std) ** 2))
    return result


def interpolation_error(problem: Problem) -> float:
    """Return the root mean squared error of the linear interpolation of each hidden column in the gaps."""
    y = ((problem.y - problem.y[:NUM_TRAIN].mean(axis=0)) / problem.y[:NUM_TRAIN].std(axis=0))[NUM_TRAIN:]
    rows, errors = np.arange(NUM_TEST), []
    for column, gap in zip(y.T, problem.hidden["gap"].T, strict=True):
        errors.append(np.interp(rows[gap], rows[~gap], column[~gap]) - column[gap])
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experiment from the command line."""
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--data", choices=list(DATA), default="synthetic", help="The type of the data.")
    p.add_argument("--dynamic", action="store_true", help="Use short sequences and a GP prior on the latent space.")
    p.add_argument(
        "--time-kernel", choices=sorted(TIME_KERNELS), default="rbf", help="With --dynamic: the kernel of the prior."
    )
    p.add_argument(
        "--separate-time-kernels",
        action="store_true",
        help="With --dynamic: give each latent dimension its own hyperparameters of the prior.",
    )
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="The models to train.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)), help="The seeds of the data sets.")
    p.add_argument("--restarts", type=positive_int, default=3, help="The number of models to train for each result.")
    p.add_argument("--iterations", type=positive_int, default=600, help="Maximum training steps of each restart.")
    p.add_argument("--refine-iterations", type=int, default=1500, help="Maximum steps of refine for the DP-GP-LVM.")
    p.add_argument("--predict-iterations", type=positive_int, default=500, help="Maximum prediction steps for q(X*).")
    p.add_argument("--output", type=Path, default=RESULTS_DIR / "hidden_groups.jsonl", help="The file for the results.")
    args = p.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch()
    saved = [json.loads(line) for line in args.output.read_text().splitlines()]
    options = {key: value for key, value in vars(args).items() if key not in ("models", "seeds", "output")}
    results: dict[str, list[dict[str, float]]] = {name: [] for name in args.models}
    for seed in args.seeds:
        problem = make_problem(args.data, args.dynamic, seed)
        for name in args.models:
            config = {"model": name, "seed": seed, **options}
            row = next((row for row in saved if config.items() <= row.items()), None)
            if row is None:
                row = {**config, **evaluate(name, problem, args)}
                with args.output.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(f"Seed {seed}, {name}: objective {row['objective']:.1f}.", flush=True)
            results[name].append({key: value for key, value in row.items() if key not in config})
    print("\nMean ± standard error of the seeds. The predictions are for standardised data.")
    for key in results[args.models[0]][0]:
        print(f"{key}:")
        for name, rows in results.items():
            print(f"  {name:13s} {summarise([row[key] for row in rows])}")
        if key == "gap_rmse":
            errors = [interpolation_error(make_problem(args.data, args.dynamic, seed)) for seed in args.seeds]
            print(f"  {'interpolation':13s} {summarise(errors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
