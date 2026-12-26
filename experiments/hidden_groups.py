"""Hidden groups of observed dimensions: the DP-GP-LVM against the Bayesian GP-LVM and MRD.

The observed dimensions come from some different sources, and their order is random. There are three types of data:

- ``synthetic``: samples of Gaussian processes. Each group is a function of one latent dimension that all groups share,
  and of one latent dimension of its own.
- ``walkers``: joint angles of CMU subject 7 for three walkers side by side, as if three people walk at the same time.
  Each walker has four of the 12 walks.
- ``people``: joint positions of three of 24 subjects of the CMU database, side by side. The seeds 0 to 7 use each
  subject once, and also the seeds 8 to 15.

The rows are independent points. With ``--dynamic``, they are short sequences, and all models have a Gaussian process
prior on the latent space. The Bayesian GP-LVM has one kernel for all observed dimensions. MRD has one kernel for each
view, so it needs the groups:

- ``mrd_true`` has the true groups, and ``mrd_random`` has random groups of the same size.
- ``mrd_clusters`` has clusters of the observed dimensions, from their correlations.
- ``mrd_independent`` has one view for each observed dimension: the fully independent MRD (fi-MRD) of the paper.

The DP-GP-LVM must find the groups. The experiment reads the groups of each model from its ARD weights
(:func:`~dp_gp_lvm.dimension_groups`) and compares them with the true groups. It also has two tests of the predictions:

- The model predicts missing values of new rows: one half of the observed dimensions and, with ``--dynamic``, one
  complete group in the middle of each sequence.
- The model makes new combinations of the groups: one group as in one training row, and the other groups as in a
  different training row. See :func:`combination_scores`. ``synthetic`` does not have this test, because its groups
  share a latent dimension.

Run ``uv run python -m experiments.hidden_groups --help`` for the options. Examples::

    uv run python -m experiments.hidden_groups --data synthetic
    uv run python -m experiments.hidden_groups --data walkers --dynamic
    uv run python -m experiments.hidden_groups --data people --dynamic --seeds 0 1 2 3 4 5 6 7
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from dp_gp_lvm import DPGPLVM, MRD, BayesianGPLVM, Estimator, dimension_groups
from dp_gp_lvm.optim import minimise
from dp_gp_lvm.prediction import frozen
from experiments._common import RESULTS_DIR, positive_int, summarise
from experiments._data import cmu_subject7, cmu_walks

MODELS = ("bgplvm", "mrd_random", "mrd_true", "mrd_clusters", "mrd_independent", "dp_gp_lvm")
NUM_TRAIN, NUM_TEST = 120, 40

#: The number of walkers, and the number of columns of each walker.
NUM_WALKERS, NUM_WALKER_DIMS = 3, 12

#: The length of a sequence with ``--dynamic``, and the number of frames between two rows of ``walkers`` (0.05 s).
LENGTH, FRAME_STEP = 10, 6

#: The part of each walk for the training data. The test data comes from the other part.
TRAIN_PART = 0.7

#: The smallest standard deviation of a joint angle, in degrees. The first columns, the position and the angles of the
#: root, have no part.
MIN_STD, NUM_ROOT_COLUMNS = 2.0, 6

#: The smallest standard deviation of a column of the joint positions, in metres.
MIN_POSITION_STD = 0.015

#: The number of new combinations for each group.
NUM_COMBINATIONS = 200

#: The version of the scores. Increase it if a score changes. The experiment does not use the saved lines of others.
VERSION = 4


def rbf(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the RBF covariance matrix of some points, for one ARD weight for each input dimension."""
    scaled = x * np.sqrt(weights)
    return np.exp(-0.5 * ((scaled[:, None] - scaled) ** 2).sum(axis=-1)) + 1e-8 * np.eye(len(x))


def synthetic(rng: np.random.Generator, sequences: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """Return four groups of ten smooth functions with noise. The latent points of a sequence are smooth in time."""
    num_groups, num_dims, noise = 4, 10, 0.1
    x = rng.standard_normal((len(times), 1 + num_groups))
    same_sequence = sequences[:, None] == sequences
    x = np.linalg.cholesky(np.where(same_sequence, rbf(times[:, None], np.array([1 / 16])), 0.0)) @ x
    groups = []
    for group in range(num_groups):
        weights = np.zeros(1 + num_groups)
        weights[0], weights[1 + group] = 0.5, 1.0
        functions = np.linalg.cholesky(rbf(x, weights)) @ rng.standard_normal((len(x), num_dims))
        groups.append(functions + noise * rng.standard_normal(functions.shape))
    return groups


def side_by_side(
    rng: np.random.Generator,
    sequences: np.ndarray,
    times: np.ndarray,
    walks: Sequence[Sequence[np.ndarray]],
    columns: Sequence[np.ndarray],
    frame_step: int = 1,
) -> list[np.ndarray]:
    """Return some of the possible ``columns`` of each walker. Each sequence starts at a random row of a random walk."""
    length = int(times.max()) + 1
    groups = []
    for part, possible in zip(walks, columns, strict=True):
        rows = []
        for sequence in np.unique(sequences):
            walk = part[int(rng.integers(len(part)))]
            cut = int(TRAIN_PART * len(walk))
            walk = walk[:cut] if sequence < NUM_TRAIN // length else walk[cut:]
            start = rng.integers(len(walk) - (length - 1) * frame_step)
            rows.append(walk[start : start + length * frame_step : frame_step])
        groups.append(np.vstack(rows)[:, rng.choice(possible, NUM_WALKER_DIMS, replace=False)])
    return groups


def walkers(rng: np.random.Generator, sequences: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """Return twelve joint angles of each of three walkers. Each walker has four of the 12 walks of CMU subject 7."""
    parts = rng.permutation(np.arange(1, 13)).reshape(NUM_WALKERS, 4)
    walks = [[cmu_subject7(walk) for walk in part] for part in parts]
    moves = np.all([np.vstack(part).std(axis=0) > MIN_STD for part in walks], axis=0)
    moves[:NUM_ROOT_COLUMNS] = False
    return side_by_side(rng, sequences, times, walks, [np.flatnonzero(moves)] * NUM_WALKERS, FRAME_STEP)


def people(rng: np.random.Generator, sequences: np.ndarray, times: np.ndarray, seed: int) -> list[np.ndarray]:
    """Return twelve columns of the joint positions of each of three subjects. See the start of this file."""
    walks = cmu_walks()
    shuffle, first = divmod(seed, len(walks) // NUM_WALKERS)
    order = np.random.default_rng(shuffle).permutation(sorted(walks))
    chosen = [walks[subject] for subject in order[NUM_WALKERS * first :][:NUM_WALKERS]]
    columns = []
    for own in chosen:
        moves = [walk[: int(TRAIN_PART * len(walk))].std(axis=0) > MIN_POSITION_STD for walk in own]
        columns.append(np.flatnonzero(np.all(moves, axis=0)))
    return side_by_side(rng, sequences, times, chosen, columns)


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
    makers = {"synthetic": synthetic, "walkers": walkers, "people": partial(people, seed=seed)}
    groups = makers[data](rng, sequences, times.astype(np.float64))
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


def column_clusters(y: np.ndarray) -> np.ndarray:
    """Return two to eight clusters of the columns: average linkage of ``1 - |r|``, where r is the correlation.

    The number of clusters has the best silhouette score (Rousseeuw, 1987): each column is near to the columns of its
    own cluster and far from those of the other clusters.
    """
    from scipy.cluster.hierarchy import fcluster, linkage  # scipy is only needed for this model.

    distances = 1.0 - np.abs(np.corrcoef(y.T))
    tree = linkage(distances[np.triu_indices(len(distances), 1)], "average")

    def silhouette(groups: np.ndarray) -> float:
        members = np.eye(groups.max() + 1)[groups]
        sizes = members.sum(axis=0)
        totals = distances @ members
        own = totals[members > 0] / np.maximum(sizes[groups] - 1, 1)
        other = np.where(members > 0, np.inf, totals / sizes).min(axis=1)
        return float(np.mean(np.where(sizes[groups] > 1, (other - own) / np.maximum(own, other), 0.0)))

    return max((fcluster(tree, count, "maxclust") - 1 for count in range(2, 9)), key=silhouette)


def error_scores(part: str, error: np.ndarray, std: np.ndarray) -> dict[str, float]:
    """Return the root mean squared error and the mean log density of the predictions for one part of the test."""
    log_density = -0.5 * np.mean(np.log(2 * np.pi * std**2) + (error / std) ** 2)
    return {f"{part}_rmse": float(np.sqrt(np.mean(error**2))), f"{part}_log_density": float(log_density)}


def combination_scores(estimator: Estimator, y: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Return two errors of new combinations of the groups, for standardised data.

    A new combination takes two training rows. The columns of one group have the values of the first row, and all other
    columns have the values of the second row. The model must predict it from a latent point:

    - ``combination_rmse``: the point has the values of the first row in the latent dimensions of the group, and the
      values of the second row in all others. This is correct only if each latent dimension has an effect on one group.
    - ``best_combination_rmse``: the point with the smallest error. An optimisation finds it, from the first point.
      Thus, the directions of the latent dimensions have no effect, and the error shows if the model can make such data.

    A latent dimension belongs to the group whose predictions change the most if the dimension has a constant value.
    This choice uses the true groups for each model. Thus, the errors do not depend on the groups that the model found.
    """

    def predict(points: np.ndarray) -> np.ndarray:
        return (estimator.inverse_transform(points) - estimator.mean_) / estimator.scale_

    latent = estimator.embedding_
    mean = predict(latent)
    effects = []
    for q in range(latent.shape[1]):
        constant = latent.copy()
        constant[:, q] = latent[:, q].mean()
        change = np.mean((mean - predict(constant)) ** 2, axis=0)
        effects.append(np.bincount(truth, change) / np.bincount(truth))
    owner = np.argmax(effects, axis=1)
    first, second = np.random.default_rng(0).integers(len(latent), size=(2, NUM_COMBINATIONS))
    groups = np.unique(truth)[:, None, None]
    rows = np.vstack(np.where(truth == groups, y[first], y[second]))
    target = torch.as_tensor((rows - estimator.mean_) / estimator.scale_)
    points = torch.nn.Parameter(torch.as_tensor(np.vstack(np.where(owner == groups, latent[first], latent[second]))))

    def squared_error() -> torch.Tensor:
        predicted, _ = estimator.model_.predict_observations(points, torch.zeros_like(points))
        return ((predicted - target) ** 2).sum()

    with frozen(estimator.model_.parameters()):
        errors = [squared_error().item()]
        minimise(squared_error, [points], estimator.test_iterations, learning_rate=0.01)
        errors.append(squared_error().item())
    names = ("combination_rmse", "best_combination_rmse")
    return {name: math.sqrt(error / target.numel()) for name, error in zip(names, errors, strict=True)}


def evaluate(name: str, problem: Problem, args: argparse.Namespace) -> dict[str, float]:
    """Train one model on the training rows, do the tests, and return the scores."""
    train, test = slice(NUM_TRAIN), slice(NUM_TRAIN, None)
    match name:
        case "mrd_true":
            views = problem.truth
        case "mrd_random":
            views = problem.random
        case "mrd_clusters":
            views = column_clusters(problem.y[train])
        case "mrd_independent":
            views = np.arange(problem.y.shape[1])
        case _:
            views = None
    order = np.arange(problem.y.shape[1]) if views is None else np.argsort(views)  # The columns of a view are adjacent.
    y, truth = problem.y[:, order], problem.truth[order]
    estimator = Estimator(
        {"bgplvm": BayesianGPLVM, "dp_gp_lvm": DPGPLVM}.get(name, MRD),
        iterations=args.iterations,
        restarts=args.restarts,
        refine_iterations=args.refine_iterations if name == "dp_gp_lvm" else 0,
        test_iterations=args.predict_iterations,
        view_sizes=None if views is None else np.bincount(views).tolist(),
        num_latent_dims=9,
        num_inducing_points=30,
    )

    def prior_inputs(rows: slice) -> dict[str, np.ndarray]:
        return {"inputs": problem.times[rows], "sequence_ids": problem.sequences[rows]} if args.dynamic else {}

    estimator.fit(y[train], **prior_inputs(train))
    groups = dimension_groups(estimator.model_)
    result = {"objective": estimator.objective_, "rand_index": adjusted_rand_index(groups, truth)}
    if args.data != "synthetic":
        result |= combination_scores(estimator, y[train], truth)
    for part, hidden in problem.hidden.items():
        mask = hidden[:, order]
        mean, std = estimator.impute(np.where(mask, np.nan, y[test]), return_std=True, **prior_inputs(test))
        error, std = ((values / estimator.scale_)[mask] for values in (mean - y[test], std))
        result |= error_scores(part, error, std)
    return result


def shrunk_covariance(rows: np.ndarray) -> np.ndarray:
    """Return the covariance matrix of rows with mean zero, moved towards a multiple of I (Ledoit and Wolf, 2004)."""
    num_rows, num_dims = rows.shape
    covariance = rows.T @ rows / num_rows
    target = np.trace(covariance) / num_dims * np.eye(num_dims)
    distance = np.sum((covariance - target) ** 2)
    noise = (np.sum(np.sum(rows**2, axis=1) ** 2) / num_rows - np.sum(covariance**2)) / num_rows
    return covariance + min(noise / distance, 1.0) * (target - covariance)


def gaussian_scores(problem: Problem) -> dict[str, float]:
    """Return the scores of a Gaussian process on the time with a covariance matrix between the columns.

    This is a reference without a latent space. The covariance of two values of a sequence is the product of two parts:
    an RBF kernel with noise on the time, and the covariance of the two columns (:func:`shrunk_covariance`). The
    function estimates them in turn, and it selects the kernel from a grid. If the rows are independent, the model is a
    Gaussian distribution of the rows.
    """
    length = int(problem.times.max()) + 1
    train = problem.y[:NUM_TRAIN]
    sequences = ((problem.y - train.mean(axis=0)) / train.std(axis=0)).reshape(-1, length, train.shape[1])
    train, test = sequences[: NUM_TRAIN // length], sequences[NUM_TRAIN // length :]
    distances = (np.arange(length)[:, None] - np.arange(length)) ** 2
    settings = itertools.product((0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0), (0.001, 0.01, 0.03, 0.1, 0.2, 0.4))
    kernels = [(1 - noise) * np.exp(-0.5 * distances / scale**2) + noise * np.eye(length) for scale, noise in settings]
    kernel, columns = kernels[0], shrunk_covariance(train.reshape(-1, train.shape[2]))
    for _ in range(2):
        white = np.linalg.solve(np.linalg.cholesky(columns), train.transpose(0, 2, 1)).transpose(0, 2, 1)

        def misfit(kernel: np.ndarray, white: np.ndarray = white) -> float:
            factor = np.linalg.cholesky(kernel)
            log_determinant = 2.0 * np.log(np.diag(factor)).sum() * white.size / length
            return float(log_determinant + np.sum(np.linalg.solve(factor, white) ** 2))

        kernel = min(kernels, key=misfit)
        rows = np.linalg.solve(np.linalg.cholesky(kernel), train)
        columns = shrunk_covariance(rows.reshape(-1, train.shape[2]))
    covariance = np.kron(kernel, columns)
    result = {}
    for part, hidden in problem.hidden.items():
        errors, variances = [], []
        for y, mask in zip(test.reshape(len(test), -1), hidden.reshape(len(test), -1), strict=True):
            weights = np.linalg.solve(covariance[np.ix_(~mask, ~mask)], covariance[np.ix_(~mask, mask)])
            errors.append(y[~mask] @ weights - y[mask])
            variances.append(np.diag(covariance)[mask] - np.sum(covariance[np.ix_(~mask, mask)] * weights, axis=0))
        result |= error_scores(part, np.concatenate(errors), np.sqrt(np.concatenate(variances)))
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
    p.add_argument(
        "--data", choices=["synthetic", "walkers", "people"], default="synthetic", help="The type of the data."
    )
    p.add_argument("--dynamic", action="store_true", help="Use short sequences and a GP prior on the latent space.")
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
            config = {"version": VERSION, "model": name, "seed": seed, **options}
            row = next((row for row in saved if config.items() <= row.items()), None)
            if row is None:
                row = {**config, **evaluate(name, problem, args)}
                with args.output.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(f"Seed {seed}, {name}: objective {row['objective']:.1f}.", flush=True)
            results[name].append({key: value for key, value in row.items() if key not in config})
    problems = [make_problem(args.data, args.dynamic, seed) for seed in args.seeds]
    references = [gaussian_scores(problem) for problem in problems]
    print("\nMean ± standard error of the seeds. The predictions are for standardised data.")
    for key in results[args.models[0]][0]:
        print(f"{key}:")
        for name, rows in results.items():
            print(f"  {name:15s} {summarise([row[key] for row in rows])}")
        if key in references[0]:
            print(f"  {'gaussian':15s} {summarise([row[key] for row in references])}")
        if key == "gap_rmse":
            print(f"  {'interpolation':15s} {summarise([interpolation_error(problem) for problem in problems])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
