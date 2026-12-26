"""CMU walk with swapped legs: an ambiguous pose structure (supplemental Fig. 2).

The data has a normal walk of CMU subject 35 and the same walk with the legs swapped. ``--variant`` gives their order:

- ``ambiguous``: one walk after the other, as in the paper. Each upper-body pose then has two lower-body configurations,
  and DP-GP-LVM must find a latent dimension that separates them.
- ``side-by-side``: the two walks in the columns of one matrix. The legacy code compared five models on this data.

Run ``uv run python -m experiments.cmu_swapped_legs --help`` for the options.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np

from experiments._common import (
    Defaults,
    Model,
    ResultStore,
    Settings,
    learn_structure,
    make_model,
    parser,
    save_figure,
    scale_data,
    settings,
)
from experiments._data import cmu_swapped_legs

DIMS_PER_WALK = 93


@dataclass(frozen=True)
class Variant:
    """One order of the two walks, with its legacy settings."""

    data_name: str
    frame_step: int
    models: tuple[str, ...]
    defaults: Defaults


VARIANTS = {
    # The legacy cmu_walking_tests.py.
    "ambiguous": Variant("cmu_walk_legs_swapped", 3, ("dp_gp_lvm",), Defaults(2000, 0.02, 10, 40, 10)),
    # The legacy cmu_swapped_legs_tests.py.
    "side-by-side": Variant(
        "cmu_walking_normal_swapped",
        4,
        ("dp_gp_lvm", "dp_gp_lvm_mask_93", "bgplvm", "mrd", "mrd_fully_independent"),
        Defaults(5000, 0.01, 20, 30, 20),
    ),
}


def walk_ids(num_rows: int) -> np.ndarray:
    """Return the walk of each row of the ``ambiguous`` variant: 0 is the normal walk, 1 has the swapped legs."""
    return (np.arange(num_rows) >= (num_rows + 1) // 2).astype(np.int64)


def builders(y: np.ndarray, run: Settings, sequence_ids: np.ndarray | None = None) -> dict[str, Callable[[int], Model]]:
    """Return the legacy model variants of this experiment. Each builder takes the seed of the initial values."""
    num_dims = y.shape[1]
    walks = [y[:, i : i + DIMS_PER_WALK] for i in range(0, num_dims, DIMS_PER_WALK)]
    joints = [y[:, i : i + 3] for i in range(0, num_dims, 3)]
    return {
        # mask_size=3 keeps the three coordinates of each joint in one group.
        "dp_gp_lvm": partial(make_model, "dp_gp_lvm", y, run, mask_size=3, sequence_ids=sequence_ids),
        "dp_gp_lvm_mask_93": partial(
            make_model, "dp_gp_lvm", y, run, mask_size=DIMS_PER_WALK, sequence_ids=sequence_ids
        ),
        "bgplvm": partial(make_model, "bgplvm", y, run, sequence_ids=sequence_ids),
        "mrd": partial(make_model, "mrd", walks, run, sequence_ids=sequence_ids),
        "mrd_fully_independent": partial(make_model, "mrd", joints, run, sequence_ids=sequence_ids),
    }


def walk_distances(latent_mean: np.ndarray) -> np.ndarray:
    """Return the distance between the means of the two walks in each latent dimension, in standard deviations.

    The maximum is 2. A value near to 2 shows that the latent dimension separates the two walks.
    """
    walk = walk_ids(len(latent_mean))
    difference = latent_mean[walk == 0].mean(axis=0) - latent_mean[walk == 1].mean(axis=0)
    return np.abs(difference) / latent_mean.std(axis=0)


def plot_walks(latent_mean: np.ndarray, dims: np.ndarray) -> None:
    """Plot some latent dimensions against the frame number, with a line between the two walks."""
    import matplotlib.pyplot as plt

    for q in dims:
        plt.plot(latent_mean[:, q], ".-", label=f"Latent dimension {q}")
    plt.axvline(np.count_nonzero(walk_ids(len(latent_mean)) == 0) - 0.5, color="0.5", linestyle="--")
    plt.xlabel("Frame: the normal walk, then the walk with swapped legs")
    plt.ylabel("Latent mean")
    plt.legend()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experiment from the command line."""
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--variant", choices=sorted(VARIANTS), default="ambiguous")
    variant = VARIANTS[first.parse_known_args(argv)[0].variant]
    p = parser(__doc__.splitlines()[0], variant.defaults, "cmu_swapped_legs")
    p.add_argument("--variant", choices=sorted(VARIANTS), default="ambiguous", help="The order of the two walks.")
    p.add_argument("--frame-step", type=int, default=variant.frame_step, help="Use every n-th frame.")
    p.add_argument("--models", nargs="+", default=list(variant.models), help="The model variants to train.")
    args = p.parse_args(argv)
    run = settings(args)
    store = ResultStore(run)
    original = cmu_swapped_legs()
    if args.variant == "ambiguous":
        original = np.concatenate(np.split(original, 2, axis=1))
    (y,) = scale_data(run, original[:: args.frame_step])
    print(f"CMU subject 35, normal and swapped walks: N={y.shape[0]}, D={y.shape[1]}.")
    available = builders(y, run, walk_ids(len(y)) if args.variant == "ambiguous" else None)
    learn_structure(
        {label: available[label] for label in args.models},
        run,
        store,
        variant.data_name,
        {"frame_step": args.frame_step},
        original_data=original,
        y_train=y,
    )
    if args.variant == "ambiguous":
        print("\nThe distance between the two walks in each used latent dimension, in standard deviations (maximum 2).")
        print("The most relevant dimension is first:")
        for label in args.models:
            result = f"{label}_{variant.data_name}"
            arrays = store.load(result)
            dims, distances = arrays["used_latent_dims"], walk_distances(arrays["x_mean"])
            print(f"  {label}, {len(dims)} dimensions: {', '.join(f'X{q} {distances[q]:.2f}' for q in dims)}")
            save_figure(store.directory / f"{result}_latent.pdf", partial(plot_walks, arrays["x_mean"], dims[:3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
