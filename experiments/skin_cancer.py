"""Skin cancer MNIST (HAM10000): one 8 x 8 image of each condition in each row (thesis experiment).

Each row holds one image of each selected condition, side by side. MRD gets one view for each condition.
DP-GP-LVM must find the groups of pixels without the views.

Run ``uv run python -m experiments.skin_cancer --help`` for the options. Examples::

    uv run python -m experiments.skin_cancer --labels 0 1
    uv run python -m experiments.skin_cancer --conditions 3 --all

With six or seven conditions (D = 384 or 448), the legacy settings need approximately 1 GB of memory.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    scale_data,
    settings,
)
from experiments._data import skin_cancer_conditions, skin_cancer_label_sets

DEFAULTS = Defaults(iterations=5000, learning_rate=0.01, latent_dims=15, inducing_points=35, truncation_level=20)
PIXELS = 64


def builders(y: np.ndarray, run: Settings) -> dict[str, Callable[[int], Model]]:
    """Return the models of this experiment. Each builder takes the seed of the initial values."""
    views = [y[:, i : i + PIXELS] for i in range(0, y.shape[1], PIXELS)]
    return {
        "bgplvm": partial(make_model, "bgplvm", y, run),
        "mrd": partial(make_model, "mrd", views, run),
        "dp_gp_lvm": partial(make_model, "dp_gp_lvm", y, run),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experiment from the command line."""
    p = parser(__doc__.splitlines()[0], DEFAULTS, "skin_cancer")
    p.add_argument("--labels", type=int, nargs="+", default=[0, 1], help="The condition labels of one run.")
    p.add_argument("--conditions", type=int, default=2, help="The number of conditions for --all.")
    p.add_argument("--all", action="store_true", help="Run every combination of --conditions labels.")
    p.add_argument(
        "--num-samples", type=int, default=None, help="The maximum number of rows. If not set, the legacy number."
    )
    p.add_argument("--models", nargs="+", default=["bgplvm", "mrd", "dp_gp_lvm"], help="The models to train.")
    args = p.parse_args(argv)
    run = settings(args)
    store = ResultStore(run)
    label_sets = skin_cancer_label_sets(args.conditions) if args.all else [tuple(sorted(args.labels))]
    for labels in label_sets:
        images = skin_cancer_conditions(labels, args.num_samples)
        (y,) = scale_data(run, images)
        name = "_".join(str(label) for label in labels)
        print(f"Skin cancer MNIST, conditions {labels}: N={y.shape[0]}, D={y.shape[1]}.")
        available = builders(y, run)
        learn_structure(
            {label: available[label] for label in args.models},
            run,
            store,
            f"skin_cancer_mnist_{name}",
            {"labels": labels, "num_samples": args.num_samples},
            original_data=images,
            y_train=y,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
