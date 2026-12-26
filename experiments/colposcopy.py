"""Colposcopy quality assessment: the structure of 62 image attributes and 7 expert assessments (thesis experiment).

The data is the UCI "Quality Assessment of Digital Colposcopies" data set. DP-GP-LVM learns which attributes and
assessments share latent dimensions.

Run ``uv run python -m experiments.colposcopy --help`` for the options.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import numpy as np

from experiments._common import Defaults, ResultStore, learn_structure, make_model, parser, scale_data, settings
from experiments._data import colposcopy

DEFAULTS = Defaults(iterations=2500, learning_rate=0.05, latent_dims=15, inducing_points=50, truncation_level=20)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experiment from the command line."""
    p = parser(__doc__.splitlines()[0], DEFAULTS, "colposcopy")
    p.add_argument(
        "--modality", choices=["hinselmann", "green", "schiller"], default="hinselmann", help="The modality."
    )
    args = p.parse_args(argv)
    run = settings(args)
    store = ResultStore(run)
    attributes, assessments = colposcopy(args.modality)
    (y,) = scale_data(run, np.hstack([attributes, assessments]))
    print(f"Colposcopy '{args.modality}': N={y.shape[0]}, D={y.shape[1]} (62 attributes and 7 assessments).")
    name = f"colposcopy_{args.modality}"
    build = partial(make_model, "dp_gp_lvm", y, run)
    learn_structure({"dp_gp_lvm": build}, run, store, name, {"modality": args.modality}, y_train=y)
    components = store.load(f"dp_gp_lvm_{name}")["assignments"].argmax(axis=-1)
    print(f"  Most probable DP components of the 7 assessments: {components[-7:].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
