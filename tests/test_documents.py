"""The examples in the documents must run."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from dp_gp_lvm import Estimator

ROOT = Path(__file__).parents[1]


@pytest.mark.slow
def test_the_examples_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run the Python blocks of the documents one after the other, in one namespace, with fewer training steps.

    The plots need a model that uses two latent dimensions or more. Thus, the models of ``README.md`` have 100 steps.
    """
    defaults = Estimator.__init__.__kwdefaults__ or {}
    for name, value in {"iterations": 100, "restarts": 1, "test_iterations": 10}.items():
        monkeypatch.setitem(defaults, name, value)
    monkeypatch.setattr("dp_gp_lvm.estimator.REFINE_ITERATIONS", 10)
    monkeypatch.chdir(tmp_path)  # One example saves a model.
    namespace: dict[str, object] = {}
    for document, steps in (("README.md", 100), ("docs/mean-functions.md", 10), ("docs/training-methods.md", 10)):
        text = (ROOT / document).read_text(encoding="utf-8")
        for block in re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE):
            exec(re.sub(r"iterations=\d+", f"iterations={steps}", block), namespace)  # noqa: S102
    plt.close("all")
