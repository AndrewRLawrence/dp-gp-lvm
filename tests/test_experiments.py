"""Smoke tests: every experiment runs end to end with tiny settings."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal
from sklearn.cluster import AgglomerativeClustering
from sklearn.covariance import ledoit_wolf
from sklearn.metrics import adjusted_rand_score, silhouette_score

from dp_gp_lvm import (
    DPGPLVM,
    MRD,
    SVIDPGPLVM,
    SVIMRD,
    ARDRBFKernel,
    BayesianGPLVM,
    ConstantMean,
    Estimator,
    GPPrior,
    LinearMean,
    SVIBayesianGPLVM,
)
from experiments import (
    cmu_dynamics,
    cmu_swapped_legs,
    colposcopy,
    frey_faces,
    hidden_groups,
    oivae_cmu,
    skin_cancer,
    synthetic,
)
from experiments._common import (
    Defaults,
    Model,
    block_permute,
    make_model,
    min_max_scale,
    parser,
    scale_data,
    settings,
    split_missing,
    standardise,
    summarise,
)
from experiments._data import cmu_walks, skin_cancer_conditions

pytestmark = pytest.mark.experiments

TINY = ["--iterations", "2", "--predict-iterations", "2", "--latent-dims", "2", "--inducing-points", "3"]
TINY += ["--truncation-level", "2", "--log-every", "1"]

# Each case gives the main function, the arguments, the number of result files, and the legacy first model seed.
CASES: dict[str, tuple[Callable[[Sequence[str] | None], int], list[str], int, int]] = {
    "synthetic": (synthetic.main, ["--variant", "two-func", "--num-samples", "20"], 2, 1),
    "synthetic-missing": (
        synthetic.main,
        [
            *("--variant", "single", "--missing", "--num-samples", "20", "--seeds", "10"),
            *("--percent-samples", "0.8", "--percent-dims", "0.8"),
        ],
        2,
        10,  # The legacy missing-data runs use the split seed for the initial model values.
    ),
    "synthetic-four-func": (synthetic.main, ["--variant", "four-func", "--num-samples", "20"], 2, 1),
    "cmu-swapped-legs": (cmu_swapped_legs.main, ["--frame-step", "20"], 1, 1),
    "cmu-swapped-legs-side-by-side": (
        cmu_swapped_legs.main,
        ["--variant", "side-by-side", "--frame-step", "20"],
        5,
        1,
    ),
    "oivae-comparison": (oivae_cmu.main, ["--mode", "comparison", "--num-frames", "20"], 1, 1),
    "oivae-test": (oivae_cmu.main, ["--mode", "test-loglikelihood", "--sequences", "1", "--frame-step", "20"], 1, 1),
    "frey-prediction": (frey_faces.main, ["--variant", "prediction", "--seeds", "0", "--num-train", "15"], 2, 10),
    "frey-split": (frey_faces.main, ["--variant", "split", "--seeds", "0", "--num-train", "15"], 2, 10),
    "frey-bgplvm": (frey_faces.main, ["--variant", "bgplvm", "--num-train", "15", "--num-test", "3"], 1, 10),
    "colposcopy": (colposcopy.main, [], 1, 1),
    "skin-cancer": (skin_cancer.main, ["--labels", "0", "1", "--num-samples", "20"], 3, 1),
}


def check_restarts(path: Path, seeds: list[int]) -> None:
    """Check that a result keeps the restart with the lowest final objective, and records every restart."""
    with np.load(path) as saved:
        objectives = saved["restart_objectives"]
        best_seed = int(saved["best_seed"])
        assert saved["restart_seeds"].tolist() == seeds
        np.testing.assert_allclose(saved["final_cost"], objectives.min(), rtol=1e-12)
    assert objectives.shape == (len(seeds),)
    assert best_seed == seeds[int(objectives.argmin())]
    config = json.loads(path.with_suffix(".json").read_text())
    assert config["restarts"] == len(seeds)
    assert config["restart_seeds"] == seeds
    assert config["best_seed"] == best_seed
    np.testing.assert_allclose(config["restart_objectives"], objectives, rtol=1e-12)


@pytest.mark.parametrize(("case", "restarts"), [("synthetic-missing", 1), *((case, 2) for case in sorted(CASES))])
def test_experiment_runs(case: str, restarts: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main, arguments, num_results, legacy_seed = CASES[case]
    command = [*TINY, *arguments, "--restarts", str(restarts), "--output", str(tmp_path)]
    assert main(command) == 0
    results = sorted(tmp_path.glob("*.npz"))
    assert len(results) == num_results
    assert len(list(tmp_path.glob("*.json"))) == num_results
    for path in results:
        check_restarts(path, list(range(legacy_seed, legacy_seed + restarts)))
    assert ("keeps seed" in capsys.readouterr().out) == (restarts > 1)
    # A second run finds the results and skips the training. It makes the figures again.
    figures = {path.name for path in tmp_path.glob("*.pdf")}
    for name in figures:
        (tmp_path / name).unlink()
    assert main(command) == 0
    output = capsys.readouterr().out
    assert "Skip" in output
    assert "keeps seed" not in output
    assert {path.name for path in tmp_path.glob("*.pdf")} == figures


SVI = ["--inference", "svi", "--samples", "4"]
SYNTHETIC = ["--variant", "two-func", "--num-samples", "20"]
MISSING = ["--variant", "single", "--missing", "--num-samples", "20", "--seeds", "10"]
MISSING += ["--percent-samples", "0.8", "--percent-dims", "0.8"]
FREY = ["--seeds", "0", "--num-train", "15"]

# Each case gives the main function, the arguments, the directory of the results, and the number of result files.
OPTION_CASES: dict[str, tuple[Callable[[Sequence[str] | None], int], list[str], str, int]] = {
    "synthetic-svi-matern": (synthetic.main, [*SYNTHETIC, *SVI, "--kernel", "matern52"], "svi-matern52", 2),
    "synthetic-svi-counts": (
        synthetic.main,
        [*SYNTHETIC, *SVI, "--sampling", "fresh", "--observation", "poisson", "--likelihood", "poisson"],
        "svi-poisson-fresh",
        2,
    ),
    "synthetic-svi-binary-missing": (
        synthetic.main,
        [*MISSING, *SVI, "--observation", "bernoulli", "--likelihood", "bernoulli"],
        "svi-bernoulli",
        2,
    ),
    "cmu-swapped-legs-time": (
        cmu_swapped_legs.main,
        [
            *("--variant", "side-by-side", "--frame-step", "20", "--latent-prior", "time"),
            *("--models", "dp_gp_lvm", "bgplvm", "mrd"),
        ],
        "time",
        3,
    ),
    "cmu-swapped-legs-svi-time": (
        cmu_swapped_legs.main,
        ["--variant", "side-by-side", "--frame-step", "20", *SVI, "--latent-prior", "time", "--time-kernel", "rbf"],
        "svi-time-rbf",
        5,
    ),
    "frey-split-svi-beta": (
        frey_faces.main,
        ["--variant", "split", *FREY, *SVI, "--likelihood", "beta"],
        "svi-beta",
        2,
    ),
    "frey-prediction-svi-student-t": (
        frey_faces.main,
        ["--variant", "prediction", *FREY, *SVI, "--likelihood", "student-t"],
        "svi-student-t",
        2,
    ),
    "skin-cancer-svi-mini-batch": (
        skin_cancer.main,
        ["--labels", "0", "1", "--num-samples", "20", *SVI, "--kernel", "rbf+linear", "--batch-size", "10"],
        "svi-rbf+linear",
        3,
    ),
    "colposcopy-svi-laplace": (colposcopy.main, [*SVI, "--likelihood", "laplace"], "svi-laplace", 1),
    "oivae-test-svi": (
        oivae_cmu.main,
        ["--mode", "test-loglikelihood", "--sequences", "1", "--frame-step", "20", *SVI],
        "svi",
        1,
    ),
    "cmu-dynamics": (cmu_dynamics.main, ["--frame-step", "16", "--gap", "2", "--horizon", "2"], "time", 2),
    "cmu-dynamics-periodic-warm-up": (
        cmu_dynamics.main,
        [
            *("--frame-step", "16", "--gap", "2", "--horizon", "2", "--models", "dp_gp_lvm"),
            *("--time-kernel", "rbf+periodic", "--warm-up", "1"),
        ],
        "time-rbf+periodic-warm1",
        1,
    ),
    "cmu-dynamics-linear-means": (
        cmu_dynamics.main,
        [
            *("--frame-step", "16", "--gap", "2", "--horizon", "2"),
            *("--time-kernel", "rbf", "--time-mean", "linear", "--mean-function", "linear"),
        ],
        "mean-linear-time-rbf-timemean-linear",
        2,
    ),
    "cmu-dynamics-svi": (
        cmu_dynamics.main,
        ["--frame-step", "16", "--gap", "2", "--horizon", "2", *SVI, "--models", "dp_gp_lvm"],
        "svi-time",
        1,
    ),
}


@pytest.mark.parametrize("case", sorted(OPTION_CASES))
def test_experiment_options(case: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Each experiment runs with the SVI models, other kernels and likelihoods, and the time prior."""
    main, arguments, directory, num_results = OPTION_CASES[case]
    command = [*TINY, *arguments, "--output", str(tmp_path)]
    assert main(command) == 0
    # The results of settings that are not the defaults go to their own directory.
    assert not list(tmp_path.glob("*.npz"))
    results = sorted((tmp_path / directory).glob("*.npz"))
    assert len(results) == num_results
    for path in results:
        config = json.loads(path.with_suffix(".json").read_text())
        assert config["inference"] == ("svi" if "svi" in directory else "collapsed")
        with np.load(path) as saved:
            assert np.isfinite(saved["final_cost"])
            assert saved["ard_weights"].shape[-1] == 2
            if "missing" in case or case.startswith("frey"):
                assert np.isfinite(saved["gt_log_likelihood"])
                assert ("gt_log_predictive_density" in saved) == ("svi" in directory)
    capsys.readouterr()
    assert main(command) == 0
    assert "Skip" in capsys.readouterr().out


def test_cmu_swapped_legs_gives_each_upper_body_pose_two_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The data of supplemental Fig. 2: only 8 joints of the legs are different in the two rows of a pose."""
    assert cmu_swapped_legs.main([*TINY, "--frame-step", "2", "--output", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "N=358, D=93" in output
    (path,) = tmp_path.glob("*.npz")
    with np.load(path) as saved:
        normal, swapped = np.split(saved["y_train"], 2)
        used = saved["used_latent_dims"].tolist()
        distances = cmu_swapped_legs.walk_distances(saved["x_mean"])
    assert sorted(used) == [0, 1]
    assert f"dp_gp_lvm, 2 dimensions: {', '.join(f'X{q} {distances[q]:.2f}' for q in used)}\n" in output
    assert (normal != swapped).any(axis=0).sum() == 24
    latent_mean = np.array([[1.0, 0.0], [1.0, 1.0], [-1.0, 0.0], [-1.0, 1.0]])
    np.testing.assert_allclose(cmu_swapped_legs.walk_distances(latent_mean), [2.0, 0.0])


def test_cmu_swapped_legs_gives_the_time_prior_two_sequences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second walk does not continue the first walk, so they are independent in the time prior."""
    models: list[Model] = []

    def record(*args: Any, **kwargs: Any) -> Model:
        models.append(make_model(*args, **kwargs))
        return models[-1]

    monkeypatch.setattr(cmu_swapped_legs, "make_model", record)
    arguments = ["--frame-step", "20", "--latent-prior", "time", "--output", str(tmp_path)]
    assert cmu_swapped_legs.main([*TINY, *arguments]) == 0
    (model,) = models
    assert isinstance(model.latent_prior, GPPrior)
    assert model.latent_prior.sequence_ids is not None
    assert model.latent_prior.sequence_ids.tolist() == [0] * 18 + [1] * 18


def test_cmu_dynamics_scores_the_removed_frames(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["--frame-step", "16", "--gap", "2", "--horizon", "3", "--models", "bgplvm", "--output", str(tmp_path)]
    assert cmu_dynamics.main([*TINY, *arguments]) == 0
    output = capsys.readouterr().out
    for label in ("training mean", "linear interpolation", "straight line", "bgplvm"):
        assert label in output
    (path,) = (tmp_path / "time").glob("*.npz")
    with np.load(path) as saved:
        assert saved["gap_mean"].shape == saved["gap_truth"].shape == (2, saved["y_train"].shape[1])
        assert saved["future_variance"].shape[0] == 3
        assert np.all(saved["future_variance"] > 0.0)
        assert saved["gap_times"].tolist() == [112.0, 128.0]
        trending = saved["trending"]
        assert 0 < trending.sum() < trending.size
        error = saved["future_mean"][:, trending] - saved["future_truth"][:, trending]
        assert float(saved["future_trend_rmse"]) == pytest.approx(np.sqrt(np.mean(error**2)))
    assert (tmp_path / "time" / f"{path.stem}_latent.pdf").exists()


def test_cmu_dynamics_helpers() -> None:
    train_frames, middle, future = cmu_dynamics.split_frames(20, gap=3, horizon=4)
    assert middle.tolist() == [6, 7, 8]
    assert future.tolist() == [16, 17, 18, 19]
    assert sorted([*train_frames, *middle, *future]) == list(range(20))
    with pytest.raises(ValueError, match="gap"):
        cmu_dynamics.split_frames(10, gap=4, horizon=4)
    truth = np.array([[0.0, 2.0]])
    assert cmu_dynamics.scores(truth, np.zeros_like(truth)) == {"rmse": pytest.approx(np.sqrt(2.0))}
    with_variance = cmu_dynamics.scores(truth, truth, np.ones_like(truth))
    assert with_variance["log_density"] == pytest.approx(-0.5 * np.log(2.0 * np.pi))
    times = np.array([0.0, 2.0])
    values = np.array([[0.0, 1.0], [2.0, 3.0]])
    np.testing.assert_allclose(cmu_dynamics.interpolate(np.array([1.0, 5.0]), times, values), [[1.0, 2.0], [2.0, 3.0]])


def test_cmu_dynamics_finds_the_columns_with_a_trend() -> None:
    times = np.linspace(0.0, 10.0, 40)
    y = np.stack([3.0 - 2.0 * times, np.sin(4.0 * times)], axis=1)
    trending = cmu_dynamics.trending_columns(times, y)
    assert trending.tolist() == [True, False]
    later = np.array([12.0, 15.0])
    np.testing.assert_allclose(cmu_dynamics.straight_line(later, times, y)[:, 0], 3.0 - 2.0 * later)
    values = cmu_dynamics.all_scores(np.array([[3.0, 4.0]]), np.zeros((1, 2)), trending)
    assert values == {"rmse": pytest.approx(np.sqrt(12.5)), "trend_rmse": pytest.approx(3.0)}
    assert "trend_rmse" not in cmu_dynamics.all_scores(y, y, np.array([False, False]))


def run_settings(*arguments: str):
    """Return the run settings for some command-line arguments."""
    defaults = Defaults(iterations=2, learning_rate=0.05, latent_dims=2, inducing_points=3, truncation_level=2)
    return settings(parser("Test.", defaults, "test").parse_args(list(arguments)))


def test_settings_tag_and_optimiser() -> None:
    default = run_settings()
    assert default.tag == ""
    assert default.optimiser is None
    assert default.predict_optimiser == "adam-lbfgs"
    assert not default.raw_data
    run = run_settings(*SVI, "--kernel", "matern32", "--likelihood", "poisson", "--latent-prior", "time")
    assert run.tag == "svi-matern32-poisson-time"
    assert run.raw_data
    assert run_settings(*SVI, "--sampling", "fixed").tag == "svi"
    assert run_settings(*SVI, "--sampling", "fresh", "--optimiser", "adam").tag == "svi-fresh"
    assert run_settings("--optimiser", "adam").predict_optimiser == "adam"
    # Each time kernel has its own directory, so a run does not read the results of a different kernel.
    assert run_settings("--latent-prior", "time", "--time-kernel", "rbf").tag == "time-rbf"
    assert run_settings("--warm-up", "100").tag == "warm100"
    # Each mean function has its own directory too. The mean of the time prior has no effect without that prior.
    assert run_settings("--mean-function", "linear").tag == "mean-linear"
    assert run_settings("--latent-prior", "time", "--time-mean", "constant").tag == "time-timemean-constant"
    assert run_settings("--time-mean", "linear").tag == ""
    # A training of q(U) that is not the default has its own directory. It is an SVI setting. `fit` selects the default.
    assert run_settings(*SVI).inducing is None
    assert run_settings(*SVI, "--inducing", "optimal").tag == "svi-optimal-q-u"
    assert run_settings(*SVI, "--inducing", "gradient").tag == "svi-gradient-q-u"
    assert run_settings(*SVI, "--inducing", "after-adam").tag == "svi"
    assert run_settings("--inducing", "gradient").tag == ""
    # The sampling is an SVI setting. It does not change the directory of a collapsed run.
    assert run_settings("--sampling", "fresh").tag == ""


def test_make_model_gives_the_model_of_each_kind(rng: np.random.Generator) -> None:
    y = rng.standard_normal((8, 6))
    views = [y[:, :3], y[:, 3:]]
    collapsed, svi = run_settings("--latent-prior", "time"), run_settings(*SVI, "--kernel", "matern12")
    assert isinstance(make_model("bgplvm", y, collapsed, 0), BayesianGPLVM)
    assert isinstance(make_model("mrd", views, collapsed, 0), MRD)
    model = make_model("dp_gp_lvm", y, collapsed, 0, mask_size=2, times=np.linspace(0.0, 1.0, 8))
    assert isinstance(model, DPGPLVM)
    assert isinstance(model.latent_prior, GPPrior)
    assert model.dp.mask_size == 2
    np.testing.assert_allclose(model.latent_prior.inputs[:, 0].numpy(), np.linspace(0.0, 1.0, 8))
    assert isinstance(make_model("bgplvm", y, svi, 0), SVIBayesianGPLVM)
    assert isinstance(make_model("mrd", views, svi, 0), SVIMRD)
    svi_model = make_model("dp_gp_lvm", y, svi, 0, mask_size=3)
    assert isinstance(svi_model, SVIDPGPLVM)
    assert svi_model.num_samples == 4
    assert svi_model.dp.mask_size == 3
    with pytest.raises(ValueError, match="Use --inference svi"):
        make_model("bgplvm", y, run_settings("--kernel", "matern52"), 0)
    with pytest.raises(ValueError, match="Use --inference svi"):
        make_model("dp_gp_lvm", y, run_settings("--likelihood", "poisson"), 0)


@pytest.mark.parametrize("arguments", [(), SVI], ids=["collapsed", "svi"])
def test_make_model_gives_the_mean_functions(arguments: Sequence[str], rng: np.random.Generator) -> None:
    y = rng.standard_normal((8, 6))
    run = run_settings(*arguments, "--mean-function", "linear", "--latent-prior", "time", "--time-mean", "constant")
    for kind in ("bgplvm", "mrd", "dp_gp_lvm"):
        model = make_model(kind, [y[:, :3], y[:, 3:]] if kind == "mrd" else y, run, 0)
        assert model.mean_function_family is LinearMean
        assert isinstance(model.latent_prior, GPPrior)
        assert model.latent_prior.mean_function_family is ConstantMean


def test_scale_data_keeps_raw_data(rng: np.random.Generator) -> None:
    counts = rng.poisson(3.0, size=(6, 2)).astype(np.float64)
    (raw,) = scale_data(run_settings(*SVI, "--likelihood", "poisson"), counts)
    np.testing.assert_array_equal(raw, counts)
    (scaled,) = scale_data(run_settings(), counts)
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize("name", sorted(synthetic.VARIANTS))
def test_synthetic_data_does_not_depend_on_rounding(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rounding error of the kernel does not change the data. With an SVD, it changed the noise of the samples."""
    variant = synthetic.VARIANTS[name]
    expected, _ = synthetic.make_data(variant)
    exact = ARDRBFKernel.covariance_matrix
    noise = torch.randn(100, 100, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    def rounded(self: ARDRBFKernel, input_0: torch.Tensor) -> torch.Tensor:
        return exact(self, input_0) * (1.0 + 1e-16 * (noise + noise.T))

    monkeypatch.setattr(ARDRBFKernel, "covariance_matrix", rounded)
    actual, _ = synthetic.make_data(variant)
    assert not np.array_equal(actual, expected)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-10)


def test_synthetic_data_has_the_covariance_of_the_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synthetic, "standardise", lambda *views: views)
    num_samples, dims_per_function = 6, 40_000
    variant = replace(synthetic.VARIANTS["two-func"], num_dims=2 * dims_per_function)
    y, truth = synthetic.make_data(variant, num_samples)
    x = np.random.RandomState(variant.data_seed).standard_normal((num_samples, synthetic.NUM_INPUT_DIMS))
    for index, (ard, beta) in enumerate(variant.functions):
        samples = y[:, truth == index]
        distance = (np.asarray(ard) * (x[:, None] - x[None]) ** 2).sum(axis=-1)
        expected = np.exp(-0.5 * distance) + np.eye(num_samples) / beta
        np.testing.assert_allclose(samples @ samples.T / dims_per_function, expected, atol=0.03)


def test_synthetic_observation_types() -> None:
    variant = synthetic.VARIANTS["two-func"]
    real, truth = synthetic.make_data(variant, 20)
    counts, _ = synthetic.make_data(variant, 20, "poisson")
    binary, _ = synthetic.make_data(variant, 20, "bernoulli")
    assert real.shape == counts.shape == binary.shape == (20, 30)
    assert truth.tolist() == [0] * 15 + [1] * 15
    assert np.all(counts >= 0.0)
    np.testing.assert_array_equal(counts, np.round(counts))
    assert set(np.unique(binary)) == {0.0, 1.0}
    # A large value of the latent function gives a large count and a one.
    assert np.corrcoef(real.ravel(), np.log1p(counts).ravel())[0, 1] > 0.8
    assert binary[real > 1.0].mean() > 0.9


@pytest.mark.parametrize(
    ("main", "arguments", "message"),
    [
        (synthetic.main, ["--observation", "poisson"], "--inference svi --likelihood poisson"),
        (synthetic.main, ["--observation", "bernoulli", "--inference", "svi"], "--likelihood bernoulli"),
        (cmu_dynamics.main, ["--latent-prior", "standard"], "--latent-prior time"),
    ],
)
def test_options_that_do_not_fit_raise(
    main: Callable[[Sequence[str] | None], int], arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(arguments)
    assert message in capsys.readouterr().err


def test_model_seed_sets_the_first_restart_seed(tmp_path: Path) -> None:
    assert colposcopy.main([*TINY, "--restarts", "3", "--model-seed", "5", "--output", str(tmp_path)]) == 0
    (path,) = tmp_path.glob("*.npz")
    check_restarts(path, [5, 6, 7])


def test_a_saved_result_with_other_options_stops_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A run does not show the result of other options as its own result."""
    command = [*TINY, "--output", str(tmp_path)]
    assert colposcopy.main(command) == 0
    with pytest.raises(SystemExit, match=r"other options: iterations = 2, not 3\. Use --force"):
        colposcopy.main([*command, "--iterations", "3"])
    assert colposcopy.main([*command, "--iterations", "3", "--force"]) == 0
    data = ["--variant", "two-func", "--output", str(tmp_path / "synthetic")]
    assert synthetic.main([*TINY, *data, "--num-samples", "20"]) == 0
    with pytest.raises(SystemExit, match="other options: num_samples = 20, not 25"):
        synthetic.main([*TINY, *data, "--num-samples", "25"])
    capsys.readouterr()
    # The options of the output do not change the result.
    assert colposcopy.main([*command, "--iterations", "3", "--log-every", "7"]) == 0
    assert "Skip" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("data", "dynamic", "models"),
    [
        ("synthetic", False, hidden_groups.MODELS),
        ("walkers", True, ("mrd_true", "dp_gp_lvm")),
        ("people", True, hidden_groups.MODELS),
    ],
)
def test_hidden_groups(
    data: str,
    dynamic: bool,
    models: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "results.jsonl"
    steps = ["--iterations", "2", "--refine-iterations", "2", "--predict-iterations", "2", "--restarts", "1"]
    command = ["--data", data, *["--dynamic"] * dynamic, *steps, "--seeds", "0", "--output", str(path)]
    command += ["--models", *models]
    assert hidden_groups.main(command) == 0
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["model"] for row in rows] == list(models)
    scores = np.array([[value for value in row.values() if isinstance(value, float)] for row in rows])
    assert scores.shape == (len(models), 8 if dynamic else 4)
    assert np.isfinite(scores).all()
    if data != "synthetic":
        assert all(row["best_combination_rmse"] < row["combination_rmse"] for row in rows)
    output = capsys.readouterr().out
    assert output.count("  gaussian ") == (4 if dynamic else 2)
    assert output.count("  interpolation ") == dynamic
    # A second run uses the saved results. With other options, or after a change of the scores, it does not.
    monkeypatch.setattr(hidden_groups, "evaluate", lambda *_: rows[0])
    assert hidden_groups.main(command) == 0
    assert len(path.read_text().splitlines()) == len(models)
    assert hidden_groups.main([*command, "--restarts", "2"]) == 0
    assert len(path.read_text().splitlines()) == 2 * len(models)
    monkeypatch.setattr(hidden_groups, "VERSION", hidden_groups.VERSION + 1)
    assert hidden_groups.main(command) == 0
    assert len(path.read_text().splitlines()) == 3 * len(models)


def test_walks_of_different_people(monkeypatch: pytest.MonkeyPatch) -> None:
    walks = cmu_walks()
    assert len(walks) == 24
    assert {walk.shape[1] for own in walks.values() for walk in own} == {36}
    assert all(50 < len(walk) <= 100 and np.abs(walk).max() < 1.0 for own in walks.values() for walk in own)

    # In these walks, each value gives the person, the column, and the row.
    code = 100.0 * np.arange(36) + np.arange(60.0)[:, None]
    code[:42, 30:] = code[0, 30:]  # The last six columns move only in the part for the test rows.
    monkeypatch.setattr(hidden_groups, "cmu_walks", lambda: {str(k): [1e4 * k + code] * 2 for k in range(24)})
    people = []
    for seed in range(8):
        problem = hidden_groups.make_problem("people", True, seed)
        person, column, row = problem.y // 1e4, problem.y // 100 % 100, problem.y % 100
        for group in range(3):
            assert len(np.unique(person[:, problem.truth == group])) == 1
            assert len(np.unique(column[:, problem.truth == group])) == 12
            people.append(person[0, problem.truth == group][0])
        assert (column == column[0]).all()
        assert column.max() < 30
        assert (np.diff(row, axis=0)[problem.times[1:] > 0] == 1).all()  # Each sequence has consecutive rows.
        assert row[: hidden_groups.NUM_TRAIN].max() < 42 <= row[hidden_groups.NUM_TRAIN :].min()
    assert sorted(people) == list(range(24))


def test_the_scores_use_the_columns_in_the_order_of_the_views(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clusters come from the training rows only. In these data, the mean of a column gives its true group."""
    problem = hidden_groups.make_problem("people", False, 0)
    problem = replace(problem, y=problem.y - problem.y.mean(axis=0) + problem.truth)

    def column_clusters(y: np.ndarray) -> np.ndarray:
        np.testing.assert_array_equal(y, problem.y[: hidden_groups.NUM_TRAIN])
        return problem.random

    def combination_scores(estimator: Estimator, y: np.ndarray, truth: np.ndarray) -> dict[str, float]:
        np.testing.assert_array_equal(estimator.mean_.round(), truth)
        np.testing.assert_array_equal(y.mean(axis=0).round(), truth)
        return {"combination_rmse": 0.5}

    monkeypatch.setattr(hidden_groups, "column_clusters", column_clusters)
    monkeypatch.setattr(hidden_groups, "combination_scores", combination_scores)
    monkeypatch.setattr(hidden_groups, "dimension_groups", lambda _: problem.truth[np.argsort(problem.random)])
    options = {"iterations": 1, "restarts": 1, "refine_iterations": 1, "predict_iterations": 1}
    args = argparse.Namespace(data="people", dynamic=False, **options)
    scores = hidden_groups.evaluate("mrd_clusters", problem, args)
    assert scores["rand_index"] == 1.0
    assert scores["combination_rmse"] == 0.5


def test_column_clusters_have_the_best_silhouette(rng: np.random.Generator) -> None:
    sources = rng.standard_normal((50, 3))
    truth = rng.permutation(np.repeat(np.arange(3), [2, 4, 6]))
    y = sources[:, truth] * rng.choice([-1.0, 1.0], 12) + 0.5 * rng.standard_normal((50, 12))
    groups = hidden_groups.column_clusters(y)
    assert adjusted_rand_score(truth, groups) == 1.0
    distances = 1.0 - np.abs(np.corrcoef(y.T))
    trees = [AgglomerativeClustering(k, metric="precomputed", linkage="average") for k in range(2, 9)]
    scores = [silhouette_score(distances, tree.fit_predict(distances), metric="precomputed") for tree in trees]
    assert silhouette_score(distances, groups, metric="precomputed") == pytest.approx(max(scores))


class Decoder(torch.nn.Module):
    """A model without noise and its estimator: the columns are linear functions of the latent dimensions."""

    def __init__(self, weights: np.ndarray, embedding: np.ndarray) -> None:
        super().__init__()
        self.weights, self.embedding_ = torch.nn.Parameter(torch.as_tensor(weights)), embedding
        columns = np.arange(weights.shape[1])
        self.mean_, self.scale_, self.test_iterations = columns + 1.0, 10.0 ** (columns % 3 - 1), 100

    @property
    def model_(self) -> Decoder:
        return self

    def predict_observations(self, points: torch.Tensor, variances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert not variances.any()  # The latent points are exact.
        return points @ self.weights, variances

    def inverse_transform(self, points: np.ndarray) -> np.ndarray:
        return self.mean_ + self.scale_ * (points @ self.weights.detach().numpy())


def test_new_combinations_need_a_latent_dimension_for_each_group(rng: np.random.Generator) -> None:
    truth = np.array([0, 1, 0, 1])
    embedding = rng.standard_normal((30, 2))
    separate = Decoder(np.array([[0.0, 2.0, 0.0, 1.0], [1.0, 0.0, -1.0, 0.0]]), embedding)
    y = separate.inverse_transform(embedding)
    scores = hidden_groups.combination_scores(cast("Any", separate), y, truth)
    assert scores == {"combination_rmse": pytest.approx(0.0), "best_combination_rmse": pytest.approx(0.0)}
    # The same data from a turned latent space: the predictions of the training data are perfect, but no latent
    # dimension belongs to one group only. The model can make the new combinations from other latent points.
    turn = np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2.0)
    turned = Decoder(turn.T @ separate.weights.detach().numpy(), embedding @ turn)
    np.testing.assert_allclose(turned.inverse_transform(turned.embedding_), y)
    scores = hidden_groups.combination_scores(cast("Any", turned), y, truth)
    assert scores["combination_rmse"] > 0.5
    assert scores["best_combination_rmse"] == pytest.approx(0.0, abs=1e-6)


def test_groups_with_the_same_latent_dimension_have_errors_in_the_new_combinations(rng: np.random.Generator) -> None:
    """The first latent dimension has an effect on the groups 0 and 1. The sums of the squared weights are 3 and 2.25.

    The dimension belongs to group 1, because its mean effect on a column is larger there. Thus, the three columns of
    group 0 are wrong in the new combinations of the groups 0 and 1. The best point is between the two latent points,
    and the squared errors then have the sum ``3 * 2.25 / (3 + 2.25)`` for a distance of 1. Group 2 has no error.
    """
    truth = np.array([0, 1, 0, 2, 0])
    decoder = Decoder(np.array([[1.0, 1.5, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 0.0]]), rng.standard_normal((30, 2)))
    y = decoder.inverse_transform(decoder.embedding_)
    scores = hidden_groups.combination_scores(cast("Any", decoder), y, truth)
    first, second = np.random.default_rng(0).integers(30, size=(2, hidden_groups.NUM_COMBINATIONS))
    distance = np.mean((decoder.embedding_[first, 0] - decoder.embedding_[second, 0]) ** 2)
    assert scores["combination_rmse"] == pytest.approx(np.sqrt(distance * 2 * 3.0 / 15))
    assert scores["best_combination_rmse"] == pytest.approx(np.sqrt(distance * 2 * 3.0 * 2.25 / 5.25 / 15))


def test_shrunk_covariance_is_that_of_scikit_learn(rng: np.random.Generator) -> None:
    for shape in ((30, 5), (10, 20)):
        rows = rng.standard_normal(shape) @ rng.standard_normal((shape[1], shape[1]))
        expected, _ = ledoit_wolf(rows, assume_centered=True)
        np.testing.assert_allclose(hidden_groups.shrunk_covariance(rows), expected, atol=1e-10)


def test_gaussian_reference_finds_the_dependence(rng: np.random.Generator) -> None:
    """If two columns are equal, the reference predicts one from the other. If a column is smooth, it fills its gap."""
    problem = hidden_groups.make_problem("synthetic", True, 0)
    truth = np.array([0, 0, 1])
    y = np.zeros((160, 3))
    sequence = np.arange(160) // 10
    phase = 0.5 * np.arange(160) + rng.uniform(0.0, 2.0 * np.pi, 16)[sequence]
    y[:, 0] = y[:, 1] = rng.standard_normal(160)
    y[:, 2] = np.sin(phase)
    hidden = {name: np.zeros((40, 3), dtype=bool) for name in ("half", "gap")}
    hidden["half"][:, 1] = True
    hidden["gap"][problem.times[120:] == 5, 2] = True
    scores = hidden_groups.gaussian_scores(replace(problem, y=y, truth=truth, hidden=hidden))
    assert scores["half_rmse"] < 0.05
    assert scores["gap_rmse"] < 0.2


def test_gaussian_reference_has_the_density_of_the_conditional_distribution(rng: np.random.Generator) -> None:
    """The rows are independent. The mean of the test rows is different, and only the training rows give the model."""
    problem = hidden_groups.make_problem("synthetic", False, 0)
    y = rng.standard_normal((160, 4)) @ rng.standard_normal((4, 4))
    y[120:] += 0.3
    hidden = np.tile([False, True, False, False], (40, 1))
    scores = hidden_groups.gaussian_scores(replace(problem, y=y, truth=np.zeros(4, int), hidden={"half": hidden}))
    y = (y - y[:120].mean(axis=0)) / y[:120].std(axis=0)
    covariance, _ = ledoit_wolf(y[:120], assume_centered=True)
    others = [0, 2, 3]
    joint = multivariate_normal(np.zeros(4), covariance).logpdf(y[120:])
    marginal = multivariate_normal(np.zeros(3), covariance[np.ix_(others, others)]).logpdf(y[120:, others])
    assert scores["half_log_density"] == pytest.approx(np.mean(joint - marginal))


def test_adjusted_rand_index_is_that_of_scikit_learn(rng: np.random.Generator) -> None:
    for size in (1, 2, 4):
        groups, truth = rng.integers(size, size=30), rng.integers(3, size=30)
        expected = adjusted_rand_score(truth, groups)
        np.testing.assert_allclose(hidden_groups.adjusted_rand_index(groups, truth), expected, atol=1e-12)


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_restarts_must_be_a_positive_integer(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        colposcopy.main(["--restarts", value])
    assert "--restarts" in capsys.readouterr().err


def test_standardise_matches_the_legacy_scaler(rng: np.random.Generator) -> None:
    train = rng.standard_normal((10, 3))
    train[:, 1] = 5.0  # A column with zero variance keeps a scale of one.
    test = rng.standard_normal((4, 3))
    scaled_train, scaled_test = standardise(train, test)
    np.testing.assert_allclose(scaled_train[:, [0, 2]].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled_train[:, [0, 2]].std(axis=0), 1.0)
    np.testing.assert_allclose(scaled_train[:, 1], 0.0)
    np.testing.assert_allclose(scaled_test[:, 0], (test[:, 0] - train[:, 0].mean()) / train[:, 0].std())
    (scaled,) = min_max_scale(train)
    np.testing.assert_allclose(scaled[:, [0, 2]].min(axis=0), 0.0)
    np.testing.assert_allclose(scaled[:, [0, 2]].max(axis=0), 1.0)


def test_block_permute_keeps_blocks_together(rng: np.random.Generator) -> None:
    data = np.tile(np.arange(6.0), (4, 1)) + 10.0 * np.arange(4.0)[:, None]
    permuted = block_permute(data, seed=3, mask_size=2)
    assert sorted(permuted[:, 0] // 10) == [0, 1, 2, 3]
    columns = permuted[0] % 10
    assert all(columns[i + 1] == columns[i] + 1 and columns[i] % 2 == 0 for i in range(0, 6, 2))
    with pytest.raises(ValueError, match="mask size"):
        block_permute(data, seed=3, mask_size=4)


def test_split_missing_sizes() -> None:
    train, observed, unobserved = split_missing(np.zeros((10, 10)), 0.8, 0.7)
    assert train.shape == (8, 10)
    assert observed.shape == (2, 7)
    assert unobserved.shape == (2, 3)


def test_summarise() -> None:
    assert summarise([]) == "no results"
    assert summarise([1.0]) == "1.00 ± 0.00 (n=1)"
    assert summarise([1.0, 3.0]) == "2.00 ± 1.00 (n=2)"


@pytest.mark.parametrize(
    ("labels", "shape", "checksum"),
    [
        ((0, 1), (100, 128), "c15b2bc0378c37da"),
        (tuple(range(6)), (70, 384), "af971ad99325b852"),
        (tuple(range(7)), (65, 448), "961317b14a6eb966"),
    ],
)
def test_skin_cancer_data_is_the_legacy_data(labels: tuple[int, ...], shape: tuple[int, int], checksum: str) -> None:
    """The checksums are those of the arrays that the legacy experiments saved."""
    images = skin_cancer_conditions(labels)
    assert images.shape == shape
    assert hashlib.sha256(images.tobytes()).hexdigest().startswith(checksum)
    np.testing.assert_array_equal(skin_cancer_conditions(labels, num_samples=10), images[:10])
