# DP-GP-LVM

[![CI](https://github.com/AndrewRLawrence/dp-gp-lvm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AndrewRLawrence/dp-gp-lvm/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/AndrewRLawrence/dp-gp-lvm/badges/tests.json)](https://github.com/AndrewRLawrence/dp-gp-lvm/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/AndrewRLawrence/dp-gp-lvm/branch/main/graph/badge.svg)](https://codecov.io/gh/AndrewRLawrence/dp-gp-lvm)
[![PyPI](https://img.shields.io/pypi/v/dp-gp-lvm)](https://pypi.org/project/dp-gp-lvm/)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)][license]
[![Paper](https://img.shields.io/badge/ICML-2019-informational)](https://proceedings.mlr.press/v97/lawrence19a.html)

DP-GP-LVM is a Bayesian non-parametric latent variable model. It finds which observed dimensions share structure.
Gaussian process (GP) priors map a latent space to the observed data. A Dirichlet process (DP) prior puts the
observed dimensions into groups. All dimensions in a group share one functional prior. The model learns the groups,
the latent space, and the hyperparameters with one variational objective.

This repository contains the PyTorch implementation of the
[ICML 2019 paper](https://proceedings.mlr.press/v97/lawrence19a.html) and of related thesis work. The package also has
three extensions of the paper:

- A GP prior on the latent space for sequence data. It works with all models.
- More kernels: Matérn, rational quadratic, periodic, linear, and sums and products of kernels.
- Likelihoods for data that is not Gaussian: counts, binary values, proportions, and noise with heavy tails.

The likelihoods, and other kernels than the RBF kernel for the mapping, need the models with stochastic variational
inference (SVI).

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Sequence data](#sequence-data)
- [Other kernels and other data types](#other-kernels-and-other-data-types)
- [Models](#models)
- [Experiments](#experiments)
- [Numerical notes](#numerical-notes)
- [Development](#development)
- [Changes from the legacy version](#changes-from-the-legacy-version)
- [Citation](#citation)
- [License](#license)

## Installation

The package needs Python 3.12, 3.13, 3.14, or 3.15. This README describes the development version:

```bash
pip install "dp-gp-lvm[plot] @ git+https://github.com/AndrewRLawrence/dp-gp-lvm"
```

The `plot` extra installs matplotlib for the plot functions. The models do not need it. On macOS, the package needs a
computer with Apple silicon: PyTorch 2.3 and later versions have no builds for Intel Macs.

The last release on [PyPI](https://pypi.org/project/dp-gp-lvm/) has only the models of the paper and `fit_restarts`:

```bash
pip install "dp-gp-lvm[plot]==0.1.0a0"
```

This package is an alpha version. The public API is not stable, and it can change in each release. Thus, use an exact
version. The [changelog][changelog] gives each change.

## Quick start

This example makes data with two groups of observed dimensions. The estimator finds the groups, and then it predicts
missing values of new data. The example takes about one minute on a CPU:

```python
import numpy as np
from dp_gp_lvm import Estimator

rng = np.random.default_rng(0)
x = rng.standard_normal((100, 3))  # Three true latent dimensions.


def make_group(dims):  # Ten smooth functions of two latent dimensions, with noise.
    distances = ((x[:, None, dims] - x[None, :, dims]) ** 2).sum(axis=-1)
    covariance = np.exp(-0.5 * distances) + 1e-6 * np.eye(100)
    return np.linalg.cholesky(covariance) @ rng.standard_normal((100, 10)) + 0.1 * rng.standard_normal((100, 10))


y = np.hstack([make_group([0, 1]), make_group([0, 2])])  # The observed data, with the shape (N, D) = (100, 20).
y_train, y_test = y[:90], y[90:]

estimator = Estimator(num_latent_dims=5, num_inducing_points=20, truncation_level=5).fit(y_train)
print(estimator.groups_)  # The group of each observed dimension: 10 dimensions in each of the two groups.

y_test[:, 4:8] = np.nan  # Missing values.
filled, std = estimator.impute(y_test, return_std=True)  # Predictions in place of NaN, and their standard deviations.
```

The example finds the two groups for each data seed from 0 to 7. `Estimator` has the interface of a scikit-learn
estimator, but it does not need scikit-learn. The input and the output have the scale of your data:

| Method | Result |
|---|---|
| `fit(data)` | Scales each column and trains 3 models with different seeds. For a `DPGPLVM`, it then improves the best one with `refine`. |
| `transform(data)`, `inverse_transform(latent_means)` | The latent means of new data, and the predicted data at latent points. |
| `impute(data)` | New data with a prediction in place of each `NaN`. |
| `predict(inputs)` | The data at new times, for [sequence data](#sequence-data). |
| `score(data)` | The approximate log-likelihood of new data, as the mean for each row. Use it to compare settings. |

Select the sizes as follows:

- `num_latent_dims` (Q) is a maximum. Training removes the latent dimensions that the model does not need. Q must be
  less than N and less than D.
- `num_inducing_points` (M) must not be more than N. More points are more accurate and need more time and memory.
- `truncation_level` (T) is the maximum number of groups. It must not be more than N or D.

### The same steps with the models and the functions

The estimator only calls the models and the functions of the package. Use them directly to control each step:

```python
from dp_gp_lvm import DPGPLVM, fit_restarts, refine, used_latent_dims

y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)
data = (y_train - y_mean) / y_std  # Standardise each column.

restarts = fit_restarts(
    lambda seed: DPGPLVM(data, num_latent_dims=5, num_inducing_points=20, truncation_level=5, seed=seed),
    seeds=range(3),
    iterations=600,
)
model = restarts.model  # The model with the lowest final objective.
result = refine(model, iterations=1500, seed=0)  # Changes the model.
print(restarts.objectives, result.objective)

groups = model.assignments.argmax(dim=-1)  # The most probable group of each observed dimension.
used = used_latent_dims(model)  # The latent dimensions that the model uses, the most relevant first.
latent = model.latent_mean[:, used]  # Shape (N, len(used)).

prediction = model.predict_missing_data((y_test - y_mean) / y_std)  # Use the scale of the training data.
mean, variance = prediction.bound.mean, prediction.bound.variance  # Each has the shape (N*, D), with this scale.
```

The objective is not convex, and one run of the optimiser (`fit`) frequently stops in a local optimum. Thus, the example
uses the training method that we recommend:

1. `fit_restarts` trains one model for each seed and keeps the model with the lowest final objective.
2. `refine` tries large changes that the optimiser cannot make in small steps. For example, it moves observed
   dimensions to a different group, joins two groups, or divides a group. It keeps a change only if the objective is
   lower.

At equal CPU time, this method reached a lower objective than restarts alone on 12 of 14 data sets, and it found better
groups. [docs/training-methods.md][training-methods] gives the tests, the causes of the local optima, and the other
methods, for example `cluster_start`.

Observed dimensions with the same most probable group can have different kernels, most frequently with a GP prior on the
latent space ([results][group-results]). Thus, also compare the rows of `model.ard_weights`: observed dimensions with
similar rows are one group. If all rows are almost the same, the model has only one group, which is frequently a local
optimum. Then use more seeds, for example `Estimator(restarts=10)`. If the result stays the same, the data possibly have
only one group.

The attribute `model_` of an estimator is its trained model. To save a complete estimator, use `pickle`. Plot, save, and
load a model as follows:

```python
import torch
from dp_gp_lvm.plotting import plot_ard_weights, plot_assignments, plot_latent_space

plot_ard_weights(model.ard_weights)  # Shape (D, Q). With a small weight, the effect is linear, or there is no effect.
plot_assignments(model.assignments)  # Shape (D, T). The probability of each group.
plot_latent_space(latent)  # The two most relevant latent dimensions.

torch.save(model.state_dict(), "model.pt")
model = DPGPLVM(data, num_latent_dims=5, num_inducing_points=20, truncation_level=5)  # The same data and sizes.
model.load_state_dict(torch.load("model.pt"))
```

## Sequence data

For sequence data, put a GP prior on the latent space. Each latent dimension is then a smooth function of the time. Give
the time of each row of the data:

```python
from functools import partial
from dp_gp_lvm import ARDMatern32Kernel, GPPrior

times = np.arange(90)  # The time of each row of y_train.
estimator = Estimator(
    num_latent_dims=5, num_inducing_points=20, truncation_level=5, prior=partial(GPPrior, kernel=ARDMatern32Kernel)
)
estimator.fit(y_train, inputs=times)
forecast, std = estimator.predict(np.arange(90, 100), return_std=True)  # The next 10 time steps.
```

The rows of `y_train` have no order in time, so this example only shows the interface. For a model, use the argument
`latent_prior=GPPrior(times, ARDMatern32Kernel)` and the method `predict_from_inputs`.

- `predict` needs no test data. It interpolates or forecasts the sequence. To predict missing values of new rows, give
  their times: `estimator.impute(y_test, inputs=np.arange(90, 100))`.
- For more than one sequence, give `sequence_ids`. The sequences are then independent in the prior.
- For cyclic motion, for example a walk, try a kernel with a periodic part: `SumKernel.of(ARDRBFKernel,
  ARDPeriodicKernel)`. If you know the period, give it: `GPPrior(times, kernel, initial={"k1_period": 33.0})`. If you
  do not, the model learns a period, but it can be a wrong one. The standard deviations of such a forecast can be too
  small.
- To forecast data with a trend, give a linear mean to the prior: `GPPrior(times, mean_function=LinearMean)`. Without
  it, a forecast far from the data returns to the mean. Do not use it for data without a trend.
- If the parts of the data change at different speeds, try one kernel for each latent dimension:
  `GPPrior(times, num_latent_dims=5)`, with the number of latent dimensions of the model. On synthetic data of this
  type, the forecasts were better. On most real walks, the predictions were worse, although the objective was lower
  ([results][time-priors]). Thus, compare the errors on rows that the model did not see.
- The models also take `mean_function=LinearMean` for the mapping from the latent space to the data. Do not use it to
  find groups: the training then finds the true groups less frequently.

[docs/mean-functions.md][mean-functions] gives the tests of this advice.

## Other kernels and other data types

The lower bound of the paper needs Gaussian noise and the RBF kernel. The SVI models work with each kernel and each
likelihood. `SVIDPGPLVM`, `SVIBayesianGPLVM`, and `SVIMRD` take the arguments of `DPGPLVM`, `BayesianGPLVM`, and `MRD`,
and also a kernel family and a likelihood:

```python
from dp_gp_lvm import SVIDPGPLVM, ARDMatern52Kernel, PoissonLikelihood

counts = rng.poisson(np.exp(3 + 0.5 * y_train[:, :10]))  # Counts, with the shape (N, D).
estimator = Estimator(
    SVIDPGPLVM,
    num_latent_dims=5,
    num_inducing_points=15,
    truncation_level=5,
    kernel=ARDMatern52Kernel,
    likelihood=PoissonLikelihood(),
).fit(counts)
```

| Kernel family | Functions |
|---|---|
| `ARDRBFKernel` | Very smooth. |
| `ARDMatern52Kernel`, `ARDMatern32Kernel`, `ARDMatern12Kernel` | Differentiable two times, one time, or not at all. |
| `ARDRationalQuadraticKernel` | A mixture of RBF kernels with different length scales. |
| `ARDPeriodicKernel` | Periodic in each latent dimension. |
| `ARDLinearKernel` | Linear. |
| `SumKernel.of(...)`, `ProductKernel.of(...)` | Sums and products, for example `SumKernel.of(ARDRBFKernel, ARDLinearKernel)`. |

| Likelihood | Data |
|---|---|
| `GaussianLikelihood()` | Real values. Standardise each column. This is the default. |
| `StudentTLikelihood()`, `LaplaceLikelihood()` | Real values with outliers. Standardise each column. |
| `PoissonLikelihood()` | Counts. |
| `BernoulliLikelihood()` | Binary values, 0 or 1. |
| `BetaLikelihood()` | Proportions between 0 and 1, for example pixel intensities. |
| `MixedLikelihood(likelihoods, columns)` | A different likelihood for each group of columns. |

- An `Estimator` standardises the columns with real values. It does not change the values of the other columns.
- A count or a binary value has less information than a real value. Thus, the models need more rows or more observed
  dimensions to find the groups ([measured limits][data-limits]).
- A `NaN` in the training data is a missing value. The models of the paper take a `NaN` only in test data.
- To report an SVI model or to compare its restarts, use `evaluate()`. The last value of the training history is too
  good.
- For large data, use `batch_size=`. `fit` then uses Adam with new samples in each step, which needs many more steps
  than the default.
- For Gaussian noise and the RBF kernel, use the models of the paper: their lower bound needs no samples.

[docs/svi-bound.md][svi-bound] gives the lower bound and the training of q(U), the distribution of the inducing
variables.

## Models

| Name | Description | Reference |
|---|---|---|
| `DPGPLVM` | The DP-GP-LVM. It learns the groups of the observed dimensions. | Lawrence et al. (2019) |
| `BayesianGPLVM` | All observed dimensions share one kernel. DP-GP-LVM with one group gives this model. | Damianou et al. (2016) |
| `MRD` | Manifold Relevance Determination. Each known view has its own kernel. | Damianou et al. (2012) |
| `SVIDPGPLVM`, `SVIBayesianGPLVM`, `SVIMRD` | The three models with SVI. They take each kernel and each likelihood. | Lalchand et al. (2022) |
| `GPPrior` | A GP prior on the latent space for sequence data. | Damianou et al. (2016), section 3.3.2 |
| `ConstantMean`, `LinearMean` | Mean functions with integrated Gaussian weights. | Rasmussen and Williams (2006), section 2.7 |

Each model has these methods:

- `objective()` is the value that the training makes lower: the negative lower bound, minus the log density of the
  hyperparameters. Use it to compare restarts of one model, or `evaluate()` for an SVI model. To compare different
  models, compare their predictions of data that they did not see: the value of a DP-GP-LVM
  [is not always a bound](#numerical-notes).
- `predict_new_latent_variables(y_test)` fits q(X\*) to new data.
- `predict_missing_data(y_observed)` fits q(X\*) to new data with missing values and predicts them. The data have all
  `D` columns with `NaN` for a missing value, or only the first columns. For the models of the paper, missing values at
  random need more time than missing columns.
- `predict_from_inputs(test_inputs)` predicts the data at new inputs of a `GPPrior`, without test data.
- `predictive_log_density(y, latent_mean, latent_variance)` gives a score for values that the model did not see. Only
  the SVI models have it.

`MRD` and `SVIMRD` take a list of views, with one array for each view. For an `Estimator`, give all columns and
`view_sizes`, the number of columns of each view.

## Experiments

The `experiments` directory contains the experiments of the paper and of the thesis, with the legacy hyperparameters as
defaults. It also has two new experiments that show the benefit of the groups, `hidden_groups` and `cmu_dynamics`. On
synthetic data with hidden groups of observed dimensions, the DP-GP-LVM predicts missing values with about one half of
the error of the Bayesian GP-LVM. Its error is near to that of MRD with the true groups. With the time prior, the
DP-GP-LVM also fills a gap in a walk better than the Bayesian GP-LVM on almost all of 12 walks.
[experiments/README.md][experiments] gives these results and their limits, the options, and the result files.

| Command | Result | Data |
|---|---|---|
| `uv run python -m experiments.synthetic --variant two-func` | Paper Fig. 3, with 30 observed dimensions in place of 20 | Generated |
| `uv run python -m experiments.synthetic --variant four-func` | Supplemental Fig. 6 | Generated |
| `uv run python -m experiments.synthetic --missing` | Missing data on synthetic data | Generated |
| `uv run python -m experiments.cmu_swapped_legs` | Supplemental Fig. 2 | `data/cmu_mocap` |
| `uv run python -m experiments.oivae_cmu` | Paper Fig. 6 | `data/cmu_mocap` |
| `uv run python -m experiments.oivae_cmu --mode test-loglikelihood` | Test log-likelihood on CMU subject 7 | `data/cmu_mocap` |
| `uv run python -m experiments.frey_faces --variant prediction` | Missing pixels: Bayesian GP-LVM and DP-GP-LVM | `data/frey_faces` |
| `uv run python -m experiments.frey_faces --variant split` | Missing half faces: MRD and DP-GP-LVM | `data/frey_faces` |
| `uv run python -m experiments.colposcopy` | Structure of colposcopy assessments | `data/colposcopy` |
| `uv run python -m experiments.skin_cancer --labels 0 1` | Multi-view skin cancer images | `data/skin_cancer_mnist` |
| `uv run python -m experiments.hidden_groups` | The three models on data with hidden groups of observed dimensions | Generated |
| `uv run python -m experiments.hidden_groups --data walkers --dynamic` | The same with three walkers side by side and the time prior | `data/cmu_mocap` |
| `uv run python -m experiments.cmu_dynamics` | Interpolation and forecast of a walk with the time prior | `data/cmu_mocap` |

The PoseTrack (paper Fig. 4 and Table 1) and horse (paper Fig. 5) experiments are not available. Their data is not
in this repository. [data/README.md][data-readme] gives the source and the licence of each data set.

## Numerical notes

- Use float64, the default. With float32, a Cholesky factorisation can fail, and the training can stop far from an
  optimum. The models then give a `UserWarning`.
- Use the CPU or a CUDA GPU (`device="cuda"`). Apple MPS does not support float64.
- The initial latent means are the first `Q` principal components of the data. If the data have fewer than `Q`
  independent columns, the model gives a `UserWarning`. Ignore it if you expect a nonlinear structure that needs more
  latent dimensions.
- The memory of `DPGPLVM` is in proportion to `D x N x M²`. The memory of an SVI model is in proportion to
  `K x M x S x n`: `K` is `D`, 1, or the number of views, `S` is `num_samples`, and `n` is N or `batch_size`. The
  largest experiment needs approximately 1 GB. If the memory is not sufficient, use fewer inducing points, or a
  `batch_size` for an SVI model.
- A `GPPrior` adds a cost of `O(Q N³)` to each evaluation, for `N` rows in the longest sequence.
- One training run uses all processor cores. If you start several runs at the same time, give each process one thread
  with `OMP_NUM_THREADS=1`. In a test with 4 runs on 4 cores, this was more than 7 times faster than 4 threads for each
  process.
- The value of `elbo()` for `DPGPLVM` and `SVIDPGPLVM` is not always a lower bound. The reason is that these models use
  the expected hyperparameters of each observed dimension ([derivation and measurements][expected-bound]). Thus, do not
  compare it with the value of a different model, for example `BayesianGPLVM`. To get a lower bound for a trained
  `DPGPLVM`, load its `state_dict` into a model with `expectation="mixture"`.
- The default optimiser does Adam steps, then L-BFGS steps. L-BFGS stops when the objective converges, so the history
  can be shorter than `iterations`. `optimiser="adam"` does Adam steps only. `optimiser="legacy"` copies the Adam
  numerics of TensorFlow 1.15. From the same initial values, the runs are almost the same as the legacy runs.

## Development

```bash
uv sync && uv run pre-commit install
```

```bash
uv run pre-commit run --all-files && uv run pytest -m "not slow and not experiments"
```

[CONTRIBUTING.md][contributing] gives the workflow, the checks, the writing style, and the release steps.
[docs/future-work.md][future-work] lists the ideas for later work.

## Changes from the legacy version

The legacy version used TensorFlow 1.15. The git tag `legacy-tf1` keeps it. This version uses PyTorch. Parity tests
compare its objectives, gradients, predictions, and training runs with golden values from the legacy code. Version
0.1.0a0 fixes seven legacy behaviours that are bugs, for example in the predictive variance.
[docs/legacy-quirks.md][legacy-quirks] compares each one with the papers and measures the effect of each fix.

## Citation

If you use this code, please cite the paper. GitHub also shows a "Cite this repository" button from
[CITATION.cff][citation]. [The errata][errata] correct the known errors in the paper and in its supplemental material.

```bibtex
@InProceedings{dp_gp_lvm,
  title     = {{DP}-{GP}-{LVM}: A {B}ayesian {N}on-{P}arametric {M}odel for {L}earning {M}ultivariate {D}ependency {S}tructures},
  author    = {Lawrence, Andrew R. and Ek, Carl Henrik and Campbell, Neill D. F.},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning},
  pages     = {3682--3691},
  year      = {2019},
  editor    = {Chaudhuri, Kamalika and Salakhutdinov, Ruslan},
  volume    = {97},
  series    = {Proceedings of Machine Learning Research},
  address   = {Long Beach, California, USA},
  month     = {09--15 Jun},
  publisher = {PMLR},
  pdf       = {https://proceedings.mlr.press/v97/lawrence19a/lawrence19a.pdf},
  url       = {https://proceedings.mlr.press/v97/lawrence19a.html}
}
```

## License

The code has the [MIT license][license]. The data sets have their own licences. See [data/README.md][data-readme].

<!-- PyPI also shows this file, and relative links do not work there. Use full URLs. -->

[changelog]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/CHANGELOG.md
[citation]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/CITATION.cff
[contributing]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/CONTRIBUTING.md
[data-limits]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/training-methods.md#data-with-less-information
[data-readme]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/data/README.md
[errata]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/errata/dp-gp-lvm-errata.pdf
[expected-bound]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/legacy-quirks.md#the-expected-gp-bound
[experiments]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/experiments/README.md
[future-work]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/future-work.md
[group-results]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/future-work.md#ideas-that-stay-open
[legacy-quirks]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/legacy-quirks.md
[mean-functions]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/mean-functions.md
[license]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/LICENSE
[svi-bound]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/svi-bound.md
[time-priors]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/experiments/README.md#three-time-priors
[training-methods]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/training-methods.md
