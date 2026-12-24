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
[ICML 2019 paper](https://proceedings.mlr.press/v97/lawrence19a.html) and of related thesis work.

The package also has three extensions of the paper:

- More kernels: Matérn, rational quadratic, periodic, linear, and sums and products of kernels.
- A GP prior on the latent space for sequence data.
- Likelihoods for data that is not Gaussian: counts, binary values, proportions, and noise with heavy tails.

The first and the third extension use models with stochastic variational inference (SVI). The second extension works
with all models.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Models](#models)
- [Experiments](#experiments)
- [Numerical notes](#numerical-notes)
- [Development](#development)
- [Changes from the legacy version](#changes-from-the-legacy-version)
- [Citation](#citation)
- [License](#license)

## Installation

The package needs Python 3.12, 3.13, 3.14, or 3.15. Install it from [PyPI](https://pypi.org/project/dp-gp-lvm/).

With pip:

```bash
pip install "dp-gp-lvm[plot]"
```

With uv, in your own project:

```bash
uv add "dp-gp-lvm[plot]"
```

The `plot` extra installs matplotlib for the plot functions. The models do not need it.

This package is an alpha version. The public API is not stable, and it can change in each release. The
[changelog][changelog] gives each change. To keep the same API, use the exact version: `dp-gp-lvm==0.1.0a0`.

To install the development version from the `main` branch, use the git URL:

```bash
pip install "dp-gp-lvm[plot] @ git+https://github.com/AndrewRLawrence/dp-gp-lvm"
```

## Quick start

```python
import numpy as np
from dp_gp_lvm import DPGPLVM, fit

y = np.load("my_data.npy")  # The observed data, with the shape (N, D).
y = (y - y.mean(axis=0)) / y.std(axis=0)  # Standardise each column.

model = DPGPLVM(y, num_latent_dims=10, num_inducing_points=25, truncation_level=8, seed=0)
history = fit(model, iterations=1500, learning_rate=0.05)  # Adam, then L-BFGS. The objective before each step.

groups = model.assignments.argmax(dim=-1)  # The DP group of each observed dimension.
ard_weights = model.ard_weights  # Shape (D, Q). A large weight means the dimension uses that latent dimension.
```

`num_latent_dims` is a maximum. Training removes the latent dimensions that the model does not need: their ARD weights
or the variances of their means become very small. `used_latent_dims` gives the other ones, the most relevant first:

```python
from dp_gp_lvm import used_latent_dims

used = used_latent_dims(model)
print(len(used))  # The number of latent dimensions that the model uses.
x = model.latent_mean[:, used]  # Shape (N, len(used)). The means of these dimensions.
```

The result describes the model, not the data. A model in a local optimum can use too few or too many dimensions.

To predict missing dimensions of new data, give the first `Do` dimensions. The model predicts the other dimensions:

```python
prediction = model.predict_missing_data(y_new[:, :Do], iterations=1000)
mean = prediction.bound.mean  # Shape (N*, D - Do).
covariance = prediction.bound.covariance  # Shape (D - Do, N*, N*).
```

The objective is not convex. Different seeds can give different local optima. For example, some seeds of the paper
Fig. 3 experiment mix the two true groups of observed dimensions. To make this problem less likely, train one model for
each of several seeds and keep the model with the lowest final objective. `fit_restarts` does this:

```python
from dp_gp_lvm import fit_restarts

restarts = fit_restarts(
    lambda seed: DPGPLVM(y, num_latent_dims=10, num_inducing_points=25, truncation_level=8, seed=seed),
    seeds=range(5),
    iterations=1500,
    learning_rate=0.05,
)
model = restarts.model  # The model with the lowest final objective.
print(restarts.seed, restarts.objectives)  # The seed of that model, and the final objective of each restart.
```

`fit_restarts` keeps only the best model so far. Thus, not more than two models use memory at the same time.

For a `DPGPLVM`, `refine` can then make the best model better. The optimiser changes a model in small steps. `refine`
tries large changes: it moves observed dimensions to a different group, joins two groups, divides a group, and turns
or replaces latent dimensions. After each change, it trains the model for some steps. It keeps the result only if the
objective is lower. If not, all parameters get their old values again. Thus, the objective never becomes worse:

```python
from dp_gp_lvm import refine

restarts = fit_restarts(
    lambda seed: DPGPLVM(y, num_latent_dims=10, num_inducing_points=25, truncation_level=8, seed=seed),
    seeds=range(5),
    iterations=600,
)
result = refine(restarts.model, iterations=1500, seed=0)  # Changes restarts.model.
print(result.initial_objective, result.objective)  # The objective before and after.
```

Short restarts and then `refine` are better than plain restarts with the same CPU time. A test compared them on 14
data sets that had no part in the design of the method (12 synthetic, 2 real), with the time of 6 default runs for
each method. The method above used two thirds of its time for restarts with 600 steps and one third for `refine` on
the best model, in two rounds:

| Method | Lower objective than the better plain restarts | Mean difference of the objective | Adjusted Rand index of the groups |
|---|---:|---:|---:|
| Plain restarts, 1500 steps | - | - | 0.79 |
| Plain restarts, 600 steps | - | - | 0.86 |
| Restarts with 600 steps, then `refine` | 12 of 14 data sets | -35 | 0.98 |
| The same, and each second restart from `cluster_start` | 11 of 14 data sets | -44 | 0.99 |

The adjusted Rand index compares the groups with the true groups of the 12 synthetic data sets. A value of 1 is a
perfect result. Of the two real data sets, the methods were better on one and worse on the other.
`cluster_start` gives a new model its first groups from clusters of the observed dimensions. The test does not show
clearly that it adds something to `refine`. In a second test, on small data sets with two groups, it gave a lower
objective in the mean ([docs/mean-functions.md][mean-functions]). `cluster_start` is for the `DPGPLVM` only. `refine`
is also for an `SVIDPGPLVM` with the Gaussian likelihood, with a different procedure:
[Other kernels and other data types](#other-kernels-and-other-data-types) gives it.
[docs/training-methods.md][training-methods] gives the tests and all results.

A result with one group is usually a local optimum. In a test on synthetic data with two or four groups, 24 of 139 runs
stopped with one group. For each of these 24 runs, a different run with more groups had a lower objective. Thus, compare
the objectives of restarts before you use such a result. If the run with one group has the lowest objective, the data
does not have sufficient evidence for more groups.

If many seeds stop with one group, add `warm_up=400` for 1500 iterations. The first 400 steps then do not change the
group assignments. Do not use a short warm-up: in the tests, it made the result worse.
Restarts and then `refine` are a second remedy. In the test of `refine` above, no result of the methods with
`refine` had one group (0 of 112), and 4 of 112 results of plain restarts had one group.
[docs/training-methods.md][training-methods] gives the causes of the local optima and the results of each method.
[docs/future-work.md][future-work] lists the ideas that stay open.

### Sequence data

For sequence data, put a Gaussian process (GP) prior on the latent space. Each latent dimension is then a smooth
function of the time. Give the time of each row of the data:

```python
from dp_gp_lvm import ARDMatern32Kernel, GPPrior

times = np.arange(y.shape[0])  # The time of each row of y.
prior = GPPrior(times, ARDMatern32Kernel)
model = DPGPLVM(y, num_latent_dims=10, num_inducing_points=25, truncation_level=8, latent_prior=prior, seed=0)
fit(model, iterations=1500, learning_rate=0.05)

forecast = model.predict_from_inputs(times[-1] + np.arange(1, 11))  # The next 10 time steps.
mean, variance = forecast.mean, forecast.variance  # Each has the shape (10, D).
```

`predict_from_inputs` needs no test data. It interpolates or forecasts the sequence. To predict missing dimensions
of test rows, give their times: `model.predict_missing_data(y_new[:, :Do], test_inputs=new_times)`. For more than
one sequence, give `sequence_ids` to `GPPrior`. Sequences are then independent in the prior.

For cyclic motion, for example a walk, use a kernel with a periodic part:
`GPPrior(times, SumKernel.of(ARDRBFKernel, ARDPeriodicKernel))`. The model learns the period.

All GPs have a zero mean by default, so a forecast far from the data cannot continue a trend. For data with a trend,
give a linear mean function to the time prior:

```python
from dp_gp_lvm import ARDRBFKernel, GPPrior, LinearMean

prior = GPPrior(times, ARDRBFKernel, mean_function=LinearMean)  # Each latent dimension has an offset and a slope.
```

The models integrate the weights of the mean function out. The models also take the argument `mean_function=LinearMean`,
which adds a linear part to the mapping from the latent space to the data. Use these options with care:

- With an RBF time kernel, the linear time mean gave a better forecast of the columns with a trend for all 12 test
  walks. It did not decrease the error of all columns, and it made the forecast of a walk without a strong trend worse.
- Do not use a linear mean in the mapping to find groups with the DP-GP-LVM. With plain restarts, the training then
  found the true groups much less frequently. If you use a linear mean in the mapping, train with restarts and then
  `refine` (see above), with `cluster_start` for each second restart. In a test with two true groups, the adjusted Rand
  index of the groups was then 0.67, against 0.21 for plain restarts and 0.83 for the same method with a zero mean.

[docs/mean-functions.md][mean-functions] gives the equations, the results, and more advice.

### Other kernels and other data types

The lower bound of the paper needs Gaussian noise and a kernel with closed-form psi statistics. The package has these
statistics for the RBF kernel. The SVI models do not have these two conditions. They keep the distribution of the
inducing variables as parameters, and they use samples of the latent points. [docs/svi-bound.md][svi-bound] gives the
lower bound and its relation to the bound of the paper.

`SVIDPGPLVM`, `SVIBayesianGPLVM`, and `SVIMRD` take the arguments of `DPGPLVM`, `BayesianGPLVM`, and `MRD`. They also
take a kernel family and a likelihood:

```python
from dp_gp_lvm import SVIDPGPLVM, ARDMatern52Kernel, PoissonLikelihood

counts = np.load("my_counts.npy")  # Counts, with the shape (N, D). Do not standardise them.
model = SVIDPGPLVM(
    counts,
    num_latent_dims=10,
    num_inducing_points=25,
    truncation_level=8,
    kernel=ARDMatern52Kernel,
    likelihood=PoissonLikelihood(),
    seed=0,
)
history = fit(model, iterations=2000, learning_rate=0.05)  # Adam, then L-BFGS, as for the other models.

groups = model.assignments.argmax(dim=-1)  # The DP group of each observed dimension.
objective = model.evaluate()  # A deterministic estimate of the objective, with many samples.
```

| Kernel family | Functions |
|---|---|
| `ARDRBFKernel` | Very smooth. |
| `ARDMatern52Kernel`, `ARDMatern32Kernel`, `ARDMatern12Kernel` | Differentiable two times, one time, or not at all. |
| `ARDRationalQuadraticKernel` | A mixture of RBF kernels with different length scales. |
| `ARDPeriodicKernel` | Periodic in each latent dimension. |
| `ARDLinearKernel` | Linear. |
| `SumKernel.of(...)`, `ProductKernel.of(...)` | Sums and products, for example `SumKernel.of(ARDRBFKernel, ARDLinearKernel)`. |

Each kernel has ARD weights. A weight of zero removes that latent dimension from the kernel, so the DP groups the
observed dimensions as in the paper.

| Likelihood | Data |
|---|---|
| `GaussianLikelihood()` | Real values. Standardise each column. This is the default. |
| `StudentTLikelihood()`, `LaplaceLikelihood()` | Real values with outliers. Standardise each column. |
| `PoissonLikelihood()` | Counts. |
| `BernoulliLikelihood()` | Binary values, 0 or 1. |
| `BetaLikelihood()` | Proportions between 0 and 1, for example pixel intensities. |
| `MixedLikelihood(likelihoods, columns)` | A different likelihood for each group of columns. |

Other properties of the SVI models:

- A `NaN` in the data is a missing value, in the training data and in the test data.
- The models keep the samples of the latent points (`sampling="fixed"`). The objective is then deterministic, so
  the default optimiser `"adam-lbfgs"` works. `num_samples` sets the number of samples. The optimiser fits these
  samples, so the last value of the training history is too good. Use `evaluate()` to report the objective.
- With fixed samples, the L-BFGS steps of `fit` set the distribution of the inducing variables, q(U), to its optimum
  before each evaluation of the objective. L-BFGS changes only the other parameters (`inducing="after-adam"`, the
  default). The optimum has a closed form for the Gaussian likelihood, and Newton steps find it for each other
  likelihood. With `inducing="gradient"`, the optimiser changes q(U) in each step, which needs many more steps. In a
  test at equal CPU time, the default gave a lower objective than gradient steps on 57 of 74 new data sets, with
  different kernels, likelihoods, and model sizes. In one run with the same seed, it was lower on 72 of 74. It had no
  gain for binary values. `inducing="optimal"` uses the optimum from the first step, and the test does not show a
  difference to the default. [docs/svi-bound.md][svi-bound] gives the equations and the results.
- `sampling="fresh"` draws new samples in each step, and `batch_size=` uses a mini-batch of the rows. `fit` then
  uses Adam and gradient steps for q(U). Use these settings for large data. Adam needs many more steps than L-BFGS.
- `fit_restarts` selects the restart with the lowest `evaluate()` value.
- `predict_missing_data` takes the first `Do` columns of the test rows, as the other models. It also takes all `D`
  columns with `NaN` for each missing value. `predictive_log_density` gives a score for held-out values.

`refine` also changes a trained `SVIDPGPLVM` that has the Gaussian likelihood and fixed samples. For this model, use
`refine` after each restart, and then select the model with the lowest objective. The restart with the lowest
objective is frequently not the best one after the moves:

```python
from dp_gp_lvm import refine

results = []
for seed in range(4):
    model = SVIDPGPLVM(y, num_latent_dims=10, num_inducing_points=25, truncation_level=8, seed=seed)
    fit(model, iterations=1500)
    result = refine(model, iterations=1500, seed=seed)  # Changes the model. The objective is evaluate().
    results.append((result.objective, model))
objective, model = min(results, key=lambda result: result[0])  # The model with the lowest objective.
```

A test compared this procedure with plain restarts at equal CPU time: the time of 6 to 9 runs of 1500 steps with
gradient steps for q(U) for each method. The test had 15 data sets that had no part in the design of the method (12 synthetic, 3 real), and the model
had the RBF kernel. The procedure and the rule for a pass were written before the test:

| Method | Lower objective than the better plain restarts | Mean difference of the objective | Adjusted Rand index of the groups |
|---|---:|---:|---:|
| Plain restarts with gradient steps for q(U), 1500 steps | - | - | 0.69 |
| Plain restarts with gradient steps for q(U), 4500 steps | - | - | 0.65 |
| Plain restarts with the default training, 1500 steps | - | - | 0.82 |
| The procedure above | 13 of 15 data sets | -54 | 0.88 |

The gain is on the synthetic data sets: the procedure was better on each of the 12. On the 3 real data sets, it was
not different from plain restarts with the default training: 29 lower, 16 higher, and 2 higher.
[docs/training-methods.md][training-methods] gives the test and all results.

A count or a binary value has less information than a real value. Thus, the SVI models need more data to find the
groups from such data. `CHANGELOG.md` gives the measured limits.

## Models

| Name | Description | Reference |
|---|---|---|
| `DPGPLVM` | The DP-GP-LVM. It learns the groups of the observed dimensions. | Lawrence et al. (2019) |
| `BayesianGPLVM` | All observed dimensions share one kernel. DP-GP-LVM with one group gives this model. | Damianou et al. (2016) |
| `MRD` | Manifold Relevance Determination. Each known view has its own kernel. | Damianou et al. (2012) |
| `DirichletProcess` | A truncated stick-breaking DP with a variational posterior. | Blei and Jordan (2005) |
| `ARDRBFKernel` | An RBF kernel with ARD weights and its psi statistics. | Supplemental section C |
| `ARDMatern12Kernel`, `ARDMatern32Kernel`, `ARDMatern52Kernel` | Matérn kernels with ARD weights. | Rasmussen and Williams (2006) |
| `ARDRationalQuadraticKernel`, `ARDPeriodicKernel`, `ARDLinearKernel` | More kernels with ARD weights. | Rasmussen and Williams (2006) |
| `SumKernel`, `ProductKernel` | The sum and the product of kernels. | - |
| `ConstantMean`, `LinearMean` | Mean functions with integrated Gaussian weights, for a `GPPrior` and for each model. | Rasmussen and Williams (2006), section 2.7 |
| `GPPrior` | A GP prior on the latent space for sequence data. The default is `StandardNormalPrior`. | Damianou et al. (2016), section 3.3.2 |
| `SVIDPGPLVM`, `SVIBayesianGPLVM`, `SVIMRD` | The three models with stochastic variational inference. They take each kernel and each likelihood. | Lalchand et al. (2022) |
| `GaussianLikelihood`, `StudentTLikelihood`, `LaplaceLikelihood` | Likelihoods for real values. | - |
| `PoissonLikelihood`, `BernoulliLikelihood`, `BetaLikelihood`, `MixedLikelihood` | Likelihoods for counts, binary values, proportions, and data with more than one type. | - |
| `fit` | The training loop. It does Adam steps, then L-BFGS steps. | - |
| `fit_restarts` | Trains one model for each seed and keeps the model with the lowest final objective. | - |
| `refine` | Tries large changes of a trained `DPGPLVM` or `SVIDPGPLVM`, and keeps a change only if the objective is lower. | - |
| `cluster_start` | Gives a new `DPGPLVM` its first groups from clusters of the observed dimensions. | - |
| `used_latent_dims` | Gives the latent dimensions that a trained model uses, the most relevant first. | - |

Each model has these prediction methods:

- `predict_new_latent_variables(y_test)` fits q(X\*) for fully observed test data.
- `predict_missing_data(y_observed)` fits q(X\*) for partly observed test data and predicts the other dimensions.
- `predict_from_inputs(test_inputs)` predicts all dimensions at new inputs of a `GPPrior`, without test data.

All models are `torch.nn.Module` objects. Use `state_dict()` and `load_state_dict()` to save and load them.

## Experiments

The `experiments` directory contains the experiments of the paper and of the thesis. The defaults are the legacy
hyperparameters. Each command shows its options with `--help`.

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
| `uv run python -m experiments.cmu_dynamics` | Interpolation and forecast of a walk with the time prior | `data/cmu_mocap` |

Each experiment writes its results to `results/<experiment>/`. Each result has an `.npz` file, a `.json` file with
the settings, and PDF plots. If a result exists, the experiment does not run it again. To run it again, add `--force`.

Each experiment trains one model with the legacy seed by default. To train more models with different seeds, add
`--restarts N`. The experiment then trains `N` models with consecutive seeds and keeps the model with the lowest final
objective. Only that model predicts the missing data. For example, this command trains five DP-GP-LVM models with the
seeds 0 to 4:

```bash
uv run python -m experiments.synthetic --variant two-func --restarts 5 --model-seed 0
```

`--model-seed` sets the first seed. If you do not set it, the first seed is the legacy seed: 1 for most experiments,
10 for Frey faces, and the split seed for the synthetic missing-data runs. Each result file records the restarts:

| Key | Value |
|---|---|
| `restart_seeds` | The seed of each restart. |
| `restart_objectives` | The final objective of each restart, in the order of `restart_seeds`. |
| `best_seed` | The seed of the model with the lowest final objective. The file contains this model. |

`train_opt_time` is the total training time of all restarts, in seconds. `train_history` is the objective history of
the best model.

Each experiment also takes the options of the extensions:

| Option | Values | Effect |
|---|---|---|
| `--inference` | `collapsed` (default), `svi` | `svi` uses the SVI model for each model of the experiment. |
| `--kernel` | `rbf` (default), `matern52`, `matern32`, `matern12`, `rational-quadratic`, `periodic`, `linear`, `rbf+linear`, `rbf+periodic` | The kernel on the latent space. Kernels other than `rbf` need `--inference svi`. |
| `--likelihood` | `gaussian` (default), `student-t`, `laplace`, `poisson`, `bernoulli`, `beta` | The likelihood. Likelihoods other than `gaussian` need `--inference svi`. The experiment does not standardise the data for `poisson`, `bernoulli`, and `beta`. |
| `--latent-prior` | `standard` (default), `time` | `time` puts a GP prior on the latent space. The row number is the time. `--time-kernel` sets its kernel. |
| `--time-mean` | `zero` (default), `constant`, `linear` | The mean function of the time prior. |
| `--mean-function` | `zero` (default), `constant`, `linear` | The mean function of the mapping from the latent space to the data. |
| `--sampling`, `--samples`, `--batch-size` | - | The samples and the mini-batches of the SVI models. |
| `--warm-up` | 0 (default) | The number of steps at the start that do not change the group assignments. |
| `--inducing` | `optimal`, `after-adam`, `gradient` | For `--inference svi`: how the training changes q(U). `gradient` lets the optimiser change q(U). `after-adam` does the same in the Adam steps, and sets q(U) to its optimum before each evaluation of the objective in the L-BFGS steps. `optimal` uses the optimum from the first step. The default is `after-adam` for fixed samples and the optimiser `adam-lbfgs`, and `gradient` in all other cases. |

A run with options that are not the defaults writes to a directory with the name of the options, for example
`results/synthetic/svi-matern52/`. Thus, it does not replace the results of the paper settings. These commands are
examples:

```bash
uv run python -m experiments.synthetic --variant two-func --inference svi --kernel matern52 --restarts 3
```

```bash
uv run python -m experiments.synthetic --inference svi --observation poisson --likelihood poisson --restarts 3
```

```bash
uv run python -m experiments.frey_faces --variant split --inference svi --likelihood beta
```

`--observation` of `experiments.synthetic` makes counts or binary values from the latent functions of the synthetic
data.

The PoseTrack (paper Fig. 4 and Table 1) and horse (paper Fig. 5) experiments are not available. Their data is not
in this repository. `data/README.md` gives the source and the licence of each data set.

## Numerical notes

- The models use float64 by default. The Cholesky factors need double precision. With float32, a `GPPrior` and an
  `ARDLinearKernel` with more inducing points than latent dimensions fail.
- Use the CPU or a CUDA GPU. Apple MPS does not support float64.
- The initial latent means are the first `Q` principal components of the data. The data must thus have a minimum of `Q`
  independent columns. Equal columns, and columns that are linear combinations of other columns, are not independent.
  With fewer independent columns, the last latent dimensions start at values that contain almost no information about
  the data. The model then gives a `UserWarning` with the number of independent columns. Ignore it if you expect a
  nonlinear structure that needs more latent dimensions.
- The Psi-2 statistic uses memory in proportion to `B x N x M²`. `B` is the size of the kernel batch. For DP-GP-LVM,
  `B` is `D`, or `T` with `expectation="mixture"`. For the Bayesian GP-LVM and for each view of MRD, `B` is 1.
  The legacy settings of the largest experiments need less than 1 GB.
  This table gives the peak memory (resident set size) of one objective evaluation and its gradient on the CPU.
  The legacy code made a `B x N x M² x Q` tensor.

  | DP-GP-LVM data set               | N  | D   | M  | Q  | Legacy code | This version |
  | -------------------------------- | -- | --- | -- | -- | ----------- | ------------ |
  | `cmu_swapped_legs`               | 90 | 186 | 30 | 20 | 12.4 GB     | 0.63 GB      |
  | `skin_cancer`, six conditions    | 70 | 384 | 35 | 15 | 20.3 GB     | 0.91 GB      |
  | `skin_cancer`, seven conditions  | 65 | 448 | 35 | 15 | 22.0 GB     | 0.96 GB      |

  If the memory is not sufficient, use a smaller `--inducing-points` value.
- An SVI model makes a tensor with the size `K x M x S x n` for each evaluation of the objective. `K` is the number
  of kernels: `D` for `SVIDPGPLVM`, 1 for `SVIBayesianGPLVM`, and 1 for each view of `SVIMRD`. `S` is `num_samples`
  and `n` is the number of rows, or `batch_size`. If the memory is not sufficient, use a smaller `num_samples` or a
  `batch_size`.
- The value of `elbo()` for `SVIDPGPLVM`, and for `DPGPLVM` with its default `expectation="plug_in"`, is not always a
  lower bound of the log evidence. These models use the expected hyperparameters of each observed dimension. This is
  exact only if each dimension has all its probability in one group. After 500 steps on 4 synthetic data sets, 6 to 11
  of the 16 dimensions had less than 0.99 in one group. The value for `DPGPLVM` was then 78 to 150 higher than the best
  lower bound that we found. Thus, do not compare it with the value of a different model, for example `BayesianGPLVM`.
  To get a lower bound for a trained `DPGPLVM`, load its `state_dict` into a model with `expectation="mixture"`.
- For the exact expectation over q(X), the lower bound of an SVI model is never above the lower bound of the
  collapsed model with the same parameters. A sample estimate can be above it. After training with fixed samples, it
  usually is, because the optimiser fits the samples. For the RBF kernel and Gaussian noise, the two bounds agree if
  q(U) is optimal. Use the collapsed models for this combination, and the SVI models for the others.
- The training history of an SVI model with fixed samples is too good. With the default of 8 samples, the difference
  was 0.04 to 0.13 nats for each observed value in 6 tests. To report a model or to compare models, use
  `evaluate()`, which uses other samples. [docs/svi-bound.md][svi-bound] gives the measured values.
- A `GPPrior` adds a cost of `O(Q N³)` to each evaluation, for `N` rows.
- The default optimiser of `fit`, `fit_restarts`, and the prediction methods is `optimiser="adam-lbfgs"`. For an SVI
  model with `sampling="fresh"`, the default of `fit` and `fit_restarts` is `optimiser="adam"`.
- On the two-function synthetic data, an SVI model with fixed samples and `"adam-lbfgs"` gets a much lower objective
  in 1500 steps than the same model with new samples and Adam. `CHANGELOG.md` gives the values.
  `torch.optim.Adam` does the first fifth of the steps. Then `torch.optim.LBFGS` with a strong Wolfe line search does
  the other steps. L-BFGS stops when the objective converges, so the history can be shorter than `iterations`.
  `learning_rate` is the Adam learning rate. L-BFGS alone can stop on a plateau near the initial values, so the Adam
  steps come first.
- On the synthetic data, `"adam-lbfgs"` gets a lower objective than Adam with the same number of steps. On the
  four-function data, it gets the final objective of 2500 Adam steps in fewer than 610 steps. For q(X\*), it gets
  the same lower bound as Adam with approximately 3.5 times fewer objective evaluations.
- `optimiser="adam"` does Adam steps only. `optimiser="legacy"` copies the Adam numerics of TensorFlow 1.15. It
  reproduces legacy runs exactly. The experiments have the same choices in `--optimiser`.

## Development

Install [uv](https://docs.astral.sh/uv/). uv installs Python and all dependencies. You do not need pyenv.

```bash
uv python install 3.15
```

```bash
uv sync
```

```bash
uv run pre-commit install
```

`uv sync` installs the package and the `dev` and `cpu` dependency groups. On Linux, the `cpu` group uses CPU-only
torch wheels. This keeps the development and CI environments small. It does not apply to users of the package:
`pip install` and `uv add` get torch from PyPI, which includes CUDA support on Linux.

To develop with a CUDA GPU on Linux or Windows, use the `cuda` group instead. It installs the CUDA 13.2 torch wheels:

```bash
uv sync --no-group cpu --group cuda
```

Run these checks before you push. CI runs the same checks.

| Check | Command |
|---|---|
| Format | `uv run ruff format .` |
| Lint and security | `uv run ruff check .` |
| Types | `uv run ty check` |
| Fast tests | `uv run pytest -m "not slow and not experiments"` |
| All tests with coverage | `uv run pytest --cov` |

The test markers are:

| Marker | Tests |
|---|---|
| `parity` | Comparisons with golden values from the legacy TensorFlow 1.15 code. |
| `slow` | Training runs that take more than a few seconds. |
| `experiments` | Runs of each experiment with tiny settings. |

The golden values are in `tests/fixtures/legacy_tf1`. To make them again, start Docker and run
`./scripts/legacy_golden/run.sh`. Read [CONTRIBUTING.md][contributing] for the writing style, the workflow, and
the release steps.

The repository has this layout:

```text
src/dp_gp_lvm/    The Python package.
experiments/      The experiments of the paper and the thesis.
data/             The data sets of the experiments.
tests/            The tests and the legacy golden values.
scripts/          The golden-value generator and the CI scripts.
docs/             The review of the legacy behaviours, the SVI lower bound, the mean functions, the training
                  methods, and the future work.
```

## Changes from the legacy version

The legacy version used TensorFlow 1.15. The git tag `legacy-tf1` keeps it. This version changes the code, not the
maths:

- PyTorch replaces TensorFlow. Parity tests compare the objectives, gradients, predictions, and training runs with
  golden values from the legacy code.
- uv, ruff, ty, and pytest replace `requirements.txt` and the old scripts.
- The experiments use one shared command-line interface.
- The web GUI, the PoseTrack and horse scripts, and the unused models are removed.

The first port ([PR #3][first-port]) kept seven legacy behaviours that are bugs, for example in the predictive
variance. Version 0.1.0a0 fixes them. [docs/legacy-quirks.md][legacy-quirks] compares each one with the papers and
measures the effect of each fix on the results. [CHANGELOG.md][changelog] lists the fixes under "Fixed".
`tests/legacy_reference.py` keeps the legacy formulas, so the parity tests still compare them with the legacy code.

## Citation

If you use this code, please cite the paper. GitHub also shows a "Cite this repository" button from
[CITATION.cff][citation].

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
[data-readme]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/data/README.md
[future-work]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/future-work.md
[legacy-quirks]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/legacy-quirks.md
[mean-functions]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/mean-functions.md
[license]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/LICENSE
[first-port]: https://github.com/AndrewRLawrence/dp-gp-lvm/pull/3
[svi-bound]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/svi-bound.md
[training-methods]: https://github.com/AndrewRLawrence/dp-gp-lvm/blob/main/docs/training-methods.md
