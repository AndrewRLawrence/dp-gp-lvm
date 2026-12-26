# Experiments

This directory contains the experiments of the paper and of the thesis, with the legacy hyperparameters as defaults. It
also has two new experiments, `hidden_groups` and `cmu_dynamics`. The [README](../README.md#experiments) lists the
commands, and [data/README.md](../data/README.md) lists the data sets. Each command shows its options with `--help`.

The next three sections do not describe `hidden_groups`. That experiment trains each model with the `Estimator` and
three restarts. It adds one line for each result to `results/hidden_groups.jsonl`. If a line with the same options
exists, it does not train the model again.

## Result files

Each experiment writes its results to `results/<experiment>/`: an `.npz` file with the arrays and a `.json` file with
the options. The experiments that show the learned structure also write PDF plots.

If a result exists, the experiment does not run it again. If the options of the existing result are different, the
experiment stops and lists the differences. To replace a result, add `--force`. To keep the two results, give a
different directory with `--output`.

A run with an extension of the paper writes to a directory with the name of the options, for example
`results/synthetic/svi-matern52/`. Thus, it does not change the results of the paper settings.

## Restarts

Each experiment trains one model with the legacy seed by default. The legacy seed is 1 for most experiments, 10 for Frey
faces, and the split seed for the synthetic missing-data runs. With `--restarts N`, the experiment trains `N` models
with consecutive seeds and keeps the model with the lowest final objective. Only that model predicts the missing data.
`--model-seed` sets the first seed. For example, this command trains five models of each type with the seeds 0 to 4:

```bash
uv run python -m experiments.synthetic --variant two-func --restarts 5 --model-seed 0
```

| Key of the result file | Value |
|---|---|
| `restart_seeds`, `restart_objectives` | The seed and the final objective of each restart. |
| `best_seed` | The seed of the model in the file: the model with the lowest final objective. |
| `train_history` | The objective history of this model. |
| `train_opt_time` | The total training time of all restarts, in seconds. |

## Options of the extensions

| Option | Values | Effect |
|---|---|---|
| `--inference` | `collapsed` (default), `svi` | `svi` uses the SVI model for each model of the experiment. |
| `--kernel` | `rbf` (default), `matern52`, `matern32`, `matern12`, `rational-quadratic`, `periodic`, `linear`, `rbf+linear`, `rbf+periodic` | The kernel on the latent space. Other kernels than `rbf` need `--inference svi`. |
| `--likelihood` | `gaussian` (default), `student-t`, `laplace`, `poisson`, `bernoulli`, `beta` | The likelihood. Other likelihoods than `gaussian` need `--inference svi`. The experiment does not standardise the data for `poisson`, `bernoulli`, and `beta`. |
| `--latent-prior` | `standard` (default), `time` | `time` puts a GP prior on the latent space. The row number is the time. `cmu_dynamics` always uses `time`. |
| `--time-kernel` | The values of `--kernel`, and `rbf+rbf`. The default is `matern32`. | The kernel of the `time` prior. |
| `--separate-time-kernels` | - | Each latent dimension has its own hyperparameters of the `time` prior. |
| `--time-mean` | `zero` (default), `constant`, `linear` | The mean function of the `time` prior. |
| `--mean-function` | `zero` (default), `constant`, `linear` | The mean function of the mapping from the latent space to the data. |
| `--sampling`, `--samples`, `--batch-size`, `--inducing` | - | For `--inference svi`: the samples, the mini-batches, and the training of q(U). |
| `--warm-up` | 0 (default) | The number of steps at the start that do not change the group assignments. |

`experiments.synthetic` also has the option `--observation`. It makes counts or binary values from the latent functions
of the synthetic data. These commands are examples:

```bash
uv run python -m experiments.synthetic --variant two-func --inference svi --kernel matern52 --restarts 3
```

```bash
uv run python -m experiments.synthetic --inference svi --observation poisson --likelihood poisson --restarts 3
```

```bash
uv run python -m experiments.frey_faces --variant split --inference svi --likelihood beta
```

## Results

### Hidden groups of observed dimensions

These are the results of `experiments.hidden_groups` with its default options. The columns come from different sources,
and their order is random. The synthetic data have 4 groups of 10 columns. The walkers data have 12 joint angles of each
of 3 walkers, side by side, as if 3 people walk at the same time. All walks are from one person (CMU subject 7), and
each walker has 4 of the 12 walks. Each data set has 120 training rows and 40 test rows. The rows are independent
points, or sequences of 10 rows with the time prior (`--dynamic`).

The models predict missing values of the test rows: one half of the columns, or 4 rows of one group in each sequence.
The error is the root mean squared error of the standardised data, and the log density is the mean for each value. Each
value is the mean ± standard error of 5 data sets. The simple prediction is the mean of the training data with the
variance 1. For the error in a gap, it is the linear interpolation of the column.

| Data | Missing values | Score | Bayesian GP-LVM | MRD, random groups | MRD, true groups | DP-GP-LVM | Simple prediction |
|---|---|---|---:|---:|---:|---:|---:|
| Synthetic | Half of the columns | Error | 0.70 ± 0.03 | 0.63 ± 0.03 | 0.37 ± 0.03 | 0.40 ± 0.06 | 1.04 ± 0.01 |
| Synthetic | Half of the columns | Log density | −1.08 ± 0.05 | −0.97 ± 0.06 | −0.51 ± 0.10 | −0.55 ± 0.19 | −1.46 ± 0.01 |
| Synthetic | Half of the columns, time prior | Error | 0.87 ± 0.07 | 0.78 ± 0.04 | 0.41 ± 0.09 | 0.41 ± 0.10 | 1.11 ± 0.03 |
| Synthetic | Half of the columns, time prior | Log density | −2.71 ± 0.42 | −2.34 ± 0.28 | −0.85 ± 0.65 | −0.85 ± 0.65 | −1.54 ± 0.04 |
| Synthetic | A gap in one group, time prior | Error | 0.68 ± 0.03 | 0.67 ± 0.07 | 0.26 ± 0.02 | 0.27 ± 0.03 | 0.54 ± 0.03 |
| Synthetic | A gap in one group, time prior | Log density | −1.77 ± 0.24 | −1.93 ± 0.47 | 0.01 ± 0.08 | 0.02 ± 0.08 | −1.54 ± 0.06 |
| Walkers | Half of the columns | Error | 0.96 ± 0.04 | 0.94 ± 0.04 | 0.90 ± 0.03 | 0.83 ± 0.06 | 1.10 ± 0.01 |
| Walkers | Half of the columns | Log density | −1.44 ± 0.05 | −1.42 ± 0.07 | −1.80 ± 0.15 | −1.66 ± 0.20 | −1.52 ± 0.01 |
| Walkers | Half of the columns, time prior | Error | 1.07 ± 0.03 | 1.06 ± 0.05 | 0.86 ± 0.08 | 0.86 ± 0.08 | 1.08 ± 0.05 |
| Walkers | Half of the columns, time prior | Log density | −2.23 ± 0.11 | −2.42 ± 0.25 | −2.36 ± 0.53 | −3.53 ± 0.70 | −1.51 ± 0.06 |
| Walkers | A gap in one group, time prior | Error | 0.96 ± 0.06 | 0.86 ± 0.07 | 0.72 ± 0.04 | 0.79 ± 0.07 | 0.68 ± 0.03 |
| Walkers | A gap in one group, time prior | Log density | −1.93 ± 0.17 | −1.76 ± 0.25 | −1.47 ± 0.24 | −1.91 ± 0.37 | −1.53 ± 0.08 |

- The DP-GP-LVM does not know the groups. On the synthetic data, its error is about one half of the error of the
  Bayesian GP-LVM, and near to the error of MRD with the true groups. MRD with random groups is much worse. The adjusted
  Rand index of the groups that the DP-GP-LVM found is 0.81 ± 0.14, and 0.98 ± 0.01 with the time prior. On one data set
  without the time prior, it is only 0.26.
- On the walkers, the DP-GP-LVM has a lower error than the Bayesian GP-LVM in 14 of the 15 comparisons, but a higher log
  density in only 6. Its groups agree only in part with the walkers: the index is 0.48 ± 0.06, and 0.43 ± 0.09 with the
  time prior.
- On the walkers, the models are too confident. The log density of the DP-GP-LVM is lower than that of the simple
  prediction in the three tests. With the time prior, this is also the case for almost all results of the other models.
  Linear interpolation has the lowest error in the gaps.
- The DP-GP-LVM also uses `refine`, so its best model has more training steps. On the data without the time prior, this
  is not the cause of the differences. With the same number of steps in each restart (2100), the mean errors of the
  other models changed by less than 0.011.
- The objectives of the DP-GP-LVM and of the other models are not comparable
  ([numerical notes](../README.md#numerical-notes)).

### Two groups of synthetic data

These are the results of `experiments.synthetic --variant two-func --restarts 3 --model-seed 0` (paper Fig. 3,
`N = 100`, `D = 30`, 1500 steps). The objective of an SVI model is the result of `evaluate()`. Compare the objectives of
one model only ([numerical notes](../README.md#numerical-notes)).

| Model | Options | Best objective | DP groups of the best restart |
|---|---|---:|---|
| DP-GP-LVM | Collapsed | 3585.0 | One group with 29 of the 30 dimensions |
| DP-GP-LVM | `--inference svi` | 1617.4 | One group |
| DP-GP-LVM | `--inference svi --kernel rational-quadratic` | 1909.9 | The two true groups |
| DP-GP-LVM | `--inference svi --kernel matern52` | 2113.0 | The two true groups |
| DP-GP-LVM | `--inference svi --samples 16` | 1572.6 | One group |
| DP-GP-LVM | `--inference svi --sampling fresh` | 3631.6 | One group with 29 of the 30 dimensions |
| DP-GP-LVM | `--inference svi --sampling fresh --iterations 6000` | 3588.2 | 29 of the 30 dimensions are correct |
| DP-GP-LVM | `--inference svi --sampling fresh --kernel matern52` | 4352.5 | One group |
| Bayesian GP-LVM | Collapsed | 3423.9 | - |
| Bayesian GP-LVM | `--inference svi` | 3123.9 | - |
| Bayesian GP-LVM | `--inference svi --sampling fresh` | 3519.5 | - |

- With fixed samples and `"adam-lbfgs"`, the objective is much lower than with new samples and Adam, also after 6000
  steps. Thus, fixed samples are the default.
- The three collapsed restarts stop in local optima. With the parameters of the best SVI model, the collapsed objective
  is 1607.4.
- Three restarts are not sufficient to find the groups. With the seeds 0 to 9, 2 collapsed runs and 5 SVI runs find the
  true groups. [docs/training-methods.md](../docs/training-methods.md) gives the methods that find them more frequently.

### A walk with swapped legs

`experiments.cmu_swapped_legs` trains the DP-GP-LVM on a normal walk and then the same walk with swapped legs
(supplemental Fig. 2). Thus, each pose of the upper body has two configurations of the legs. In each of the three runs,
one latent dimension separates the two walks: its values in the two walks do not overlap. In each other used dimension,
the means of the two walks are almost equal: their distance is less than 0.1 standard deviations. The ranks in the table
are those of the dimension that separates the walks:

| Options | Seeds | Used latent dimensions | Rank by the effect on the predictions | Rank by the mean ARD weight |
|---|---|---:|---:|---:|
| Default | 1 | 7 | 3 | 5 |
| `--optimiser legacy`, as in the original code | 1 and 2 | 6 | 2 | 5 and 4 |

The ARD weight of this dimension is small because its effect is almost linear. The figure of the paper shows the three
dimensions with the largest ARD weights, so it does not show this dimension
([errata](../docs/errata/dp-gp-lvm-errata.pdf)). The plot of the experiment shows the three dimensions with the largest
effect.

### Interpolation and forecast of a walk

These are the results of `experiments.cmu_dynamics` for the 12 walks of CMU subject 7, with 56 joint angles. The models
have the time prior. They predict 8 frames in a gap and the 16 last frames from their times only. This command gives one
of the 24 runs:

```bash
uv run python -m experiments.cmu_dynamics --sequence 1 --frame-step 3 --horizon 16 --time-kernel rbf --model-seed 11
```

The error is the root mean squared error of the standardised joint angles, and the log density is the mean for each
value. Each value is the mean of the 12 walks. The number in parentheses is the number of walks on which the DP-GP-LVM
is better. The difference has its standard error.

| Frames | Score | `--time-kernel` | Bayesian GP-LVM | DP-GP-LVM | Difference |
|---|---|---|---:|---:|---:|
| Gap | Error | `rbf` | 0.474 | 0.421 (11) | −0.054 ± 0.010 |
| Gap | Error | `rbf+periodic` | 0.483 | 0.436 (10) | −0.047 ± 0.014 |
| Gap | Log density | `rbf` | −0.71 | −0.16 (12) | +0.55 ± 0.07 |
| Gap | Log density | `rbf+periodic` | −0.73 | −0.29 (11) | +0.44 ± 0.14 |
| Last frames | Error | `rbf` | 1.166 | 1.063 (8) | −0.103 ± 0.044 |
| Last frames | Error | `rbf+periodic` | 1.158 | 1.041 (11) | −0.118 ± 0.029 |
| Last frames | Log density | `rbf` | −1.78 | −1.56 (9) | +0.22 ± 0.11 |
| Last frames | Log density | `rbf+periodic` | −2.25 | −2.31 (7) | −0.06 ± 0.31 |

- With the same time prior, the DP-GP-LVM predicts the gap better than the Bayesian GP-LVM on almost all walks. The two
  models are better than linear interpolation, which has an error of 0.527.
- The forecast is difficult. An error of 1 is one standard deviation of the training data. The mean of the training data
  has an error of 1.387 and a log density of −1.95. With the periodic part, the models are too confident: their log
  density is lower than this value.
- All walks are from one person, and each model has one run for each walk and each time kernel.
- The default command uses walk 1, each fourth frame, and a Matérn time kernel. The errors of the gap and of the last 8
  frames are 0.486 and 0.700 for the DP-GP-LVM, and 0.640 and 0.860 for the Bayesian GP-LVM. With
  `--time-kernel rbf+periodic`, the two models find a period of approximately 130 frames of the recording. This is the
  cycle of the walk, 1.1 seconds. But in the runs of the table, the two models did not find the cycle of the walks 3, 5,
  6, and 7.

[docs/mean-functions.md](../docs/mean-functions.md#forecast-of-a-walk) gives the results with a linear mean in the time
prior.

### Three time priors

These results compare three priors on the time, for the same models and data:

- **One kernel**: all latent dimensions share one RBF kernel (`--time-kernel rbf`).
- **A sum**: all latent dimensions share one sum of two RBF kernels, for slow and fast changes
  (`--time-kernel rbf+rbf`).
- **Separate kernels**: each latent dimension has its own RBF kernel (`--time-kernel rbf --separate-time-kernels`).

One shared kernel stays the default of `GPPrior`. The separate kernels gave a lower objective on almost all data sets.
But on most of the real walks, their predictions were worse. They gave better predictions for synthetic sequences with
different speeds, if the rows had no observed value, and for one walk of a different person.

**The walks.** The table has the 12 walks of the [section above](#interpolation-and-forecast-of-a-walk), with the same
settings. This command gives one of the runs:

```bash
uv run python -m experiments.cmu_dynamics --frame-step 3 --horizon 16 --model-seed 11 \
  --time-kernel rbf --separate-time-kernels
```

Each value is the mean of the walks. The number in parentheses is the number of walks on which the prior is better than
one kernel. The difference is the value of the separate kernels minus that of one kernel, with its standard error. The
last column has the number of walks on which each of the three priors is the best one. The other tables of this section
have the same columns.

| Model | Score | One kernel | A sum | Separate kernels | Difference | Best prior |
|---|---|---:|---:|---:|---:|---:|
| Bayesian GP-LVM | Objective | 3305 | 3261 (10) | 2699 (12) | −606 ± 82 | 0 / 0 / 12 |
| Bayesian GP-LVM | Gap, error | 0.475 | 0.507 (5) | 0.695 (1) | +0.221 ± 0.042 | 7 / 4 / 1 |
| Bayesian GP-LVM | Gap, log density | −0.71 | −0.75 (4) | −0.92 (3) | −0.20 ± 0.08 | 6 / 3 / 3 |
| Bayesian GP-LVM | Last frames, error | 1.162 | 1.230 (5) | 1.284 (3) | +0.122 ± 0.042 | 6 / 3 / 3 |
| Bayesian GP-LVM | Last frames, log density | −1.76 | −1.98 (5) | −1.84 (6) | −0.08 ± 0.08 | 4 / 4 / 4 |
| Bayesian GP-LVM | Last frames, error of the columns with a trend | 1.353 | 1.367 (6) | 1.051 (11) | −0.302 ± 0.077 | 1 / 1 / 10 |
| DP-GP-LVM | Objective | −112 | −117 (7) | −315 (12) | −202 ± 28 | 0 / 0 / 12 |
| DP-GP-LVM | Gap, error | 0.423 | 0.428 (4) | 0.447 (2) | +0.024 ± 0.009 | 6 / 4 / 2 |
| DP-GP-LVM | Gap, log density | −0.16 | −0.17 (4) | −0.40 (3) | −0.24 ± 0.12 | 6 / 3 / 3 |
| DP-GP-LVM | Last frames, error | 1.065 | 1.060 (8) | 1.148 (3) | +0.083 ± 0.033 | 3 / 7 / 2 |
| DP-GP-LVM | Last frames, log density | −1.52 | −1.61 (6) | −1.65 (5) | −0.13 ± 0.10 | 5 / 3 / 4 |
| DP-GP-LVM | Last frames, error of the columns with a trend | 1.118 | 1.077 (7) | 0.849 (10) | −0.269 ± 0.075 | 1 / 1 / 10 |

- The objective of the separate kernels is lower on each walk, for the two models. But the errors in the gap and in the
  last frames are higher on most walks. Thus, a lower objective does not show better predictions here.
- The forecast of the columns with a trend, for example the forward position, is the exception. There, the separate
  kernels are the best prior on 10 of the 12 walks for each model.
- The sum of two kernels gives no clear gain on these data.
- The learned length scales of the Bayesian GP-LVM on five walks (1, 3, 5, 7, and 10) show a cause of the larger error
  in the gap. With the separate kernels, one latent dimension has a length scale of only 1.1 to 1.7 rows on four of
  these walks. Such a dimension cannot fill a gap of 8 rows, and the error increased by 0.19 to 0.42. On walk 10, the
  shortest length scale is 2.9 rows, and the error increased by only 0.03. The shared kernel has a length scale of 4 to
  28 rows on the five walks.
- More restarts do not change the conclusion. With `--restarts 3`, the separate kernels of the Bayesian GP-LVM have an
  error of 0.608 in the gap and 1.270 in the last frames. One kernel has 0.479 and 1.197, and it is better on 10 and 7
  of the 12 walks. The differences of the log density are not clear: −0.07 ± 0.07 and +0.01 ± 0.09.
- The means for one kernel are not exactly those of the section above, because rounding errors change the end of the
  training. All walks are from one person, and each model of the table has one run for each walk and each prior.

**Hidden groups.** These are the results of `experiments.hidden_groups --dynamic` for MRD with the true groups on 10
data sets of each type. The walkers and the data with equal speeds are those of the
[first section](#hidden-groups-of-observed-dimensions). In the data with different speeds (`--data synthetic-speeds`),
the length scales of the four groups are 1.5, 3, 8, and 20 rows, and that of the shared latent dimension is 5 rows. With
equal speeds, all of them are 4 rows. This command trains MRD with the separate kernels:

```bash
uv run python -m experiments.hidden_groups --data synthetic-speeds --dynamic --separate-time-kernels \
  --models mrd_true --seeds 0 1 2 3 4 5 6 7 8 9
```

| Data | Score | One kernel | A sum | Separate kernels | Difference | Best prior |
|---|---|---:|---:|---:|---:|---:|
| Walkers | Objective | 3625 | 3543 (10) | 3497 (10) | −128 ± 15 | 0 / 2 / 8 |
| Walkers | Gap, error | 0.78 | 0.78 (7) | 0.84 (5) | +0.06 ± 0.04 | 3 / 6 / 1 |
| Walkers | Gap, log density | −1.69 | −1.53 (6) | −1.67 (5) | +0.02 ± 0.14 | 3 / 5 / 2 |
| Walkers | Half of the columns, error | 0.90 | 0.92 (4) | 0.92 (4) | +0.02 ± 0.03 | 4 / 4 / 2 |
| Walkers | Half of the columns, log density | −2.46 | −2.65 (4) | −2.78 (4) | −0.31 ± 0.16 | 4 / 4 / 2 |
| Different speeds | Objective | 1728 | 1525 (9) | 1176 (10) | −552 ± 30 | 0 / 0 / 10 |
| Different speeds | Gap, error | 0.49 | 0.48 (6) | 0.51 (5) | +0.02 ± 0.06 | 3 / 4 / 3 |
| Different speeds | Gap, log density | −0.78 | −0.63 (6) | −0.63 (6) | +0.14 ± 0.22 | 3 / 4 / 3 |
| Different speeds | Half of the columns, error | 0.54 | 0.52 (5) | 0.51 (6) | −0.03 ± 0.03 | 3 / 2 / 5 |
| Different speeds | Half of the columns, log density | −1.30 | −1.14 (6) | −1.34 (5) | −0.04 ± 0.24 | 4 / 3 / 3 |
| Equal speeds | Objective | 1215 | 1012 (10) | 1090 (9) | −124 ± 26 | 0 / 10 / 0 |
| Equal speeds | Gap, error | 0.34 | 0.32 (6) | 0.38 (4) | +0.04 ± 0.03 | 3 / 5 / 2 |
| Equal speeds | Gap, log density | −0.31 | −0.11 (9) | −0.46 (4) | −0.15 ± 0.11 | 1 / 7 / 2 |
| Equal speeds | Half of the columns, error | 0.42 | 0.40 (8) | 0.43 (4) | +0.01 ± 0.01 | 0 / 8 / 2 |
| Equal speeds | Half of the columns, log density | −0.77 | −0.67 (6) | −0.74 (6) | +0.04 ± 0.14 | 2 / 5 / 3 |

- On the real walkers, the separate kernels are also not better than one kernel: they have the lowest objective on 8 of
  the 10 data sets, but the lowest error in the gap on only one.
- With different speeds, the objective is much lower, but the errors are not clearly different. The sequences have only
  10 rows, and the models also use the observed columns of the same rows.
- With equal speeds, the separate kernels bring no gain. The sum has the lowest objective on each of these data sets.

The DP-GP-LVM does not know the groups (`--models dp_gp_lvm`). The table has 5 data sets of each type:

| Data | Score | One kernel | A sum | Separate kernels | Difference | Best prior |
|---|---|---:|---:|---:|---:|---:|
| Walkers | Objective | 3026 | 3102 (2) | 2843 (5) | −184 ± 54 | 0 / 1 / 4 |
| Walkers | Gap, error | 0.77 | 0.80 (2) | 0.84 (2) | +0.08 ± 0.08 | 2 / 1 / 2 |
| Walkers | Gap, log density | −1.63 | −1.88 (1) | −2.78 (1) | −1.15 ± 0.87 | 3 / 1 / 1 |
| Walkers | Half of the columns, error | 0.88 | 0.89 (2) | 0.85 (4) | −0.03 ± 0.02 | 1 / 2 / 2 |
| Walkers | Half of the columns, log density | −3.68 | −3.48 (3) | −3.40 (3) | +0.27 ± 0.32 | 2 / 2 / 1 |
| Walkers | Adjusted Rand index | 0.45 | 0.36 (1) | 0.47 (2) | +0.02 ± 0.06 | 2 / 1 / 2 |
| Different speeds | Objective | 1985 | 1674 (5) | 1311 (5) | −674 ± 116 | 0 / 0 / 5 |
| Different speeds | Gap, error | 0.58 | 0.51 (5) | 0.59 (3) | +0.01 ± 0.10 | 0 / 3 / 2 |
| Different speeds | Gap, log density | −1.52 | −0.87 (5) | −1.01 (3) | +0.51 ± 0.54 | 0 / 2 / 3 |
| Different speeds | Half of the columns, error | 0.55 | 0.51 (4) | 0.53 (3) | −0.02 ± 0.07 | 1 / 2 / 2 |
| Different speeds | Half of the columns, log density | −1.44 | −1.13 (3) | −1.64 (2) | −0.20 ± 0.43 | 2 / 1 / 2 |
| Different speeds | Adjusted Rand index | 0.74 | 0.79 (3) | 0.89 (3) | +0.15 ± 0.07 | 2 / 0 / 3 |

- The separate kernels have a lower objective than one kernel on each data set, but no clear difference in the
  predictions. On the walkers, the error in the gap is lower on 2 of the 5 data sets.
- With different speeds, the groups agree better with the true groups in the mean, but on only 3 of the 5 data sets.
  These are too few data sets for a conclusion.

**Rows without observed values.** This test uses the same synthetic data with different speeds, but with 4 sequences of
40 rows. MRD with the true groups predicts two gaps of 3 rows and the last 3 rows of each sequence from their times
only. The table has the means of 10 data sets. The test is not an option of `experiments.hidden_groups`.

| Score | One kernel | A sum | Separate kernels | Difference | Best prior |
|---|---:|---:|---:|---:|---:|
| Objective | 1843 | 1537 (10) | 1120 (10) | −723 ± 45 | 0 / 0 / 10 |
| Gaps, error | 0.46 | 0.42 (8) | 0.39 (9) | −0.07 ± 0.03 | 1 / 2 / 7 |
| Gaps, log density | −0.43 | −0.28 (8) | −0.11 (10) | +0.32 ± 0.05 | 0 / 0 / 10 |
| Last rows, error | 0.65 | 0.61 (8) | 0.56 (10) | −0.09 ± 0.01 | 0 / 1 / 9 |
| Last rows, log density | −0.71 | −0.66 (8) | −0.49 (10) | +0.22 ± 0.02 | 0 / 0 / 10 |

- Here, the separate kernels are the best prior for almost all data sets and scores, and the sum is the second best.
- The models with separate kernels find the true length scales. On the 8 data sets with 5 used latent dimensions, the
  learned values for 1.5, 3, 5, 8, and 20 rows are 1.5 to 1.9, 3.3 to 3.9, 4.6 to 5.5, 9 to 11, and 25 to 43. The other
  four latent dimensions have a very long length scale, so they are constant. The shared kernel has a length scale of
  3.0 to 4.1 rows.

**The first length scales.** All separate kernels start with the same length scale, one tenth of the range of the times.
A test on other data compared this start with two others. These have length scales from 1/20 to 1/2 of the range, with
the shortest or the longest one for the first principal component. The data were 4 data sets of `synthetic-speeds` (MRD)
and 4 parts of the normal walk of CMU subject 35 (Bayesian GP-LVM). Each model had three restarts. The values are means:

| First length scales | Synthetic: objective | Error in the gap | Error, half of the columns | Walk: objective | Error in the gap | Error, last frames |
|---|---:|---:|---:|---:|---:|---:|
| One shared kernel, for comparison | 1731 | 0.76 | 0.52 | −1724 | 0.62 | 1.05 |
| Equal (default) | 1226 | 0.67 | 0.56 | −2429 | 0.32 | 0.88 |
| The shortest one first | 1261 | 0.65 | 0.58 | −2353 | 0.29 | 0.81 |
| The longest one first | 1220 | 0.81 | 0.60 | −1776 | 0.26 | 1.15 |

- The default stays the simplest start. With the shortest length scale first, three of the four errors are lower by 0.02
  to 0.07, but the two objectives are higher. This is not a clear gain on only 8 data sets.
- On this walk, the separate kernels predict better than one kernel: the two errors are lower for each of the 4 parts.
  This is different from the walks of subject 7. But the parts are different frames of the same walk, so this is only
  one more walk.
- The two kernels of the sum start with 1/20 and 1/5 of the range. Of three starts on the same data, this one had the
  lowest mean objective.
