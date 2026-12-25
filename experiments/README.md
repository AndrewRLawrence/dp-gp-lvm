# Experiments

This directory contains the experiments of the paper and of the thesis, with the legacy hyperparameters as defaults. It
also has two new experiments, `hidden_groups` and `cmu_dynamics`. The [README](../README.md#experiments) lists the
commands, and [data/README.md](../data/README.md) lists the data sets. Each command shows its options with `--help`.

The next three sections do not describe `hidden_groups`. That experiment trains each model with the `Estimator` and three
restarts. It adds one line for each result to `results/hidden_groups.jsonl`. If a line with the same options exists, it
does not train the model again.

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
| `--time-kernel` | The values of `--kernel`. The default is `matern32`. | The kernel of the `time` prior. |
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

### Two groups of synthetic data

These are the results of `experiments.synthetic --variant two-func --restarts 3 --model-seed 0` (paper Fig. 3,
`N = 100`, `D = 30`, 1500 steps). The objective of an SVI model is the result of `evaluate()`.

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

### Interpolation and forecast of a walk

These are the results of `experiments.cmu_dynamics` (CMU subject 7, sequence 1, each fourth frame: 63 training frames
and 56 joint angles). The models predict 8 frames in a gap and the 8 last frames from their times only. The values are
the root mean squared errors of the standardised joint angles.

| Prediction | Gap | Last frames |
|---|---:|---:|
| DP-GP-LVM, `--time-kernel matern32` (default) | 0.527 | 0.886 |
| DP-GP-LVM, `--time-kernel rbf` | 0.421 | 0.640 |
| DP-GP-LVM, `--time-kernel rbf+periodic` | 0.395 | 0.645 |
| DP-GP-LVM, `--time-kernel rbf+periodic --inference svi --kernel matern52` | 0.406 | 0.565 |
| Bayesian GP-LVM, `--time-kernel matern32` (default) | 0.513 | 0.985 |
| Bayesian GP-LVM, `--time-kernel rbf` | 0.418 | 0.819 |
| Bayesian GP-LVM, `--time-kernel rbf+periodic` | 0.400 | 0.613 |
| Bayesian GP-LVM, `--time-kernel rbf+periodic --inference svi --kernel matern52` | 0.402 | 0.603 |
| Linear interpolation of the adjacent training frames | 0.787 | 1.110 |
| Mean of the training data | 1.085 | 0.976 |

The time prior helps the interpolation with each time kernel. The forecast depends on the time kernel. With the periodic
part, the Bayesian GP-LVM finds a period of 32.7 frames, or 1.1 seconds, for the cycle of the walk.
[docs/mean-functions.md](../docs/mean-functions.md) gives the results for 12 walks.
