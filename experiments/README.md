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

### Hidden groups of observed dimensions

These are the results of `experiments.hidden_groups` for two types of data. The columns come from different sources, and
their order is random. The synthetic data have 4 groups of 10 columns. Each group is a function of one latent dimension
of its own and of one latent dimension that all groups share. The walkers data have 12 joint angles of each of 3
walkers, side by side, as if 3 people walk at the same time. All walks are from one person (CMU subject 7), and each
walker has 4 of the 12 walks. [The next section](#walks-of-different-people) has the results for the third type of data.
Each data set has 120 training rows and 40 test rows. The rows are independent points, or sequences of 10 rows with the
time prior (`--dynamic`). Thus, the data with the time prior and the data without it are different. Do not compare their
errors.

The models predict missing values of the test rows: one half of the columns, or 4 rows of one group in each sequence.
The error is the root mean squared error of the standardised data, and the log density is the mean for each value. Each
value is the mean ± standard error of 5 data sets.

"MRD, clusters" has clusters of the columns as its views, from their correlations in the training data. The last two
methods have no latent space. The GP on the time has a covariance matrix between the columns. Without the time prior, it
is a Gaussian distribution of the rows. The simple prediction is the mean of the training data with the variance 1. For
the error in a gap, it is the linear interpolation of the column.

| Data | Missing values | Score | Bayesian GP-LVM | MRD, random groups | MRD, clusters | MRD, true groups | DP-GP-LVM | GP on the time | Simple prediction |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Synthetic | Half of the columns | Error | 0.70 ± 0.03 | 0.63 ± 0.03 | 0.48 ± 0.03 | 0.37 ± 0.03 | 0.40 ± 0.06 | 0.71 ± 0.03 | 1.04 ± 0.01 |
| Synthetic | Half of the columns | Log density | −1.08 ± 0.05 | −0.97 ± 0.06 | −0.74 ± 0.14 | −0.51 ± 0.10 | −0.55 ± 0.19 | −1.05 ± 0.03 | −1.46 ± 0.01 |
| Synthetic | Half of the columns, time prior | Error | 0.87 ± 0.07 | 0.78 ± 0.04 | 0.65 ± 0.10 | 0.41 ± 0.09 | 0.41 ± 0.10 | 0.86 ± 0.05 | 1.11 ± 0.03 |
| Synthetic | Half of the columns, time prior | Log density | −2.71 ± 0.42 | −2.34 ± 0.28 | −1.61 ± 0.52 | −0.85 ± 0.65 | −0.85 ± 0.65 | −1.30 ± 0.08 | −1.54 ± 0.04 |
| Synthetic | A gap in one group, time prior | Error | 0.68 ± 0.03 | 0.67 ± 0.07 | 0.47 ± 0.07 | 0.26 ± 0.02 | 0.27 ± 0.03 | 0.49 ± 0.02 | 0.54 ± 0.03 |
| Synthetic | A gap in one group, time prior | Log density | −1.77 ± 0.24 | −1.93 ± 0.47 | −0.80 ± 0.24 | 0.01 ± 0.08 | 0.02 ± 0.08 | −0.68 ± 0.05 | −1.54 ± 0.06 |
| Walkers | Half of the columns | Error | 0.96 ± 0.04 | 0.94 ± 0.04 | 0.86 ± 0.04 | 0.90 ± 0.03 | 0.83 ± 0.06 | 0.86 ± 0.04 | 1.10 ± 0.01 |
| Walkers | Half of the columns | Log density | −1.44 ± 0.05 | −1.42 ± 0.07 | −1.79 ± 0.18 | −1.80 ± 0.15 | −1.66 ± 0.20 | −1.22 ± 0.05 | −1.52 ± 0.01 |
| Walkers | Half of the columns, time prior | Error | 1.07 ± 0.03 | 1.06 ± 0.05 | 0.88 ± 0.08 | 0.86 ± 0.08 | 0.86 ± 0.08 | 0.92 ± 0.07 | 1.08 ± 0.05 |
| Walkers | Half of the columns, time prior | Log density | −2.23 ± 0.11 | −2.42 ± 0.25 | −2.76 ± 0.28 | −2.36 ± 0.53 | −3.53 ± 0.70 | −1.31 ± 0.05 | −1.51 ± 0.06 |
| Walkers | A gap in one group, time prior | Error | 0.96 ± 0.06 | 0.86 ± 0.07 | 0.79 ± 0.07 | 0.72 ± 0.04 | 0.79 ± 0.07 | 0.66 ± 0.05 | 0.68 ± 0.03 |
| Walkers | A gap in one group, time prior | Log density | −1.93 ± 0.17 | −1.76 ± 0.25 | −1.64 ± 0.36 | −1.47 ± 0.24 | −1.91 ± 0.37 | −0.91 ± 0.08 | −1.53 ± 0.08 |

- The DP-GP-LVM does not know the groups. On the synthetic data, its error is near to the error of MRD with the true
  groups. It is about one half of the error of the Bayesian GP-LVM. MRD with random groups is much worse. The DP-GP-LVM
  found the true groups on 8 of the 10 data sets ([table](#the-groups-from-the-ard-weights)).
- MRD with clusters also does not know the groups. On the synthetic data with the time prior, its error is higher than
  that of the DP-GP-LVM on each data set. The groups share a latent dimension, so the correlations do not show them. On
  each of the 10 data sets, some of the clusters have columns of two or more groups. On the walkers, the errors of the
  two models are about the same.
- The fully independent MRD (fi-MRD) of the paper has one view for each column. It also does not know the groups. It is
  not in the table, because it ran only on the synthetic data with the time prior. There, its errors are a little higher
  than those of the DP-GP-LVM on 4 of the 5 data sets. They are 0.44 ± 0.09 for one half of the columns, and 0.30 ± 0.02
  for the gap.
- On the synthetic data, the error of the GP on the time is about two times that of the DP-GP-LVM. This GP can only
  describe linear relations between the columns.
- On the walkers, the DP-GP-LVM has a lower error than the Bayesian GP-LVM in 14 of the 15 comparisons. But it has a
  higher log density in only 6. Its groups agree only in part with the walkers.
- On the walkers, the models are too confident. The log density of the DP-GP-LVM is lower than that of the simple
  prediction in the three tests. With the time prior, this is also the case for almost all results of the other models.
  The GP on the time has the highest log density in the three tests, and the lowest error in the gaps.
- The DP-GP-LVM also uses `refine`, so its best model has 2100 training steps, not 600. On the data without the time
  prior, this is not the cause of the differences. A test gave 2100 steps to each restart of the Bayesian GP-LVM and of
  MRD with the random and the true groups. Their mean errors changed by less than 0.011.
- The objectives of the DP-GP-LVM and of the other models are not comparable
  ([numerical notes](../README.md#numerical-notes)).

### Walks of different people

These are the results of `experiments.hidden_groups --data people` for the seeds 0 to 7. Each data set has the walks of
3 subjects of the CMU database, side by side. There are 12 columns of joint positions for each subject, and the order of
the columns is random. The 8 data sets use each of the 24 subjects once. The subjects walked alone, and each sequence
starts at a random row of a walk. Thus, the subjects are independent sources, and they are the true groups. The test
rows come from the last 30% of each walk.

The missing values and the methods are those of the previous section. The test also measures new combinations. In a new
combination, one subject has the pose of one training row, and the other two have the pose of a different training row.
The model must make this row from a latent point:

- **Separate** (`combination_rmse`): the values of the first row in the latent dimensions of the one subject, and of the
  second row in all others. A latent dimension belongs to the subject on whose columns it has the largest effect. The
  error is low only if the subjects have different latent dimensions.
- **Best point** (`best_combination_rmse`): the latent point with the smallest error, which an optimisation finds. The
  error is low if there is a latent point from which the model can make this row.

Each value is the mean ± standard error of the 8 data sets. With the time prior:

| Test | Score | Bayesian GP-LVM | MRD, random groups | fi-MRD | MRD, clusters | MRD, true groups | DP-GP-LVM | GP on the time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Groups | Adjusted Rand index | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.87 ± 0.03 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.94 ± 0.03 | - |
| New combinations, separate | Error | 0.70 ± 0.03 | 0.53 ± 0.05 | 0.15 ± 0.01 | 0.08 ± 0.01 | 0.08 ± 0.01 | 0.10 ± 0.02 | - |
| New combinations, best point | Error | 0.27 ± 0.02 | 0.24 ± 0.02 | 0.11 ± 0.01 | 0.06 ± 0.01 | 0.05 ± 0.01 | 0.07 ± 0.02 | - |
| Half of the columns | Error | 0.87 ± 0.08 | 0.93 ± 0.12 | 0.68 ± 0.13 | 0.64 ± 0.12 | 0.70 ± 0.15 | 0.67 ± 0.11 | 0.71 ± 0.06 |
| Half of the columns | Log density | −8.74 ± 1.41 | −11.19 ± 1.83 | −9.48 ± 2.27 | −10.96 ± 2.21 | −15.02 ± 3.56 | −14.09 ± 2.93 | −1.09 ± 0.12 |
| A gap in one subject | Error | 0.51 ± 0.05 | 0.50 ± 0.05 | 0.39 ± 0.05 | 0.46 ± 0.08 | 0.43 ± 0.05 | 0.44 ± 0.05 | 0.21 ± 0.02 |
| A gap in one subject | Log density | −2.47 ± 0.26 | −2.60 ± 0.24 | −1.77 ± 0.39 | −5.76 ± 3.13 | −5.67 ± 1.84 | −3.90 ± 1.18 | 0.32 ± 0.09 |

Without the time prior:

| Test | Score | Bayesian GP-LVM | MRD, random groups | fi-MRD | MRD, clusters | MRD, true groups | DP-GP-LVM | GP on the time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Groups | Adjusted Rand index | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.89 ± 0.02 | 0.96 ± 0.02 | 1.00 ± 0.00 | 0.92 ± 0.04 | - |
| New combinations, separate | Error | 0.40 ± 0.03 | 0.25 ± 0.02 | 0.12 ± 0.02 | 0.12 ± 0.03 | 0.08 ± 0.02 | 0.11 ± 0.03 | - |
| New combinations, best point | Error | 0.27 ± 0.02 | 0.19 ± 0.02 | 0.10 ± 0.02 | 0.11 ± 0.03 | 0.08 ± 0.01 | 0.10 ± 0.02 | - |
| Half of the columns | Error | 0.63 ± 0.06 | 0.59 ± 0.05 | 0.51 ± 0.05 | 0.55 ± 0.06 | 0.55 ± 0.06 | 0.54 ± 0.06 | 0.61 ± 0.05 |
| Half of the columns | Log density | −1.13 ± 0.15 | −1.36 ± 0.26 | −2.40 ± 0.57 | −6.25 ± 1.25 | −8.89 ± 1.53 | −5.50 ± 0.97 | −0.82 ± 0.08 |

- **Groups.** The index compares the subjects with the groups from the ARD weights of each trained model
  ([next section](#the-groups-from-the-ard-weights)). Thus, MRD with clusters can have an index of 1, although it has 6
  to 8 clusters as its views with the time prior. The DP-GP-LVM does not know the subjects. With the time prior, its
  groups are exactly the three subjects on 5 of the 8 data sets. The subjects are the correct groups only because they
  walked alone. The legs of two people who walk in step depend on each other
  ([results](../docs/future-work.md#real-data-with-known-groups)).
- **New combinations.** The Bayesian GP-LVM has only one set of ARD weights, so one latent dimension can have an effect
  on more than one subject. With the time prior, its error is 7.0 times that of the DP-GP-LVM, and 3.6 times at the best
  points. On the 5 data sets on which the DP-GP-LVM found the subjects, it is as good as MRD with the true groups.
  There, the separate errors are 0.086 and 0.084. On the 3 others, its error is higher: 0.125, compared with 0.067 for
  MRD with the true groups.
- **Missing values.** These results are for the time prior. With half of the columns missing, the DP-GP-LVM has a lower
  error than the Bayesian GP-LVM on 7 of the 8 data sets. Its error is also lower than that of the GP on the time on 7
  of the 8. The data set with the seed 7 is difficult for each model: the last part of one walk is very different from
  the first part. In a gap of one subject, the other subjects give no information about the missing values. There, the
  GP on the time has a lower error than each latent variable model on 7 of the 8 data sets. On the other one, the fi-MRD
  is equally good. Linear interpolation (0.34 ± 0.02) also has a lower mean error than each latent variable model.
- **MRD without the true groups.** The fi-MRD and MRD with clusters also do not know the subjects. Their errors of the
  missing values are about the same as those of the DP-GP-LVM, or lower. MRD with clusters also makes the new
  combinations equally well. The fi-MRD makes them less well with the time prior. Its separate error is higher than that
  of the DP-GP-LVM on 7 of the 8 data sets. Without the time prior, the two are equally good. With the time prior, no
  cluster has columns of two subjects, so the correlations show the subjects. This is not so for the synthetic data of
  the previous section.
- **Log density.** All latent variable models are too confident. With the time prior, their log densities are below
  those of the GP on the time on each data set. Most of them are also below −1.5, approximately the value of the simple
  prediction. With half of the columns missing, the DP-GP-LVM seldom has a higher log density than the Bayesian GP-LVM.
  With the time prior, this occurs on 2 of the 8 data sets, and without it on 0. The numbers are the same for the
  comparison with the fi-MRD. One cause is that the test rows come from a later part of the walks
  ([more steps and the errors on new rows](../docs/training-methods.md#more-steps-and-the-errors-on-new-rows)).
- **Training steps.** The best DP-GP-LVM has 2100 training steps, and each other model has 600. With 1500 more steps,
  the mean separate error of the fi-MRD changed from 0.15 to 0.14 with the time prior. The error of the DP-GP-LVM was
  lower on 7 of the 8 data sets. In an earlier test, all models had 2100 steps
  ([other data sets](#more-tests-with-the-walks-of-different-people)).
- **Time.** These are the mean times for one data set with the time prior, on one core. The training needed
  approximately 7 minutes for the DP-GP-LVM and 8 minutes for the fi-MRD. Each other model needed less than 3 minutes.

### More tests with the walks of different people

These tests used the time prior, if the text does not say something different. Their code is not in the repository.

- **The latent space.** In this test, each model predicted coordinates of joint positions that were not in its data, for
  its training rows. For most of them, the data had a different coordinate of the same joint. The model used its latent
  points and the values of the coordinate in only 10 of the rows. The mean error was 0.44 for the DP-GP-LVM and 0.78 for
  the Bayesian GP-LVM. It was 0.45 to 0.46 for the fi-MRD, MRD with clusters, and MRD with the true groups. With 9
  principal components in place of the latent points, it was 0.61. But with only 3 rows, the principal components were
  better than each model.
- **The walking cycle.** This test predicted the position of each subject in the walking cycle from the latent points.
  The position came from the forward distance between the ankles and its change. The prediction used the 5 nearest rows
  of the other sequences. Each latent dimension was multiplied by the square root of its mean ARD weight for the columns
  of the subject. An error of 0 is a perfect prediction, and 1 is no information. The error was 0.15 for the DP-GP-LVM,
  and 0.13 to 0.14 for the fi-MRD and for MRD with clusters or with the true groups. Thus, these models have a separate
  walking cycle for each subject. For the Bayesian GP-LVM, it was 0.71, because its latent dimensions mix the subjects.
  Its latent points also have the information: a linear prediction from all latent dimensions had an error of 0.39, and
  0.33 for the DP-GP-LVM.
- **New rows.** This test compared 1000 generated rows with 1000 real new combinations of poses from the first 70% of
  the walks. The score is the percentage of the real rows that have a generated row nearer than their fifth nearest real
  row. A different set of real rows had 97%, and the training rows had 25%. For rows from the prior, it was 23% for the
  DP-GP-LVM and 21% for the Bayesian GP-LVM. It was 8% for the fi-MRD and 42% for MRD with the true groups. Thus, rows
  from the prior are not good new rows. In a second version, each group that the model found took its latent values from
  its own training row. Then the scores were 88%, 29%, 84%, and 89%. The DP-GP-LVM was only a little better than the
  fi-MRD (3.5 ± 1.0 percentage points). This version mainly shows if the groups are correct: training rows of the true
  subjects, combined without a model, had 89%.
- **MRD with incorrect groups.** MRD needs views that do not mix the subjects. More than one view for each subject is
  not a problem, as MRD with clusters shows. But in one test, 2 of the 12 columns of each subject were in the view of a
  different subject. The error of the separate new combinations was then 0.27 ± 0.05. In a second test, the views were
  the parts of the body of all subjects: the legs, the arms, and the head with the neck. There, the error was 0.55 ±
  0.06. In the two tests, the objective was higher on each data set than with the subjects as the views.
- **Other data sets.** An earlier test used 16 other data sets of the same 24 subjects. One half of the columns was
  missing in the first 5 rows of each test sequence, and the other half in the last 5 rows. All models had 1500 more
  steps after the restarts. Thus, do not compare these errors with those of the table. The mean errors with the time
  prior were 0.46 for the DP-GP-LVM and 0.66 for the Bayesian GP-LVM. They were 0.48 for MRD with clusters and 0.51 for
  MRD with the true groups. Without the time prior, the four errors were 0.69, 0.88, 0.62, and 0.62. Thus, without the
  time prior, the DP-GP-LVM was worse there than the two MRDs. It was better than MRD with clusters on only 5 of the 16
  data sets.

### Fewer training rows and a different start

In these tests, each data set of the walks of different people had 60 training rows, not 120. All models used the time
prior. In the last column, each of the 3 restarts of the DP-GP-LVM started from `cluster_start` with 500 steps and
`max_groups=6`. These settings came from a test with different data. The code of these tests is not in the repository.

| Test | Score | Bayesian GP-LVM | fi-MRD | MRD, clusters | MRD, true groups | DP-GP-LVM | DP-GP-LVM, `cluster_start` |
|---|---|---:|---:|---:|---:|---:|---:|
| Groups | Adjusted Rand index | 0.00 ± 0.00 | 0.69 ± 0.10 | 0.78 ± 0.06 | 1.00 ± 0.00 | 0.44 ± 0.10 | 0.87 ± 0.06 |
| New combinations, separate | Error | 0.82 ± 0.04 | 0.37 ± 0.07 | 0.36 ± 0.06 | 0.19 ± 0.04 | 0.57 ± 0.11 | 0.25 ± 0.06 |
| New combinations, best point | Error | 0.46 ± 0.03 | 0.26 ± 0.04 | 0.22 ± 0.04 | 0.14 ± 0.02 | 0.32 ± 0.06 | 0.19 ± 0.05 |
| Half of the columns | Error | 1.14 ± 0.14 | 0.81 ± 0.11 | 0.78 ± 0.10 | 0.80 ± 0.13 | 0.94 ± 0.19 | 0.75 ± 0.10 |
| A gap in one subject | Error | 1.09 ± 0.10 | 0.58 ± 0.07 | 0.68 ± 0.10 | 0.72 ± 0.10 | 0.77 ± 0.13 | 0.68 ± 0.11 |

- **The default start.** With 60 rows and its default start, the DP-GP-LVM did not find exactly the three subjects on
  any data set. For the separate new combinations, it was worse than the fi-MRD on 7 of the 8 data sets.
- **The start from `cluster_start`.** This start was a second try, after the result of the default start. With it, the
  DP-GP-LVM was better than the fi-MRD on all 8 data sets for the new combinations. The mean differences were −0.12 ±
  0.03 for the separate errors and −0.08 ± 0.01 for the best points. For the missing values, the results were not clear.
  With half of the columns missing, it was better than the fi-MRD on 6 data sets, but in the gap, it was worse on 6. A
  test with new data sets is necessary.
- **MRD with clusters.** With 60 rows, the correlations show the subjects less well. On 7 of the 8 data sets, some of
  the clusters had columns of more than one subject. Thus, the error of MRD with clusters was higher than that of MRD
  with the true groups. The DP-GP-LVM with `cluster_start` was better than MRD with clusters on only 5 of the 8.
- **The number of steps.** The start is the cause of the gain, not the larger number of steps. With 3 more restarts from
  the default start, the best of the 6 restarts had an error of 0.54 for the separate new combinations. With 1500 more
  steps, this error of the fi-MRD changed from 0.37 to 0.33. The DP-GP-LVM with `cluster_start` was still better on all
  8 data sets.
- **120 training rows.** With more rows, `cluster_start` was not better in general. The mean error of the separate new
  combinations was 0.10 from each of the two starts. With `cluster_start`, the objective was lower on 3 of the 8 data
  sets. With 60 rows, it was lower on 6.
- **Restarts of the two types.** The objective can select one of the two models of the DP-GP-LVM. Then this error is
  0.31 with 60 rows and 0.08 with 120 rows. With 120 rows, this mean is lower than that of each start alone, by 0.02 ±
  0.01. With 60 rows, it is lower than that of the default start, but higher than that of `cluster_start` alone.
  `Estimator` has only the default start ([idea](../docs/future-work.md)).

### The groups from the ARD weights

`dimension_groups` puts observed dimensions with similar ARD weights into one group, and `Estimator.groups_` uses it.
The other way to read the groups of a DP-GP-LVM is the most probable DP component of each observed dimension. The table
compares the two ways with the true groups. The models are the DP-GP-LVMs of the two previous sections. The last two
rows are from an earlier test with 16 different data sets of the same 24 subjects. Each value is the mean ± standard
error of the adjusted Rand index. It is 1 for the true groups, and near 0 for random groups:

| Data | Data sets | Most probable component | `dimension_groups` | True groups found |
|---|---:|---:|---:|---:|
| Synthetic | 5 | 0.81 ± 0.14 | 0.81 ± 0.14 | 3 |
| Synthetic, time prior | 5 | 0.98 ± 0.01 | 1.00 ± 0.00 | 5 |
| Walkers | 5 | 0.48 ± 0.06 | 0.59 ± 0.12 | 1 |
| Walkers, time prior | 5 | 0.43 ± 0.09 | 0.63 ± 0.09 | 0 |
| Walks of different people | 8 | 0.80 ± 0.11 | 0.92 ± 0.04 | 5 |
| Walks of different people, time prior | 8 | 0.27 ± 0.16 | 0.94 ± 0.03 | 5 |
| Walks of different people, earlier test | 16 | 0.74 ± 0.09 | 0.87 ± 0.07 | 10 |
| Walks of different people, earlier test, time prior | 16 | 0.29 ± 0.11 | 0.93 ± 0.03 | 8 |

- With the default `expectation="plug_in"`, a DP-GP-LVM uses the mean of the ARD weights over the DP components. With
  the time prior, many observed dimensions have their probability on more than one component. Then dimensions with the
  same most probable component can have different ARD weights.
- With `expectation="mixture"`, the two ways gave almost the same index on the 16 data sets of the earlier test. The
  most probable components had 0.80 with the time prior and 0.53 without it. `dimension_groups` had 0.84 and 0.52. With
  the default expectation, `dimension_groups` was better: 0.93 and 0.87.
- `dimension_groups` cannot find groups that the training did not find. On 27 other synthetic data sets with 2 to 4
  groups, the mean index was 0.33 for the most probable components, and 0.32 for `dimension_groups`. On 10 data sets
  with only one true group, `dimension_groups` gave one group for 9, and the most probable components for 5.
- The limit `max_distance` has a small effect. Each value from 0.1 to 0.3 changed the mean index of each row by not more
  than 0.05. But the fi-MRD trains separate ARD weights for each observed dimension, so the weights in one group are
  less similar. There, a higher limit is better. On the walks of different people with the time prior, its index was
  0.87 ± 0.03 for the limit 0.2. For 0.3, it was 0.98 ± 0.02, and the index of the DP-GP-LVM was 0.94 ± 0.03. Thus, with
  a higher limit, the ARD weights of the fi-MRD also show the subjects.

### Two groups of synthetic data

These are the results of `experiments.synthetic --variant two-func --restarts 3 --model-seed 0` (paper Fig. 3,
`N = 100`, `D = 30`, 1500 steps). The objective of an SVI model is the result of `evaluate()`. Compare the objectives of
one model only ([numerical notes](../README.md#numerical-notes)).

| Model | Options | Best objective | Most probable DP components of the best restart |
|---|---|---:|---|
| DP-GP-LVM | Collapsed | 3585.0 | One component with 29 of the 30 dimensions |
| DP-GP-LVM | `--inference svi` | 1617.4 | One component |
| DP-GP-LVM | `--inference svi --kernel rational-quadratic` | 1909.9 | The two true groups |
| DP-GP-LVM | `--inference svi --kernel matern52` | 2113.0 | The two true groups |
| DP-GP-LVM | `--inference svi --samples 16` | 1572.6 | One component |
| DP-GP-LVM | `--inference svi --sampling fresh` | 3631.6 | One component with 29 of the 30 dimensions |
| DP-GP-LVM | `--inference svi --sampling fresh --iterations 6000` | 3588.2 | 29 of the 30 dimensions are correct |
| DP-GP-LVM | `--inference svi --sampling fresh --kernel matern52` | 4352.5 | One component |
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
