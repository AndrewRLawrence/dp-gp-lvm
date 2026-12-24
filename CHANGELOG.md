# Changelog

This file records the notable changes of each version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- The top level of the package has the names that a user makes, calls, or gets as a result: the models, the
  kernels, the likelihoods, the priors on the latent space, the mean functions, the training functions, and the result
  types. The base classes and the types are in their modules: `Kernel`, `ElementaryKernel`, `StationaryKernel`,
  `CombinationKernel`, `KernelFamily`, and `KernelCombination` in `dp_gp_lvm.kernels`, `Likelihood` in
  `dp_gp_lvm.likelihoods`, `LatentPrior` and `JointLatents` in `dp_gp_lvm.latent_priors`, `SVIModel` and
  `SingleViewSVIModel` in `dp_gp_lvm.svi`, and `MeanFunction` and `PsiMeanFunction` in `dp_gp_lvm.means`. Use them
  for an extension, for example a new kernel, and for type hints. The modules also have these constants:
  `UNIT_INTERVAL_MARGIN` in `dp_gp_lvm.likelihoods`, `INITIAL_LAMBDA` in `dp_gp_lvm.latent_priors`, and
  `DEFAULT_SAMPLES`, `EVALUATION_SAMPLES`, `MIN_FIXED_SAMPLES`, and `TEST_FIT_SAMPLES` in `dp_gp_lvm.svi`. A test
  compares the public names with a fixed list.
- `Kernel`: the base class for a batch of kernels with ARD weights. `hyperparameters` gives the values and
  `select` gives some entries of the batch.
- `ElementaryKernel`: the base class for a kernel that is not a combination of other kernels. The class is a kernel
  family: `hyperparameter_shapes` gives the shape of each hyperparameter, and `build` makes a kernel from the values.
- More kernels with ARD weights: `ARDMatern12Kernel`, `ARDMatern32Kernel`, `ARDMatern52Kernel`,
  `ARDRationalQuadraticKernel`, `ARDPeriodicKernel`, and `ARDLinearKernel`. `StationaryKernel` is the base class for
  a kernel that is a function of the scaled distance. In each kernel, an ARD weight of zero removes that input
  dimension. These kernels have no psi statistics, so the models with the collapsed lower bound cannot use them.
- For a square covariance matrix, the stationary kernels compute each distance from the differences of the inputs.
  The distance between equal inputs is then exactly zero, and the matrix is symmetric.
- `SumKernel` and `ProductKernel` combine kernels. `SumKernel.of(...)` and `ProductKernel.of(...)` give the kernel
  family of a combination, for example `SumKernel.of(ARDRBFKernel, ARDLinearKernel)`.
- `GPPrior`: a Gaussian process prior on the latent space for sequence data, as in Damianou et al. (2016), section
  3.3.2, and supplemental section E of the paper. Each latent dimension is a function of an observed input, for
  example the time. `BayesianGPLVM`, `MRD`, and `DPGPLVM` take it in the new `latent_prior` argument. The default is
  `StandardNormalPrior`, which gives the results of before.
  - The lower bound stays exact. The prior changes only the KL term and the marginals of q(X).
  - The free parameters are `μ̄` and the diagonal of `Λ`, with `μ = K_t μ̄` and `S = (K_t⁻¹ + Λ)⁻¹`. Their number
    is the same as for the standard normal prior. The model parameters `x_mean` and `x_covar_raw` hold them.
  - The kernel on the inputs is a kernel family, for example `ARDMatern32Kernel`. The model learns its
    hyperparameters. The signal variance has the fixed value 1 by default.
  - For cyclic motion, use `SumKernel.of(ARDRBFKernel, ARDPeriodicKernel)`. The first period is one half of the range
    of the inputs. To give a different value, use `initial={"k1_period": ...}`.
  - q(X) starts as the GP regression on the PCA values with the noise variance `1 / Λ`.
  - `sequence_ids` makes the sequences independent in the prior.
  - The cost of one evaluation of the prior is `O(Q N³)`.
  - The prior needs float64. With a different type, it gives a warning, because the Cholesky factorisations can
    fail.
  - The default ARD weight of an `ARDLinearKernel` on the inputs is `1 / max(t²)`. The prior variance is then not
    more than 1.
- Mean functions: `ConstantMean` (an offset) and `LinearMean` (an offset and one slope for each input dimension). The
  default is a zero mean, which gives the results of before. [docs/mean-functions.md](docs/mean-functions.md) gives the
  equations and the measured results.
  - `GPPrior(times, mean_function=LinearMean)` adds a trend to the prior of each latent dimension.
  - The argument `mean_function` of `BayesianGPLVM`, `MRD`, `DPGPLVM`, and the three SVI models adds a linear part to
    the mapping from the latent space to the data.
  - The weights have a Gaussian prior, and the models integrate them out. The lower bound of the collapsed models stays
    exact. The models learn only the variances of the weights. The DP atoms hold these variances, and each observed
    dimension has its own weights.
  - `mean_weights()` gives the posterior mean and variance of the weights of each observed dimension.
  - `ard_weights` of a model is the sum of the ARD weights of the kernel and the variances of the slopes.
  - With a mean function, the `bias` of an SVI model is a buffer with a fixed value, not a parameter.
  - `dp_gp_lvm.means.MeanFunction` is the base class for new mean functions. It is sufficient for `GPPrior` and the
    SVI models. The collapsed models need a subclass of `dp_gp_lvm.means.PsiMeanFunction`.
  - These are the results of a study with 12 walks of CMU subject 7 (RBF time kernel, forecast of 16 frames, three
    seeds). The values are the root mean squared errors of the standardised data. `time` is a linear mean in the
    `GPPrior`, `mapping` is a linear mean in the model, and the number in parentheses is the number of walks with a
    lower error than the zero mean.

    | Model | Columns | Zero mean | `time` | `mapping` | Both |
    |---|---|---|---|---|---|
    | Bayesian GP-LVM | With a trend | 1.372 | 1.036 (12) | 1.137 (9) | 1.010 (11) |
    | Bayesian GP-LVM | All | 1.179 | 1.214 (5) | 1.253 (4) | 1.224 (5) |
    | DP-GP-LVM | With a trend | 1.092 | 0.887 (12) | 1.013 (8) | 0.785 (11) |
    | DP-GP-LVM | All | 1.146 | 1.155 (4) | 1.135 (7) | 1.196 (4) |

  - A linear time mean helps the columns with a trend, but not the mean error of all columns. With a periodic part in
    the time kernel, it has no clear effect. On a walk without a strong trend, it made the forecast worse.
  - Do not use a linear mean in the mapping to find the DP groups. On 40 synthetic data sets with nonlinear functions,
    the mean adjusted Rand index of the groups was 0.50 with a zero mean and 0.15 with a linear mean. The true groups
    have the better lower bound, but the training does not find them. With restarts and `refine`, the index was 0.83
    with a zero mean and 0.67 with a linear mean (see the test of `refine` below).
- `ARDRBFKernel.psi_1_times_input`: the expected product of the cross-covariance and the latent input.
- The experiment options `--mean-function` and `--time-mean`. `experiments.cmu_dynamics` also gives the errors of the
  columns with a trend, and the errors of one straight line for each column.
- `predict_from_inputs(test_inputs)` for the three models: the prediction of all observed dimensions at new inputs
  of a `GPPrior`, without test data. The result types are `InputPrediction` and `ViewsInputPrediction`.
- The arguments `test_inputs` and `test_sequence_ids` of `new_data_bound`, `missing_data_bound`,
  `predict_new_latent_variables`, and `predict_missing_data`. With a `GPPrior`, the test points and the training
  points are not independent. The bound then uses q(X, X\*) of all points (Damianou et al. 2016, section 4.2). The
  fit changes the free parameters of the test points and a copy of the free parameters of the training points, as in
  appendix D.1 of that paper. The model does not change. In 43 of 48 test cases on two CMU walks, this fit has a
  better lower bound after 1000 steps than a fit of the test points only. In the other cases, the fit did not converge
  in 1000 steps.
  - The free means of a test point in a training sequence start at zero. Its latent mean is then the GP prediction
    from the training points.
  - A test sequence that is not in the training data has no such prediction. Its points start at the GP regression
    on the latent means of the nearest training rows. In 24 tests with one CMU walk as the training data and a
    different walk as the test sequence, the root mean squared error of the predicted dimensions after 1000 steps
    was lower by more than 0.04 in 14 tests, and changed by less than 0.02 in the other 10 tests. The largest
    decrease was 0.36. The test log-likelihood was higher by more than 400 nats in 7 tests, and lower by 176 nats
    in 1 test.
- `LatentPrior`, `StandardNormalPrior`, and `JointLatents`. `kl_divergence()` and `test_marginals()` are methods of
  the base class of the models. `test_marginals()` gives the marginals of q(X\*) for the result of
  `fit_test_latents`.
- Prediction for the SVI models. `SVIBayesianGPLVM` and `SVIDPGPLVM` have `predict_new_latent_variables`,
  `predict_missing_data`, and `predict_from_inputs`. `SVIMRD` has the same methods for lists of views.
  - q(U) is explicit, so a test row adds only its own term to the lower bound. The fit of q(X\*) uses fixed
    samples, so `"adam-lbfgs"` works. The model parameters do not change.
  - The fit uses 32 samples for each latent point, or the number of the model if this is larger. In 6 tests, the
    test log-likelihood of a fit with 8 samples was 9 to 282 nats lower than that of a fit with 256 samples. With 32
    samples, it was 1.1 to 1.8 nats lower.
  - The result has the lower bound and the test log-likelihood for 64 other samples, not for the samples of the
    fit. The optimiser fits the samples of the fit, so their value is too good: in one test, it was -164.9, and the
    value for other samples was -217.3. The samples have fixed seeds, so a second call gives the same result.
  - The first values of q(X\*) come from the nearest training row. The function uses matrix products, so its
    largest array has the size `N x N*`.
  - `predict_missing_data` takes the first `Do` dimensions, as the collapsed models, and predicts the other
    dimensions. It also takes all `D` dimensions with `NaN` for each missing value. It then predicts all dimensions.
  - `predict_observations` gives the predictive mean and variance at latent points with uncertainty, for each
    likelihood. `predictive_log_density` gives the log predictive density of held-out values.
  - For an RBF kernel and Gaussian noise, the prediction with the best q(U) is the prediction of `BayesianGPLVM`.
    The tests check this.
- Experiment options for the extensions: `--inference`, `--kernel`, `--likelihood`, `--latent-prior`,
  `--time-kernel`, `--sampling`, `--samples`, and `--batch-size`. With `--inference svi`, each experiment uses the SVI
  model for each of its models. A run with options that are not the defaults writes to a directory with the name of
  the options, for example `results/synthetic/svi-matern52/`. `experiments._common.make_model` makes the models.
- The option `--observation` of `experiments.synthetic`: counts or binary values from the latent functions of the
  synthetic data.
- `experiments.cmu_dynamics`: interpolation and forecast of a CMU walk with the time prior.
- [docs/svi-bound.md](docs/svi-bound.md): the SVI lower bound, its relation to the collapsed bound, and the GP prior.
- [docs/future-work.md](docs/future-work.md): extensions for a later study, for example non-stationary kernels and a
  better optimisation of the DP groups, with their references.
- These are the results of `experiments.synthetic --variant two-func --restarts 3 --model-seed 0` (paper Fig. 3:
  `N = 100`, `D = 30`, 1500 steps). The objective of an SVI model is the result of `evaluate()`.

  | Model | Options | Best objective | DP groups of the best restart |
  |---|---|---|---|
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
  - The result depends on the seed for each model. For the collapsed DP-GP-LVM, the objectives of the three
    restarts are 3603.6, 3585.0, and 3641.2. For the SVI model, they are 1866.9, 1720.8, and 1617.4.
  - The three collapsed restarts stop in local optima. With the parameters of the best SVI model, the collapsed
    objective is 1607.4.
  - Three restarts are not sufficient to find the groups. With the seeds 0 to 9, 2 collapsed runs and 5 SVI runs find
    the true groups (an adjusted Rand index of more than 0.85). The best of the 10 collapsed runs finds them, with an
    objective of 3366.8. The best of the 10 SVI runs is the run with one group in the table.
- These are the results of `experiments.cmu_dynamics` (CMU subject 7, sequence 1, each fourth frame: 63 training
  frames and 56 joint angles). The models predict 8 frames in a gap and the 8 last frames from their times only.
  The values are the root mean squared errors of the standardised joint angles.

  | Prediction | Gap | Last frames |
  |---|---|---|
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

  The time prior helps the interpolation with each time kernel. The forecast depends on the time kernel. With the
  periodic part, the Bayesian GP-LVM finds a period of 32.7 frames, or 1.1 seconds, for the cycle of the walk.
- `SVIDPGPLVM`: the DP-GP-LVM with stochastic variational inference. The DP atoms hold the hyperparameters of the
  kernel family and of the likelihood. Each observed dimension uses the expected hyperparameters of its group
  assignments, as in `DPGPLVM` with `expectation="plug_in"` (paper eqs. 22 and 23). The DP terms are the terms of
  `DPGPLVM`.
- `SVIMRD`: MRD with stochastic variational inference. Each known view has its own kernel, inducing inputs, and
  likelihood hyperparameters.
- The three SVI models have the same variational family for q(U), so an experiment can compare DP-GP-LVM with its
  two special cases under one kernel, one likelihood, and one inference. `SVIDPGPLVM` with `truncation_level=1` and
  `SVIMRD` with one view give the bound of `SVIBayesianGPLVM`.
- On the synthetic test data with two groups, `SVIDPGPLVM` with 3 restarts finds the two groups with the RBF kernel
  and with the Matérn 5/2 kernel. It also finds them from counts (`PoissonLikelihood`) of the same latent functions.
  From binary values (`BernoulliLikelihood`), some restarts find them. Data with less information needs more rows or
  more observed dimensions to show its groups. These are the measured values for data that is not Gaussian:
  - A count or a binary value has less information than a real value with small noise. The data must be larger.
    The tests use 20 observed dimensions in each group, counts with a mean of approximately 30 and 120 points, and
    binary data with 300 points.
  - With 6 observed dimensions in each group and 120 points, a model without latent structure has a lower bound
    that is as good. The model then does not learn the latent space.
  - With 20 observed dimensions in each group, 120 points, and counts with a mean of approximately 5 or binary
    values, the lower bounds of one group and of the two true groups differ by less than the difference between
    two restarts. The restart with the best lower bound then does not always have the true groups.
  - With 20 observed dimensions in each group, 300 points, and binary values, the best of 6 restarts has one group. Its
    objective is 6678, and the objective of the restart with the two true groups is 6706 (600 steps with the default
    training of q(U)). With 600 steps of `inducing="gradient"`, the training does not converge, and the order is the
    opposite: 6791 and 6750. With 1800 of these steps, the order is the same as with the default.
- The argument `warm_up` of `fit` and `fit_restarts`, and the experiment option `--warm-up`: the number of steps at
  the start that do not change the Dirichlet process. These steps do not calculate the gradients of its parameters.
  The default is 0. Some seeds put all observed dimensions in one
  group early in the training. This is usually a local optimum, not the selection of a simpler model: for each of the
  24 default runs that stopped with one group, a different run with more groups had a lower objective. The table gives
  the results of 72 runs of 1500 steps for each length, with the collapsed and the SVI models (with
  `inducing="gradient"`), two or four true groups, and Gaussian data or counts. A run finds the true groups if its
  adjusted Rand index is more than 0.85:

  | `warm_up` | Runs that find the true groups | Runs with one group |
  |---|---|---|
  | 0 | 32 | 5 |
  | 100 | 19 | 15 |
  | 200 | 21 | 7 |
  | 400 | 34 | 0 |

  A long warm-up prevents the one group, but the result continues to depend on the seed. A short warm-up makes the
  result worse. Thus, restarts (`fit_restarts`) are the first remedy, and the warm-up is not the default.
- `refine(model, iterations)`: moves on a trained `DPGPLVM` that the optimiser cannot make in small steps. A trial is
  one move and then not more than 200 L-BFGS steps. The model keeps the result only if the objective is lower. If not,
  all parameters get their values from before the move again. Thus, the objective is never higher after the function
  than before. `Refinement` is the result, with a `Move` record for each trial. The moves are:
  - `"reassign"`: move each observed dimension to the group whose hyperparameters give it the best lower bound.
  - `"rotate"`: turn two latent dimensions by a random angle. The move is not possible with one latent dimension.
  - `"reset"`: replace the latent dimension with the least relevance by a principal component of the residuals.
  - `"merge"`: join two groups.
  - `"split"`: divide one group into two groups, from clusters of the ARD weights of its observed dimensions.
- `cluster_start(model)`: first groups of a new `DPGPLVM` from the data. The function trains the latent space with
  separate hyperparameters for each observed dimension. It then puts the observed dimensions with similar ARD weights
  into one group (Ward's method).
- A test compared restarts and `refine` with plain restarts (`fit_restarts`) at equal CPU time: the time of 6 default
  runs for each method on each data set. The methods and the rule for a pass were written before the test. The data
  sets had no part in the design of the methods: 12 synthetic data sets with 2 to 4 groups, and 2 real data sets
  (colposcopy images and a CMU walk). The comparison uses the better of two baselines on each data set: plain restarts
  with 600 steps and with 1500 steps. The difference is the mean of 4 repetitions.

  | Method | Data sets with a lower objective than the better baseline | Mean difference of the objective | 95% interval of the mean difference for each observed value |
  |---|---|---|---|
  | Restarts with the default start and with `cluster_start` in turn, then `refine` (the primary method) | 11 of 14 | -44 | -0.027 to -0.004 |
  | Restarts with the default start, then `refine` | 12 of 14 | -35 | -0.021 to -0.004 |

  - The two methods pass the rule: the mean difference is below zero, the interval does not include zero, and the
    method is better on at least two thirds of the data sets.
  - `refine` gives the gain. Restarts with 600 steps and `refine` are 75 lower than restarts with 600 steps alone,
    on 13 of 14 data sets. The test does not show clearly that `cluster_start` adds something (9 lower in the mean,
    and the interval includes zero).
  - The adjusted Rand index of the groups on the synthetic data sets is 0.99 and 0.98 for the two methods, and 0.79
    and 0.86 for plain restarts with 1500 and 600 steps.
  - On the real data sets, the two methods are better on the colposcopy images (49 and 104 lower) and worse on the
    CMU walk (34 and 92 higher).
  - [docs/training-methods.md](docs/training-methods.md) gives the methods, the rule, and all results.
- A second test of `refine` and `cluster_start` at equal CPU time, with the same rule, on 40 new synthetic data sets
  with two groups. Each data set had a zero mean and a linear mean in the mapping. The primary method was restarts of
  two kinds in turn (the default start with 1500 steps of `fit`, and `cluster_start` with 1000 steps of `fit`), then
  `refine`. The baselines were plain restarts with 1500 steps and with 3000 steps.

  | Mean of the mapping | Data sets with a lower objective than the better baseline | Mean difference of the objective | 95% interval of the mean difference for each observed value | Adjusted Rand index: plain restarts with 1500 steps, method |
  |---|---|---|---|---|
  | Linear (the primary test) | 35 of 40 | -52 | -0.067 to -0.040 | 0.21, 0.67 |
  | Zero | 29 of 40 | -70 | -0.101 to -0.047 | 0.42, 0.83 |

  - The two tests pass. Thus, use restarts and `refine` also with a linear mean in the mapping.
  - With a linear mean, the groups stay worse than with a zero mean. About one half of the results without the true
    groups have a lower objective than a model that starts at the true groups.
  - On these data sets, `cluster_start` gave a gain in the mean: 25 lower with a linear mean (32 of 40 data sets) and 49
    lower with a zero mean (23 of 40) than the same method without it.
  - Three changes of the moves for a linear mean were not better on the development data sets, so the moves did not
    change. [docs/mean-functions.md](docs/mean-functions.md#restarts-and-moves-for-the-dp-groups) gives all results.
- [docs/training-methods.md](docs/training-methods.md): the local optima of the training, their causes, the
  training methods of the package, and the results of the tests at equal CPU time.
  [docs/future-work.md](docs/future-work.md) keeps the ideas that stay open.
- The argument `inducing` of `fit` and `fit_restarts`, the experiment option `--inducing`, and the method
  `optimise_inducing_distribution()` of the SVI models: the optimum of q(U) during training. For given values of all
  other parameters and fixed samples, the best q(U) has a closed form for the Gaussian likelihood, and Newton steps
  find it for each other likelihood. The optimum includes the weights of a mean function.
  - `inducing="after-adam"`: the L-BFGS steps set q(U) to its optimum before each evaluation of the objective, and
    L-BFGS changes only the other parameters. This is the default for a model with fixed samples and the optimiser
    `"adam-lbfgs"`.
  - `inducing="gradient"`: the optimiser changes q(U) as it changes each other parameter. This is the default in all
    other cases: mini-batches, new samples in each step, an Adam optimiser, a frozen q(U), or a training of q(U) only.
  - `inducing="optimal"`: as `"after-adam"`, but from the first step.
  - The new default changes the results of all SVI models with fixed samples. It is different from the development
    builds before this change, and no release has the SVI models. To get the results of before, use
    `inducing="gradient"` or `--inducing gradient`. An experiment does not train again if its result file exists. The
    directories with `svi` in the name can have results of the old default. Use `--force` to replace them.
  - Two tests compared the options at equal CPU time. The data sets had no part in the development, and the rules
    were written before the tests. The first test had 18 data sets, the RBF kernel, and one model size. There,
    `"after-adam"` was lower than the best of three numbers of steps with `"gradient"` on 18 of 18 data sets. On 4
    data sets with the rational quadratic kernel and a larger model, it was not better, so the default did not change.
  - The second test had 80 data sets with 5 kernel families, real values, counts, binary values, missing values, two
    model sizes, and the three SVI models. On 6 data sets, all methods found the same optimum. These are the results
    for the other 74. The first two rows are for the time of 6 runs of 1500 steps with `"gradient"`, against the best
    of `"gradient"` with 1500, 3000, and 4500 steps. The next two rows are for one run with the same seed and 1500
    steps.

    | Comparison | Data sets with a lower objective | Mean difference of the objective | 95% interval of the mean difference for each observed value |
    |---|---|---|---|
    | `"after-adam"` against `"gradient"`, equal CPU time | 57 of 74 | -76 | -0.0290 to -0.0145 |
    | `"optimal"` against `"gradient"`, equal CPU time | 55 of 74 | -71 | -0.0294 to -0.0128 |
    | `"after-adam"` against `"gradient"`, one run | 72 of 74 | -157 | -0.0532 to -0.0349 |
    | `"optimal"` against `"gradient"`, one run | 59 of 74 | -141 | -0.0522 to -0.0297 |
    | `"after-adam"` against `"optimal"`, equal CPU time | 40 of 74 | -4 | -0.0098 to 0.0088 |

  - The rule selected `"after-adam"`. No kernel, likelihood, model size, or model class was worse by the rule. For
    binary values, there was no gain, and one run needs 1.4 times the CPU time. The test did not have the Student-t,
    Laplace, beta, and mixed likelihoods. In a small check of these, one run with `"after-adam"` was lower than with
    `"gradient"` in 23 of 24 runs, with 0.9 to 2.8 times the CPU time.
  - An example, not a test: the DP-GP-LVM of `experiments.synthetic --variant two-func --restarts 3 --model-seed 0`
    with two values of `--inducing`. Each value is the best `evaluate()` value of the 3 restarts. With `gradient`, the
    best restart has 29 of the 30 dimensions in the correct group in the first three rows, and one group in the last
    row. With `after-adam`, it has the two true groups in the second and third rows, and one group in the other rows.

    | Model options | `gradient` | `after-adam` (the default) |
    |---|---|---|
    | `--inference svi` | 2050.7 | 1617.4 |
    | `--inference svi --kernel rational-quadratic` | 2847.2 | 1909.9 |
    | `--inference svi --kernel matern52` | 2344.3 | 2113.0 |
    | `--inference svi --samples 16` | 1826.9 | 1572.6 |

  - [docs/svi-bound.md](docs/svi-bound.md) gives the equations and all results.
- `refine` also takes a trained `SVIDPGPLVM` that has the Gaussian likelihood and fixed samples. For a different
  likelihood and for `sampling="fresh"`, it raises a `ValueError`. These things are different from the `DPGPLVM`:
  - The moves use the SVI bound of each observed dimension with q(U) at its optimum and with the fixed samples of
    the model. Each evaluation of the L-BFGS steps of a trial first sets q(U) to its optimum, as
    `inducing="after-adam"` does.
  - `evaluate()` decides if the model keeps a trial. It uses other samples than the training. Thus, a trial that
    only fits the fixed samples does not stay. A rejected trial also puts back all buffers and the state of the
    sample generator.
  - After training, an observed dimension of this model can have its probability on two DP components. A move
    changes only the assignments that it moves, and `"reassign"` moves an assignment only if one group is better
    than the mix.
  - A sixth move, `"train"`, makes no change and only trains the model for more steps. It is possible only if the
    model kept a different move after the last `"train"`. The default moves for an `SVIDPGPLVM` have `"train"` after
    each other move. The default moves for a `DPGPLVM` do not change, and the results of `refine` for a `DPGPLVM`
    are bit-identical to the results before this change.
  - Use `refine` after each restart, and then select the model with the lowest `evaluate()` value. On the
    development data sets, `refine` on the best restart only was not better than plain restarts.
- A test compared restarts with `refine` and plain restarts of the `SVIDPGPLVM` at equal CPU time, with the rules of
  the tests of `refine` above. The method was, for each restart: `fit` with `inducing="after-adam"` and 1500 steps,
  then `refine` with 1500 steps and the default moves. The method, its settings, and the rule for a pass were written
  before the test. The data sets had no part in the design of the method: 12 synthetic Gaussian data sets with 2 to 4
  groups, and 3 real data sets (colposcopy images, a CMU walk, and skin images). The baselines were plain restarts
  with `"after-adam"` and 1500 steps, and with `"gradient"` and 1500 or 4500 steps. The score is `evaluate()`, and
  the difference is the mean of 3 repetitions.

  | Comparison | Data sets with a lower objective | Mean difference of the objective | 95% interval of the mean difference for each observed value |
  |---|---|---|---|
  | Restarts with `refine` against the better baseline (the primary test) | 13 of 15 | -54 | -0.031 to -0.011 |
  | Restarts with `refine` against plain restarts with `"after-adam"` | 13 of 15 | -55 | -0.031 to -0.011 |
  | Restarts with `refine` against plain restarts with `"gradient"` and 4500 steps | 15 of 15 | -169 | -0.068 to -0.040 |
  | Restarts with `refine` against plain restarts with `"gradient"` and 1500 steps | 15 of 15 | -299 | -0.112 to -0.074 |

  - The method passes the rule. The better baseline was `"after-adam"` on 14 of the 15 data sets.
  - The gain is on the synthetic data sets: 67 lower in the mean, and lower on 12 of 12. On the 3 real data sets,
    the method was not different from plain restarts with `"after-adam"`: 29 lower on the colposcopy images, 16
    higher on the CMU walk, and 2 higher on the skin images. The interval for the real data sets includes zero.
  - The adjusted Rand index of the groups on the synthetic data sets is 0.88 for the method, 0.82 for plain restarts
    with `"after-adam"`, and 0.69 and 0.65 for `"gradient"` with 1500 and 4500 steps. No result had one group.
  - The time unit of the test was measured while the machine had more load than in most of the test. Thus, the time
    of each method was that of 6 to 9 default runs. Each method had the same CPU time.
  - [docs/training-methods.md](docs/training-methods.md) gives the method, the rule, and all results.
- `SVIBayesianGPLVM`: the Bayesian GP-LVM with stochastic variational inference (SVI). It uses the doubly stochastic
  lower bound of Lalchand, Ravuri, and Lawrence (AISTATS 2022). The bound keeps q(U) as parameters and uses samples
  of the latent points. Thus, the model works with each kernel family (`kernel=`), each likelihood (`likelihood=`),
  each prior on the latent space (`latent_prior=`), mini-batches (`batch_size=`), and missing values (`NaN`).
  - `sampling="fixed"` keeps the samples of the latent points. The objective is then deterministic, so
    `"adam-lbfgs"` works. This is the default.
  - `sampling="fresh"` draws new samples for each evaluation of the objective. A mini-batch needs it. It is the
    default with `batch_size`.
  - `evaluate()` gives a deterministic estimate of the objective with many samples. Use it to report a model or to
    compare models. The optimiser fits the fixed samples, so the training history is too good: in 6 tests, by 0.04
    to 0.13 nats for each observed value with the default of 8 samples. `docs/svi-bound.md` gives the measured
    values.
  - With fewer than 4 fixed samples, the model gives a warning. The trained model is then not useful with other
    samples.
  - For an RBF kernel and Gaussian noise, the bound with the best q(U) is the collapsed bound of `BayesianGPLVM`.
    The tests use this fact.
  - `dp_gp_lvm.svi.SVIModel` is the base class. A new SVI model gives `function_moments`, `prior_terms`, and
    `likelihood_hyperparameters`. `set_inducing_distribution` sets q(U). `dp_gp_lvm.svi._bound` has the shared
    steps of the bound.
- Likelihoods for data that is not Gaussian, in `dp_gp_lvm.likelihoods`. A likelihood gives `p(y | f)` for each
  observed value and its function value. The SVI models use them.
  - `GaussianLikelihood`: the noise of the paper, with closed forms.
  - `StudentTLikelihood` and `LaplaceLikelihood`: noise with heavy tails, for data with outliers.
  - `BernoulliLikelihood` for binary data, `PoissonLikelihood` for counts, and `BetaLikelihood` for proportions.
    `BetaLikelihood` gives a warning if the training data has a value of exactly 0 or 1. The log density of such a
    value depends on the margin of `1e-6` that keeps it in the open interval. Move the data into the open interval
    first, for example with `(y * (n - 1) + 0.5) / n` for `n` rows.
  - `MixedLikelihood`: a different likelihood for each group of observed dimensions.
  - Each likelihood gives the expected log density, the predictive mean and variance, and the log predictive
    density for a Gaussian `q(f)`. The default is a Gauss-Hermite quadrature with 20 points. The Gaussian, Laplace,
    and Poisson likelihoods have closed forms. In the expected log density of the Bernoulli likelihood, only the
    softplus term uses the quadrature.
  - A `NaN` in the observed data is a missing value. Its term is zero.
- `gauss_hermite` in `dp_gp_lvm._numerics`: the nodes and the weights of the Gauss-Hermite quadrature.
- `hyperprior_log_likelihood()` for `BayesianGPLVM` and `MRD`: the log density of the kernel hyperparameters and
  of the noise precision. `DPGPLVM` had this method before.
- Each model gives a `UserWarning` if the number of latent dimensions is more than the number of independent columns of
  the data. The PCA start then has no information for the other latent dimensions, and the training can stop at a worse
  optimum. The check uses the eigenvalues of the PCA start, so it has almost no cost. Columns that are nearly equal are
  not independent, but `numpy.linalg.matrix_rank` can count them. The training does not change.
- `used_latent_dims` gives the latent dimensions that a trained model uses, the most relevant first. The length of the
  result is their number. The function works for the six models, each kernel, and each prior on the latent space.
  - A dimension is in the result if its largest ARD weight times the variance of its means is more than 0.1% of the
    largest such product. The argument `threshold` changes this value.
  - The data must also determine more than half of the variance of the dimension. The ARD weights are not sufficient: if
    the data are noise, the hyperprior keeps all of them at the same value, but the model uses no dimension.
  - With an `ARDPeriodicKernel`, a model can use many dimensions a little. The result does not have these dimensions.

### Changed

These changes are not compatible with version 0.1.0a0. The noise belongs to the likelihood, not to the kernel, so
`ARDRBFKernel` does not hold the noise precision. The results of the models do not change, and the saved parameters
have the same names. Change your code as follows:

- `ARDRBFKernel` takes the arguments `(ard_weights, signal_variance)`. Remove the third argument, `noise_precision`.
- `ARDRBFKernel` has no `noise_precision` attribute. Read the `noise_precision` property of the model. For example,
  `model.kernel.noise_precision` becomes `model.noise_precision`. `MRD` gives a list with one value for each view.
- `covariance_matrix` and `covariance_diag` have no `include_noise` argument. To get the covariance of noisy data,
  add the noise variance `1 / model.noise_precision` to the diagonal.
- `ARDRBFKernel.prior_log_likelihood` does not include the noise precision. To get the log density of all
  hyperparameters, use `model.hyperprior_log_likelihood()`.

These changes are compatible:

- The experiments do not have `"adam-lbfgs"` as the default of `--optimiser`. If the option is not set, `fit`
  selects the optimiser. The results of the default runs do not change.
- The default of the `optimiser` argument of `fit` and `fit_restarts` is `None`. It selects `"adam-lbfgs"`, as
  before, or `"adam"` for a model with a stochastic objective. `fit` raises an error if a stochastic model gets
  `"adam-lbfgs"`.
- `fit_restarts` uses the `evaluate()` method of a model for the final objective, if the model has this method.
- `"adam-lbfgs"` makes each gradient contiguous before the L-BFGS step. `torch.optim.LBFGS` cannot read a gradient
  that passed through a transpose.
- `BayesianGPLVM`, `MRD`, and `DPGPLVM` compute the lower bound without an `N x N` matrix. The data term
  `tr(Cᵀ C Y Yᵀ)` of the bound is equal to `‖C Y‖²`, so the results change only by rounding errors. This table gives the
  time and the added peak memory of one objective evaluation and its gradient on the CPU, for 2000 observations and 30
  observed dimensions:

  | Model           | Time before | Time now | Memory before | Memory now |
  | --------------- | ----------- | -------- | ------------- | ---------- |
  | `BayesianGPLVM` | 228 ms      | 85 ms    | 0.22 GB       | 0.13 GB    |
  | `MRD`, 2 views  | 498 ms      | 177 ms   | 0.38 GB       | 0.25 GB    |
  | `DPGPLVM`       | 814 ms      | 332 ms   | 2.1 GB        | 0.62 GB    |

  With 100 observations, the time is almost the same. `DPGPLVM` with `expectation="mixture"` does not change.
- `BayesianGPLVM` and `MRD` are faster for data with many more observed dimensions than observations. The bound uses the
  data `Y` only through `Y Yᵀ`. Thus, if `D` is more than `4 N`, the model computes an `N x N` matrix `R` with
  `R Rᵀ = Y Yᵀ` one time, and each evaluation uses `R` in place of `Y`, as in Damianou et al. (2016), section 3.4. The
  cost of an evaluation then does not change with `D`. The results change only by rounding errors. For `D` of `4 N` or
  less, the code does not use `R`. This table gives the time of one objective evaluation and its gradient on 4 CPU
  threads. The last column is the time to compute `R`:

  | Model                             | `N` | `D`     | Time before | Time now | Time for `R` |
  | --------------------------------- | --- | ------- | ----------- | -------- | ------------ |
  | `BayesianGPLVM`                   | 100 | 1000    | 7.6 ms      | 6.8 ms   | 1.1 ms       |
  | `BayesianGPLVM`                   | 300 | 3000    | 27 ms       | 21 ms    | 13 ms        |
  | `BayesianGPLVM`                   | 100 | 20,000  | 9.6 ms      | 6.1 ms   | 3.8 ms       |
  | `BayesianGPLVM`                   | 300 | 30,000  | 73 ms       | 17 ms    | 51 ms        |
  | `BayesianGPLVM`                   | 100 | 100,000 | 26 ms       | 6.5 ms   | 15 ms        |
  | `MRD`, 2 views of 20,000 columns  | 100 | 40,000  | 21 ms       | 14 ms    | 3.8 ms each  |

  - The time to compute `R` is approximately the time to construct the model. For `D` near `4 N`, it was equal to the
    gain of 15 to 63 evaluations. For a smaller `D`, the gain was too small. A prediction with few iterations can thus
    be slower: with 2000 observations, 8005 observed dimensions, and 10 iterations, `predict_new_latent_variables` took
    1.8 s in place of 1.6 s.
  - Each wide view of an `MRD` has its own `R`. `predict_new_latent_variables` and `predict_missing_data` compute one
    `R` for each part of the data that they use. With 100 observations and 20,000 observed dimensions, 100 steps of
    `predict_new_latent_variables` were approximately 2.5 times faster. `new_data_bound` and `missing_data_bound` use
    the test data directly, because `R` has a benefit only for many evaluations with the same data.
  - The model computes `R` again if the training data change, for example after `load_state_dict` or an operation in
    place on `y_train`. It cannot find a change through a second tensor or array that shares the memory, for example
    `y_train.data` or `y_train.numpy()`. Thus, do not change the data in this way.
  - `R` is not in the state dict, so old state dicts load as before. An old model that `torch.save(model)` saved as a
    complete object does not work with this version. Load its state dict into a new model.
  - The model uses `Y`, not `R`, if you compile it with `torch.compile`, and for a derivative with respect to the data,
    for example with `torch.func`. The results are correct, but the time increases with `D` as before.
  - The predictions of the data use `Y`, not `R`. `DPGPLVM` does not use `R`, because each observed dimension has its
    own kernel.

### Fixed

- The documentation of `DPGPLVM` and `SVIDPGPLVM` no longer calls each value of `elbo()` a lower bound. With the expected
  hyperparameters (`expectation="plug_in"`, the default of `DPGPLVM`, and always for `SVIDPGPLVM`), the value can be
  above the log evidence. In a small example with an exact log evidence of −13.7, it was −7.0. With
  `expectation="mixture"`, it was −14.1, which is a lower bound. The computed values do not change.
- The documentation corrects two statements about the papers. `experiments.synthetic --variant two-func` has 30 observed
  dimensions, but paper Fig. 3 has 20. The linear kernel has psi statistics in closed form too, not only the RBF kernel.
  A new section of [docs/legacy-quirks.md](docs/legacy-quirks.md) lists the differences between the code and the text of
  the DP-GP-LVM paper. The equation numbers of the DP-GP-LVM, Bayesian GP-LVM, and MRD papers were correct.
- `experiments.synthetic` gives the same data on each computer, except for rounding errors of about 1e-12. Before, it
  used `RandomState.multivariate_normal`, which uses an SVD. The noise makes many eigenvalues of the covariance matrix
  almost equal, so a rounding error changed the samples. The data then depended on the CPU, on the libraries, and on
  the rounding of the kernel. The differences were up to 0.5 for `two-func` and 2.4 for `four-func`, in units of the
  standard deviation. The data now come from a Cholesky factor.
  - The samples are different from before, but their distribution is the same. Thus, the results of all commands of
    `experiments.synthetic` change. An experiment does not train again if its result file exists. Use `--force` to
    replace the old results.
  - The table of the two-function data in this file has new values. The values for version 0.1.0a0 below and in
    [docs/legacy-quirks.md](docs/legacy-quirks.md) are for the old data.
- `standardise` in `experiments/_common.py` finds a constant column with a tolerance. Before, it compared the standard
  deviation with zero. The mean of equal values can have a rounding error, so the standard deviation was not always
  exactly zero, and the function then divided the rounding error by itself. The column became 1 or −1.
- Two models with the same data and the same seed have exactly the same initial values if numpy uses MKL, for example
  from conda-forge. Before, the last bits of the PCA values could change from model to model. The objective after the
  training then also changed, by 2e-12 to 6e-12 in the tests. The cause is the memory alignment of a work array of
  `numpy.linalg.eigh`. The PCA now uses `torch.linalg.eigh`, which aligns this array. The PCA values change only by
  rounding errors.
- The `"reset"` move of `refine` had the same problem with `numpy.linalg.svd`. It now uses the same function as the PCA.
  The new latent dimension can have the opposite sign. The sign does not change the objective.
- The PCA start is faster for data with fewer observed dimensions than observations. It decomposes a `D x D` matrix in
  place of an `N x N` matrix. For 5000 observations and 30 dimensions, the time decreased from 7 s to 1 ms.
- The objective of `DPGPLVM` and `SVIDPGPLVM` stays finite if an assignment probability is exactly zero. Before, a
  difference of 746 or more between two assignment logits made the objective NaN, because the entropy computed
  `0 · log 0`. The term is now zero, and its gradient is finite.
- A model copies its training data. Before, a model on the CPU shared the memory of a float64 tensor that you gave as
  the training data. A later change of this tensor in place then also changed the data of the model, but not its initial
  values. A numpy array did not have this problem.
- `ARDRBFKernel`, the Matérn kernels, and `ARDRationalQuadraticKernel` are accurate for inputs far from zero, for example
  for a `GPPrior` with Unix times in seconds. They now subtract a common centre from the inputs before they compute the
  covariance matrix. Before, with 20 times that were one minute apart, the errors were up to 0.03 for a variance of 1.
  The covariance matrix of the RBF kernel had this error and a negative eigenvalue, and all these kernels had it in the
  covariance between the training times and new times. For inputs near zero, for example the latent points, the results
  change only by rounding errors.

## [0.1.0a0] - 2026-12-15

This is the first release on PyPI. It is an alpha version. It ports the code from TensorFlow 1.15 to PyTorch, and
fixes seven legacy behaviours that are bugs. The git tag `legacy-tf1` keeps the legacy version.

The public API is not stable, and it can change in each alpha version. [CONTRIBUTING.md](CONTRIBUTING.md#versions)
gives the version rules.

Installations from the git URL before this release give the version 1.0.0. That version was never released. "Before"
in this section refers to the legacy version or to these installations.

### Added

- The `dp_gp_lvm` package: `DPGPLVM`, `BayesianGPLVM`, `MRD`, `DirichletProcess`, `ARDRBFKernel`, and `fit`.
- `DPGPLVM(..., expectation="mixture")`: the objective of the legacy T-batched variant.
- `LegacyAdam` and `optimiser="legacy"`: Adam with the numerics of TensorFlow 1.15.
- Plot functions for ARD weights, DP assignments, and latent spaces, with the `plot` extra.
- Experiments with one command-line interface for each experiment.
- Golden values from the legacy code, and parity tests against them.
- Unit tests, identity tests from the paper, gradient checks, and smoke tests. Branch coverage is 100%.
- CI on GitHub Actions for Python 3.12 to 3.15, coverage on Codecov, and Dependabot updates.
- The `cpu` (default) and `cuda` dependency groups, which select the torch build for development.
- `CITATION.cff`, `CONTRIBUTING.md`, and `data/README.md`.
- `optimiser="adam-lbfgs"`: Adam steps for the first fifth of the iterations, then L-BFGS steps
  (`torch.optim.LBFGS` with a strong Wolfe line search) until the objective converges. It uses no new dependency.
  `dp_gp_lvm.optim.minimise` is the optimisation loop of `fit`, `fit_restarts`, and the q(X\*) fit.
- The experiment option `--optimiser adam-lbfgs`.
- `fit_restarts` and `Restarts`: train one model for each seed and keep the model with the lowest final objective.
  The objective is not convex, so restarts make a bad local optimum less likely.
- The experiment options `--restarts N` and `--model-seed`. The defaults train one model with the legacy seed, as
  before.
- The keys `restart_seeds`, `restart_objectives`, and `best_seed` in the `.npz` and `.json` result files.
- The release workflow `.github/workflows/release.yml`. It builds the sdist and the wheel one time, checks them, and
  publishes the same files with Trusted Publishing and PEP 740 attestations. The repository has no PyPI token.
  - Each push to `main` uploads the dev build `X.Y.Z.devN` to TestPyPI.
  - A tag `vX.Y.Z` on `main` uploads the release to PyPI after an approval. Then the workflow makes a GitHub release
    with the notes from this file.
  - `CONTRIBUTING.md` gives the version rules and the release checklist.
- `scripts/ci/release.py`: it gets the version to build, checks that `pyproject.toml`, `CHANGELOG.md`, and
  `CITATION.cff` agree, checks the files in the wheel and the sdist, and writes the release notes.
- The `release` dependency group, with twine.

### Changed

- PyTorch replaces TensorFlow 1.15. The models use float64 by default.
- uv and `pyproject.toml` replace `requirements.txt`. The dependencies use version ranges.
- The PCA initialisation uses a sorted symmetric eigendecomposition and a fixed sign. The legacy code used ARPACK,
  which gave random signs. Only the initial values change. A test checks that the column space is the same.
- The models take a `seed` and use their own random generator. They do not use the global numpy random state.
- The data sets moved from `src/data_io/data_sets` to `data`.
- The CMU joint dimensions file is JSON. The legacy file was a pickle.
- `"adam-lbfgs"` is the default optimiser of `fit`, `fit_restarts`, `optimise_test_latents`, the prediction methods,
  and the experiments. Before, the default was `"adam"`. Thus, trained models and predictions with the default
  settings change. To get the old behaviour, use `optimiser="adam"` or `--optimiser adam`. `optimiser="legacy"` and
  `LegacyAdam` do not change.
- With `"adam-lbfgs"`, the history can be shorter than `iterations`, because L-BFGS stops when the objective
  converges. `iterations`, `--iterations`, and `--predict-iterations` give the maximum number of steps.
- These are the benchmark results of `"adam-lbfgs"` against `"adam"`, with 5 model seeds:
  - `experiments.synthetic --variant two-func`, 1500 steps: the median final objective is 2282.0 against 2327.0.
    Both optimisers find the true groups with 3 of the 5 seeds.
  - `--variant four-func` with 30 inducing points, 2500 steps: the median final objective is 5410.2 against 6258.4.
    `"adam-lbfgs"` gets the final objective of `"adam"` in 543 to 605 steps.
  - The q(X\*) fit of `--missing` (DP-GP-LVM and Bayesian GP-LVM, 750 steps): the same lower bound and the same
    ground-truth log-likelihood, with a median of 215 objective evaluations against 750.
- A step of L-BFGS usually evaluates the objective one time, and not more than 25 times. If a trial point of the line
  search makes a Cholesky factorisation fail, or gives an objective that is not finite, the line search makes the step
  shorter.
- `ARDRBFKernel.psi_2` and `ARDRBFKernel.psi_1` use less memory. A batched matrix product calculates the sum over
  the latent dimensions. Psi-2 does not make the `(B, N, M, M, Q)` tensor of the legacy code, and Psi-1 does not
  make the `(B, N, M, Q)` tensor. Memory use of Psi-2 is in proportion to `B x N x M²`. The values do not change.
  Only the order of the operations is different, so the values agree to approximately 1e-13 (relative).
  The parity tests pass at the same tolerances.
- These are the peak memory values of one DP-GP-LVM objective evaluation and its gradient, at the legacy settings:
  - `experiments.cmu_swapped_legs`: 12.4 GB before, 0.63 GB after.
  - `experiments.skin_cancer` with six conditions: 20.3 GB before, 0.91 GB after.
  - `experiments.skin_cancer` with seven conditions: 22.0 GB before, 0.96 GB after.
- One objective evaluation and its gradient are also approximately 5 times faster at these sizes on the CPU.
- `train_opt_time` in the experiment result files is the total training time of all restarts. With one restart, the
  value has the same meaning as before.
- The experiments print the seed of each training run, and the final objective of each restart.
- The README installs the package from PyPI. The git URL installs the development version.
- The build of the distributions moves from `ci.yml` to `release.yml`. The check of the files now includes the sdist,
  and the fast tests also run against the installed wheel.
- Dependabot waits 7 days before it proposes a new version. Security updates do not wait.

### Removed

- The TensorFlow 1.15 code, the remi web GUI, and the old test scripts.
- The PoseTrack and horse experiments. Their data is not in the repository.
- The unused GP regression, GP-LVM, linear kernel, and stochastic variational inference code.
- About 125 MB of unused data files.

### Fixed

These fixes follow the review in [docs/legacy-quirks.md](docs/legacy-quirks.md). The item numbers are the numbers in
that document. The document also gives the measured effect of each fix on the experiments. `tests/legacy_reference.py`
keeps the legacy formulas, and the parity tests compare them with the legacy golden values.

- Item 1: the DP-GP-LVM predictive variance subtracts the trace term `tr[(K_uu⁻¹ − (K_uu + βΨ2)⁻¹) Ψ2*]`, as in the
  BGP-LVM papers and the BGP-LVM and MRD code. Before, DP-GP-LVM added it. The fix makes the DP-GP-LVM predictive
  variance smaller, so the missing-data log-likelihoods change.
- Item 2: the predictive covariance uses the statistics ψ0\*, ψ1\*, and Ψ2\* of each test point, as in the formula
  for one test point of the BGP-LVM papers. Each covariance matrix `(N*, N*)` is diagonal, with the predictive
  variance of each test point. Before, the statistics were sums over all test points, so the variance grew with N\*,
  and a constant term coupled all test points. The fix changes the predictive covariances of all models when N\* > 1,
  so all missing-data log-likelihoods change.
- Item 3: all models return the approximate test log-likelihood `F(q(X, X*)) − F(q(X))` of the BGP-LVM papers.
  Before, the Bayesian GP-LVM returned `F̂* − F̂`, and MRD returned none. `NewDataBound.test_log_likelihood` is now
  always a tensor. The value of DP-GP-LVM does not change. No experiment uses the value of the Bayesian GP-LVM or MRD.
- Item 4: with `mask_size > 1`, the DP terms `E[log p(Z|V)]` and `H[q(Z)]` count each shared assignment once. They
  use the `D / mask_size` free rows of Φ. Before, they counted each assignment `mask_size` times, so the DP prior and
  the entropy were too strong. The fix changes the training objective when `mask_size > 1`, for example in
  `experiments.cmu_swapped_legs`.
- Item 5: the test bound is one collapsed bound on the training data augmented with the test data, as in the BGP-LVM,
  MRD, and DP-GP-LVM papers. The statistics are `ψ0 + ψ0*`, `[Ψ1; Ψ1*]`, and `Ψ2 + Ψ2*`. For missing data, the
  observed dimensions use this bound, and the unobserved dimensions keep their training terms (eq. (52) of the journal
  paper). Before, the test data had a separate collapsed bound. The fix changes q(X*) in all models, so all
  missing-data results and all test log-likelihoods change. The predictive formulas still use the training statistics.
- Item 6: MRD predicts each unobserved view with the training term of that view. Before, every unobserved view used
  the term of the last view. The fix has no effect when only the last view is unobserved, as in all the experiments.
- Item 7: the DP-GP-LVM test bound has one trace term for each dimension, as in eq. (18) of the DP-GP-LVM
  paper. Before, a `(D,)` minus `(D, 1)` broadcast made a `(D, D)` term. The fix changes q(X*), the missing-data
  predictions, and the test log-likelihood of DP-GP-LVM.

[Unreleased]: https://github.com/AndrewRLawrence/dp-gp-lvm/compare/v0.1.0a0...HEAD
[0.1.0a0]: https://github.com/AndrewRLawrence/dp-gp-lvm/releases/tag/v0.1.0a0
