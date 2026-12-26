# Changelog

This file records the notable changes of each version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `Estimator`: an interface in the style of scikit-learn. One object scales the data, trains a model with restarts and
  `refine`, and makes predictions (`fit`, `transform`, `impute`, `predict`, `score`). It works with all models and, for
  data without `inputs`, with the tools of scikit-learn. The package does not need scikit-learn. The models and the
  functions do not change.
- Three models with stochastic variational inference (SVI): `SVIDPGPLVM`, `SVIBayesianGPLVM`, and `SVIMRD`. They work
  with each kernel, each likelihood, mini-batches (`batch_size`), and missing values (`NaN`) in the training data. They
  use the lower bound of Lalchand, Ravuri, and Lawrence (AISTATS 2022). `evaluate()` gives the objective to report.
  [docs/svi-bound.md](docs/svi-bound.md) gives the equations.
- Kernels for the SVI models and for `GPPrior`: `ARDMatern12Kernel`, `ARDMatern32Kernel`, `ARDMatern52Kernel`,
  `ARDRationalQuadraticKernel`, `ARDPeriodicKernel`, and `ARDLinearKernel`. `SumKernel.of(...)` and
  `ProductKernel.of(...)` combine kernels. The models with the collapsed lower bound need the RBF kernel.
- Likelihoods for the SVI models: `GaussianLikelihood`, `StudentTLikelihood`, `LaplaceLikelihood`,
  `BernoulliLikelihood`, `PoissonLikelihood`, `BetaLikelihood`, and `MixedLikelihood`.
- `GPPrior`: a Gaussian process prior on the latent space for sequence data. All models take it in the argument
  `latent_prior`. `predict_from_inputs` then interpolates and forecasts, and the other prediction methods take
  `test_inputs` and `test_sequence_ids`. The default is `StandardNormalPrior`, the prior of version 0.1.0a0. The
  parameters of q(X) with a `GPPrior` have a new meaning, but the same names. Thus, if you saved a model with a
  `GPPrior` from an earlier development version, train it again.
- Mean functions: `ConstantMean` and `LinearMean`, for a `GPPrior` and for the mapping of each model
  (`mean_function`). The default is a zero mean. [docs/mean-functions.md](docs/mean-functions.md) gives the cases in
  which a mean function helps.
- `refine`: large changes of a trained `DPGPLVM` or `SVIDPGPLVM` that the optimiser cannot make, for example to join or
  to divide DP components. The function keeps a change only if the objective is lower. `cluster_start` gives a new
  `DPGPLVM` its first DP components from clusters of the observed dimensions.
- The argument `inducing` of `fit` and `fit_restarts`: how the training of an SVI model changes q(U). The default for
  fixed samples, `"after-adam"`, uses the optimum of q(U) for each evaluation in the L-BFGS steps.
- The argument `warm_up` of `fit` and `fit_restarts`: the number of steps at the start that do not change the DP
  components of the observed dimensions.
- `used_latent_dims`: the latent dimensions that a trained model uses, the most relevant first.
- `dimension_groups`: the groups of observed dimensions with similar ARD weights in a trained model. `Estimator.groups_`
  uses it for each model without `view_sizes`.
- Missing values (`NaN`) in the test data of the models with the collapsed bound. `predict_missing_data` takes each
  pattern of missing values, not only the first columns. Missing values at random need more time than missing columns.
- `DPGPLVM` with `expectation="mixture"` also makes predictions.
- `MissingDataBound.variance` and `ViewsMissingDataBound.variances`: the predictive variances, with the shape of the
  data. `covariance` and `covariances` give the same values as before.
- A `UserWarning` if the number of latent dimensions is more than the number of independent columns of the data.
- Clear errors for training data with infinite or missing values, for test data with infinite values, and for data that
  a likelihood does not allow.
- `predict_observations()` for each model, and `hyperprior_log_likelihood()` for `BayesianGPLVM` and `MRD`. The new
  result types are `InputPrediction`, `ViewsInputPrediction`, `Refinement`, and `Move`.
- The base classes and the types for an extension, for example a new kernel, are in the modules `dp_gp_lvm.kernels`,
  `dp_gp_lvm.likelihoods`, `dp_gp_lvm.latent_priors`, `dp_gp_lvm.means`, and `dp_gp_lvm.svi`.
- `experiments.hidden_groups`: the DP-GP-LVM against the Bayesian GP-LVM and MRD, on data with hidden groups of observed
  dimensions. `experiments.cmu_dynamics`: interpolation and forecast of a walk with the time prior. The other
  experiments have new options for the extensions ([experiments/README.md](experiments/README.md)).
- `experiments.hidden_groups --data people`: walks of 24 different subjects, three side by side. `scripts/cmu_walks.py`
  makes this data from the CMU database.
- Two new models in `experiments.hidden_groups`: MRD with one view for each observed dimension, and MRD with views from
  clusters of the observed dimensions. A new test makes new combinations of the groups from the latent space. A new
  reference, `gaussian`, has no latent space.
- [docs/training-methods.md](docs/training-methods.md): the training methods, the tests that compare them, and their
  results. [docs/future-work.md](docs/future-work.md) gives the ideas that stay open.
- [The errata](docs/errata/dp-gp-lvm-errata.pdf) of the paper and of its supplemental material, with the LaTeX source.

### Changed

These changes are not compatible with version 0.1.0a0. The noise belongs to the likelihood, not to the kernel, so
`ARDRBFKernel` does not hold the noise precision. This does not change the results, and the saved parameters have the
same names. Change your code as follows:

- `ARDRBFKernel` takes the arguments `(ard_weights, signal_variance)`. Remove the third argument, `noise_precision`.
- `ARDRBFKernel` has no `noise_precision` attribute. Read the `noise_precision` property of the model. For example,
  `model.kernel.noise_precision` becomes `model.noise_precision`. `MRD` gives a list with one value for each view.
- `covariance_matrix` and `covariance_diag` have no arguments `include_noise` and `include_jitter`. To get the
  covariance of noisy data, add the noise variance `1 / model.noise_precision` to the diagonal.
- `ARDRBFKernel` has no property `prior_log_likelihood`. To get the log density of all hyperparameters, use
  `model.hyperprior_log_likelihood()`.
- The result types `MissingDataBound` and `ViewsMissingDataBound` hold variances. `covariance` and `covariances` are now
  properties, so you cannot give them to the constructor.
- An old model that `torch.save(model)` saved as a complete object does not work with this version. Load its state dict
  into a new model.
- Some functions and classes that no document describes do not exist, or have a different name or different arguments:
  `mvn_log_pdf`, `log_normal_log_pdf`, `make_optimiser`, `initial_test_mean`, `fit_test_latents`, `TestLatents`,
  `frozen`, and `AdamName`.
- An experiment stops if a saved result has other options. Before, it kept the old result. A result of version 0.1.0a0
  has no values for the new options, so it always stops the experiment. Use `--force` or a different `--output`.
- In the result files of the experiments, the key `predicted_covar` is now `predicted_variance`, with the shape of the
  data.

These changes are compatible:

- One core computes the collapsed lower bound for training data, new data, and missing data of all models. It uses the
  data only through sums over the rows, so a step of a prediction uses only the test rows. If the noise is not small,
  the results change only by rounding errors. For 400 rows and 50 inducing points, the time of one training step
  decreased to 9% for `BayesianGPLVM`, to 8% for `MRD`, and to 73% for `DPGPLVM`. The time of one step of a fit of 20
  test rows decreased to between 2% and 6%. But for 100 rows and 25 inducing points, a training step of `DPGPLVM` takes
  10% to 30% more time, because the formula for data with little noise has more operations.
- The default of the `optimiser` argument of `fit` and `fit_restarts` is `None`. It selects `"adam-lbfgs"`, as before,
  or `"adam"` for a model with new samples in each step.
- `fit` is faster for `BayesianGPLVM` if `D` is more than `4 N`, and for `MRD` if a view has more than `4 N` columns. It
  uses an `N x N` matrix in place of the data, as in Damianou et al. (2016), section 3.4. Thus, do not change the
  training data in a callback of `fit`. For the same speed in your own training loop, use the context
  `model.constant_data()`.
- `BayesianGPLVM` and `MRD` allow as many inducing points as observations, as `DPGPLVM`.
- A second prediction of the same model gives the same result. Before, the first values of q(X\*) had random noise.
- The fit of q(X\*) to test data has better starts, so the predictions can change. For data with little noise or with
  groups of observed dimensions, they are much more accurate. Each latent dimension starts at its own nearest training
  row, with the ARD weights of the dimension as the weights of the distance. Before, one training row gave the start of
  all latent dimensions. The fit has two starts, with the variances 1 and 0.01, and keeps the result with the higher
  lower bound. With a `GPPrior`, it has one start, with the variances 0.1. Before, it had one start, with the
  variances 1.
- A model gives a warning if its floating point type is not float64.
- The PCA start is faster for data with fewer observed dimensions than observations. For 5000 observations and 30
  dimensions, the time decreased from 7 s to 1 ms.
- The skin cancer experiment makes its data from the CSV file, so the repository no longer has `.npy` files of these
  data. The data are the same as before.

### Fixed

- The collapsed lower bound and its predictions are accurate for data with little noise. Before, the rounding errors of
  the psi statistics could make the bound too high by many nats. The training then stopped too early, or a Cholesky
  factorisation failed.
- `fit` does not return a model with `NaN` parameters. Before, an L-BFGS step could accept a point with a finite
  objective and a `NaN` gradient.
- The documentation of `DPGPLVM` no longer calls each value of `elbo()` a lower bound. With the default
  `expectation="plug_in"`, the value can be above `log p(Y, Θ, β)`. The computed values do not change.
- `experiments.synthetic` gives the same data on each computer, except for rounding errors. Before, a rounding error
  could change the samples by up to 2.4 standard deviations. The samples are different from before, but their
  distribution is the same. Thus, the results of `experiments.synthetic` change. Use `--force` to replace old results.
- `experiments.cmu_swapped_legs` uses the data of supplemental Fig. 2: one walk after the other. Before, the two walks
  were side by side. The default now trains only the DP-GP-LVM, with 2000 steps. `--variant side-by-side` gives the old
  data, models, and settings. The `.npz` result files have the new key `used_latent_dims`: the latent dimensions that
  the model uses, the most relevant first.
- `standardise` in `experiments/_common.py` finds a constant column with a tolerance. Before, it could make the column
  1 or −1.
- Two models with the same data and the same seed have exactly the same initial values, also if numpy uses MKL. Before,
  the last bits of the PCA values could change from model to model.
- The objective of `DPGPLVM` stays finite if an assignment probability is exactly zero, and if a parameter of the prior
  of `α` is more than 709. Before, it became NaN.
- The predictions work after `model.to(...)` with a different device or type. Before, they used the device and the type
  of the constructor. They also work inside `torch.no_grad()`.
- A model copies its training data. Before, a model on the CPU shared the memory of a float64 tensor that you gave as
  the training data, so a later change of the tensor also changed the model. The attribute `x_init` also keeps the
  initial latent means now.
- `ARDRBFKernel` is accurate for inputs far from zero.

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
