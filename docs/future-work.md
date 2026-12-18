# Future work

This document lists extensions that the package does not have, and that are worth a study. Each section gives the
state of the package, the idea, and the questions to answer first.

## Contents

- [What a new kernel needs](#what-a-new-kernel-needs)
- [Non-stationary kernels](#non-stationary-kernels)
- [Kernels with a learned structure](#kernels-with-a-learned-structure)
- [A different kernel for each group](#a-different-kernel-for-each-group)
- [Better optima for the DP groups](#better-optima-for-the-dp-groups)
- [Mean functions](#mean-functions)
- [Long sequences](#long-sequences)
- [References](#references)

## What a new kernel needs

The package already combines kernels. `SumKernel.of(...)` adds kernels and `ProductKernel.of(...)` multiplies them.
A combination can contain other combinations, for example
`SumKernel.of(ProductKernel.of(ARDRBFKernel, ARDPeriodicKernel), ARDLinearKernel)`. The sums and the products of the
basic kernels cover the models of the kernel cookbook (Duvenaud, 2014). Other operations are not planned.

A new kernel on the latent space must have these properties:

- **ARD weights.** A weight of zero must remove a latent dimension from the kernel. The DP groups the observed
  dimensions by their hyperparameters, and the ARD weights show which latent dimensions each group uses. A kernel that
  mixes the latent dimensions does not have this interpretation.
- **A small number of hyperparameters.** Each DP component has its own hyperparameters, and the hyperparameters of an
  observed dimension are a weighted mean of the components. The mean of the weights of two neural networks is not a
  useful neural network.
- **An inference method.** The collapsed bound needs the psi statistics of the kernel in closed form. All other kernels
  need the SVI models.

A kernel of the time prior (`GPPrior`) has only one set of hyperparameters and does not need ARD weights. Thus, the
time prior is the easier place to try a new kernel.

## Non-stationary kernels

A stationary kernel uses only the difference `x − x'`. The functions then have the same smoothness and the same
variance at all points. The linear kernel is the only basic kernel of the package that is not stationary. Two cases in
which this is a limit are a walk that changes its speed, and a latent space in which some regions map to large changes
of the data.

| Approach | Idea | Reference |
|---|---|---|
| Length scales that change with the input | The length scale of each dimension is a function of `x`. It can have its own GP prior. | Gibbs (1997), Paciorek and Schervish (2006), Heinonen et al. (2016) |
| Non-stationary spectral kernels | A spectral mixture in which the frequencies, the length scales, and the weights change with the input. A neural network can give these functions. | Remes et al. (2017, 2018) |
| Input warping | A stationary kernel on a learned transformation of the input. Deep kernels and deep GPs are examples. | Wilson et al. (2016), Damianou and Lawrence (2013) |
| A comparison of these methods | A review with experiments. | Noack et al. (2023) |

Questions to answer first:

- The GP-LVM can already move the latent points, and this is a type of input warping. Does a non-stationary kernel then
  give a better lower bound, or is it not identifiable?
- The kernel of Paciorek and Schervish with one length-scale function for each latent dimension keeps the ARD
  interpretation. It is thus the first candidate for the latent space.

## Kernels with a learned structure

- **Spectral mixture kernels** (Wilson and Adams, 2013) are a mixture of Gaussians in the frequency domain. They can
  find more than one period. They are a candidate for the time prior, where `SumKernel` with `ARDPeriodicKernel`
  finds one period from a good first value.
- **Deep kernel learning** (Wilson et al., 2016) uses a neural network before a basic kernel. The number of parameters
  is large in comparison with the data of the paper, and the network mixes the latent dimensions.
- **Neural kernel networks** (Sun et al., 2018) are networks of sums and products of basic kernels. They learn the
  combination by gradient descent.
- **Compositional kernel search** (Duvenaud et al., 2013) does a search over sums and products. The kernel families of
  the package and `evaluate()` are sufficient for a simple version.

## A different kernel for each group

All DP components use the same kernel family. With `expectation="plug_in"`, an observed dimension uses a weighted mean
of the hyperparameters, and such a mean has no meaning for two different families. A mixture over the components, as in
`expectation="mixture"` of `DPGPLVM`, can use a different family for each one. The SVI models do not have this
expectation. It needs a `q(U)` for each pair of an observed dimension and a component.

## Better optima for the DP groups

The objective is not convex, and a run frequently stops in a local optimum. A first test had 577 runs of 1500 steps,
with different training schedules, on 19 problems. A problem is a model and a synthetic data set with two or four true
groups. The lowest objective of all runs on a problem is the lowest known objective.

- A run with the default training stops at an objective that is 243 higher than the lowest known objective (median of
  139 runs).
- 24 of these 139 runs stopped with one group. For each of them, a different run with more groups has a lower objective.
  Thus, one group was the result of the optimisation, not of the evidence.
- The run with the lowest known objective has the true groups in 11 of the 19 problems. In the others, it has a
  different division, and in 2 problems it has one group. Thus, a lower objective does not always give the true groups.

### The causes

The DP assignments are not the main cause. Diagnostic runs on two of the problems gave these mean gaps to the lowest
known objective (4 seeds for each value, 1500 steps):

| Start | Collapsed, paper data | Collapsed, two groups | SVI, paper data | SVI, two groups |
|---|---:|---:|---:|---:|
| Default | 249 | 237 | 419 | 439 |
| The true groups | 174 | 262 | 302 | 510 |
| The true latent points | 15 | 224 | -19 | 487 |
| 4500 more L-BFGS steps after the default run | 249 | 237 | 97 | 256 |

- A start at the true groups does not close the gap, and some runs leave the true groups.
- On the paper data, a start at the true latent points closes the gap. Thus, the local optimum is in the latent space
  there. On the second problem, no start closes the gap.
- The default runs of the collapsed model have converged: more steps change nothing. All seeds start at the same
  principal components, so restarts explore q(X) badly.
- For the SVI model with gradient steps for q(U), 1500 steps are not sufficient: more steps make the gap much smaller.
  `fit(..., inducing="after-adam")` sets q(U) to its optimum in the L-BFGS steps.
  [svi-bound.md](svi-bound.md#the-optimum-of-qu-during-training) gives the method.

### A study of training methods

A study compared training methods with plain restarts (`fit_restarts`) at equal cost. These were its rules:

- Each method gets the same CPU time on a problem: 6 times the time of one default run of 1500 steps. All work of a
  method counts, also the selection of a model and moves that the method does not keep.
- The baselines are plain restarts with a fixed number of steps. The comparison uses the better baseline of each
  problem.
- The methods were selected on development problems. Then a rule was written, and the selected methods ran on new
  problems with new seeds: 12 synthetic Gaussian data sets with 2 to 4 groups, 4 synthetic data sets of counts (SVI
  only), and 2 real data sets (colposcopy images and a CMU walk).
- A method passes if its mean difference to the better baseline is below zero with a 95% bootstrap interval that does
  not include zero, and if it is better on at least two thirds of the problems. The difference is in nats for each
  observed value.

### Results for the `DPGPLVM`

The data sets were the 12 synthetic Gaussian data sets and the 2 real data sets, with 4 repetitions of each method.
The baselines were plain restarts with 600 steps and with 1500 steps. The two methods of the test were:

- **Restarts of two kinds, then moves (the primary method).** Restarts run for the time of two default runs. Then
  the moves of `refine` run on the best model for the time of one default run. This repeats until the time ends. The
  restarts are of two kinds in turn: the default start with 600 steps of `fit`, and `cluster_start` (500 steps) with
  1000 steps of `fit`.
- **Default restarts, then moves.** The same method with the default start only.

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| Restarts of two kinds and moves, against the better baseline (the primary test) | -0.0150 | -0.0274 to -0.0039 | 11 of 14 | -44 |
| Default restarts and moves, against the better baseline | -0.0120 | -0.0208 to -0.0037 | 12 of 14 | -35 |
| Default restarts and moves, against plain restarts with 600 steps (what the moves add) | -0.0234 | -0.0369 to -0.0121 | 13 of 14 | -75 |
| Restarts of two kinds against default restarts, each with moves (what `cluster_start` adds) | -0.0031 | -0.0100 to 0.0041 | 10 of 14 | -9 |
| Plain restarts with 600 steps against 1500 steps | 0.0095 | 0.0008 to 0.0192 | 8 of 14 | 35 |

- The primary method passes the rule. Thus, restarts with moves reach a lower objective than plain restarts at equal
  cost on these data sets. The moves keep a change only if the objective is lower, as the birth and merge moves of
  Hughes and Sudderth (2013) for DP mixture models.
- The moves give the gain. The test does not show clearly that `cluster_start` adds something: the interval of its
  difference includes zero. Its largest gains were on data sets with four groups, and one of these became worse.
- The groups are also better. The adjusted Rand index of the selected model on the synthetic data sets is 0.99 and
  0.98 for the two methods with moves, 0.86 for plain restarts with 600 steps, and 0.79 for plain restarts with 1500
  steps. No result of a method with moves had one group (0 of 112). 4 of 112 results of plain restarts had one group.
- With half of the time, the result is the same: -76 (11 of 14 data sets) and -65 (12 of 14) for the two methods with
  moves.
- The two real data sets do not agree. On the colposcopy images, the two methods with moves are 49 and 104 lower than
  the better baseline. On the CMU walk, they are 34 and 92 higher. Two data sets are not sufficient for a statement
  about real data.
- No number of steps is the best for plain restarts. With the time of 6 default runs, 1500 steps are better in the
  mean. With the time of 3 default runs, 600 steps are better on 11 of 14 data sets.
- The accepted trials of the moves in the primary method: rotate 38%, reset 27%, reassign 12%, merge 5%, split 1%.

The limits of the test: each model had 5 latent dimensions, 25 inducing points, and 8 DP components. The synthetic data
sets came from one generator, with 80 to 113 rows and 22 to 38 observed dimensions.

### Results for the `SVIDPGPLVM`

The method of the test was `fit_restarts(..., iterations=1500, inducing="after-adam")`. The baselines were plain
restarts with gradient steps for q(U) and 1500, 3000, or 4500 steps. The data sets were all 18, with 3 repetitions.
The score is `evaluate()`.

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| `"after-adam"` against the better baseline (the primary test) | -0.0254 | -0.0334 to -0.0180 | 18 of 18 | -69 |
| `"after-adam"` against gradient steps with 1500 steps | -0.0646 | -0.0842 to -0.0478 | 18 of 18 | -190 |
| `"optimal"` against the better baseline | -0.0156 | -0.0274 to -0.0041 | 15 of 18 | -43 |

- The method passes the rule: it is lower than the better baseline on each of the 18 data sets.
- A second, small family of 4 data sets had the rational quadratic kernel and a larger model. There, `"after-adam"`
  was 111 lower than gradient steps with 1500 steps, but 50 higher than the better baseline, which was gradient steps
  with 4500 steps on 3 of the 4 data sets. The intervals include zero.
- The rule for the default of `fit` was written before the test: `"after-adam"` becomes the default only if it is also
  not worse in the second family. Thus, `"gradient"` stays the default, and `"after-adam"` is an option.

[svi-bound.md](svi-bound.md#results-of-a-test-at-equal-cost) gives all results of this test.

### Ideas that stay open

- **Moves for the SVI model.** `refine` uses the collapsed lower bound of each observed dimension, so it is for the
  `DPGPLVM` only. A first version for the `SVIDPGPLVM` was 72 lower than the best plain restarts on the 4 development
  data sets. It did not go to the test on new data, so this is not a confirmed result.
- **The number of steps of each restart.** No number of steps was the best for plain restarts. The CMU walk needs
  long restarts: there, plain restarts with 1500 steps were 110 lower than plain restarts with 600 steps, and the
  moves did not close this difference. A rule that selects the number of steps from the first restarts can help.
- **Restarts that stop early.** Train many seeds for a small number of steps and continue only the best ones. On the
  development data sets, this changed the mean result by not more than 21. Thus, it had no part in the test on new
  data.
- **A different start of the latent space for each seed.** All seeds start at the same principal components. A random
  rotation of this start with a smaller first variance gave no clear gain on the development data sets: 12 lower in
  the mean, and better on 2 of 4 data sets. The moves `"rotate"` and `"reset"` of `refine` change the latent space
  after the training.
- **A better first division.** `cluster_start` helped on some data sets with four groups, and it did not help in the
  mean. A different measure than the ARD weights can give better clusters, for example the lower bound of each
  observed dimension with the hyperparameters of each other dimension.
- **The moves with a linear mean in the mapping.** With a linear mean, the training finds the true groups much less
  frequently, but the true groups have the better lower bound ([results](mean-functions.md#dp-groups)). `refine` and
  `cluster_start` work with a mean function, and the move `"reassign"` uses the lower bound of each observed dimension
  directly. No test measured the moves on these data sets.
- **The default training of q(U).** `inducing="after-adam"` was better than gradient steps on each of 18 data sets
  with the RBF kernel. A test with 4 data sets, the rational quadratic kernel, and a larger model did not confirm
  this. A larger test with more kernels and sizes can show if `"after-adam"` can become the default, and for which
  models `"optimal"` is better. In the small test, `"optimal"` was the best method on 3 of 4 data sets.
- **Newton steps for other likelihoods.** On the 4 data sets of counts, `"after-adam"` was 64 lower than the better
  baseline at equal cost (4 of 4 data sets). Each evaluation is 2 to 4 times as expensive, so a rule for the number
  of Newton steps can make this better.
- **The objective and the true groups.** A lower objective does not always come with better groups. In the test of
  the `DPGPLVM`, the methods with a lower objective also had better groups. On the 12 synthetic Gaussian data sets,
  the adjusted Rand index was 0.62 to 0.74 for each method of the `SVIDPGPLVM`, and 0.79 to 0.99 for each method of
  the `DPGPLVM`. Thus, the SVI model finds the true groups less frequently, also with the better training.

## Mean functions

The package has constant and linear mean functions, for the time prior and for the mapping.
[mean-functions.md](mean-functions.md) describes them. These topics are open:

- **Other basis functions.** A new subclass of `MeanFunction` works with `GPPrior` and the SVI models. A polynomial mean
  function goes away from the data quickly after the last point, so it needs a reason from the data.
- **The parts of a seasonal decomposition.** The prior of a latent dimension can be the sum of a trend, a season, and a
  remainder. The posterior mean of each part has a closed form: the covariance matrix of the part times `μ̄`. The
  package has no method that returns the parts. The parts add up in the latent space. They do not add up in the data
  space, because the mapping is not linear.
- **The DP groups with a linear mean in the mapping.** The training finds the true groups much less frequently than with
  a zero mean, but the true groups have the better lower bound ([results](mean-functions.md#dp-groups)). Smaller first
  values of the variances, or a start with a zero mean, are possible solutions. The ideas in
  [Better optima for the DP groups](#better-optima-for-the-dp-groups) also apply.

## Long sequences

A `GPPrior` costs `O(Q N³)` for each evaluation, and it does not work with mini-batches. Two methods can remove this
limit:

- A time prior with inducing points.
- For a Markov kernel, for example a Matérn kernel on the time, a Kalman filter with a cost of `O(N)`.
  [The GP prior on the latent space](svi-bound.md#the-gp-prior-on-the-latent-space) describes the relation between the
  time prior and Gauss-Markov processes.

## References

- A. C. Damianou and N. D. Lawrence. [Deep Gaussian processes](https://arxiv.org/abs/1211.0358). AISTATS, 2013.
- D. Duvenaud. [The kernel cookbook](https://www.cs.toronto.edu/~duvenaud/cookbook/): advice on covariance functions.
  2014.
- D. Duvenaud, J. R. Lloyd, R. Grosse, J. B. Tenenbaum, and Z. Ghahramani.
  [Structure discovery in nonparametric regression through compositional kernel
  search](https://arxiv.org/abs/1302.4922). ICML, 2013.
- M. N. Gibbs. Bayesian Gaussian processes for regression and classification. PhD thesis, University of Cambridge,
  1997.
- M. Heinonen, H. Mannerström, J. Rousu, S. Kaski, and H. Lähdesmäki.
  [Non-stationary Gaussian process regression with Hamiltonian Monte Carlo](https://arxiv.org/abs/1508.04319).
  AISTATS, 2016.
- M. C. Hughes and E. B. Sudderth. Memoized online variational inference for Dirichlet process mixture models. NIPS,
  2013.
- M. M. Noack, H. Luo, and M. D. Risser.
  [A unifying perspective on non-stationary kernels for deeper Gaussian processes](https://arxiv.org/abs/2309.10068).
  arXiv 2309.10068, 2023.
- C. J. Paciorek and M. J. Schervish. Spatial modelling using a new class of nonstationary covariance functions.
  Environmetrics 17, 2006.
- S. Remes, M. Heinonen, and S. Kaski. [Non-stationary spectral kernels](https://arxiv.org/abs/1705.08736). NIPS, 2017.
- S. Remes, M. Heinonen, and S. Kaski. [Neural non-stationary spectral kernel](https://arxiv.org/abs/1811.10978). arXiv
  1811.10978, 2018.
- S. Sun, G. Zhang, C. Wang, W. Zeng, J. Li, and R. Grosse.
  [Differentiable compositional kernel learning for Gaussian processes](https://arxiv.org/abs/1806.04326). ICML, 2018.
- A. G. Wilson and R. P. Adams.
  [Gaussian process kernels for pattern discovery and extrapolation](https://arxiv.org/abs/1302.4245). ICML, 2013.
- A. G. Wilson, Z. Hu, R. Salakhutdinov, and E. P. Xing. [Deep kernel learning](https://arxiv.org/abs/1511.02222).
  AISTATS, 2016.
