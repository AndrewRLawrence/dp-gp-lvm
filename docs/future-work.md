# Future work

This document lists extensions that the package does not have, and that are worth a study. Each section gives the
state of the package, the idea, and the questions to answer first.

## Contents

- [What a new kernel needs](#what-a-new-kernel-needs)
- [Non-stationary kernels](#non-stationary-kernels)
- [Kernels with a learned structure](#kernels-with-a-learned-structure)
- [A different kernel for each group](#a-different-kernel-for-each-group)
- [One time kernel for each latent dimension](#one-time-kernel-for-each-latent-dimension)
- [Better optima for the DP groups](#better-optima-for-the-dp-groups)
- [Mean functions](#mean-functions)
- [The fit of a new sequence](#the-fit-of-a-new-sequence)
- [Missing values at random](#missing-values-at-random)
- [Long sequences](#long-sequences)
- [Time and memory](#time-and-memory)
- [Predictions that are too confident](#predictions-that-are-too-confident)
- [Real data with known groups](#real-data-with-known-groups)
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

## One time kernel for each latent dimension

All latent dimensions share the kernel of a `GPPrior`, as in Damianou et al. (2016) and in the paper (supplemental
eq. 49). If the groups of observed dimensions change at different speeds, one length scale is not correct for all of
them.

A prototype gave each latent dimension its own RBF kernel. The test used `MRD` with the true groups and six synthetic
data sets with four groups. The length scales of the latent dimensions of the groups were 1.5, 3, 8, and 20 rows. The
dimension that all groups share had a length scale of 5 rows. The models predicted two gaps of 3 rows and the last 3
rows of each of the 4 sequences. The values are the means of the data sets, and a lower value is better:

| Kernel of the time prior | Objective | Error in the gaps | Error in the last rows |
|---|---:|---:|---:|
| One RBF kernel | 1515 | 0.46 | 0.64 |
| One sum of two RBF kernels | 1292 | 0.39 | 0.57 |
| One RBF kernel for each latent dimension (prototype) | 953 | 0.39 | 0.52 |

- The prototype was better than one RBF kernel on each data set, for each of the three values.
- With `DPGPLVM` on four of these data sets, the objective was also lower on each one (mean 1352, not 1755). The two
  errors were lower on three of the four.
- The five length scales were near to the true values on each data set. For the true values 1.5, 3, 5, 8, and 20, they
  were 1.3 to 1.9, 3.2 to 4.0, 4.7 to 5.3, 7 to 12, and 25 to 35.
- The model had two latent dimensions more than necessary. Their length scales became very long, so these dimensions
  were constant.
- With the same length scale for all latent dimensions (four data sets), the errors were equal.
- The order of the cost does not change, because each latent dimension already has its own Cholesky factorisation.

Until the package has this option, use a sum of two kernels with different initial length scales for such data.

Questions to answer first:

- The prior does not know the number of latent dimensions, because the user makes it before the model. Does the user
  give it, or does the model?
- Is one kernel for each latent dimension the new default? A model with a `GPPrior` from an earlier version then needs a
  rule for its saved parameters.
- Does each latent dimension also have its own prior variances of the mean function, and its own period?

## Better optima for the DP groups

The objective is not convex, and a run frequently stops in a local optimum. The package has training methods that
reach a lower objective than plain restarts with the same CPU time: `refine` for the `DPGPLVM` and the `SVIDPGPLVM`,
`cluster_start` for the `DPGPLVM`, and `fit(..., inducing="after-adam")` for the SVI models (the default).
[training-methods.md](training-methods.md) gives the causes of the local optima, the methods, and the results of their
tests. The tests and the development data sets in the list below are those of that document.

### Ideas that stay open

- **The moves for the SVI model in more cases.** `refine` for an `SVIDPGPLVM` needs the Gaussian likelihood and
  fixed samples, and its test showed no gain on real data
  ([results](training-methods.md#restarts-and-moves-for-the-svidpgplvm)). These parts stay open:
  - Other likelihoods. The moves use the bound of each observed dimension with q(U) at its optimum. This bound has a
    closed form only for the Gaussian likelihood. For each other likelihood, Newton steps can give it, as in
    `inducing="after-adam"`, at a higher cost.
  - Real data. With the full time, the moves gave no gain on the 3 real data sets of the test. A test with more real
    data sets can show where the moves help.
  - The division of the time. The method uses about half of its time for the moves, and it uses them after each
    restart. No test measured a rule that stops the moves early if the first trials of a restart keep nothing.
  - Mini-batches and new samples in each step. The moves need a deterministic objective, so they need fixed samples.
- **The number of steps of each restart.** No number of steps was the best for plain restarts. The CMU walk needs
  long restarts: there, plain restarts with 1500 steps were 110 lower than plain restarts with 600 steps, and the
  moves did not close this difference. A rule that selects the number of steps from the first restarts can help.
- **More steps for a trained model.** `fit` always starts with Adam steps, which increase the objective of a trained
  model at first. An option for L-BFGS steps only is safer there. In a test, it gave a smaller increase of the errors on
  later rows than `fit`, but also a smaller decrease of the objective
  ([results](training-methods.md#more-steps-and-the-errors-on-new-rows)).
- **Restarts that stop early.** Train many seeds for a small number of steps and continue only the best ones. On the
  development data sets, this changed the mean result by not more than 21. Thus, it had no part in the test on new
  data.
- **A different start of the latent space for each seed.** All seeds start at the same principal components. A random
  rotation of this start with a smaller first variance gave no clear gain on the development data sets: 12 lower in
  the mean, and better on 2 of 4 data sets. The moves `"rotate"` and `"reset"` of `refine` change the latent space
  after the training.
- **A better first division.** `cluster_start` gave a lower objective in the mean on small data sets with two groups. In
  the first test, with larger data sets, its gain was not clear. Its gain was large on two other types of data. These
  are walks of different people with only 60 training rows
  ([results](../experiments/README.md#fewer-training-rows-and-a-different-start)), and light curves of stars
  ([below](#real-data-with-known-groups)). Thus, some of the restarts of `Estimator` can use it. This needs a test at
  equal cost. A different measure than the ARD weights can give better clusters, for example the lower bound of each
  observed dimension with the hyperparameters of each other dimension. A first try of this measure in the move
  `"split"`, on 3 data sets with a linear mean in the mapping, was not better.
- **A measure that includes linear effects.** `refine`, `cluster_start`, `dimension_groups`, and the start of q(X\*)
  compare the ARD weights of the latent dimensions. But a latent dimension with a small ARD weight can have a large
  linear effect if the signal variance is large. The prior variance of the slope `σ² γ_q`, or the measure of
  `used_latent_dims`, can be better. `refine` keeps a change only if the objective is lower, so the present measure can
  make it slower, but not incorrect.
- **The two ways to use the optimum of q(U).** `inducing="after-adam"` (the default) and `"optimal"` gave the same
  objective in the mean ([results](training-methods.md#the-optimum-of-qu)), but `"optimal"` had better
  groups in that test. In the test before it, the order of the groups was the opposite. These parts stay open:
  - A test with the groups as the score, which was not a part of the rule of the two tests.
  - A method that starts one half of the restarts with each option. The two options stop in different local optima.
  - The predictions on test data. The two tests measured only the objective.
- **Moves for observed dimensions with more than one component.** For a `DPGPLVM` with a time prior, `refine` by default
  has only the moves `"reassign"`, `"merge"`, and `"split"`. Each of these moves gives almost all probability of each
  observed dimension to one DP component. If many observed dimensions had more than one component before the move, the
  objective can be higher after it. Then `refine` does not keep the move. This was frequent on 16 data sets with
  [walks of different people](training-methods.md#more-steps-and-the-errors-on-new-rows) and the time prior: `refine`
  kept no move for 7. For these 7, the same number of training steps without moves gave a lower objective, but not lower
  errors. Two other versions of `refine` gave no lower objective in a test on 4 of the 16 data
  sets. In the first version, a move changes only the observed dimensions that it moves to a different component. In the
  second version, the first move makes the components from clusters of the ARD weights. The clusters came from average
  linkage up to a cosine distance of 0.5. The distance was between the ARD weights, not between their square roots as in
  `dimension_groups`.
- **Newton steps for other likelihoods.** For counts and binary values, one run with the optimum of q(U) needs 1.4 to
  1.5 times the CPU time of a run with gradient steps. A rule for the number of Newton steps can make this better. For
  binary values, the optimum gave no lower objective.
- **The objective and the true groups.** A lower objective does not always come with better groups. In the tests of
  the moves, the methods with a lower objective also had better groups in the mean. But on one data set with four
  groups, the `SVIDPGPLVM` with moves was 212 lower than the better baseline, and its adjusted Rand index was 0.79
  against 0.93. The first test of `refine` and the test of `inducing="after-adam"` had the same 12 synthetic Gaussian
  data sets. On these, the adjusted Rand index was 0.62 to 0.74 for each method of the `SVIDPGPLVM`, and 0.79 to 0.99
  for each method of the `DPGPLVM`. Thus, the SVI model finds the true groups less frequently, also with the better
  training. In the test of the moves for the `SVIDPGPLVM`, the index was 0.88 with moves and 0.82 without. That test
  had different data sets, so its values do not compare with the values of the `DPGPLVM`. No test measured the two
  models with moves on the same data sets.

## Mean functions

The package has constant and linear mean functions, for the time prior and for the mapping.
[mean-functions.md](mean-functions.md) describes them. These topics are open:

- **Other basis functions.** A new subclass of `MeanFunction` works with `GPPrior` and the SVI models. A polynomial mean
  function diverges from the data quickly after the last point, so it needs a reason from the data.
- **The parts of a seasonal decomposition.** The prior of a latent dimension can be the sum of a trend, a season, and a
  remainder. The posterior mean of each part has a closed form: the covariance matrix of the part times the weights `w`
  of [the GP prior](svi-bound.md#the-gp-prior-on-the-latent-space). The package has no method that returns the parts.
  The sum of the parts is the latent path. This is not true in the data space, because the mapping is not linear.
- **The DP groups with a linear mean in the mapping.** Restarts and `refine` find the true groups much more frequently
  than plain restarts, but less frequently than with a zero mean: the adjusted Rand index was 0.67 against 0.83
  ([results](mean-functions.md#restarts-and-moves-for-the-dp-groups)). About one half of the results without the true
  groups are local optima. Smaller first values of the variances, or a start with a zero mean, are possible solutions
  for them. Most of the others have a lower objective than the best known model with the true groups. For these, a
  better optimiser is possibly not sufficient. A different prior of the variances of the slopes is an idea to test. But
  the zero mean also has such results, so this prior is not the only possible cause. Two changes of `refine` were not
  better on 20 development data sets: `"rotate"` and `"reset"` that also change the variances of the slopes, and
  `"split"` without its second step, which moves each dimension to the better part.

## The fit of a new sequence

For a new sequence with many missing values, the fit of q(X\*) can stop in a local optimum. A small test used the five
data sets of `experiments.hidden_groups --data synthetic --dynamic`, the MRD model with the true groups, and the test
sequences without one half of the columns. The reference is a fit that starts at the solution for the complete data,
which a user does not have. On three of the data sets, the lower bound was less than 3 below the reference. On the other
two, it was 27 and 188 below the reference. There, the error of one of the four test sequences was 1.6 and 1.7 times
that of the reference. More than one start is an idea to test. But a start from separate fits of the rows was not
better, and a start at the mean of five training rows was worse.

## Missing values at random

For test data, the collapsed bound has one block for all observed dimensions with values in the same rows. If the
missing values are at random, each observed dimension is a different block, and a prediction is slow. For example,
`Estimator.impute` of a `BayesianGPLVM` with 100 test rows and 20 columns needed 0.5 s for 4 missing columns, but 9.4 s
for 20% missing values at random. One batch with a mark for each observed value can calculate all blocks at the same
time. A prototype for the `BayesianGPLVM` and the `DPGPLVM` gave the same bound, and each step was 4 to 43 times faster.
These points are open: mean functions, `MRD`, and one more argument for the psi statistics of a kernel.

## Long sequences

A `GPPrior` costs `O(Q N³)` for each evaluation, for `N` rows in the longest sequence. Mini-batches do not reduce this
cost. Two methods can remove this limit:

- A time prior with inducing points.
- For a Markov kernel, for example a Matérn kernel on the time, a Kalman filter with a cost of `O(N)`.
  [The GP prior on the latent space](svi-bound.md#the-gp-prior-on-the-latent-space) describes the relation between the
  time prior and Gauss-Markov processes.

## Time and memory

- **Restarts at the same time.** `fit_restarts` trains one model after the other. A test trained 4 `DPGPLVM` models in 4
  processes, on a computer with 4 cores. The final objectives were the same. The training took 34% of the time for 100
  rows, 30 observed dimensions, and 35 inducing points. For 400 rows, 60 observed dimensions, and 50 inducing points, it
  took 71%. `fit_restarts` and `Estimator` need an argument for the number of processes. Each process needs its own
  memory and only one thread ([numerical notes](../README.md#numerical-notes)).
- **One kernel for each component after the training.** By default, `DPGPLVM` has one kernel for each observed
  dimension. After the training, each observed dimension frequently has almost all of its probability on one DP
  component. `MRD` with these components as views and with the same inducing points then has almost the same bound. This
  is not so if observed dimensions have their probability on more than one component. The [walks of different
  people](../experiments/README.md#the-groups-from-the-ard-weights) with the time prior are an example. In the larger
  example above with 4 groups, a training step of `MRD` took 9% of the time. A prediction at an uncertain latent point
  took 10%. A function can make the `MRD` from a trained `DPGPLVM`, for more training steps and for the predictions.
- **The memory of a training step.** `DPGPLVM` keeps values for each observed dimension, each row, and each pair of
  inducing points. This is approximately 1 GB for the larger example. In a test, the backward pass computed the largest
  of these values again. This saved only 20% of the memory and took 33% to 70% more time, so it is not a solution.
- **The best values of the DP distributions.** For given probabilities of the DP components, q(V) and q(α) have updates
  in closed form (Blei and Jordan, 2006). The package trains their `2 T` parameters with gradients. The updates can make
  the number of steps smaller. No test measured this.
- **Graphics devices.** The package works with a CUDA device, but no test used a real one. A measurement can show the
  size of the data from which it is faster than a CPU. The graphics devices of Apple have no float64. With float32, the
  results are not sufficiently accurate ([numerical notes](../README.md#numerical-notes)).

## Predictions that are too confident

On some real data, the predicted standard deviations are too small. Examples are the
[walkers](../experiments/README.md#hidden-groups-of-observed-dimensions), the
[walks of different people](../experiments/README.md#walks-of-different-people), and the
[forecasts with a periodic kernel](../experiments/README.md#interpolation-and-forecast-of-a-walk). The predictions use one
value for each hyperparameter and an approximate q(X\*), so they do not include all of the uncertainty. A simple first
test is one factor for the standard deviations, from the errors on rows that are not in the training data. Student-t
noise in an SVI model is a second idea.

## Real data with known groups

A test of the groups needs data with known groups, and a test of the time prior needs sequences. The repository has the
[walks of different people](../experiments/README.md#walks-of-different-people). But their correlations show the groups,
so `MRD` with clusters of the observed dimensions is as good as the `DPGPLVM` there. The data in this table are
candidates for more tests. Read the licence before you add data to the repository.

| Data | Groups | Rows |
|---|---|---|
| [Light curves of the Kepler mission](https://archive.stsci.edu/missions-and-data/kepler), for example of RR Lyrae stars. [Most data of this archive](https://archive.stsci.edu/data_use.html) are in the public domain | The stars. The observed dimensions of a star are its brightness at a time and at some delays before it | One row for each 30 minutes, approximately 90 days in each file |
| [Signals of people on a treadmill](https://physionet.org/content/simultaneous-measurements/1.0.2/) (CC BY 4.0) | The heart, the legs, and the breath. The five devices are not the groups, because some of them measure more than one of the three | 256 rows per second, 13 people, 5 minutes for each task |
| Two people who walk together, from the [CMU database](http://mocap.cs.cmu.edu/) (free to use) | The people, or the parts of the body if the people walk in step, as subjects 20 and 21 do | 120 frames per second, short walks |
| [Daily and sports activities](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) (CC BY 4.0) | Five sensor units on the body, each with nine sensors | 25 rows per second, 8 people, 19 activities |
| [Gait in Parkinson's disease](https://physionet.org/content/gaitpdb/) (ODC-BY 1.0) | The two feet, each with eight force sensors | 100 rows per second, approximately 2 minutes for each walk |

Small tests with some data gave these results. The code of the tests is not in the repository:

- **Stars and treadmill.** Each data set had 120 training rows and no time prior. One half of the observed dimensions
  was missing in each of the 60 test rows. The table gives the mean of the root mean squared error of the standardised
  data. The fi-MRD has one view for each observed dimension. The next MRD has clusters of the observed dimensions as its
  views, from their correlations. For the last column, each restart of the DP-GP-LVM started from `cluster_start` with
  `max_groups=6`:

  | Data | Bayesian GP-LVM | fi-MRD | MRD, clusters | MRD, true groups | DP-GP-LVM | DP-GP-LVM, `cluster_start` |
  |---|---:|---:|---:|---:|---:|---:|
  | 4 of 7 stars (3 data sets) | 0.85 | 0.43 | 0.15 | 0.14 | 0.67 | 0.16 |
  | Treadmill (2 people) | 0.74 | - | 0.54 | 0.52 | 0.59 | 0.55 |

  With only 7 stars, the 3 data sets are not independent: each two of them share one or two stars. From the default
  start, the DP-GP-LVM did not find the 4 stars. From `cluster_start`, it found them on each data set. Its objective was
  then −140 in the mean, not 2828. On the treadmill, MRD with the devices as its views had an error of 0.80. Thus, these
  incorrect groups were worse than only one group. A Gaussian distribution of the rows, without a latent space, had
  errors of 0.72 and 0.65. Thus, the Bayesian GP-LVM was worse than this simple reference. These data have the same
  limit as the walks of different people: MRD with the clusters was as good as the DP-GP-LVM.
- **Two people who walk in step.** This test used 7 recordings of the subjects 20 and 21. They are two walks with linked
  arms, two synchronised walks, and three marches. In a new recording, the legs of one person predicted the legs of the
  other person (kernel ridge, R² = 0.58). The arms of the same person did not predict them (0.02). But with linked arms
  or in a march, the arms do not move as in a usual walk. If the second person came from a different recording, the legs
  of that person did not predict the legs of the first person (−0.10). Thus, the legs of the two people can be one
  group. But the parts of the body were not clearly better groups than the people. In a kernel regression with given
  groups, the error was lower by only 0.06 ± 0.03 with the parts of the body. The groups of the DP-GP-LVM do not show if
  the people walk in step. In all 6 fits, the groups were parts of the body, with the two people together. But this was
  also so in 3 of 6 fits with the second person from a different recording. Only 2 of these 6 fits divided the people.
  The recordings have only 1.8 to 2.4 seconds.
- **Two people who do not move in step**, for example in a conversation or a ball game. On 4 recordings, MRD with the
  people as its views was not clearly better than the Bayesian GP-LVM.
- **[Appliances energy data](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction).** The rooms are not
  the groups. Over the 4.5 months, the temperature of a room follows the temperatures of the other rooms, not its own
  humidity. The types of the sensors are possible groups. But MRD with these groups was not clearly better than the
  Bayesian GP-LVM.

## References

- D. M. Blei and M. I. Jordan. Variational inference for Dirichlet process mixtures. Bayesian Analysis 1, 2006.
- A. C. Damianou and N. D. Lawrence. [Deep Gaussian processes](https://arxiv.org/abs/1211.0358). AISTATS, 2013.
- A. C. Damianou, M. K. Titsias, and N. D. Lawrence. Variational inference for latent variables and uncertain
  inputs in Gaussian processes. JMLR 17, 2016.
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
