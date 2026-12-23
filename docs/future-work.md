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
- [Data with very many observed dimensions](#data-with-very-many-observed-dimensions)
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

The objective is not convex, and a run frequently stops in a local optimum. The package has training methods that
reach a lower objective than plain restarts with the same CPU time: `refine` for the `DPGPLVM` and the `SVIDPGPLVM`,
`cluster_start` for the `DPGPLVM`, and `fit(..., inducing="after-adam")` for the `SVIDPGPLVM`.
[training-methods.md](training-methods.md) gives the causes of the local optima, the methods, and the results of their
tests. The tests and the development data sets in the list below are those of that document.

### Ideas that stay open

- **The moves for the SVI model in more cases.** `refine` for an `SVIDPGPLVM` needs the Gaussian likelihood and
  fixed samples, and its test showed no gain on real data
  ([results](training-methods.md#results-for-the-moves-of-the-svidpgplvm)). These parts stay open:
  - Other likelihoods. The moves use the bound of each observed dimension with q(U) at its optimum. This bound has a
    closed form only for the Gaussian likelihood. For each other likelihood, Newton steps can give it, as in
    `inducing="after-adam"`, at a higher cost.
  - Real data. With the full time, the moves gave no gain on the 3 real data sets of the test. A test with more real
    data sets can show where the moves help.
  - The division of the time. The method uses about half of its time for the moves, and it uses them after each
    restart. A rule that stops the moves early if the first trials of a restart keep nothing was not tested.
  - Mini-batches and new samples in each step. The moves need a deterministic objective, so they need fixed samples.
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
- **A better first division.** `cluster_start` gave a lower objective in the mean on small data sets with two groups. In
  the first test, with larger data sets, its gain was not clear. A different measure than the ARD weights can give
  better clusters, for example the lower bound of each observed dimension with the hyperparameters of each other
  dimension. A first try of this measure in the move `"split"`, on 3 data sets with a linear mean in the mapping, was
  not better.
- **The default training of q(U).** `inducing="after-adam"` was better than gradient steps on each of 18 data sets
  with the RBF kernel. A test with 4 data sets, the rational quadratic kernel, and a larger model did not confirm
  this. A larger test with more kernels and sizes can show if `"after-adam"` can become the default, and for which
  models `"optimal"` is better. In the small test, `"optimal"` was the best method on 3 of 4 data sets.
- **Newton steps for other likelihoods.** On the 4 data sets of counts, `"after-adam"` was 64 lower than the better
  baseline at equal cost (4 of 4 data sets). Each evaluation is 2 to 4 times as expensive, so a rule for the number
  of Newton steps can make this better.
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
  function goes away from the data quickly after the last point, so it needs a reason from the data.
- **The parts of a seasonal decomposition.** The prior of a latent dimension can be the sum of a trend, a season, and a
  remainder. The posterior mean of each part has a closed form: the covariance matrix of the part times `μ̄`. The
  package has no method that returns the parts. The parts add up in the latent space. They do not add up in the data
  space, because the mapping is not linear.
- **The DP groups with a linear mean in the mapping.** Restarts and `refine` find the true groups much more frequently
  than plain restarts, but less frequently than with a zero mean: the adjusted Rand index was 0.67 against 0.83
  ([results](mean-functions.md#restarts-and-moves-for-the-dp-groups)). About one half of the results without the true
  groups are local optima. Smaller first values of the variances, or a start with a zero mean, are possible solutions
  for them. Most of the others have a lower objective than the best known model with the true groups. For these, a
  better optimiser is possibly not sufficient. A different prior of the variances of the slopes is an idea to test. But
  the zero mean also has such results, so this prior is not the only possible cause.

## Long sequences

A `GPPrior` costs `O(Q N³)` for each evaluation, and it does not work with mini-batches. Two methods can remove this
limit:

- A time prior with inducing points.
- For a Markov kernel, for example a Matérn kernel on the time, a Kalman filter with a cost of `O(N)`.
  [The GP prior on the latent space](svi-bound.md#the-gp-prior-on-the-latent-space) describes the relation between the
  time prior and Gauss-Markov processes.

## Data with very many observed dimensions

The data term of the collapsed bound is `‖C Y‖²`, with the `M x N` matrix `C` and the `N x D` data `Y`. For the
`BayesianGPLVM` and for each view of the `MRD`, each evaluation costs `O(D M N)`. An earlier version computed
`tr(Cᵀ C Y Yᵀ)`. That form is faster only for a small number of observations and a very large number of observed
dimensions, for example 100 observations and 100,000 dimensions.

The idea is to compute a matrix `R` with `R Rᵀ = Y Yᵀ` one time, before the training. `R` has the shape `N x N`, and an
eigendecomposition of `Y Yᵀ` gives it. Then `‖C R‖²` is equal to `‖C Y‖²`, and each evaluation costs `O(M N²)`. This
cost does not change with `D`. Damianou et al. (2016), section 3.4, describe this method. They used it for video data
with each pixel as an observed dimension. The table gives the time of one objective evaluation and its gradient for a
`BayesianGPLVM` with 25 inducing points, on 4 CPU threads:

| `N` | `D` | Earlier version | This version | With `R` |
|---|---|---|---|---|
| 100 | 1000 | 3.3 ms | 3.2 ms | 3.1 ms |
| 100 | 20,000 | 4.1 ms | 4.1 ms | 2.6 ms |
| 100 | 100,000 | 10.4 ms | 16.8 ms | 2.7 ms |
| 300 | 3000 | 7.8 ms | 5.0 ms | 4.3 ms |
| 300 | 30,000 | 39.4 ms | 13.4 ms | 5.2 ms |

In this test, the bound with `R` was equal to the bound with `Y`, except for rounding errors. The first computation of
`R` was less than 0.2 seconds.

Questions to answer first:

- When does the model use `R`? It is an advantage only if `D` is larger than `N`.
- What do the bounds for new data and for missing data use? They have other rows and columns of `Y`, so each one needs
  its own matrix. The data do not change during the fit of q(X\*), so one computation for each fit is sufficient.
- Does the `DPGPLVM` need this? It has one matrix `C` for each observed dimension, so `R` does not help there. With
  `expectation="mixture"`, all dimensions share the `T` matrices of the components, but each dimension has its own
  weights. That needs one matrix `R` for each component, and these change in each step.

## References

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
