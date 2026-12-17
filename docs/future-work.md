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

The objective is not convex, and the DP assignments frequently stop in a local optimum. The tests of the warm-up have
577 runs of 1500 steps, with different training schedules, on 19 problems. A problem is a model and a synthetic data set
with two or four true groups. The lowest objective of all runs on a problem is the lowest known objective.

- A run with the default training stops at an objective that is 243 higher than the lowest known objective (median of
  139 runs).
- 24 of these 139 runs stopped with one group. For each of them, a different run with more groups has a lower objective.
  Thus, one group was the result of the optimisation, not of the evidence.
- The run with the lowest known objective has the true groups in 11 of the 19 problems. In the others, it has a
  different division, and in 2 problems it has one group. Thus, a lower objective does not always give the true groups.

`fit_restarts` and a long `warm_up` help, but they do not solve the problem. These are ideas for a better method:

- **First values from the data.** Now, the first assignments are random. A first clustering of the observed dimensions
  can replace them, for example from the ARD weights of one GP for each dimension on the latent space of a trained
  `SVIBayesianGPLVM`.
- **Split and merge moves.** After convergence, split a group or merge two groups, train for some steps, and keep the
  result if the objective is lower. Hughes and Sudderth (2013) use birth and merge moves for DP mixture models. A move of
  this type can leave a local optimum, and the objective never becomes worse.
- **Restarts that stop early.** Train many seeds for a small number of steps and continue only the best ones. The
  cost of a fixed number of full restarts then gives more seeds.

A study must use more than one data set, and it must confirm the result with new seeds. A first study of the warm-up
gave a large improvement, and new seeds did not confirm it.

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
