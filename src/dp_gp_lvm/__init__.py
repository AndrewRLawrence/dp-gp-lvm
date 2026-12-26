"""DP-GP-LVM: a Bayesian non-parametric model that learns multivariate dependency structures.

The package implements the model of Lawrence, Ek, and Campbell (ICML 2019) in PyTorch. It also contains the two
models that DP-GP-LVM generalises: the Bayesian GP-LVM and Manifold Relevance Determination (MRD).
"""

from importlib.metadata import version

from dp_gp_lvm.dimensions import dimension_groups, used_latent_dims
from dp_gp_lvm.dirichlet_process import DirichletProcess
from dp_gp_lvm.dp_gp_lvm import DPGPLVM
from dp_gp_lvm.estimator import Estimator
from dp_gp_lvm.gplvm import MRD, BayesianGPLVM
from dp_gp_lvm.kernels import (
    ARDLinearKernel,
    ARDMatern12Kernel,
    ARDMatern32Kernel,
    ARDMatern52Kernel,
    ARDPeriodicKernel,
    ARDRationalQuadraticKernel,
    ARDRBFKernel,
    ProductKernel,
    SumKernel,
)
from dp_gp_lvm.latent_priors import GPPrior, StandardNormalPrior
from dp_gp_lvm.likelihoods import (
    BernoulliLikelihood,
    BetaLikelihood,
    GaussianLikelihood,
    LaplaceLikelihood,
    MixedLikelihood,
    PoissonLikelihood,
    StudentTLikelihood,
)
from dp_gp_lvm.means import ConstantMean, LinearMean
from dp_gp_lvm.prediction import (
    InputPrediction,
    LatentPrediction,
    MissingDataBound,
    MissingDataPrediction,
    NewDataBound,
    ViewsInputPrediction,
    ViewsMissingDataBound,
)
from dp_gp_lvm.refinement import Move, Refinement, refine
from dp_gp_lvm.restarts import Restarts, fit_restarts
from dp_gp_lvm.starts import cluster_start
from dp_gp_lvm.svi import SVIDPGPLVM, SVIMRD, SVIBayesianGPLVM
from dp_gp_lvm.training import fit

__version__ = version("dp-gp-lvm")

__all__ = [
    "DPGPLVM",
    "MRD",
    "SVIDPGPLVM",
    "SVIMRD",
    "ARDLinearKernel",
    "ARDMatern12Kernel",
    "ARDMatern32Kernel",
    "ARDMatern52Kernel",
    "ARDPeriodicKernel",
    "ARDRBFKernel",
    "ARDRationalQuadraticKernel",
    "BayesianGPLVM",
    "BernoulliLikelihood",
    "BetaLikelihood",
    "ConstantMean",
    "DirichletProcess",
    "Estimator",
    "GPPrior",
    "GaussianLikelihood",
    "InputPrediction",
    "LaplaceLikelihood",
    "LatentPrediction",
    "LinearMean",
    "MissingDataBound",
    "MissingDataPrediction",
    "MixedLikelihood",
    "Move",
    "NewDataBound",
    "PoissonLikelihood",
    "ProductKernel",
    "Refinement",
    "Restarts",
    "SVIBayesianGPLVM",
    "StandardNormalPrior",
    "StudentTLikelihood",
    "SumKernel",
    "ViewsInputPrediction",
    "ViewsMissingDataBound",
    "__version__",
    "cluster_start",
    "dimension_groups",
    "fit",
    "fit_restarts",
    "refine",
    "used_latent_dims",
]
