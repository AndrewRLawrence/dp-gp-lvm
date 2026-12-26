"""The public names of the package. A change to a list in this file is a change to the public API."""

from types import ModuleType

import pytest

import dp_gp_lvm
from dp_gp_lvm import kernels, latent_priors, likelihoods, means, svi

#: The names that a user imports from ``dp_gp_lvm``: what a user makes, calls, or gets as a result.
TOP_LEVEL = {
    "models": ["BayesianGPLVM", "MRD", "DPGPLVM", "SVIBayesianGPLVM", "SVIMRD", "SVIDPGPLVM"],
    "training": ["fit", "fit_restarts", "Restarts", "refine", "Refinement", "Move", "cluster_start"],
    "analysis": ["used_latent_dims", "dimension_groups"],
    "kernels": [
        "ARDRBFKernel",
        "ARDMatern12Kernel",
        "ARDMatern32Kernel",
        "ARDMatern52Kernel",
        "ARDRationalQuadraticKernel",
        "ARDPeriodicKernel",
        "ARDLinearKernel",
        "SumKernel",
        "ProductKernel",
    ],
    "likelihoods": [
        "GaussianLikelihood",
        "StudentTLikelihood",
        "LaplaceLikelihood",
        "BernoulliLikelihood",
        "PoissonLikelihood",
        "BetaLikelihood",
        "MixedLikelihood",
    ],
    "priors on the latent space": ["GPPrior", "StandardNormalPrior"],
    "mean functions": ["ConstantMean", "LinearMean"],
    "interface in the style of scikit-learn": ["Estimator"],
    "results": [
        "LatentPrediction",
        "MissingDataPrediction",
        "InputPrediction",
        "ViewsInputPrediction",
        "NewDataBound",
        "MissingDataBound",
        "ViewsMissingDataBound",
    ],
    "other": ["DirichletProcess", "__version__"],
}

#: The public names of the modules that have base classes and types. A user makes the names of the top level.
#: The other names are for an extension, for example a new kernel, and for type hints.
MODULES: dict[ModuleType, list[str]] = {
    kernels: [
        *TOP_LEVEL["kernels"],
        "Kernel",
        "ElementaryKernel",
        "StationaryKernel",
        "CombinationKernel",
        "KernelCombination",
        "KernelFamily",
    ],
    likelihoods: [*TOP_LEVEL["likelihoods"], "Likelihood", "UNIT_INTERVAL_MARGIN"],
    latent_priors: [
        *TOP_LEVEL["priors on the latent space"],
        "LatentPrior",
        "Posterior",
        "JointLatents",
    ],
    means: [*TOP_LEVEL["mean functions"], "MeanFunction", "PsiMeanFunction"],
    svi: [
        "SVIBayesianGPLVM",
        "SVIMRD",
        "SVIDPGPLVM",
        "SVIModel",
        "SingleViewSVIModel",
        "View",
        "DEFAULT_SAMPLES",
        "EVALUATION_SAMPLES",
        "MIN_FIXED_SAMPLES",
        "TEST_FIT_SAMPLES",
    ],
}


def test_top_level_names() -> None:
    expected = [name for group in TOP_LEVEL.values() for name in group]
    assert len(expected) == len(set(expected))
    assert sorted(dp_gp_lvm.__all__) == sorted(expected)
    for name in expected:
        assert hasattr(dp_gp_lvm, name)


@pytest.mark.parametrize("module", MODULES, ids=[module.__name__ for module in MODULES])
def test_module_names(module: ModuleType) -> None:
    expected = MODULES[module]
    assert sorted(module.__all__) == sorted(expected)
    for name in expected:
        assert hasattr(module, name)
        # A name of the top level is the same object in its module.
        assert (name in dp_gp_lvm.__all__) == (getattr(dp_gp_lvm, name, None) is getattr(module, name))
