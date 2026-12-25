"""Naive numpy reference implementations (oracles) for the unit tests.

These functions use explicit loops, inverses, and determinants. They follow the equations of the paper and its
supplemental material, not the stable formulation of the package. Most of them are ports of the legacy unit tests.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
from scipy.integrate import quad
from scipy.special import digamma, gammaln

JITTER = 1.0e-8


def rbf_covariance(x0, gamma, alpha, beta, x1=None, *, include_noise=False, include_jitter=False):
    """One ARD RBF kernel. gamma is (Q,), alpha and beta are scalars."""
    square = x1 is None
    x1 = x0 if x1 is None else x1
    k = np.zeros((x0.shape[0], x1.shape[0]))
    for i in range(x0.shape[0]):
        for j in range(x1.shape[0]):
            k[i, j] = alpha * np.exp(-0.5 * np.sum(gamma * (x0[i] - x1[j]) ** 2))
    if square and include_noise:
        k += np.eye(x0.shape[0]) / beta
    if square and include_jitter:
        k += JITTER * np.eye(x0.shape[0])
    return k


def psi_0(num_samples, alpha):
    return num_samples * alpha


def psi_1(x_mean, x_var, x_u, gamma, alpha):
    n, q = x_mean.shape
    m = x_u.shape[0]
    log_psi = np.log(alpha) * np.ones((n, m))
    for i in range(n):
        for k in range(m):
            for j in range(q):
                denominator = gamma[j] * x_var[i, j] + 1.0
                log_psi[i, k] -= 0.5 * (np.log(denominator) + gamma[j] * (x_mean[i, j] - x_u[k, j]) ** 2 / denominator)
    return np.exp(log_psi)


def psi_2(x_mean, x_var, x_u, gamma, alpha):
    n, q = x_mean.shape
    m = x_u.shape[0]
    result = np.zeros((m, m))
    for i in range(n):
        for k1 in range(m):
            for k2 in range(m):
                log_value = 2.0 * np.log(alpha)
                for j in range(q):
                    denominator = 2.0 * gamma[j] * x_var[i, j] + 1.0
                    x_bar = 0.5 * (x_u[k1, j] + x_u[k2, j])
                    log_value -= (
                        0.5 * np.log(denominator)
                        + 0.25 * gamma[j] * (x_u[k1, j] - x_u[k2, j]) ** 2
                        + gamma[j] * (x_mean[i, j] - x_bar) ** 2 / denominator
                    )
                result[k1, k2] += np.exp(log_value)
    return result


def statistics(x_mean, x_var, x_u, gamma, alpha, v=None):
    """K_uu and the psi statistics of an RBF kernel, and of a mean function h(x)ᵀ w with w ~ N(0, diag(v)).

    v is (K,) for the first K functions of h(x) = (1, x). The weights are more inducing variables: their block of K_uu
    is diag(v), and their features are diag(v) h(x). The package uses the features sqrt(v) h(x), with an identity block.
    """
    n, q = x_mean.shape
    k_uu = rbf_covariance(x_u, gamma, alpha, None, include_jitter=True)
    p0, p1, p2 = psi_0(n, alpha), psi_1(x_mean, x_var, x_u, gamma, alpha), psi_2(x_mean, x_var, x_u, gamma, alpha)
    if v is None:
        return k_uu, p0, p1, p2
    m, k = x_u.shape[0], len(v)
    all_k_uu, all_p1, all_p2 = np.zeros((m + k, m + k)), np.zeros((n, m + k)), np.zeros((m + k, m + k))
    all_k_uu[:m, :m], all_p1[:, :m], all_p2[:m, :m] = k_uu, p1, p2
    all_k_uu[m:, m:] = np.diag(v)
    for i in range(n):
        # The moments of (1, x_i): the first function is constant, so its variance is zero.
        mean = np.concatenate([[1.0], x_mean[i]])[:k]
        outer = np.outer(mean, mean) + np.diag(np.concatenate([[0.0], x_var[i]])[:k])
        p0 += np.sum(v * np.diag(outer))
        all_p1[i, m:] = v * mean
        all_p2[m:, m:] += np.diag(v) @ outer @ np.diag(v)
        for a in range(m):
            all_p2[a, m] += v[0] * p1[i, a]
            for j in range(min(q, k - 1)):
                gamma_s = gamma[j] * x_var[i, j]
                all_p2[a, m + 1 + j] += v[1 + j] * p1[i, a] * (x_mean[i, j] + gamma_s * x_u[a, j]) / (1.0 + gamma_s)
    all_p2[m:, :m] = all_p2[:m, m:].T
    return all_k_uu, p0, all_p1, all_p2


def free_energy(y, x_mean, x_var, x_u, gamma, alpha, beta, v=None):
    """The free energy F of one kernel, with or without a mean function."""
    return free_energy_of_statistics(y, beta, *statistics(x_mean, x_var, x_u, gamma, alpha, v))


def free_energy_of_statistics(y, beta, k_uu, p0, p1, p2):
    """The free energy F of supplemental eq. 14, with explicit inverses and determinants."""
    n, d = y.shape
    w = beta * np.eye(n) - beta**2 * p1 @ np.linalg.inv(beta * p2 + k_uu) @ p1.T
    yy_t = y @ y.T
    return (
        0.5 * n * d * np.log(beta)
        + 0.5 * d * np.log(np.linalg.det(k_uu))
        - 0.5 * n * d * np.log(2.0 * np.pi)
        - 0.5 * d * np.log(np.linalg.det(beta * p2 + k_uu))
        - 0.5 * d * beta * p0
        + 0.5 * d * beta * np.trace(np.linalg.inv(k_uu) @ p2)
        - 0.5 * np.trace(w @ yy_t)
    )


def _solve(a, b):
    """Return a⁻¹ b and log|a| for a positive definite matrix of decimal numbers, by Gaussian elimination."""
    a, b, log_det = a.copy(), b.copy(), Decimal(0)
    for i in range(len(a)):
        log_det += a[i, i].ln()
        a[i], b[i] = a[i] / a[i, i], b[i] / a[i, i]
        for j in range(len(a)):
            if j != i:
                a[j], b[j] = a[j] - a[j, i] * a[i], b[j] - a[j, i] * b[i]
    return b, log_det


def exact_free_energy(y, x_mean, x_var, x_u, gamma, alpha, beta):
    """The free energy F of one RBF kernel (supplemental eq. 14), calculated with 50 digits."""
    exp, ln, number = (np.vectorize(f, otypes=[object]) for f in (Decimal.exp, Decimal.ln, Decimal))
    with localcontext(prec=50):
        y, x_mean, x_var, x_u, gamma = (number(value) for value in (y, x_mean, x_var, x_u, gamma))
        alpha, beta, (n, d) = Decimal(alpha), Decimal(beta), y.shape
        difference, middle = x_u[:, None] - x_u, (x_u[:, None] + x_u) / 2
        k_uu = alpha * exp(-(difference**2 @ gamma) / 2) + Decimal(JITTER) * np.eye(len(x_u), dtype=int)
        s = 1 + gamma * x_var
        exponent = ((x_mean[:, None] - x_u) ** 2 * (gamma / s)[:, None]).sum(axis=2)
        projected = (alpha * exp(-(exponent + ln(s).sum(axis=1, keepdims=True)) / 2)).T @ y
        s = 1 + 2 * gamma * x_var
        p2 = sum(
            alpha**2 * exp(-(difference**2 @ gamma) / 4 - (mean - middle) ** 2 @ (gamma / si) - ln(si).sum() / 2)
            for mean, si in zip(x_mean, s, strict=True)
        )
        ratio, log_det_k = _solve(k_uu, p2)
        posterior, log_det = _solve(k_uu + beta * p2, projected)
        total = n * d * (beta.ln() - Decimal(np.log(2.0 * np.pi))) + d * (log_det_k - log_det)
        total += d * beta * (np.trace(ratio) - n * alpha) - beta * (y**2).sum()
        return float(total + beta**2 * (projected * posterior).sum()) / 2


def kl_standard_normal(x_mean, x_var):
    n, q = x_mean.shape
    return 0.5 * (np.sum(x_mean**2) + np.sum(x_var) - np.sum(np.log(x_var)) - n * q)


def log_normal_log_pdf(x):
    return -np.log(x) - 0.5 * (np.log(2.0 * np.pi) + np.log(x) ** 2)


def dp_elbo(phi, gamma_1, gamma_2, w_1, w_2, s_1, s_2):
    """The DP lower bound of supplemental eqs. 42 to 47."""
    t = phi.shape[1]
    tail = np.cumsum(phi[:, ::-1], axis=-1)[:, ::-1][:, 1:]
    digamma_sum = digamma(gamma_1 + gamma_2)
    ev_z = np.sum(phi[:, :-1] * (digamma(gamma_1) - digamma_sum) + tail * (digamma(gamma_2) - digamma_sum))
    ev_v = (t - 1.0) * (digamma(w_1) - np.log(w_2)) + ((w_1 / w_2) - 1.0) * np.sum(digamma(gamma_2) - digamma_sum)
    ev_alpha = s_1 * np.log(s_2) - gammaln(s_1) + (s_1 - 1.0) * (digamma(w_1) - np.log(w_2)) - s_2 * (w_1 / w_2)
    entropy_z = -np.sum(phi * np.log(phi))
    total = gamma_1 + gamma_2
    entropy_v = np.sum(
        gammaln(gamma_1)
        + gammaln(gamma_2)
        - gammaln(total)
        - (gamma_1 - 1.0) * digamma(gamma_1)
        - (gamma_2 - 1.0) * digamma(gamma_2)
        + (total - 2.0) * digamma(total)
    )
    entropy_alpha = w_1 - np.log(w_2) + gammaln(w_1) + (1.0 - w_1) * digamma(w_1)
    return ev_z + ev_v + ev_alpha + entropy_z + entropy_v + entropy_alpha


def softplus(x):
    return np.log1p(np.exp(x))


def covariance_with_mean(x0, x1, gamma, alpha, v=None):
    """The covariance k(x, x') + h(x)ᵀ diag(v) h(x') of Rasmussen and Williams (2006), eq. (2.40)."""
    k = rbf_covariance(x0, gamma, alpha, None, x1)
    if v is None:
        return k
    size = len(v)
    return k + linear_basis(x0)[:, :size] @ np.diag(v) @ linear_basis(x1)[:, :size].T


def gp_log_marginal_likelihood(y, x, gamma, alpha, beta, v=None):
    """The exact log marginal likelihood of independent GP columns with RBF covariance, and a mean function."""
    n, d = y.shape
    k = covariance_with_mean(x, x, gamma, alpha, v) + np.eye(n) / beta
    sign, log_det = np.linalg.slogdet(k)
    assert sign > 0
    return -0.5 * (d * log_det + np.trace(y.T @ np.linalg.solve(k, y)) + n * d * np.log(2.0 * np.pi))


def predictive_moments(y_unobserved, x_mean, x_var, x_u, gamma, alpha, beta, v, test_mean, test_var):
    """The predictive mean and variance of each test point and unobserved dimension, for one kernel.

    This is the formula of Titsias and Lawrence (2010), section 4, and Damianou et al. (2016), eqs. (40) and (41), for
    one test point x*: E(f*) = Λᵀ ψ1* and Cov(f*) = Λᵀ (Ψ2* - ψ1* ψ1*ᵀ) Λ + (ψ0* - tr[(K_uu⁻¹ - (K_uu + β Ψ2)⁻¹) Ψ2*])
    I, with Λ = β (K_uu + β Ψ2)⁻¹ Ψ1ᵀ Y_U. The training statistics use q(X). The predictive variance of y* adds β⁻¹.
    Returns the means and the variances, each with the shape (N*, Du).
    """
    k_uu, _, train_p1, train_p2 = statistics(x_mean, x_var, x_u, gamma, alpha, v)
    sigma = np.linalg.inv(k_uu + beta * train_p2)
    lam = beta * sigma @ train_p1.T @ y_unobserved
    difference = np.linalg.inv(k_uu) - sigma
    num_test, num_unobserved = test_mean.shape[0], y_unobserved.shape[1]
    mean, variance = np.zeros((num_test, num_unobserved)), np.zeros((num_test, num_unobserved))
    for n in range(num_test):
        _, p0, p1, p2 = statistics(test_mean[n : n + 1], test_var[n : n + 1], x_u, gamma, alpha, v)
        p1 = p1[0]
        mean[n] = lam.T @ p1
        covariance = lam.T @ (p2 - np.outer(p1, p1)) @ lam + (p0 - np.trace(difference @ p2)) * np.eye(num_unobserved)
        variance[n] = np.diag(covariance) + 1.0 / beta
    return mean, variance


def training_bound(y_train, x_mean, x_var, kernels):
    """The lower bound F(q(X)) of the training data. kernels has one (x_u, gamma, alpha, beta, v) for each column."""
    total = -kl_standard_normal(x_mean, x_var)
    for d, kernel in enumerate(kernels):
        total += free_energy(y_train[:, d : d + 1], x_mean, x_var, *kernel)
    return total


def augmented_bound(y_train, x_mean, x_var, y_test, test_mean, test_var, kernels):
    """The lower bound F(q(X, X*)) of the training data augmented with the test data.

    This is Damianou et al. (2016), section 4.1 and eq. (52). Each column uses the training points and the test points
    at which it has a value. NaN marks a missing value. If y_test has fewer columns than y_train, the other columns
    have no test values. kernels has one (x_u, gamma, alpha, beta, v) for each column.
    """
    total = -kl_standard_normal(x_mean, x_var) - kl_standard_normal(test_mean, test_var)
    for d, kernel in enumerate(kernels):
        rows = ~np.isnan(y_test[:, d]) if d < y_test.shape[1] else np.zeros(y_test.shape[0], dtype=bool)
        y = np.concatenate([y_train[:, d], y_test[rows, min(d, y_test.shape[1] - 1)]])[:, None]
        total += free_energy(y, np.vstack([x_mean, test_mean[rows]]), np.vstack([x_var, test_var[rows]]), *kernel)
    return total


def kernel_value(name, x, z, gamma, alpha=1.0, extra=1.0):
    """One value of an ARD kernel. gamma is (Q,), alpha is the signal variance, extra is the third hyperparameter."""
    difference = x - z
    r2 = np.sum(gamma * difference**2)
    r = np.sqrt(r2)
    if name == "rbf":
        return alpha * np.exp(-0.5 * r2)
    if name == "matern12":
        return alpha * np.exp(-r)
    if name == "matern32":
        return alpha * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)
    if name == "matern52":
        return alpha * (1.0 + np.sqrt(5.0) * r + 5.0 * r2 / 3.0) * np.exp(-np.sqrt(5.0) * r)
    if name == "rational_quadratic":
        return alpha * (1.0 + r2 / (2.0 * extra)) ** (-extra)
    if name == "periodic":
        return alpha * np.exp(-2.0 * np.sum(gamma * np.sin(np.pi * difference / extra) ** 2))
    if name == "linear":
        return np.sum(gamma * x * z)
    raise ValueError(name)


def kernel_matrix(name, x0, x1, gamma, alpha=1.0, extra=1.0):
    """The covariance matrix of an ARD kernel between two sets of inputs, with explicit loops."""
    k = np.zeros((x0.shape[0], x1.shape[0]))
    for i in range(x0.shape[0]):
        for j in range(x1.shape[0]):
            k[i, j] = kernel_value(name, x0[i], x1[j], gamma, alpha, extra)
    return k


def gp_posterior(covariances, x, noise):
    """The posterior of Q independent GPs with one observation of each point, and the KL divergence to the prior.

    covariances is (Q, N, N), the prior covariance K of each GP. The observations x and their noise variances are
    (N, Q). With R = diag(noise), the posterior covariance is S = (K⁻¹ + R⁻¹)⁻¹, and the posterior mean is S R⁻¹ x.
    Returns the means (N, Q), the variances (N, Q), and the sum of the KL divergences.
    """
    n, num_gps = x.shape
    means, variances, kl = np.zeros((n, num_gps)), np.zeros((n, num_gps)), 0.0
    for q in range(num_gps):
        k_inverse = np.linalg.inv(covariances[q])
        s = np.linalg.inv(k_inverse + np.diag(1.0 / noise[:, q]))
        mean = s @ (x[:, q] / noise[:, q])
        log_ratio = np.linalg.slogdet(covariances[q])[1] - np.linalg.slogdet(s)[1]
        kl += 0.5 * (np.trace(k_inverse @ s) + mean @ k_inverse @ mean - n + log_ratio)
        means[:, q], variances[:, q] = mean, np.diag(s)
    return means, variances, kl


def gp_prediction(covariances, cross_covariances, test_variances, x, noise):
    """The means and variances of Q independent GPs at N* new points (Rasmussen and Williams 2006, eqs. 2.23, 2.24).

    covariances is (Q, N, N), cross_covariances is (Q, N*, N), and test_variances is (Q, N*). The observations x and
    their noise variances are (N, Q). Returns the means (N*, Q) and the variances (N*, Q).
    """
    num_gps, num_test = test_variances.shape
    means, variances = np.zeros((num_test, num_gps)), np.zeros((num_test, num_gps))
    for q in range(num_gps):
        inverse = np.linalg.inv(covariances[q] + np.diag(noise[:, q]))
        for i in range(num_test):
            k = cross_covariances[q, i]
            means[i, q] = k @ inverse @ x[:, q]
            variances[i, q] = test_variances[q, i] - k @ inverse @ k
    return means, variances


def linear_basis(x):
    """The basis functions h(x) = (1, x) of a linear mean function, with explicit loops."""
    n, q = x.shape
    h = np.zeros((n, q + 1))
    for i in range(n):
        h[i, 0] = 1.0
        for j in range(q):
            h[i, j + 1] = x[i, j]
    return h


def gaussian_expectation(function, mean, var, num_nodes=40):
    """E[function(x)] for x ~ N(mean, diag(var)), with a Gauss-Hermite rule on a grid. mean and var are (Q,)."""
    nodes, weights = np.polynomial.hermite.hermgauss(num_nodes)
    total = 0.0
    for index in np.ndindex(*(num_nodes,) * mean.size):
        point = mean + np.sqrt(2.0 * var) * nodes[list(index)]
        total = total + np.prod(weights[list(index)]) / np.pi ** (0.5 * mean.size) * function(point)
    return total


def mean_statistics(basis, x_mean, x_var, x_u, gamma, alpha):
    """The sums over the data of E[h hᵀ] (K, K) and E[k(x_u, x) hᵀ] (M, K), and E[h] of each point (N, K)."""

    def kernel_times_basis(x):
        k = np.array([alpha * np.exp(-0.5 * np.sum(gamma * (z - x) ** 2)) for z in x_u])
        return np.outer(k, basis(x[None])[0])

    points = list(zip(x_mean, x_var, strict=True))
    expected = np.stack([gaussian_expectation(lambda x: basis(x[None])[0], m, v) for m, v in points])
    product = sum(
        gaussian_expectation(lambda x: np.outer(basis(x[None])[0], basis(x[None])[0]), m, v) for m, v in points
    )
    return expected, product, sum(gaussian_expectation(kernel_times_basis, m, v) for m, v in points)


def two_by_two_log_evidence(y, gamma, alpha, betas):
    """The exact log p(Y | atoms) of a DP-GP-LVM with N = 2, D = 2, Q = 1, T = 2, and the prior Gamma(1, 1) on the DP.

    The two components have the same RBF kernel and the noise precisions ``betas``. A sum over the two latent points
    on a grid gives the integral over X. The grid is dense in comparison with the length scale, so the error is small.
    """
    x = np.linspace(-7.0, 7.0, 281)
    weights = np.exp(-0.5 * x**2) / np.sum(np.exp(-0.5 * x**2))
    k_12 = alpha * np.exp(-0.5 * gamma * (x[:, None] - x[None, :]) ** 2)

    def density(d, t):
        k_11 = alpha + 1.0 / betas[t]
        det = k_11**2 - k_12**2
        quadratic = (k_11 * (y[0, d] ** 2 + y[1, d] ** 2) - 2.0 * k_12 * y[0, d] * y[1, d]) / det
        return np.exp(-0.5 * quadratic) / (2.0 * np.pi * np.sqrt(det))

    # The first two moments of the first stick, v ~ Beta(1, a), with the integral over a ~ Gamma(1, 1).
    first = quad(lambda a: np.exp(-a) / (1.0 + a), 0.0, np.inf)[0]
    second = quad(lambda a: 2.0 * np.exp(-a) / ((1.0 + a) * (2.0 + a)), 0.0, np.inf)[0]
    prior = np.array([[second, first - second], [first - second, 1.0 - 2.0 * first + second]])
    likelihood = sum(prior[s, t] * density(0, s) * density(1, t) for s in range(2) for t in range(2))
    return np.log(weights @ likelihood @ weights)
