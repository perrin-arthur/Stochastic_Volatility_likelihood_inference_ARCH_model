"""Tests for src/parameters.py: each draw is compared with its exact full conditional, h being fixed."""

import numpy as np
import pytest
from numba import njit
from scipy import stats

from src.data import simulating_sv
from src.parameters import draw_mu, draw_phi, draw_sigma2

N_DRAWS = 100_000

# Short h starting far from mu, so that the prior and the h_1 term both matter
MU, PHI, SIGMA2 = -0.86, 0.9, 0.04


def make_h(n=50, seed=1):
    rng = np.random.default_rng(seed)
    h = np.empty(n)
    h[0] = MU + 1.5
    for t in range(1, n):
        h[t] = MU + PHI * (h[t - 1] - MU) + rng.normal(0, np.sqrt(SIGMA2))
    return h


def sigma2_conditional(h, sigma_r=5.0, S_sigma=0.05):
    """Eq. 4 written with scipy."""
    x = h - MU
    Q = x[0] ** 2 * (1 - PHI**2) + np.sum((x[1:] - PHI * x[:-1]) ** 2)
    return stats.invgamma((len(h) + sigma_r) / 2, scale=(S_sigma + Q) / 2)


@njit
def repeat_sigma2(h, mu, phi, n_draws, rng):
    draws = np.empty(n_draws)
    for i in range(n_draws):
        draws[i] = draw_sigma2(h, mu, phi, rng)
    return draws


def test_sigma2_eq4_is_prior_times_likelihood():
    """Eq. 4 must equal IG prior x f(h | mu, phi, sigma2) up to a constant."""
    h = make_h()
    s2 = np.linspace(0.02, 0.2, 30)
    sd = np.sqrt(s2)
    log_post = stats.invgamma(2.5, scale=0.025).logpdf(s2)
    log_post += stats.norm.logpdf(h[0], MU, sd / np.sqrt(1 - PHI**2))
    for t in range(1, len(h)):
        log_post += stats.norm.logpdf(h[t], MU + PHI * (h[t - 1] - MU), sd)
    gap = log_post - sigma2_conditional(h).logpdf(s2)

    np.testing.assert_allclose(gap, gap[0], atol=1e-8)


def test_draw_sigma2_moments():
    h = make_h()
    exact = sigma2_conditional(h)
    draws = repeat_sigma2(h, MU, PHI, N_DRAWS, np.random.default_rng(1))

    # 4 Monte Carlo standard errors for the mean, 3% for the variance (its standard error is below 1%)
    assert draws.mean() == pytest.approx(exact.mean(), abs=4 * exact.std() / np.sqrt(N_DRAWS))
    assert draws.var() == pytest.approx(exact.var(), rel=0.03)


def phi_bin_edges(h, phi_max, n_bins=20):
    """Edges of n_bins intervals of equal probability under the exact density (Eqs. 5-6), normalised on a grid."""
    grid = np.linspace(-1, phi_max, 400_001)
    phi = (grid[1:] + grid[:-1]) / 2
    x = h - MU
    log_post = stats.beta.logpdf((1 + phi) / 2, 20, 1.5)
    log_post += stats.norm.logpdf(x[0], 0, np.sqrt(SIGMA2 / (1 - phi**2)))
    for t in range(1, len(h)):
        log_post += stats.norm.logpdf(x[t], phi * x[t - 1], np.sqrt(SIGMA2))
    cdf = np.cumsum(np.exp(log_post - log_post.max()))
    cdf = np.concatenate([[0], cdf / cdf[-1]])
    return np.interp(np.linspace(0, 1, n_bins + 1), cdf, grid)


@njit
def repeat_phi(h, mu, sigma2, phi_max, n_draws, thin, rng):
    draws = np.empty(n_draws)
    phi, n_accepted = 0.9, 0
    for i in range(n_draws * thin):
        phi, accepted = draw_phi(h, mu, phi, sigma2, rng, phi_max=phi_max)
        n_accepted += accepted
        draws[i // thin] = phi
    return draws, n_accepted / (n_draws * thin)


@pytest.mark.parametrize("phi_max", [1.0, 0.995])
def test_draw_phi_histogram(phi_max):
    """Chi-square test of the histogram; one draw in 20 is kept to make the draws nearly independent."""
    h = make_h()
    draws, rate = repeat_phi(h, MU, SIGMA2, phi_max, N_DRAWS, 20, np.random.default_rng(1))
    counts, _ = np.histogram(draws, bins=phi_bin_edges(h, phi_max))
    print(f"phi_max = {phi_max}: acceptance rate of phi = {rate:.3f}")

    assert counts.sum() == N_DRAWS
    assert draws.max() < phi_max
    assert stats.chisquare(counts).pvalue > 0.001


@njit
def repeat_mu(h, phi, sigma2, prior_var, n_draws, rng):
    draws = np.empty(n_draws)
    for i in range(n_draws):
        draws[i] = draw_mu(h, phi, sigma2, rng, prior_var)
    return draws


@pytest.mark.parametrize("prior_var", [10.0, 0.05, np.inf])
def test_draw_mu_moments(prior_var):
    """Exact moments from prior x likelihood on a grid (prior_var = 0.05 makes the prior matter)."""
    h = make_h()
    grid = np.linspace(-6, 4, 100_001)
    log_post = stats.norm.logpdf(h[0], grid, np.sqrt(SIGMA2 / (1 - PHI**2)))
    for t in range(1, len(h)):
        log_post += stats.norm.logpdf(h[t], grid + PHI * (h[t - 1] - grid), np.sqrt(SIGMA2))
    if np.isfinite(prior_var):
        log_post += stats.norm.logpdf(grid, 0, np.sqrt(prior_var))
    weights = np.exp(log_post - log_post.max())
    weights /= weights.sum()
    mean = np.sum(weights * grid)
    var = np.sum(weights * (grid - mean) ** 2)
    draws = repeat_mu(h, PHI, SIGMA2, prior_var, N_DRAWS, np.random.default_rng(1))

    assert draws.mean() == pytest.approx(mean, abs=4 * np.sqrt(var / N_DRAWS))
    assert draws.var() == pytest.approx(var, rel=0.03)


def test_draw_mu_diffuse_prior_is_eq7():
    """prior_var = inf gives exactly mu_hat + sigma_mu z, with mu_hat and sigma_mu^2 as printed in Eq. 7."""
    h, n = make_h(), 50
    var = SIGMA2 / ((n - 1) * (1 - PHI) ** 2 + (1 - PHI**2))
    mean = var * ((1 - PHI**2) / SIGMA2 * h[0] + (1 - PHI) / SIGMA2 * np.sum(h[1:] - PHI * h[:-1]))
    z = np.random.default_rng(3).normal()

    assert draw_mu(h, PHI, SIGMA2, np.random.default_rng(3), np.inf) == pytest.approx(mean + np.sqrt(var) * z, abs=1e-12)


@njit
def gibbs_given_h(h, n_burn, n_keep, rng):
    """Alternate the three updates, h staying fixed. Columns: phi, sigma_eta, mu."""
    mu, phi, sigma2 = 0.0, 0.95, 0.02
    draws, n_accepted = np.empty((n_keep, 3)), 0
    for i in range(-n_burn, n_keep):
        sigma2 = draw_sigma2(h, mu, phi, rng)
        phi, accepted = draw_phi(h, mu, phi, sigma2, rng)
        mu = draw_mu(h, phi, sigma2, rng)
        if i >= 0:
            draws[i] = phi, np.sqrt(sigma2), mu
            n_accepted += accepted
    return draws, n_accepted / n_keep


@pytest.mark.slow
@pytest.mark.parametrize("first_seed", [100, 200])
def test_coverage_given_true_h(first_seed):
    """90% intervals over 50 simulated series, h being known."""
    true = np.array([0.976, 0.166, -0.86])
    inside, rates = np.zeros(3), []
    for seed in range(first_seed, first_seed + 50):
        _, h = simulating_sv(5000, true[2], true[0], true[1], seed=seed)
        draws, rate = gibbs_given_h(h, 500, 5000, np.random.default_rng(seed))
        low, high = np.quantile(draws, [0.05, 0.95], axis=0)
        inside += (low <= true) & (true <= high)
        rates.append(rate)
    print(f"coverage (phi, sigma_eta, mu) = {inside / 50}, acceptance rate of phi = {np.mean(rates):.3f}")

    assert np.all((inside / 50 >= 0.80) & (inside / 50 <= 0.98))
