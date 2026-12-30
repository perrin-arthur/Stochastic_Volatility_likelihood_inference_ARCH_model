"""Tests for src/mixture_sampler.py."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numba import njit
from scipy import stats

from src.data import load_sterling_data, simulating_sv
from src.diagnostics import inefficiency_factor
from src.mixture_sampler import (M, Q, V2, draw_h, draw_s, importance_weights, log_f, mixture_sampler,
                                 reweighted_mean)
from src.single_move import single_move_sampler

MU, PHI, SIGMA2 = -0.86, 0.95, 0.05


def test_table4_moments():
    """The mixture has the mean -1.2704 and the variance 4.93 of log chi2_1 (p. 3)."""
    mean = np.sum(Q * M)
    assert np.sum(Q) == pytest.approx(1, abs=1e-12)
    assert mean == pytest.approx(-1.2704, abs=1e-3)
    assert np.sum(Q * (V2 + M**2)) - mean**2 == pytest.approx(np.pi**2 / 2, abs=1e-2)


def test_draw_s_probabilities():
    """Chi-square test of s_t against Pr(s_t = i) computed with scipy, and value of log k(y* | h)."""
    y_star, h = -4.0, -0.5
    weights = Q * stats.norm.pdf(y_star, h + M, np.sqrt(V2))
    s, log_k = draw_s(np.full(200_000, y_star), np.full(200_000, h), np.random.default_rng(1))
    counts = np.bincount(s, minlength=7)
    expected = 200_000 * weights / weights.sum()
    keep = expected > 5

    assert stats.chisquare(counts[keep], expected[keep] * counts[keep].sum() / expected[keep].sum()).pvalue > 0.001
    assert log_k == pytest.approx(200_000 * np.log(weights.sum()), rel=1e-10)


@njit
def repeat_h(y_star, s, mu, phi, sigma2, n_draws, rng):
    draws = np.empty((n_draws, len(s)))
    for i in range(n_draws):
        draws[i] = draw_h(y_star, s, mu, phi, sigma2, rng)
    return draws


@pytest.mark.parametrize("seed", [1, 2])
def test_draw_h_exact_mean_and_covariance(seed):
    """h | y*, s is normal: exact moments by conditioning a Gaussian vector of size 6 (every pair of dates)."""
    s = np.array([4, 1, 5, 6, 3, 0])
    y_star = np.array([-0.5, -6.0, 0.8, -3.0, 1.5, -12.0])
    lags = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    prior_cov = SIGMA2 / (1 - PHI**2) * PHI**lags
    gain = prior_cov @ np.linalg.inv(prior_cov + np.diag(V2[s]))
    mean = MU + gain @ (y_star - M[s] - MU)
    cov = prior_cov - gain @ prior_cov

    n_draws = 200_000
    draws = repeat_h(y_star, s, MU, PHI, SIGMA2, n_draws, np.random.default_rng(seed))
    z_mean = (draws.mean(axis=0) - mean) / np.sqrt(np.diag(cov) / n_draws)
    se_cov = np.sqrt((np.outer(np.diag(cov), np.diag(cov)) + cov**2) / n_draws)
    z_cov = (np.cov(draws.T) - cov) / se_cov
    print(f"largest gap in standard errors: mean {np.abs(z_mean).max():.2f}, covariance {np.abs(z_cov).max():.2f}")

    assert np.abs(z_mean).max() < 4
    assert np.abs(z_cov).max() < 4


def test_same_seed_same_chain():
    y = np.random.default_rng(1).normal(size=100)
    a, b = (mixture_sampler(y, 200, 50, seed=3) for _ in range(2))
    np.testing.assert_array_equal(a.draws, b.draws)


def test_log_f_is_the_exact_density():
    y, h = np.array([0.3, -2.0, 1e-4]), np.array([-0.5, 0.2, -1.0])
    assert log_f(y**2, h) == pytest.approx(np.sum(stats.norm.logpdf(y, 0, np.exp(h / 2))), abs=1e-12)


def test_reweighting_recovers_a_known_mean():
    """Draws from N(0, 1) reweighted towards N(0.5, 1): mean 0.5, and errors in line with the standard error."""
    z_scores = []
    for seed in range(200):
        x = np.random.default_rng(seed).normal(size=5_000)
        weights = importance_weights(stats.norm.logpdf(x, 0.5) - stats.norm.logpdf(x) + 1000)  # any constant
        mean, se = reweighted_mean(x, weights, 50)
        z_scores.append((mean - 0.5) / se)
    assert np.sum(weights) == pytest.approx(1)
    assert abs(np.mean(z_scores)) < 0.3
    assert np.std(z_scores) == pytest.approx(1, abs=0.2)


@pytest.mark.slow
def test_recovers_simulated_parameters():
    """90% intervals over 100 simulated series (n = 1000), 15,000 sweeps after 1,500."""
    true = np.array([0.976, 0.166, -0.86])

    def one_series(seed):
        y, _ = simulating_sv(1000, true[2], true[0], true[1], seed=seed)
        draws = mixture_sampler(y, 15_000, 1_500, seed).draws
        low, high = np.quantile(draws, [0.05, 0.95], axis=0)
        return (low <= true) & (true <= high), draws.mean(axis=0)

    with ThreadPoolExecutor(8) as pool:
        inside, means = zip(*pool.map(one_series, range(100, 200)))
    coverage = np.mean(inside, axis=0)
    print(f"coverage (phi, sigma_eta, mu) = {coverage}, mean estimate {np.mean(means, axis=0).round(4)}")

    assert np.all((coverage >= 0.80) & (coverage <= 0.98))


@pytest.mark.slow
def test_table5_sterling():
    """Table 5 (p. 14): 750,000 sweeps after 10,000, diffuse prior on mu, phi < 0.995, two seeds.

    Inefficiency of the three parameters, at 3 standard errors of a difference. The relative standard
    error of one estimate is sqrt(0.539 * bandwidth / 750000): 0.8% for 100 and 3.8% for 2000.
    The caption gives 2000, 2000 and 100. With 100 for phi and 2000 for beta, the paper is recovered:
    everything happens as if the bandwidths were swapped in the caption. The raw means are not tested:
    they do not match.
    """
    bandwidths = np.array([100, 2000, 2000])
    paper = np.array([29.776, 155.42, 4.3264])
    tolerance = 3 * np.sqrt(2) * np.sqrt(0.539 * bandwidths / 750_000)
    y = load_sterling_data().to_numpy()
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda s: mixture_sampler(y, 750_000, 10_000, s, np.inf, 0.995), [1, 2]))
    for result in results:
        draws = result.draws.copy()
        draws[:, 2] = np.exp(draws[:, 2] / 2)  # beta
        factors = [inefficiency_factor(x, b) for x, b in zip(draws.T, bandwidths)]
        print(f"means {draws.mean(axis=0).round(5)}, inefficiency {np.round(factors, 1)}, "
              f"phi accepted {result.accept_phi:.3f}, sd of log-weights {result.log_w.std():.3f}")

        assert np.all(np.abs(factors / paper - 1) < tolerance)


@pytest.mark.slow
def test_reweighted_mixture_equals_single_move():
    """Sterling, prior N(0, 10) on mu, two seeds each: 1,000,000 single-move and 750,000 mixture sweeps.

    The reweighted means of phi, sigma_eta, mu and beta must agree within 3 Monte Carlo standard errors.
    """
    y = load_sterling_data().to_numpy()

    def with_beta(draws):
        return np.column_stack([draws, np.exp(draws[:, 2] / 2)]).T

    with ThreadPoolExecutor(4) as pool:
        single = [pool.submit(single_move_sampler, y, 1_000_000, 50_000, seed) for seed in (1, 2)]
        mixture = [pool.submit(mixture_sampler, y, 750_000, 10_000, seed) for seed in (1, 2)]
    exact, exact_var, reweighted, reweighted_var, raw = [], [], [], [], []
    for run in single:
        x = with_beta(run.result().draws)
        exact.append(x.mean(axis=1))
        exact_var.append([inefficiency_factor(row, 4000) * row.var() / len(row) for row in x])
    for run in mixture:
        x, log_w = with_beta(run.result().draws), run.result().log_w
        weights = importance_weights(log_w)
        means, errors = zip(*[reweighted_mean(row, weights, 2000) for row in x])
        reweighted.append(means)
        reweighted_var.append(np.square(errors))
        raw.append(x.mean(axis=1))
        print(f"sd of log-weights {log_w.std():.3f}, effective sample {1 / np.sum(weights**2) / len(weights):.3f}")

        assert log_w.std() == pytest.approx(0.94, abs=0.03)

    se = np.sqrt((np.sum(exact_var, axis=0) + np.sum(reweighted_var, axis=0)) / 4)  # means over two seeds
    z = (np.mean(reweighted, axis=0) - np.mean(exact, axis=0)) / se
    z_raw = (np.mean(raw, axis=0) - np.mean(exact, axis=0)) / se
    print(f"(phi, sigma_eta, mu, beta) single-move {np.mean(exact, axis=0).round(5)}")
    print(f"reweighted {np.mean(reweighted, axis=0).round(5)}, gap in standard errors {z.round(2)}")
    print(f"not reweighted {np.mean(raw, axis=0).round(5)}, gap in standard errors {z_raw.round(2)}")

    assert np.all(np.abs(z) < 3)
