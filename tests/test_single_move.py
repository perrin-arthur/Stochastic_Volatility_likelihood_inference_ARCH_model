"""Tests for src/single_move.py."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numba import njit
from scipy import stats

from src.data import load_sterling_data, simulating_sv
from src.diagnostics import inefficiency_factor
from src.single_move import draw_h_t, neighbour_moments, single_move_sampler

MU, PHI, SIGMA2 = -0.86, 0.9, 0.3
H = np.array([-0.5, -1.2, 0.1, -0.7])
Y = np.array([1.5, 0.4, -3.0, 0.01])


def log_joint(h, y):
    """log f(y, h | mu, phi, sigma2) written term by term from Eq. 1."""
    value = stats.norm.logpdf(h[0], MU, np.sqrt(SIGMA2 / (1 - PHI**2)))
    for t in range(1, len(h)):
        value += stats.norm.logpdf(h[t], MU + PHI * (h[t - 1] - MU), np.sqrt(SIGMA2))
    for t in range(len(h)):
        value += stats.norm.logpdf(y[t], 0, np.exp(h[t] / 2))
    return value


def equal_probability_edges(t, n_bins=20):
    """Bins of equal probability for h_t given the rest, from the joint density on a grid."""
    grid = np.linspace(-6, 6, 20_001)
    middle = (grid[1:] + grid[:-1]) / 2
    paths = [np.full(len(middle), value) for value in H]
    paths[t] = middle
    log_density = log_joint(paths, Y)
    cdf = np.cumsum(np.exp(log_density - log_density.max()))
    return np.interp(np.linspace(0, 1, n_bins + 1), np.concatenate([[0], cdf / cdf[-1]]), grid)


@njit
def repeat_h_t(t, y2, h, mu, phi, sigma2, h_old, max_tries, rng):
    """One draw of h_t for each starting value h_old[i]."""
    draws, accepted, n_proposals = np.empty(len(h_old)), np.empty(len(h_old), np.bool_), 0
    h_star, v2 = neighbour_moments(t, h, mu, phi, sigma2)
    for i in range(len(h_old)):
        draws[i], n_tries, accepted[i] = draw_h_t(y2[t], h_old[i], h_star, v2, rng, max_tries)
        n_proposals += n_tries
    return draws, accepted, accepted.sum() / n_proposals


@pytest.mark.parametrize("t", [0, 1, 2, 3])
def test_draw_h_t_exact_conditional(t):
    """Accepted draws follow the exact conditional density; t = 0 and 3 are the end points."""
    h_old = np.zeros(50_000)
    draws, accepted, rate = repeat_h_t(t, Y**2, H, MU, PHI, SIGMA2, h_old, 1000, np.random.default_rng(1))
    counts, _ = np.histogram(draws[accepted], bins=equal_probability_edges(t))
    pvalue = stats.chisquare(counts).pvalue
    print(f"h_{t + 1}: acceptance rate {rate:.4f}, failures {np.mean(~accepted):.3f}, p-value {pvalue:.3f}")

    assert counts.sum() == accepted.sum()
    assert pvalue > 0.001


@pytest.mark.parametrize("t, max_tries", [(0, 3), (2, 100)])
def test_keeping_the_old_value_leaves_the_target_invariant(t, max_tries):
    """Start from the exact law, stop after max_tries rejections: the output must still follow the exact law."""
    edges = equal_probability_edges(t, 2000)
    rng = np.random.default_rng(2)
    h_old = np.interp(rng.uniform(size=50_000), np.linspace(0, 1, 2001), edges)
    draws, accepted, _ = repeat_h_t(t, Y**2, H, MU, PHI, SIGMA2, h_old, max_tries, rng)
    counts, _ = np.histogram(draws, bins=edges[::100])
    print(f"h_{t + 1}: old value kept {np.mean(~accepted):.3f}, p-value {stats.chisquare(counts).pvalue:.3f}")

    assert 0.01 < np.mean(~accepted) < 0.99
    assert stats.chisquare(counts).pvalue > 0.001


def test_rejections_are_limited_and_reported():
    h_new, n_tries, accepted = draw_h_t(1e4, -0.3, -1.0, 0.5, np.random.default_rng(1), 50)
    assert (h_new, n_tries, accepted) == (-0.3, 50, False)

    y = np.random.default_rng(1).normal(size=50)
    y[25] = 100
    with pytest.warns(UserWarning, match="kept their old value"):
        assert single_move_sampler(y, 10, 0, seed=1, max_tries=5).n_failed > 0


def test_same_seed_same_chain():
    y = np.random.default_rng(1).normal(size=100)
    a, b = (single_move_sampler(y, 200, 50, seed=3) for _ in range(2))
    np.testing.assert_array_equal(a.draws, b.draws)


@pytest.mark.slow
def test_recovers_simulated_parameters():
    """90% intervals over 100 simulated series (n = 1000), 40,000 sweeps after 4,000."""
    true = np.array([0.976, 0.166, -0.86])

    def one_series(seed):
        y, _ = simulating_sv(1000, true[2], true[0], true[1], seed=seed)
        result = single_move_sampler(y, 40_000, 4_000, seed)
        low, high = np.quantile(result.draws, [0.05, 0.95], axis=0)
        return (low <= true) & (true <= high), result.draws.mean(axis=0), result.n_failed

    with ThreadPoolExecutor(8) as pool:
        inside, means, failed = zip(*pool.map(one_series, range(100, 200)))
    coverage = np.mean(inside, axis=0)
    print(f"coverage (phi, sigma_eta, mu) = {coverage}, mean estimate {np.mean(means, axis=0).round(4)}, "
          f"old value kept {sum(failed)} times in {sum(f > 0 for f in failed)} series")

    assert np.all((coverage >= 0.80) & (coverage <= 0.98))


@pytest.mark.slow
def test_table1_sterling():
    """Table 1 (p. 10): 1,000,000 sweeps after 50,000, diffuse prior on mu, phi < 0.995, two seeds.

    Tolerances: 4 standard errors of a difference for the means, 3 for the inefficiency of sigma_eta
    (relative standard error of one estimate with a Parzen window: sqrt(0.539 * 4000 / 1e6) = 4.6%).
    """
    y = load_sterling_data().to_numpy()
    paper = np.array([0.97762, 0.15820, 0.64884])
    paper_se = np.array([0.00013754, 0.00063273, 0.00036464])

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda s: single_move_sampler(y, 1_000_000, 50_000, s, np.inf, 0.995), [1, 2]))
    for result in results:
        draws = result.draws.copy()
        draws[:, 2] = np.exp(draws[:, 2] / 2)  # beta
        factors = [inefficiency_factor(x, b) for x, b in zip(draws.T, (2000, 4000, 2000))]
        print(f"means {draws.mean(axis=0).round(5)}, inefficiency {np.round(factors, 1)}, "
              f"h accepted {result.accept_h:.4f}, phi accepted {result.accept_phi:.3f}, failures {result.n_failed}")

        assert np.all(np.abs(draws.mean(axis=0) - paper) < 4 * np.sqrt(2) * paper_se)
        assert factors[1] == pytest.approx(386.80, rel=3 * np.sqrt(2) * 0.046)
