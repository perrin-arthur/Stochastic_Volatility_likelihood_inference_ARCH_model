"""Tests for the inefficiency factor of src/diagnostics.py."""

import numpy as np
import pytest
from scipy.signal import lfilter

from src.diagnostics import autocorrelations, inefficiency_factor, parzen_kernel


def simulate_ar1(rho, n, seed):
    eps = np.random.default_rng(seed).normal(size=n)
    eps[0] /= np.sqrt(1 - rho**2)  # stationary start
    return lfilter([1], [1, -rho], eps)


def test_autocorrelations_match_direct_sum():
    x = simulate_ar1(0.8, 500, seed=1)
    d = x - x.mean()
    direct = [np.sum(d[k:] * d[: len(d) - k]) / np.sum(d**2) for k in range(21)]

    np.testing.assert_allclose(autocorrelations(x, 20), direct, atol=1e-12)


def test_parzen_kernel_values():
    np.testing.assert_allclose(parzen_kernel(np.array([0, 0.25, 0.5, 0.75, 1])), [1, 0.71875, 0.25, 0.03125, 0])


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("rho, bandwidth", [(0.0, 100), (0.5, 100), (0.9, 500), (0.99, 4000), (0.995, 8000)])
def test_inefficiency_of_ar1(rho, bandwidth, seed):
    """Theory: (1 + rho) / (1 - rho). The 10% tolerance is above twice the standard error, at most 4.7%."""
    x = simulate_ar1(rho, 2_000_000, seed)
    value = inefficiency_factor(x, bandwidth)
    print(f"rho = {rho}, seed {seed}: {value:.2f}, theory {(1 + rho) / (1 - rho):.2f}")

    assert value == pytest.approx((1 + rho) / (1 - rho), rel=0.10)
