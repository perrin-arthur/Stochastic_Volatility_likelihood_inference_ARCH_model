"""Tests for src/data.py (no network access)."""

import numpy as np
import pandas as pd
import pytest

from src import data
from src.data import compute_returns, load_market_data, load_sterling_data, simulating_sv


def test_sterling_shape_and_dates():
    y = load_sterling_data()

    assert isinstance(y, pd.Series)
    assert len(y) == 945
    assert y.index[0] == pd.Timestamp("1981-10-02")
    assert y.index[-1] == pd.Timestamp("1985-06-28")
    assert y.mean() == pytest.approx(0, abs=1e-12)


def test_sterling_iid_normal_loglik():
    """Table 10 of the paper: log-likelihood of the iid N(0, sigma^2) model is -1018.2."""
    y = load_sterling_data()
    sigma2 = np.mean(y**2)  # maximum likelihood estimate
    loglik = -len(y) / 2 * (np.log(2 * np.pi * sigma2) + 1)

    assert loglik == pytest.approx(-1018.19, abs=0.01)


def test_simulating_sv_same_seed():
    y1, h1 = simulating_sv(500, -1, 0.95, 0.2, seed=1)
    y2, h2 = simulating_sv(500, -1, 0.95, 0.2, seed=1)

    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(h1, h2)


def test_simulating_sv_stationary_moments():
    mu, phi, sigma_eta = -1, 0.95, 0.2
    _, h = simulating_sv(200_000, mu, phi, sigma_eta, seed=1)

    # Monte Carlo standard error of the mean: sigma_eta / (1 - phi) / sqrt(n) = 0.009
    assert h.mean() == pytest.approx(mu, abs=0.04)
    assert h.std() == pytest.approx(sigma_eta / np.sqrt(1 - phi**2), rel=0.03)


def test_compute_returns_from_rebuilt_prices():
    returns = np.random.default_rng(1).normal(0.05, 1, size=300)  # log-returns x100
    prices = 100 * np.exp(np.concatenate([[0], np.cumsum(returns)]) / 100)

    np.testing.assert_allclose(compute_returns(prices), returns - returns.mean(), atol=1e-10)


def test_load_market_data_keeps_dates(monkeypatch):
    """The download is replaced by three fixed prices."""
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    prices = pd.Series([100.0, 101.0, 99.0], index=dates)
    monkeypatch.setattr(data, "fetch_close_prices", lambda ticker, start, end: prices)

    y = load_market_data()

    assert isinstance(y, pd.Series)
    assert list(y.index) == list(dates[1:])
    np.testing.assert_allclose(y, compute_returns(prices))
