"""Diagnostics: Parzen-kernel inefficiency factor (p. 369) and Rosenblatt PIT tests (Eq. 16, Fig. 8, Table 10)."""

import numpy as np


# --- MCMC efficiency (Section 2.2.1, pp. 9-10) ---


def autocorrelations(x, max_lag):
    """Sample autocorrelations of x at lags 0, ..., max_lag, computed by FFT."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n_fft = 2 ** int(np.ceil(np.log2(2 * len(x))))  # zero padding, so that the convolution is not circular
    spectrum = np.abs(np.fft.rfft(x, n_fft)) ** 2
    autocov = np.fft.irfft(spectrum)[: max_lag + 1]

    return autocov / autocov[0]


def parzen_kernel(z):
    """Parzen kernel K(z) for z in [0, 1] (p. 10)."""
    return np.where(z <= 0.5, 1 - 6 * z**2 + 6 * z**3, 2 * (1 - z) ** 3)


def inefficiency_factor(x, bandwidth):
    """Simulation inefficiency factor R_BM with a Parzen window (p. 10).

    Number of correlated draws worth one independent draw for estimating the mean of x.
    """
    rho = autocorrelations(x, bandwidth)[1:]
    z = np.arange(1, bandwidth + 1) / bandwidth

    return 1 + 2 * bandwidth / (bandwidth - 1) * np.sum(parzen_kernel(z) * rho)
