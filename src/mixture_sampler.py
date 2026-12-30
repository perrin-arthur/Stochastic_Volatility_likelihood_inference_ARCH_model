"""Step 3: 7-component offset mixture Gibbs sampler (Table 4), block h sampler, and importance reweighting (Eq. 12)."""

from collections import namedtuple

import numpy as np
from numba import njit

from .diagnostics import inefficiency_factor
from .parameters import draw_mu, draw_phi, draw_sigma2

# Table 4 (p. 13): probabilities q_i, means m_i - 1.2704 (Eq. 10) and variances v_i^2 of the 7 normals
Q = np.array([0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750])
M = np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819]) - 1.2704
V2 = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261])

# draws: one row per kept sweep, columns phi, sigma_eta, mu; log_w: log-weights w(theta, h) of p. 17
MixtureResult = namedtuple("MixtureResult", "draws log_w h_mean accept_phi")


@njit
def draw_s(y_star, h, rng):
    """Draw each indicator s_t given y*_t and h_t (p. 13). Also returns log k(y* | h) (p. 17)."""
    s, log_k = np.empty(len(h), np.int64), 0.0
    weight = Q / np.sqrt(2 * np.pi * V2)
    cumulated = np.empty(7)
    for t in range(len(h)):
        total = 0.0
        for i in range(7):
            total += weight[i] * np.exp(-((y_star[t] - h[t] - M[i]) ** 2) / (2 * V2[i]))
            cumulated[i] = total
        s[t] = np.searchsorted(cumulated, rng.random() * total)
        log_k += np.log(total)  # total is the mixture density of y*_t given h_t
    return s, log_k


@njit
def draw_h(y_star, s, mu, phi, sigma2, rng):
    """Draw h_1, ..., h_n in one block given y* and s: simulation smoother (Appendix, Eqs. 22-23, p. 34).

    Notation of the paper with Z_t = 1, T_t = phi, c_t = m_{s_t} - 1.2704 and Sigma_t = v^2_{s_t}.
    """
    n = len(y_star)
    c, Sigma = M[s], V2[s]
    v, F, K, L = np.empty(n), np.empty(n), np.empty(n), np.empty(n)

    # Kalman filter, t = 1, ..., n (Eq. 22): a = E(h_t | past), P = var(h_t | past)
    a, P = mu, sigma2 / (1 - phi**2)
    for t in range(n):
        v[t] = y_star[t] - c[t] - a
        F[t] = P + Sigma[t]
        K[t] = phi * P / F[t]
        L[t] = phi - K[t]
        a = mu * (1 - phi) + phi * a + K[t] * v[t]
        P = phi * P * L[t] + sigma2

    # Backward simulation, t = n, ..., 1 (Eq. 23): the noise y*_t - c_t - h_t is N(Sigma_t n_t, C_t)
    h = np.empty(n)
    r, N = 0.0, 0.0
    for t in range(n - 1, -1, -1):
        D = 1 / F[t] + K[t] ** 2 * N
        C = Sigma[t] - Sigma[t] ** 2 * D
        kappa = rng.normal(0, np.sqrt(C))
        n_t = v[t] / F[t] - K[t] * r
        h[t] = y_star[t] - c[t] - Sigma[t] * n_t - kappa

        V = Sigma[t] * (D - K[t] * N * phi)
        r = v[t] / F[t] + L[t] * r - V * kappa / C
        N = 1 / F[t] + L[t] ** 2 * N + V**2 / C
    return h


@njit
def log_f(y2, h):
    """log f(y | h) for the exact model (p. 17)."""
    return np.sum(-0.5 * np.log(2 * np.pi) - h / 2 - y2 * np.exp(-h) / 2)


@njit(nogil=True)
def run_chain(y, n_burn, n_keep, rng, prior_var, phi_max, c):
    y2 = y**2
    y_star = np.log(y2 + c)  # Eq. 9
    mu, phi, sigma2 = 0.0, 0.95, 0.02
    s, _ = draw_s(y_star, np.zeros(len(y)), rng)
    draws, log_w, h_mean, n_accepted = np.empty((n_keep, 3)), np.empty(n_keep), np.zeros(len(y)), 0

    for i in range(-n_burn, n_keep):
        h = draw_h(y_star, s, mu, phi, sigma2, rng)
        s, log_k = draw_s(y_star, h, rng)
        sigma2 = draw_sigma2(h, mu, phi, rng)
        phi, accepted = draw_phi(h, mu, phi, sigma2, rng, phi_max=phi_max)
        mu = draw_mu(h, phi, sigma2, rng, prior_var)
        if i >= 0:
            draws[i] = phi, np.sqrt(sigma2), mu
            log_w[i] = log_f(y2, h) - log_k
            h_mean += h / n_keep
            n_accepted += accepted

    return draws, log_w, h_mean, n_accepted / n_keep


def mixture_sampler(y, n_keep, n_burn, seed, prior_var=10.0, phi_max=1.0, c=0.001):
    """Mixture sampler of Section 3.2 (p. 13): h in one block, then s, then sigma_eta^2, phi and mu.

    n_burn sweeps are discarded and n_keep are kept.
    """
    y = np.asarray(y, dtype=float)
    return MixtureResult(*run_chain(y, n_burn, n_keep, np.random.default_rng(seed), prior_var, phi_max, c))


def importance_weights(log_w):
    """Weights c^j of Eq. 12 (p. 18): exp(w) normalised to sum to one."""
    c = np.exp(log_w - np.max(log_w))  # subtracting the maximum avoids overflow and cancels out
    return c / np.sum(c)


def reweighted_mean(x, weights, bandwidth):
    """Posterior mean of x under the exact model (p. 18) and its Monte Carlo standard error.

    The error is that of a ratio of means: long-run variance of z = M c^j (x^j - mean), divided by M.
    """
    mean = np.sum(weights * x)
    z = len(x) * weights * (x - mean)

    return mean, np.sqrt(inefficiency_factor(z, bandwidth) * np.var(z) / len(x))
