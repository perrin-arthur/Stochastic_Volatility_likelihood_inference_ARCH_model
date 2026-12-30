"""Step 3 (optional): Single-move Gibbs sampler for log-volatilities (Section 2.1, Eq. 3)."""

import warnings
from collections import namedtuple

import numpy as np
from numba import njit

from .parameters import draw_mu, draw_phi, draw_sigma2

# draws: one row per kept sweep, columns phi, sigma_eta, mu
SingleMoveResult = namedtuple("SingleMoveResult", "draws h_mean accept_h accept_phi n_failed")


@njit
def neighbour_moments(t, h, mu, phi, sigma2):
    """Mean h*_t and variance v^2 of h_t given its neighbours, without y_t (p. 6).

    The paper leaves out the two end points: they have one neighbour only, hence an AR(1) step.
    """
    n = len(h)
    if t == 0:
        return mu + phi * (h[1] - mu), sigma2
    if t == n - 1:
        return mu + phi * (h[n - 2] - mu), sigma2
    h_star = mu + phi * ((h[t - 1] - mu) + (h[t + 1] - mu)) / (1 + phi**2)
    return h_star, sigma2 / (1 + phi**2)


@njit
def draw_h_t(y2_t, h_old, h_star, v2, rng, max_tries):
    """Accept-reject draw of h_t given its neighbours and y_t (Eq. 3, pp. 6-7).

    Returns the draw, the number of proposals and whether one was accepted. After max_tries
    rejections h_old is kept: the target is still invariant, as this event does not depend on h_old.
    """
    slope = np.exp(-h_star)
    mu_t = h_star + v2 / 2 * (y2_t * slope - 1)

    for n_tries in range(1, max_tries + 1):
        h_new = rng.normal(mu_t, np.sqrt(v2))
        log_accept = -y2_t / 2 * (np.exp(-h_new) - slope * (1 + h_star - h_new))  # log f* - log g* <= 0
        if np.log(rng.random()) < log_accept:
            return h_new, n_tries, True
    return h_old, max_tries, False


@njit
def sweep_h(y2, h, mu, phi, sigma2, rng, max_tries):
    """Update h_1, ..., h_n in place, one at a time. Returns the numbers of proposals and of failures."""
    n_proposals, n_failed = 0, 0
    for t in range(len(h)):
        h_star, v2 = neighbour_moments(t, h, mu, phi, sigma2)
        h[t], n_tries, accepted = draw_h_t(y2[t], h[t], h_star, v2, rng, max_tries)
        n_proposals += n_tries
        n_failed += not accepted
    return n_proposals, n_failed


@njit(nogil=True)
def run_chain(y, n_init, n_burn, n_keep, rng, prior_var, phi_max, max_tries):
    y2 = y**2
    h = np.zeros(len(y))
    mu, phi, sigma2 = 0.0, 0.95, 0.02  # starting values of p. 8
    draws, h_mean = np.empty((n_keep, 3)), np.zeros(len(y))
    n_proposals, n_failed, n_accepted = 0, 0, 0

    for i in range(-n_init - n_burn, n_keep):
        proposals, failed = sweep_h(y2, h, mu, phi, sigma2, rng, max_tries)
        n_proposals += proposals
        n_failed += failed
        if i < -n_burn:
            continue  # first sweeps: h only
        sigma2 = draw_sigma2(h, mu, phi, rng)
        phi, accepted = draw_phi(h, mu, phi, sigma2, rng, phi_max=phi_max)
        mu = draw_mu(h, phi, sigma2, rng, prior_var)
        if i >= 0:
            draws[i] = phi, np.sqrt(sigma2), mu
            h_mean += h / n_keep
            n_accepted += accepted

    accept_h = (len(y) * (n_init + n_burn + n_keep) - n_failed) / n_proposals
    return draws, h_mean, accept_h, n_accepted / n_keep, n_failed


def single_move_sampler(y, n_keep, n_burn, seed, prior_var=10.0, phi_max=1.0, n_init=1000, max_tries=1000):
    """Single-move Gibbs sampler of Section 2.2.1 (pp. 5-8): h_1, ..., h_n, then sigma_eta^2, phi and mu.

    n_init sweeps update h only, n_burn full sweeps are discarded and n_keep are kept.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    result = SingleMoveResult(*run_chain(y, n_init, n_burn, n_keep, rng, prior_var, phi_max, max_tries))
    if result.n_failed > 0:
        warnings.warn(f"{result.n_failed} draws of h_t kept their old value after {max_tries} rejections")
    return result
