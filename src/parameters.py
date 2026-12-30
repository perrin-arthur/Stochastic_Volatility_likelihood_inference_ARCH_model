"""Step 2: Full-conditional parameter updates (sigma_eta^2 Eq. 4, phi MH Eqs. 5-6, mu Eq. 7)."""

import numpy as np
from numba import njit


@njit
def draw_sigma2(h, mu, phi, rng, sigma_r=5.0, S_sigma=0.01 * 5.0):
    """Draw sigma_eta^2 given h, mu and phi from its inverse-gamma full conditional (Eq. 4, p. 7).

    Prior: IG(sigma_r / 2, S_sigma / 2).
    """
    x = h - mu
    Q = x[0] ** 2 * (1 - phi**2) + np.sum((x[1:] - phi * x[:-1]) ** 2)

    shape = (len(h) + sigma_r) / 2
    scale = (S_sigma + Q) / 2

    return scale / rng.standard_gamma(shape)


@njit
def log_g(phi, x1, sigma2, phi_1, phi_2):
    """Part of the log full conditional of phi left out of the normal proposal: g(phi), p. 8."""
    log_prior = (phi_1 - 1) * np.log((1 + phi) / 2) + (phi_2 - 1) * np.log((1 - phi) / 2)
    return log_prior - x1**2 * (1 - phi**2) / (2 * sigma2) + 0.5 * np.log(1 - phi**2)


@njit
def draw_phi(h, mu, phi_old, sigma2, rng, phi_1=20.0, phi_2=1.5, phi_max=1.0):
    """Metropolis-Hastings update of phi given h, mu and sigma_eta^2 (Eqs. 5-6, pp. 7-8).

    Prior: phi = 2 phi* - 1 with phi* ~ Beta(phi_1, phi_2), restricted to (-1, phi_max).
    Returns the new value (phi_old if the proposal is rejected) and whether it was accepted.
    """
    x = h - mu
    sum_x2 = np.sum(x[:-1] ** 2)
    phi_hat = np.sum(x[1:] * x[:-1]) / sum_x2
    V_phi = sigma2 / sum_x2

    phi_new = rng.normal(phi_hat, np.sqrt(V_phi))
    if phi_new <= -1 or phi_new >= phi_max:
        return phi_old, False

    log_ratio = log_g(phi_new, x[0], sigma2, phi_1, phi_2) - log_g(phi_old, x[0], sigma2, phi_1, phi_2)
    if np.log(rng.random()) < log_ratio:
        return phi_new, True
    return phi_old, False


@njit
def draw_mu(h, phi, sigma2, rng, prior_var=10.0):
    """Draw mu given h, phi and sigma_eta^2 from its normal full conditional (Eq. 7, p. 8).

    Prior: N(0, prior_var) as in footnote 4, p. 8; prior_var=np.inf gives the diffuse prior of Eq. 7.
    """
    n = len(h)
    precision = ((n - 1) * (1 - phi) ** 2 + (1 - phi**2)) / sigma2 + 1 / prior_var
    weighted_sum = ((1 - phi**2) * h[0] + (1 - phi) * np.sum(h[1:] - phi * h[:-1])) / sigma2

    return rng.normal(weighted_sum / precision, np.sqrt(1 / precision))
