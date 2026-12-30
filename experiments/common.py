"""Helpers shared by experiments 1 and 2a: posterior summaries, parallel runs and figure style."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.diagnostics import autocorrelations, inefficiency_factor
from src.mixture_sampler import reweighted_mean

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

COLORS = {"single-move": "#257de0", "mixture": "#f47230"}
INK, GREY = "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.titlesize": 10, "font.size": 9, "legend.frameon": False, "savefig.dpi": 200})


def run_parallel(jobs, n_threads=6):
    """jobs: {key: (function, arguments)}. The compiled chains release the GIL, so threads run in parallel."""
    with ThreadPoolExecutor(n_threads) as pool:
        futures = {key: pool.submit(function, *args) for key, (function, args) in jobs.items()}
        return {key: future.result() for key, future in futures.items()}


def with_beta(draws):
    """Replace mu by beta = exp(mu / 2), as in the tables of the paper (p. 8)."""
    return {"phi": draws[:, 0], "sigma_eta": draws[:, 1], "beta": np.exp(draws[:, 2] / 2)}


def summarise(draws, bandwidths, weights=None):
    """One row per parameter: mean, Monte Carlo standard error, sd, quantiles and inefficiency factor.

    With importance weights, everything refers to the exact posterior (Eq. 12, p. 18).
    """
    rows = []
    for (name, x), bandwidth in zip(with_beta(draws).items(), bandwidths):
        if weights is None:
            mean, var = x.mean(), x.var()
            inefficiency = inefficiency_factor(x, bandwidth)
            q05, median, q95 = np.quantile(x, [0.05, 0.5, 0.95])
        else:
            mean, error = reweighted_mean(x, weights, bandwidth)
            var = np.sum(weights * (x - mean) ** 2)
            inefficiency = error**2 * len(x) / var
            order = np.argsort(x)
            q05, median, q95 = np.interp([0.05, 0.5, 0.95], np.cumsum(weights[order]), x[order])
        rows.append({"parameter": name, "mean": mean, "mc_se": np.sqrt(inefficiency * var / len(x)),
                     "sd": np.sqrt(var), "q05": q05, "median": median, "q95": q95, "inefficiency": inefficiency})
    return pd.DataFrame(rows)


def chain_figure(draws, color, max_lags, path):
    """Same layout as Figures 2 and 4: paths, histograms and correlograms of phi, sigma_eta and beta."""
    labels = {"phi": r"$\phi$", "sigma_eta": r"$\sigma_\eta$", "beta": r"$\beta$"}
    fig, axes = plt.subplots(3, 3, figsize=(9, 6.5), layout="constrained")
    for j, ((name, x), max_lag) in enumerate(zip(with_beta(draws).items(), max_lags)):
        step = max(1, len(x) // 5000)
        axes[0, j].plot(np.arange(0, len(x), step) / 1000, x[::step], color=color, lw=0.3)
        axes[0, j].set(title=f"{labels[name]}: draws", xlabel="sweep (thousands)")
        axes[1, j].hist(x, bins=100, density=True, color=color)
        axes[1, j].set(title=f"{labels[name]}: posterior density")
        axes[2, j].plot(autocorrelations(x, max_lag), color=color, lw=1.5)
        axes[2, j].axhline(0, color=GREY, lw=0.6)
        axes[2, j].set(title=f"{labels[name]}: autocorrelation", xlabel="lag (sweeps)", ylim=(-0.05, 1))
    fig.savefig(path)
    plt.close(fig)
