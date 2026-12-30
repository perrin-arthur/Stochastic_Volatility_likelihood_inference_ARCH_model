"""Experiment 1: Synthetic SV parameter recovery and MCMC mixing comparison.

Two simulated series, both samplers, two chain seeds each. Run from the project root (about 1 minute):
python -m experiments.exp1_synthetic
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import COLORS, FIGURES, GREY, INK, TABLES, run_parallel, summarise, with_beta
from src.data import simulating_sv
from src.diagnostics import autocorrelations
from src.mixture_sampler import importance_weights, mixture_sampler
from src.single_move import single_move_sampler

N = 1000
PHI, SIGMA_ETA, MU = 0.976, 0.166, -0.86  # close to the Sterling estimates of Table 9 (p. 21)
TRUE = {"phi": PHI, "sigma_eta": SIGMA_ETA, "beta": np.exp(MU / 2)}
N_KEEP, N_BURN = 200_000, 20_000
SERIES_SEEDS, CHAIN_SEEDS = (1, 2), (1, 2)
BANDWIDTHS = {"single-move": (2000, 4000, 2000), "mixture": (2000, 2000, 2000)}  # as in experiment 2a


def main():
    series = {seed: simulating_sv(N, MU, PHI, SIGMA_ETA, seed=seed) for seed in SERIES_SEEDS}
    samplers = {"single-move": single_move_sampler, "mixture": mixture_sampler}
    jobs = {(i, name, seed): (samplers[name], (series[i][0], N_KEEP, N_BURN, seed))
            for i in SERIES_SEEDS for name in samplers for seed in CHAIN_SEEDS}
    results = run_parallel(jobs)

    tables = []
    for (i, name, seed), result in results.items():
        summaries = {name: summarise(result.draws, BANDWIDTHS[name])}
        if name == "mixture":
            weights = importance_weights(result.log_w)
            summaries["mixture reweighted"] = summarise(result.draws, (2000, 2000, 2000), weights)
        for label, summary in summaries.items():
            tables.append(summary.assign(series=i, sampler=label, seed=seed, sweeps=N_KEEP))
    table = pd.concat(tables)
    table["true"] = table["parameter"].map(TRUE)
    table = table[["series", "sampler", "seed", "sweeps", "parameter", "true", "mean", "mc_se", "sd",
                   "q05", "q95", "inefficiency"]].sort_values(["series", "parameter", "sampler", "seed"])
    table.to_csv(TABLES / "exp1_synthetic.csv", index=False, float_format="%.6g")
    print(table.round(4).to_string(index=False))

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    h_true = series[1][1]
    axes[0].plot(h_true, color=INK, lw=0.8, label="true $h_t$")
    for name in samplers:
        axes[0].plot(results[1, name, 1].h_mean, color=COLORS[name], lw=1.5, label=f"posterior mean, {name}",
                     ls="-" if name == "single-move" else (0, (4, 3)))
    axes[0].set(title="Simulated log-volatility and its posterior mean", xlabel="$t$")
    axes[0].legend(ncols=3)
    for name in samplers:
        for seed in CHAIN_SEEDS:
            x = with_beta(results[1, name, seed].draws)["sigma_eta"]
            axes[1].plot(autocorrelations(x, 1500), color=COLORS[name], lw=1.5, label=name if seed == 1 else None)
    axes[1].axhline(0, color=GREY, lw=0.6)
    axes[1].set(title=r"Autocorrelation of the draws of $\sigma_\eta$ (two seeds)", xlabel="lag (sweeps)")
    axes[1].legend()
    fig.savefig(FIGURES / "exp1_synthetic.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
