"""Experiment 2a: Estimation on the Sterling series, Tables 1 and 5 and Figures 2, 3 and 4 of the paper.

Both samplers, three priors, two seeds, with the chain lengths of the paper. Run from the project root
(about 6 minutes): python -m experiments.exp2a_estimation
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from experiments.common import (COLORS, FIGURES, GREY, INK, TABLES, chain_figure, run_parallel, summarise,
                                with_beta)
from src.data import load_sterling_data
from src.diagnostics import autocorrelations
from src.mixture_sampler import M, Q, V2, importance_weights, mixture_sampler
from src.single_move import single_move_sampler

SAMPLERS = {"single-move": single_move_sampler, "mixture": mixture_sampler}
LENGTHS = {"single-move": (1_000_000, 50_000), "mixture": (750_000, 10_000)}  # kept and discarded sweeps
# Single-move: Table 1. Mixture: 2000 everywhere, because with 100 the estimates have not stabilised yet.
BANDWIDTHS = {"single-move": (2000, 4000, 2000), "mixture": (2000, 2000, 2000)}
# Used only to compare with Table 5. Its inefficiencies are recovered with the bandwidths of phi and beta
# swapped: everything happens as if the bandwidths were swapped in the caption.
TABLE5_BANDWIDTHS = {"caption": (2000, 2000, 100), "swapped": (100, 2000, 2000)}
SEEDS = (1, 2)
# (prior_var, phi_max). The bound 0.995 is not stated in the paper: its histograms of phi look cut there.
PRIORS = {"flat, phi < 0.995": (np.inf, 0.995), "N(0, 10)": (10.0, 1.0), "flat": (np.inf, 1.0)}

PAPER = pd.DataFrame({
    "sampler": ["single-move"] * 3 + ["mixture"] * 3,
    "parameter": ["phi", "sigma_eta", "beta"] * 2,
    "mean": [0.97762, 0.15820, 0.64884, 0.97779, 0.15850, 0.64733],
    "mc_se": [0.00013754, 0.00063273, 0.00036464, 6.6811e-05, 0.00046128, 0.00024217],
    "inefficiency": [163.55, 386.80, 12.764, 29.776, 155.42, 4.3264],
})
PAPER_SECONDS = {"single-move": 0.58295, "mixture": 2.0498}  # per 100 sweeps, Pentium Pro/200


def time_per_sweep(y):
    """Microseconds per sweep, one chain at a time, median of 5 runs of 10,000 sweeps."""
    rows = []
    for name, sampler in SAMPLERS.items():
        sampler(y, 10, 0, 1)  # compilation
        times = []
        for seed in range(5):
            start = time.perf_counter()
            sampler(y, 10_000, 0, seed)
            n_sweeps = 11_000 if name == "single-move" else 10_000  # 1,000 initial sweeps of h
            times.append((time.perf_counter() - start) / n_sweeps * 1e6)
        rows.append({"sampler": name, "microseconds_per_sweep": np.median(times),
                     "paper_seconds_per_100_sweeps": PAPER_SECONDS[name]})
    return pd.DataFrame(rows)


def mixture_figure(path):
    """Figure 3 (p. 14): chi2_1 density against the mixture, and log of the ratio of the two densities."""
    r = np.linspace(0.005, 8, 4000)
    mixture = np.sum(Q * stats.norm.pdf(np.log(r)[:, None], M, np.sqrt(V2)), axis=1) / r  # density of exp(z)
    true = stats.chi2.pdf(r, 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    axes[0].plot(r, true, color=INK, lw=2, label=r"$\chi^2_1$ density")
    axes[0].plot(r, mixture, color=COLORS["mixture"], lw=2, ls=(0, (4, 3)), label="7-component mixture")
    axes[0].set(title="Densities", ylim=(0, 2.1), xlabel=r"$\varepsilon_t^2$")
    axes[0].legend()
    axes[1].plot(r, np.log(true / mixture), color=COLORS["mixture"], lw=1.5)
    axes[1].axhline(0, color=GREY, lw=0.6)
    axes[1].set(title=r"Log of the ratio $\chi^2_1$ / mixture", xlabel=r"$\varepsilon_t^2$")
    fig.savefig(path)
    plt.close(fig)


def main():
    y = load_sterling_data().to_numpy()
    timing = time_per_sweep(y)

    jobs = {(prior, name, seed): (SAMPLERS[name], (y, *LENGTHS[name], seed, *PRIORS[prior]))
            for prior in PRIORS for name in SAMPLERS for seed in SEEDS}
    results = run_parallel(jobs)

    tables, extra = [], []
    for (prior, name, seed), result in results.items():
        summaries = {name: summarise(result.draws, BANDWIDTHS[name])}
        info = {"prior": prior, "sampler": name, "seed": seed, "accept_phi": result.accept_phi}
        if name == "mixture":
            weights = importance_weights(result.log_w)
            summaries["mixture reweighted"] = summarise(result.draws, (2000, 2000, 2000), weights)
            info |= {"sd_log_weights": result.log_w.std(), "effective_share": 1 / np.sum(weights**2) / len(weights)}
        else:
            info |= {"accept_h": result.accept_h, "old_value_kept": result.n_failed}
        extra.append(info)
        for label, summary in summaries.items():
            tables.append(summary.assign(prior=prior, sampler=label, seed=seed, sweeps=LENGTHS[name][0]))
    estimates = pd.concat(tables)[["prior", "sampler", "seed", "sweeps", "parameter", "mean", "mc_se", "sd",
                                   "q05", "median", "q95", "inefficiency"]]
    estimates.to_csv(TABLES / "exp2a_estimates.csv", index=False, float_format="%.6g")
    pd.DataFrame(extra).to_csv(TABLES / "exp2a_chains.csv", index=False, float_format="%.6g")

    # Tables 1 and 5, paper against us
    ours = estimates[estimates["prior"] == "flat, phi < 0.995"]
    comparison = PAPER.rename(columns={c: f"paper_{c}" for c in ("mean", "mc_se", "inefficiency")})
    for seed in SEEDS:
        one = ours[ours["seed"] == seed][["sampler", "parameter", "mean", "mc_se", "inefficiency"]]
        one = one.rename(columns={c: f"seed{seed}_{c}" for c in ("mean", "mc_se", "inefficiency")})
        comparison = comparison.merge(one, on=["sampler", "parameter"])
    comparison.insert(0, "table", comparison["sampler"].map({"single-move": 1, "mixture": 5}))
    comparison.to_csv(TABLES / "exp2a_table1_table5.csv", index=False, float_format="%.6g")

    # Table 5 with the bandwidths of its caption, then with those of phi and beta swapped
    table5 = []
    for label, bandwidths in TABLE5_BANDWIDTHS.items():
        rows = PAPER[PAPER["sampler"] == "mixture"][["parameter", "mc_se", "inefficiency"]].add_prefix("paper_")
        rows = rows.rename(columns={"paper_parameter": "parameter"}).assign(bandwidths=label, bandwidth=bandwidths)
        for seed in SEEDS:
            one = summarise(results["flat, phi < 0.995", "mixture", seed].draws, bandwidths)
            rows[f"seed{seed}_mc_se"] = one["mc_se"].to_numpy()
            rows[f"seed{seed}_inefficiency"] = one["inefficiency"].to_numpy()
        table5.append(rows)
    table5 = pd.concat(table5).set_index(["bandwidths", "parameter", "bandwidth"]).reset_index()
    table5.to_csv(TABLES / "exp2a_table5_bandwidths.csv", index=False, float_format="%.6g")

    # Time per sweep, and time needed for one independent draw of sigma_eta
    sigma = ours[ours["parameter"] == "sigma_eta"].groupby("sampler")["inefficiency"].mean()
    timing["inefficiency_sigma_eta"] = timing["sampler"].map(sigma)
    timing["ms_per_independent_draw"] = timing["microseconds_per_sweep"] * timing["inefficiency_sigma_eta"] / 1000
    paper_sigma = PAPER[PAPER["parameter"] == "sigma_eta"].set_index("sampler")["inefficiency"]
    timing["paper_s_per_independent_draw"] = (timing["paper_seconds_per_100_sweeps"] / 100
                                              * timing["sampler"].map(paper_sigma))
    timing.to_csv(TABLES / "exp2a_time_per_sweep.csv", index=False, float_format="%.6g")

    for table in (comparison, table5, estimates[estimates["parameter"] == "beta"], pd.DataFrame(extra), timing):
        print(table.round(5).to_string(index=False), "\n")

    chain_figure(results["flat, phi < 0.995", "single-move", 1].draws, COLORS["single-move"], (1800, 1800, 100),
                 FIGURES / "fig2_single_move.png")
    mixture_figure(FIGURES / "fig3_mixture_density.png")
    chain_figure(results["flat, phi < 0.995", "mixture", 1].draws, COLORS["mixture"], (1800, 1800, 100),
                 FIGURES / "fig4_mixture_sampler.png")

    # Light extract of the long chains: correlograms, one draw in 100, posterior means of h
    light = {}
    for name in SAMPLERS:
        result = results["flat, phi < 0.995", name, 1]
        light[f"{name}_acf"] = np.array([autocorrelations(x, 1800) for x in with_beta(result.draws).values()])
        light[f"{name}_draws"] = result.draws[::100]
        light[f"{name}_h_mean"] = result.h_mean
    light["mixture_log_w"] = results["flat, phi < 0.995", "mixture", 1].log_w[::10]
    np.savez_compressed(TABLES / "exp2a_extract.npz", **{k: v.astype("float32") for k, v in light.items()})


if __name__ == "__main__":
    main()
