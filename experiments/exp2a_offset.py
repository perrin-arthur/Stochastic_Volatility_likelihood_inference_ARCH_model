"""Experiment 2a (continued): effect of the offset c of Eq. 9 on the mixture sampler, Sterling series.

The raw means of Table 5 are not recovered with c = 0.001, the value given on p. 12. Here c varies, everything
else being as in Table 5: 750,000 sweeps, flat prior on mu, phi < 0.995, two seeds. The raw means are compared
with Tables 5 and 6 (two samplers, same approximate model), the reweighted means with Table 7 and with our
single-move chains, read from outputs/tables/exp2a_estimates.csv (run exp2a_estimation first).

Result: everything happens as if Table 5 had been computed with c close to 0.00004 (compatible range: 0.00003 to
0.00005). The reweighted means do not depend on c.

Run from the project root (about 5 minutes): python -m experiments.exp2a_offset
"""

import numpy as np
import pandas as pd

from experiments.common import TABLES, run_parallel, summarise
from src.data import load_sterling_data
from src.mixture_sampler import importance_weights, mixture_sampler

# 0.001 is the value of the paper. The others were chosen after seeing Table 5: the grid gives a range, not a proof.
OFFSETS = (1e-3, 3e-4, 2e-4, 1e-4, 7e-5, 5e-5, 4e-5, 3e-5, 2e-5, 1e-5)
SEEDS = (1, 2)
N_KEEP, N_BURN = 750_000, 10_000
PRIOR = (np.inf, 0.995)  # flat prior on mu, phi < 0.995, as in experiment 2a

PARAMETERS = ["phi", "sigma_eta", "beta"]
# Mean and Monte Carlo standard error. The error printed for phi in Table 5 looks too small by a factor of 1.6:
# everything happens as if its bandwidth were 100, too short for this chain. It is corrected here.
TABLE5 = {"phi": (0.97779, 1.6 * 6.6811e-5), "sigma_eta": (0.15850, 0.00046128), "beta": (0.64733, 0.00024217)}
TABLE6 = {"phi": (0.97780, 6.7031e-5), "sigma_eta": (0.15832, 0.00025965), "beta": (0.64767, 0.00023753)}
TABLE7 = {"phi": (0.97752, 7.0324e-5), "sigma_eta": (0.15815, 0.00024573), "beta": (0.64909, 0.00025713)}


def gap(means, errors, reference):
    """Mean of our two seeds minus the reference, in standard errors of the difference."""
    value, error = reference
    return (np.mean(means) - value) / np.sqrt(error**2 + np.sum(np.square(errors)) / len(errors) ** 2)


def single_move_reference():
    table = pd.read_csv(TABLES / "exp2a_estimates.csv")
    table = table[(table["prior"] == "flat, phi < 0.995") & (table["sampler"] == "single-move")]
    return {name: (rows["mean"].mean(), np.sqrt(np.sum(rows["mc_se"] ** 2)) / len(rows))
            for name, rows in table.groupby("parameter")}


def main():
    y = load_sterling_data().to_numpy()
    jobs = {(c, seed): (mixture_sampler, (y, N_KEEP, N_BURN, seed, *PRIOR, c)) for c in OFFSETS for seed in SEEDS}
    results = run_parallel(jobs, n_threads=10)
    single_move = single_move_reference()

    rows = []
    for c in OFFSETS:
        chains = [results[c, seed] for seed in SEEDS]
        weights = [importance_weights(chain.log_w) for chain in chains]
        raw = [summarise(chain.draws, (2000, 2000, 2000)).set_index("parameter") for chain in chains]
        swapped = [summarise(chain.draws, (100, 2000, 2000)).set_index("parameter") for chain in chains]  # see Table 5
        exact = [summarise(chain.draws, (2000, 2000, 2000), w).set_index("parameter") for chain, w in zip(chains, weights)]
        for name in PARAMETERS:
            row = {"c": c, "parameter": name}
            for seed, r, s, e in zip(SEEDS, raw, swapped, exact):
                row |= {f"raw_mean_{seed}": r.loc[name, "mean"], f"raw_mc_se_{seed}": r.loc[name, "mc_se"],
                        f"inefficiency_{seed}": s.loc[name, "inefficiency"],
                        f"reweighted_mean_{seed}": e.loc[name, "mean"], f"reweighted_mc_se_{seed}": e.loc[name, "mc_se"]}
            means, errors = ([row[f"raw_{k}_{seed}"] for seed in SEEDS] for k in ("mean", "mc_se"))
            row |= {"gap_table5": gap(means, errors, TABLE5[name]), "gap_table6": gap(means, errors, TABLE6[name])}
            means, errors = ([row[f"reweighted_{k}_{seed}"] for seed in SEEDS] for k in ("mean", "mc_se"))
            row |= {"gap_single_move": gap(means, errors, single_move[name]), "gap_table7": gap(means, errors, TABLE7[name])}
            for seed, chain, w in zip(SEEDS, chains, weights):
                row |= {f"sd_log_weights_{seed}": chain.log_w.std(), f"effective_share_{seed}": 1 / np.sum(w**2) / len(w)}
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "exp2a_offset.csv", index=False, float_format="%.6g")
    for prefix in ("raw", "inefficiency", "reweighted", "gap", "sd_log|effective"):
        print(table.set_index(["c", "parameter"]).filter(regex=prefix).round(5).to_string(), "\n")
    print("Largest absolute gap over the three parameters")
    print(table.set_index("c").filter(regex="gap").abs().groupby("c").max().round(2).to_string())


if __name__ == "__main__":
    main()
