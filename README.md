# Stochastic Volatility: Likelihood Inference and Comparison with ARCH Models

Numerical replication and empirical experiments based on **Kim, Shephard & Chib (1998)**, *"Stochastic Volatility: Likelihood Inference and Comparison with ARCH Models"*, *Review of Economic Studies*, 65(3), 361–393.

## Project Structure

- `src/data.py` & `src/loader.py`: Canonical SV simulator ($\beta = 1$ parameterization, Eq. 1) and daily market returns loader (Eq. 8).
- `src/parameters.py`: Full-conditional MCMC updates for $\sigma_\eta^2$ (Eq. 4), $\phi$ (Metropolis–Hastings, Eqs. 5–6), and $\mu$ (Eq. 7).
- `src/single_move.py`: Single-move accept/reject Gibbs sampler for latent log-volatilities $h_t$ (Eq. 3).
- `src/mixture_sampler.py`: 7-component $\log \chi_1^2$ offset mixture Gibbs sampler (Table 4), block sampling of $h$, and exact importance reweighting (Eq. 12).
- `src/particle_filter.py`: Auxiliary/accept-reject particle filter (Eqs. 13–15) and simulation-based log-likelihood evaluation (Eq. 17).
- `src/diagnostics.py`: Parzen-kernel MCMC inefficiency factors (p. 369) and Rosenblatt PIT forecast diagnostics (Eq. 16, Table 10).
- `src/garch_baseline.py`: Maximum-likelihood Gaussian GARCH(1,1) and Student-$t$ GARCH(1,1) benchmarks (Section 5).
- `experiments/`: Scripts reproducing synthetic parameter recovery, FX/commodity empirical inference, and SV vs. GARCH comparisons.
